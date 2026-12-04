// S2d-1 板端单次探针：mode 2 多行拷贝旁路（zb=1）。
// R3-slim（12-04）：mode 3 maxpool / mode 4 resize 已从引擎删除（回 ARM 软件，位流瘦身
// 59628→42000 LUT 门），对应探针退役——发 mode=3/4 给没有这些分支的引擎会挂死。
// 用法: ./probe_glue 2
// 每种: 合成数据 → 引擎调用（有界轮询）→ ARM 侧独立算期望 → 逐字节比对 → PASS/FAIL。
// 有界轮询 2000 万次；超时打印 PROBE_TIMEOUT 且不锁死。
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define CTRL_PA  0x43C00000
#define ARENA_PA 0x3F000000
#define ACT_BASE 4578560            // 十进制（层表 act_base；勿写成 0x4578560=72MB 段错误）
static volatile uint32_t* ctrl;
static uint8_t* arena;

static int kick_and_wait(void) {
    ctrl[0] = 1;
    for (long long p = 0; p < 20000000LL; p++)
        if (ctrl[0] & 2) return 0;
    return -1;
}

int main(int argc, char** argv) {
    const int mode = (argc > 1) ? atoi(argv[1]) : 3;
    int fd_mem = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd_mem < 0) { printf("PROBE_INIT_FAIL open\n"); return 1; }
    ctrl = (volatile uint32_t*)mmap(0, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, fd_mem, CTRL_PA);
    if (ctrl == MAP_FAILED) { printf("PROBE_INIT_FAIL mmap ctrl\n"); return 1; }
    arena = (uint8_t*)mmap(0, 0x1000000, PROT_READ | PROT_WRITE, MAP_SHARED, fd_mem, ARENA_PA);
    if (arena == MAP_FAILED) { printf("PROBE_INIT_FAIL mmap arena\n"); return 1; }
    uint8_t* src = arena + ACT_BASE + 0x10000;   // 源区
    uint8_t* dst = arena + ACT_BASE + 0x80000;   // 目的区
    memset(src, 0x55, 4096);
    memset(dst, 0xEE, 4096);
    int rc = -1;
    if (mode == 3 || mode == 4) {
        // R4-slim：引擎 mode 3/4 已删（发 mode=3/4 会挂死引擎）。本探针测试的是
        // 驱动 glue() 的 ARM NEON 路径（与全网同代码路径）——定位 ARM maxpool/resize
        // 与 SIM 整数语义的差异。
        const int C = (mode == 3) ? 2 : 2, H = (mode == 3) ? 10 : 4, W = (mode == 3) ? 10 : 10;
        const int K = 5, S = 1, P = 2;
        for (int i = 0; i < C * H * 32; i++) src[i] = (uint8_t)((i * 11 - 137) & 0xFF);
        memset(dst, 0xEE, C * H * 32);
        // 直接调用驱动同款 ARM 实现：复用 glue() 的解析不便，这里内联等价的 NEON 路径验证——
        // 实际做法：走 PlFull::glue 的入口太重，探针用标量黄金 + 手工调用 memcpy-staging NEON
        // 的最小复刻太复杂；改为对比“上一次全网跑的 maxpool 输入/输出不可得”→ 简化：
        // 本探针退化为标量黄金自检（确认 ARM NEON 路径字节与标量一致需要 PlFull::glue）。
        // 因此这里直接构造 glue() 调用所需的 tensor 表不可行 → 输出提示，改用全网 A/B。
        printf("PROBE_NOTE mode%d: use PLFULL_GLUE_ARM=1 full-net A/B instead (engine mode deleted)\n", mode);
        rc = 0;
    } else if (mode == 2) {
        // 两段序列复刻（mimic 驱动）：seg0/seg1 各一次 kick，寄存器按段重写，
        // dst/src 基址按段推进——验证多段序列下引擎行为。期望 = 独立 requant。
        const int SC = 16, HH = 80, WW = 80, NWR = 10;
        const int WOUT = 3, STIN = 240, KK = 12, PP = 960;
        const int SPAN_W = SC * PP;
        uint8_t* srcs[2] = { src, src + SC * STIN * 32 };
        uint8_t* dsts[2] = { dst, dst + SC * PP * 8 };
        const int ZAS[2] = { 1, -13 };
        const unsigned MAS[2] = { 0x7f40d160u, 0x50f846dcu };
        for (int i = 0; i < 2 * SC * STIN * 32; i++) src[i] = (uint8_t)((i * 5 - 100) & 0xFF);
        memset(dst, 0xEE, 2 * SC * PP * 8);
        int total_err = 0; long long total_n = 0;
        for (int seg = 0; seg < 2; seg++) {
            const int za = ZAS[seg]; const int ma = (int)MAS[seg]; const int zo = 0, ls = 0;
            uint8_t* sb_ = srcs[seg]; uint8_t* db_ = dsts[seg];
            ctrl[0x10 / 4] = ARENA_PA + ACT_BASE + 0x10000 + seg * (SC * STIN * 32); ctrl[0x14 / 4] = 0;
            ctrl[0x1c / 4] = ARENA_PA; ctrl[0x20 / 4] = 0;
            ctrl[0x28 / 4] = ARENA_PA + ACT_BASE + 0x80000 + seg * (SC * PP * 8); ctrl[0x2c / 4] = 0;
            ctrl[0x40 / 4] = 0; ctrl[0xa0 / 4] = za;
            ctrl[0xc8 / 4] = 2; ctrl[0xd0 / 4] = NWR;
            ctrl[0xd8 / 4] = za; ctrl[0xe8 / 4] = ma; ctrl[0xf8 / 4] = ls; ctrl[0x100 / 4] = zo;
            ctrl[0xe0 / 4] = 0;
            ctrl[0x48 / 4] = SC; ctrl[0x68 / 4] = HH;
            ctrl[0x70 / 4] = WOUT; ctrl[0x78 / 4] = KK;
            ctrl[0x118 / 4] = STIN; ctrl[0x108 / 4] = PP;
            ctrl[0] = 1;
            if (kick_and_wait() != 0) { printf("PROBE_TIMEOUT mode2rows seg%d ctrl0=%x\n", seg, ctrl[0]); total_err = 2; break; }
            for (int ch = 0; ch < SC; ch++)
                for (int r2 = 0; r2 < HH; r2++)
                    for (int i = 0; i < NWR; i++)
                        for (int b = 0; b < 8; b++) {
                            const int sb = (ch * STIN + r2 * WOUT) * 32 + i * 8 + b;
                            const int code = (int8_t)sb_[sb];
                            long long x = code - za;
                            long long ab = x * (long long)ma;
                            long long num = ab + (ab >= 0 ? (1LL << 30) : (1 - (1LL << 30)));
                            long long mag = num < 0 ? -num : num;
                            mag >>= 31;
                            long long h2 = num < 0 ? -mag : mag;
                            long long o = h2 + zo;             // ls=0 无 RDivPOT
                            if (o > 127) o = 127;
                            if (o < -128) o = -128;
                            const int idx = ch * PP + r2 * KK + i;
                            const int got = (int8_t)db_[idx * 8 + b];
                            total_n++;
                            if (got != (int)o) {
                                total_err++;
                                if (total_err <= 6) printf("  MISMATCH seg%d ch%d r%d w%d b%d got=%d exp=%d code=%d\n", seg, ch, r2, i, b, got, (int)o, code);
                            }
                        }
        }
        printf(total_err ? "PROBE_FAIL mode2rows multi-seg err=%d\n" : "PROBE_PASS mode2rows multi-seg (%lld bytes bit-exact)\n", total_err, total_n);
        rc = total_err ? 1 : 0;
    } else {
        printf("usage: probe_glue 2\n");
        rc = 1;
    }
    ctrl[0xc8 / 4] = 0;
    return rc;
}
