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
        // R3-slim：引擎 mode 3/4 已删，探针退役（发 mode=3/4 会挂死引擎）
        printf("PROBE_REMOVED mode%d (engine mode 3/4 deleted; ARM software path only)\n", mode);
        rc = 1;
    } else if (mode == 2) {
        // 多行 requant：sc=3 通道 × h=2 行 × w=20（nwrow=3）。引擎当前无 zb 旁路（恒 requant），
        // 期望 = pl_requant 链独立实现（x=code−za; SRDHM(x·Ma>>31); RDivPOT(−ls); +zo; clamp）。
        const int SC = 3, HH = 2, WW = 20, NWR = 3;
        const int WOUT = 1, STIN = HH * WOUT, KK = 4, PP = HH * KK;
        const int ZA = 1, MA = 0x40000000, LS = 0, ZO = 0;
        for (int i = 0; i < SC * STIN * 32; i++) src[i] = (uint8_t)((i * 5 - 100) & 0xFF);
        memset(dst, 0xEE, SC * PP * 8);
        ctrl[0x10 / 4] = ARENA_PA + ACT_BASE + 0x10000; ctrl[0x14 / 4] = 0;
        ctrl[0x1c / 4] = ARENA_PA; ctrl[0x20 / 4] = 0;
        ctrl[0x28 / 4] = ARENA_PA + ACT_BASE + 0x80000; ctrl[0x2c / 4] = 0;
        ctrl[0x40 / 4] = 0; ctrl[0xa0 / 4] = ZA;
        ctrl[0xc8 / 4] = 2; ctrl[0xd0 / 4] = NWR;
        ctrl[0xd8 / 4] = ZA; ctrl[0xe8 / 4] = MA; ctrl[0xf8 / 4] = LS; ctrl[0x100 / 4] = ZO;
        ctrl[0xe0 / 4] = 0;                          // zb 未用（引擎恒 requant）
        ctrl[0x48 / 4] = SC; ctrl[0x68 / 4] = HH;
        ctrl[0x70 / 4] = WOUT; ctrl[0x78 / 4] = KK;
        ctrl[0x118 / 4] = STIN; ctrl[0x108 / 4] = PP;
        ctrl[0] = 1;
        if (kick_and_wait() == 0) {
            printf("  SRC[0..31]:");
            for (int b = 0; b < 32; b++) printf(" %3d", (int8_t)src[b]);
            printf("\n  DST[0..31]:");
            for (int b = 0; b < 32; b++) printf(" %3d", (int8_t)dst[b]);
            printf("\n  DST[32..63]:");
            for (int b = 0; b < 32; b++) printf(" %3d", (int8_t)dst[32 + b]);
            printf("\n");
            int err = 0, n = 0;
            for (int ch = 0; ch < SC && err == 0; ch++)
                for (int r = 0; r < HH && err == 0; r++)
                    for (int i = 0; i < NWR; i++)
                        for (int b = 0; b < 8; b++) {
                            const int sb = (ch * STIN + r * WOUT) * 32 + i * 8 + b;
                            const int code = (int8_t)src[sb];
                            // 独立 requant 参考（gemmlowp 链，与 pl_requant/plq 逐位同形）
                            long long x = code - ZA;
                            long long ab = x * (long long)MA;
                            long long num = ab + (ab >= 0 ? (1LL << 30) : (1 - (1LL << 30)));
                            long long mag = num < 0 ? -num : num;
                            mag >>= 31;
                            long long h = num < 0 ? -mag : mag;
                            int rs = LS < 0 ? -LS : 0, lup = LS > 0 ? LS : 0;
                            long long xs = x << lup; (void)xs;
                            long long r = h;
                            if (rs > 0) {
                                long long mask = (1LL << rs) - 1;
                                long long rem = h & mask;
                                long long thr = (mask >> 1) + (h < 0 ? 1 : 0);
                                r = (h >> rs) + (rem > thr ? 1 : 0);
                            }
                            long long o = r + ZO;
                            if (o > 127) o = 127;
                            if (o < -128) o = -128;
                            const int idx = ch * PP + r * KK + i;
                            const int got = (int8_t)dst[idx * 8 + b];
                            n++;
                            if (got != (int)o) { printf("  MISMATCH ch%d r%d w%d b%d got=%d exp=%d code=%d\n", ch, r, i, b, got, (int)o, code); err = 1; break; }
                        }
            printf(err ? "PROBE_FAIL mode2rows\n" : "PROBE_PASS mode2rows (%d bytes requant bit-exact)\n", n);
            rc = err;
        } else { printf("PROBE_TIMEOUT mode2rows ctrl0=%x modereg=%x\n", ctrl[0], ctrl[0xc8 / 4]); rc = 2; }
    } else {
        printf("usage: probe_glue 2\n");
        rc = 1;
    }
    ctrl[0xc8 / 4] = 0;
    return rc;
}
