// S2 诊断探针：引擎 mode 2（concat requant）单次最小调用 + 有界轮询。
// 目的：判定引擎 mode 2 是完成、还是挂死（ARM 永等 done）。
// 用法（板上）: ./probe_mode2
// 输出: PROBE_DONE <out0..15 hex> 或 PROBE_TIMEOUT 或 PROBE_INIT_FAIL <err>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define CTRL_PA  0x43C00000
#define ARENA_PA 0x3F000000
#define ACT_BASE 4578560        // 层表 act_base（十进制 4578560 = 0x45DD80；原 0x4578560 是进制错，指到 16MB 映射外）
static volatile uint32_t* ctrl;
static uint8_t* arena;

int main() {
    int fd_mem = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd_mem < 0) { printf("PROBE_INIT_FAIL open /dev/mem\n"); return 1; }
    ctrl = (volatile uint32_t*)mmap(0, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, fd_mem, CTRL_PA);
    if (ctrl == MAP_FAILED) { printf("PROBE_INIT_FAIL mmap ctrl\n"); return 1; }
    arena = (uint8_t*)mmap(0, 0x1000000, PROT_READ | PROT_WRITE, MAP_SHARED, fd_mem, ARENA_PA);
    if (arena == MAP_FAILED) { printf("PROBE_INIT_FAIL mmap arena\n"); return 1; }

    // 测试数据：16 字节源码（act 区 0x1000 偏移处），目的段 0x900000 偏移处
    printf("TRACE mmap_ok\n"); fflush(stdout);
    uint8_t* src = arena + ACT_BASE + 0x1000;
    uint8_t* dst = arena + ACT_BASE + 0x900000;
    volatile uint8_t* probe_base = arena;                 // 基址写入测试（区分"整区不可写"vs"偏移越界"）
    probe_base[0] = 0xA5;
    printf("TRACE base_write_ok %02x\n", probe_base[0]); fflush(stdout);
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(0x30 + i);
    memset(dst, 0xEE, 16);
    printf("TRACE data_ok\n"); fflush(stdout);

    // 寄存器：mode=2, nwords=2, za=1, Ma=q31(m≈0.47)=2018479616, ls=−1, zo=2
    const uint32_t MA = 2018479616u;
    const int32_t  LS = -1;
    ctrl[0x10 / 4] = (uint32_t)(ARENA_PA + ACT_BASE + 0x1000); ctrl[0x14 / 4] = 0;
    ctrl[0x28 / 4] = (uint32_t)(ARENA_PA + ACT_BASE + 0x900000); ctrl[0x2c / 4] = 0;
    ctrl[0x40 / 4] = 0;                    // acc_mode
    ctrl[0xa0 / 4] = 1;                    // zp_in
    ctrl[0xc8 / 4] = 2;                    // mode = concat requant
    ctrl[0xd0 / 4] = 2;                    // nwords（2×256b = 16B）
    ctrl[0xd8 / 4] = 1;                    // za = zp_in
    ctrl[0xe8 / 4] = MA;                   // q31
    ctrl[0xf8 / 4] = (uint32_t)LS;         // shift
    ctrl[0x100 / 4] = 2;                   // zo = zp_out
    ctrl[0] = 1;                           // kick
    for (long long p = 0; p < 20000000LL; p++) {
        if (ctrl[0] & 2) {                 // done
            printf("PROBE_DONE out=");
            for (int i = 0; i < 16; i++) printf("%02x", dst[i]);
            printf("\n");
            ctrl[0xc8 / 4] = 0;
            return 0;
        }
    }
    printf("PROBE_TIMEOUT mode_reg=%u ctrl0=%u\n", ctrl[0xc8 / 4], ctrl[0]);
    return 2;
}
