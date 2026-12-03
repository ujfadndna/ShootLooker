// E6：ARMv7 NEON int8 卷积吞吐实测（朴素 NEON，无 im2col/Winograd——量"ARM 侧真实可达"的下限口径）。
// 对照：R@125 引擎板测 6.78 GMAC/s；调研文档曾写"ARM int8 ≈0.28 GMAC/s"但查无出处，本程序给出可复核数字。
// 用法: ./bench_conv   逐形状打印 best ms 与 GMAC/s，末行 BENCH_CONV_DONE。
// 口径：pad 环显式补零（右侧另加 16 字节防 8 路越界读）；K 维 8 路 vmull+vpadal；单输出像素逐个算。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <arm_neon.h>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double bench_shape(int cin, int cout, int k, int s, int hin, int win, int reps) {
    const int pad = (k == 3) ? 1 : 0;
    const int hout = (hin + 2 * pad - k) / s + 1, wout = (win + 2 * pad - k) / s + 1;
    const int Hp = hin + 2 * pad + 2;        // 底部再补 2 行零
    const int Wp = win + 2 * pad + 16;       // 右侧再补 16 字节零，vld1_s8 不越界
    const int K = cin * k * k;
    const long long macs = (long long)hout * wout * cout * K;

    std::vector<int8_t> pin((size_t)cin * Hp * Wp, 0);
    std::vector<int8_t> w((size_t)cout * K);
    std::vector<int32_t> out((size_t)cout * hout * wout);
    srand(12345);
    for (auto& v : w) v = (int8_t)(rand() % 256 - 128);
    for (int ci = 0; ci < cin; ci++)
        for (int y = 0; y < hin; y++)
            for (int x = 0; x < win; x++)
                pin[(((size_t)ci * Hp + (y + pad)) * Wp) + (x + pad)] = (int8_t)(rand() % 256 - 128);

    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        for (int oc = 0; oc < cout; oc++) {
            const int8_t* wc = w.data() + (size_t)oc * K;
            int32_t* orow = out.data() + (size_t)oc * hout * wout;
            for (int oy = 0; oy < hout; oy++) {
                const int iy = oy * s + pad;
                for (int ox = 0; ox < wout; ox++) {
                    const int ix = ox * s + pad;
                    int32x4_t acc = vdupq_n_s32(0);
                    int t = 0;
                    for (int ci = 0; ci < cin; ci++) {
                        const int8_t* base = pin.data() + ((size_t)ci * Hp + iy) * Wp + ix;
                        for (int ky = 0; ky < k; ky++)
                            for (int kx = 0; kx < k; kx++, t += 8) {
                                int8x8_t i8 = vld1_s8(base + ky * Wp + kx);
                                int8x8_t w8 = vld1_s8(wc + t);
                                acc = vpadalq_s16(acc, vmull_s8(i8, w8));
                            }
                    }
                    vst1q_s32(orow + oy * wout + ox, acc);
                }
            }
        }
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    printf("SHAPE cin=%3d cout=%3d k=%d s=%d %3dx%3d->%3dx%3d K=%4d MACs/帧=%6.1fM best=%7.2f ms  %5.2f GMAC/s\n",
           cin, cout, k, s, hin, win, hout, wout, K, macs / 1e6, best * 1000.0,
           (double)macs / best / 1e9);
    return (double)macs / best / 1e9;
}

int main() {
    printf("ARMV7_NEON_INT8_NAIVE (-O2 -march=armv7-a -mfpu=neon -mfloat-abi=hard)\n");
    bench_shape(16, 32, 3, 2, 160, 160, 5);     // stem 层：输出像素最多
    bench_shape(64, 128, 3, 1, 40, 40, 100);    // 中段 dense k3
    bench_shape(192, 256, 1, 1, 40, 40, 100);   // 中段 k1 大 cout
    printf("BENCH_CONV_DONE\n");
    return 0;
}
