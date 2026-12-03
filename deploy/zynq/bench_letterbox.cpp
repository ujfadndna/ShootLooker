// E6：YUYV 640x480 → RGB 320x320 letterbox 在板端 A9 上的耗时（与 pose_live.cpp 的 yuyv_to_rgb320 逐字同源）。
// 用法: ./bench_letterbox <in.yuyv> [迭代次数=100]   输入 614400 B（out/camera_link_test_*/snap_YUYV_640x480.yuyv）。
// 末行 BENCH_LETTERBOX_DONE。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <vector>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// 与 deploy/zynq/pose_live.cpp:57 同源（2 倍最近邻 + BT.601，内容 320x240 居中，上下 40 行填 114）。
static void yuyv_to_rgb320(const uint8_t* yuyv, int src_w, int src_h, std::vector<uint8_t>& out) {
    out.assign(320 * 320 * 3, 114);
    const int content_h = src_h / 2 > 320 ? 320 : src_h / 2;
    const int y_top = (320 - content_h) / 2;
    for (int oy = 0; oy < content_h; ++oy) {
        const int sy = 2 * oy;
        const uint8_t* row = yuyv + (size_t)sy * src_w * 2;
        uint8_t* dst = out.data() + ((size_t)(y_top + oy) * 320) * 3;
        for (int ox = 0; ox < 320; ++ox) {
            const int sx = 2 * ox;
            size_t pair = ((size_t)sy * src_w + (sx & ~1)) * 2;
            uint8_t y = row[(size_t)sx * 2];
            int u = row[pair + 1] - 128;
            int v = row[pair + 3] - 128;
            int r = y + ((719 * v) >> 9);
            int g = y - ((176 * u + 366 * v) >> 9);
            int b = y + ((908 * u) >> 9);
            dst[ox * 3 + 0] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : r);
            dst[ox * 3 + 1] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
            dst[ox * 3 + 2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: bench_letterbox <in.yuyv> [reps=100]\n"); return 1; }
    const int reps = argc > 2 ? atoi(argv[2]) : 100;
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 1; }
    std::vector<uint8_t> yuyv(640 * 480 * 2);
    if (fread(yuyv.data(), 1, yuyv.size(), f) != yuyv.size()) { printf("SHORT_INPUT\n"); fclose(f); return 1; }
    fclose(f);

    std::vector<uint8_t> rgb;
    double best = 1e30, sum = 0;
    for (int i = 0; i < reps; i++) {
        double t0 = now_s();
        yuyv_to_rgb320(yuyv.data(), 640, 480, rgb);
        double dt = now_s() - t0;
        sum += dt;
        if (dt < best) best = dt;
    }
    printf("LETTERBOX 640x480->320x320  best=%.3f ms  avg=%.3f ms  (%d reps)\n",
           best * 1000.0, sum / reps * 1000.0, reps);
    printf("BENCH_LETTERBOX_DONE\n");
    return 0;
}
