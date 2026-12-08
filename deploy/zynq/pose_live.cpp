// pose_live — 可见光骨架演示（ShootLooker）。
// 数据流：UVC 相机（YUYV 640x480@~25fps）→ ARM 2 倍降采样 letterbox 到 320×320 RGB
//        → PlFull（v2 blob：73 图卷积走 PL 引擎，胶水 + 姿态尾部在 ARM）→ decode（框 + COCO-17 关键点）
//        → TCP：IRYR = JSON（boxes 每框 6+51 数 = 坐标/置信度/17×3 关键点） + IRYF = 320×320 RGB 帧。
// 不依赖 ncnn（与 ir_infer 的差别：无红外窗口、无 LCD、无 ncnn fp32 回退路径）。
// 协议与 host/protocol.py、host/pose_view.py 互指。
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <cerrno>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "decode.h"
#include "pl_full.h"
#include "v4l2_cap.h"

namespace {

struct Args {
    int port = 5000;
    const char* uvc = "/dev/video0";
    const char* blob = "/root/shootlooker/pose_blob.bin";
    const char* ops = "/root/shootlooker/pose_ops.bin";
    float conf = 0.25f;
    float iou = 0.45f;
    int cam_w = 640, cam_h = 480;
    int dump_every = 0;              // 诊断：每 N 帧落盘 (rgb, out0, json) 三件套
    const char* dump_dir = "out_dump";
};

bool send_all(int c, const char* buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t k = send(c, buf + off, n - off, MSG_NOSIGNAL);
        if (k <= 0) return false;
        off += (size_t)k;
    }
    return true;
}

bool send_msg(int c, const char* magic, const std::string& body) {
    uint32_t n = (uint32_t)body.size();
    char hdr[8];
    memcpy(hdr, magic, 4);
    memcpy(hdr + 4, &n, 4);
    return send_all(c, hdr, 8) && (n == 0 || send_all(c, body.data(), body.size()));
}

// YUYV 640x480 → RGB 320x320 letterbox（内容 320x240 居中，上下各 40 行填 114）。
// 2 倍最近邻降采样直接从 YUYV 取点；BT.601 转换与 ncnn from_pixels 同族。
void yuyv_to_rgb320(const uint8_t* yuyv, int src_w, int src_h, std::vector<uint8_t>& out) {
    out.assign(320 * 320 * 3, 114);
    const int content_h = src_h / 2 > 320 ? 320 : src_h / 2;   // 640x480 → 320x240
    const int y_top = (320 - content_h) / 2;
    for (int oy = 0; oy < content_h; ++oy) {
        const int sy = 2 * oy;
        const uint8_t* row = yuyv + (size_t)sy * src_w * 2;
        uint8_t* dst = out.data() + ((size_t)(y_top + oy) * 320) * 3;
        for (int ox = 0; ox < 320; ++ox) {
            const int sx = 2 * ox;
            // E8 根因修复：row 已指向源行 sy 起点，U/V 必须用行内偏移；旧代码把全图偏移 pair
            // 叠加在 row 上 → 色度从错误行采样（亮度对、色度乱）→ 检测框正常但关键点头崩塌。
            size_t pair = ((size_t)sx & ~1) * 2;
            uint8_t y = row[(size_t)sx * 2];
            int u = row[pair + 1] - 128;
            int v = row[pair + 3] - 128;
            int r = y + ((719 * v) >> 9);            // ≈1.402·v
            int g = y - ((176 * u + 366 * v) >> 9);  // ≈0.344·u + 0.714·v
            int b = y + ((908 * u) >> 9);            // ≈1.772·u
            dst[ox * 3 + 0] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : r);
            dst[ox * 3 + 1] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
            dst[ox * 3 + 2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
        }
    }
}

struct Live {
    std::mutex mu;
    std::string json;                  // 最新 IRYR payload
    std::vector<uint8_t> frame;        // 最新 IRYF payload（320*320*3）
    bool has = false;
};

} // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? argv[++i] : ""; };
        if (s == "--port") a.port = atoi(next());
        else if (s == "--uvc") a.uvc = next();
        else if (s == "--blob") a.blob = next();
        else if (s == "--ops") a.ops = next();
        else if (s == "--conf") a.conf = atof(next());
        else if (s == "--iou") a.iou = atof(next());
        else if (s == "--dump-every") a.dump_every = atoi(next());
        else if (s == "--dump-dir") a.dump_dir = next();
        else { fprintf(stderr, "unknown arg %s\n", s.c_str()); return 2; }
    }

    PlFull pf;
    if (!pf.init(a.blob, a.ops)) { fprintf(stderr, "INIT_FAIL %s\n", pf.err.c_str()); return 1; }
    if (!pf.is_pose()) { fprintf(stderr, "blob 不是姿态版（需要 v2 ops 文件）\n"); return 1; }
    printf("INIT_OK convs=%zu ops=%zu out0_rows=%d\n", pf.n_convs(), pf.n_ops(), pf.out0_rows());

    iryl::V4l2Capture cam;
    bool cam_ok = cam.open(a.uvc, a.cam_w, a.cam_h);
    if (!cam_ok) {
        fprintf(stderr, "CAM_OPEN_FAIL %s（相机插 USB-A 口；只允许 YUYV 640x480）\n", a.uvc);
        // 相机缺席不退出：照常起 TCP，IRYR 里 cam_ok=false
    } else {
        cam.start();
    }

    Live live;
    std::atomic<bool> running{true};

    // 推理线程：取最新帧 → letterbox → PlFull → 解码 → 打 JSON
    std::thread infer([&]() {
        std::vector<uint8_t> yuyv(a.cam_w * a.cam_h * 2), rgb;
        long frames_done = 0;
        while (running) {
            if (!cam_ok) { usleep(500 * 1000); continue; }
            unsigned n = cam.latest(yuyv.data(), (unsigned)yuyv.size());   // 只保留最新帧（V4l2Capture 语义）
            if (n == 0) { usleep(20 * 1000); continue; }
            double t0 = pf.conv_ms * 0;                          // 计时起点见下
            struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
            double t_cap = ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
            yuyv_to_rgb320(yuyv.data(), a.cam_w, a.cam_h, rgb);
            clock_gettime(CLOCK_MONOTONIC, &ts);
            double t_pre = ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
            std::vector<float> out0(pf.out0_rows() * 2100);
            if (!pf.run(rgb.data(), out0.data())) {
                fprintf(stderr, "RUN_FAIL %s\n", pf.err.c_str());
                break;
            }
            clock_gettime(CLOCK_MONOTONIC, &ts);
            double t_inf = ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
            std::vector<iryl::Det> dets = iryl::decode(out0.data(), pf.out0_rows(), 2100,
                                                       320, a.cam_w, a.cam_h, a.conf, a.iou, 1, 17);
            clock_gettime(CLOCK_MONOTONIC, &ts);
            double t_post = ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;

            char buf[256];   // E8 修复：ms 对象 7 字段 ~110B、尾段 dev/pose/w/h ~105B，64B 会被 snprintf 截断出非法 JSON
            std::string json = "{\"boxes\":[";
            for (size_t i = 0; i < dets.size(); ++i) {
                const iryl::Det& d = dets[i];
                json += (i ? "," : "");
                snprintf(buf, sizeof buf, "[%.1f,%.1f,%.1f,%.1f,%.3f,0", d.x1, d.y1, d.x2, d.y2, d.conf);
                json += buf;
                for (int k = 0; k < 17; ++k) {
                    snprintf(buf, sizeof buf, ",%.1f,%.1f,%.2f", d.kpt[k][0], d.kpt[k][1], d.kpt[k][2]);
                    json += buf;
                }
                json += "]";
            }
            json += "],\"ms\":{";
            snprintf(buf, sizeof buf, "\"cap\":%.1f,\"pre\":%.1f,\"infer\":%.1f,\"post\":%.1f,\"conv\":%.1f,\"glue\":%.1f,\"tail\":%.1f",
                     t_pre - t_cap, t_inf - t_pre, 0.0, t_post - t_inf, pf.conv_ms, pf.glue_ms, pf.tail_ms);
            json += buf;
            snprintf(buf, sizeof buf, "},\"dev\":\"shootlooker\",\"pose\":true,\"conf\":%.2f,\"iou\":%.2f,"
                     "\"w\":320,\"h\":320,\"src_w\":%d,\"src_h\":%d,\"cam_ok\":%s}",
                     a.conf, a.iou, a.cam_w, a.cam_h, cam_ok ? "true" : "false");
            json += buf;
            {
                std::lock_guard<std::mutex> lk(live.mu);
                live.json = json;
                live.frame = rgb;
                live.has = true;
            }
            // 诊断三件套：同一拍的 (模型输入帧, 引擎原始 out0, 解码 JSON) 落盘，PC 端逐行对拍用
            if (a.dump_every > 0 && (frames_done % a.dump_every) == 0) {
                char p1[512], p2[512], p3[512];
                snprintf(p1, sizeof p1, "%s/d%06ld.rgb", a.dump_dir, frames_done);
                snprintf(p2, sizeof p2, "%s/d%06ld.out0.bin", a.dump_dir, frames_done);
                snprintf(p3, sizeof p3, "%s/d%06ld.json", a.dump_dir, frames_done);
                FILE* f1 = fopen(p1, "wb");
                if (f1) { fwrite(rgb.data(), 1, rgb.size(), f1); fclose(f1); }
                FILE* f2 = fopen(p2, "wb");
                if (f2) { fwrite(out0.data(), 4, out0.size(), f2); fclose(f2); }
                FILE* f3 = fopen(p3, "wb");
                if (f3) { fwrite(json.data(), 1, json.size(), f3); fclose(f3); }
            }
            ++frames_done;
        }
    });

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)a.port);
    if (bind(srv, (sockaddr*)&addr, sizeof addr) < 0 || listen(srv, 2) < 0) {
        fprintf(stderr, "BIND_FAIL port %d\n", a.port);
        return 1;
    }
    printf("POSE_LIVE_READY port=%d\n", a.port);

    while (running) {
        int c = accept(srv, nullptr, nullptr);
        if (c < 0) continue;
        {   // E8 修复：2s 发送超时 + 无延迟——死客户端不再卡死服务循环（卡 accept 尾单）
            struct timeval tv{2, 0};
            setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
            int nd = 1;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof nd);
        }
        while (true) {
            {   // 客户端断开检测（FIN 或 RST 即退出本连接，回到 accept 服务下一个）
                char pk;
                ssize_t n = recv(c, &pk, 1, MSG_PEEK | MSG_DONTWAIT);
                if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) break;
            }
            Live snapshot;
            { std::lock_guard<std::mutex> lk(live.mu);
              if (!live.has) { usleep(50 * 1000); continue; }
              snapshot.json = live.json; snapshot.frame = live.frame; }
            if (!send_msg(c, "IRYR", snapshot.json)) break;
            std::string frame((const char*)snapshot.frame.data(), snapshot.frame.size());
            if (!send_msg(c, "IRYF", frame)) break;
            usleep(120 * 1000);   // ~8 Hz 下发
        }
        close(c);
    }
    running = false;
    infer.join();
    pf.close();
    return 0;
}
