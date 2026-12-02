// ir-yolo-edge 板端解码器 — scripts/decode_ncnn.py 同逻辑 C++ 实现（单一来源，注释互指）。
// raw: ncnn out0，dims==2 (h=4+nc+3nk, w=N)：
//      行 0..3 = cx,cy,w,h（letterbox 网格像素），
//      行 4..4+nc-1 = 各类分数（图内已含 sigmoid），
//      行 4+nc.. = (x0,y0,v0,...)（姿态模式：导出图已含 sigmoid 与网格数学，x/y 为 letterbox 像素）。
#ifndef IR_DECODE_H
#define IR_DECODE_H

#include <vector>

namespace iryl {

struct Det {
    float x1, y1, x2, y2; // 原图像素坐标
    float conf;
    int cls;
    float kpt[17][3];     // [x,y,v]，原图像素；nk=0（纯检测）时 v 全 0、x/y 置 0
};

// data: 行主序 (channels 行 × count 列)；与 decode_ncnn.py decode()/decode_pose() 一致。
// nc<0 时按 channels−4−3·nk 推；nk=0 为纯检测解码。
std::vector<Det> decode(const float* data, int channels, int count,
                        int imgsz, int orig_w, int orig_h,
                        float conf_thres = 0.25f, float iou_thr = 0.45f,
                        int nc = -1, int nk = 0);

} // namespace iryl

#endif // IR_DECODE_H
