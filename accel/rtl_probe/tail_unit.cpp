// S0.1 资源形状骨架（ShootLooker accel/rtl_probe）——尾段单元 tail_unit
// 目的：探剩余 Slice 装不装得下的资源形状；精确定点行为 S0.2 定。
// 结构：9 个头张量（int8，单 m_axi 顺序布局）→ 2100 锚点流水：
//   DFL 16bin softmax（exp 查 4K×16b BRAM LUT）→ dist2bbox → sigmoid LUT → kpt 解码 → 输出 56×2100 int16。
// 面积策略：16 bin 顺序处理（II=1）不展开 → exp/sig LUT 每 LUT 单读口，BRAM 不复制；除法共享 1 个 sdiv。
#include <ap_int.h>

#define NANCH 2100
#define NBIN 16
#define LUTN 4096
#define NOUT 56    // 每锚点输出项：4 box + 1 cls + 17×3 kpt(x,y,conf)
#define HWORDS 81  // 每锚点输入字数（9 头拼接 64b/字：box DFL 8 + cls 2 + kpt xy 68 + kpt conf 3）
#define OWORDS 7   // 每锚点输出字数（56×int16 = 7×64b）

void tail_unit(ap_uint<64>* heads, ap_uint<64>* out, int n_anchors) {
#pragma HLS INTERFACE m_axi port=heads offset=slave bundle=gmem_t depth=262144 num_read_outstanding=8 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=out  offset=slave bundle=gmem_to depth=32768 num_write_outstanding=4 max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=n_anchors bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return bundle=ctrl

    // 查表 BRAM：exp 与 sigmoid 各 4K×16b（=2×RAMB36/表）；刻度/公式精确值 S0.2 定，骨架只保形状
    static ap_uint<16> exp_lut[LUTN];
    static ap_uint<16> sig_lut[LUTN];
#pragma HLS BIND_STORAGE variable=exp_lut type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=sig_lut type=ram_2p impl=bram
    for (int i = 0; i < LUTN; i++) {
#pragma HLS PIPELINE II=1
        exp_lut[i] = (ap_uint<16>)(0x10000u >> (i >> 8));        // 形状占位：单调递减指数近似
        sig_lut[i] = (ap_uint<16>)((i >= 2048) ? 0xF000u : 0x1000u);
    }

    int hbase = 0;      // 递增基址（连续访问，可推断突发）；乘法变址 SYNCHK 200-61 不支持
    int obase = 0;
    for (int a = 0; a < n_anchors; a++) {
        // 每锚点 81 个 64b 字流式读入（顺序 II=1，单口 BRAM 不复制）
        ap_uint<64> hw[HWORDS];
        for (int w = 0; w < HWORDS; w++) {
#pragma HLS PIPELINE II=1
            hw[w] = heads[hbase + w];
        }
        hbase += HWORDS;
        ap_uint<64> ow[OWORDS];
        for (int o = 0; o < NOUT; o++) {
            // softmax 路径（box DFL / kpt x,y）：两遍 16 bin；sigmoid 路径（cls / kpt conf）：单值查表
            const bool sm = (o < 8) || (o >= 9 && o < 41);   // 形状占位：0-7 box、9-40 kpt xy 走 softmax
            ap_int<16> res = 0;
            if (sm) {
                ap_uint<32> esum = 0;
                ap_uint<32> wsum = 0;
                // 第一遍：exp 查表累加
                for (int b = 0; b < NBIN; b++) {
#pragma HLS PIPELINE II=1
                    const int wi = (o * NBIN + b) >> 3;      // 字下标，byte 段 = b&7
                    const ap_uint<8> x = hw[wi].range((b & 7) * 8 + 7, (b & 7) * 8);
                    const ap_uint<16> e = exp_lut[(x * 16) & (LUTN - 1)];
                    esum += e;
                    wsum += (ap_uint<32>)b * e;              // 加权和（bin×prob）
                }
                // 归一化：一次顺序除法（共享 sdiv，2.1 万次/帧 ÷ 帧预算 13ms 内），商取 8.8 定位由 S0.2 校
                const ap_uint<16> inv = (ap_uint<16>)(((ap_uint<32>)1 << 20) / ((esum != 0) ? esum : (ap_uint<32>)1));
                ap_uint<32> acc = 0;
                for (int b = 0; b < NBIN; b++) {
#pragma HLS PIPELINE II=1
                    const int wi = (o * NBIN + b) >> 3;
                    const ap_uint<8> x = hw[wi].range((b & 7) * 8 + 7, (b & 7) * 8);
                    const ap_uint<16> e = exp_lut[(x * 16) & (LUTN - 1)];
                    acc += (ap_uint<32>)b * e;               // 第二遍重算加权（省 16 深缓冲）
                }
                res = (ap_int<16>)((acc >> 4) * inv);        // dist2bbox 前的 DFL 期望值（粗定位）
            } else {
                const int wi = (o * NBIN) >> 3;
                const ap_uint<8> x = hw[wi].range((o & 7) * 8 + 7, (o & 7) * 8);
                res = (ap_int<16>)sig_lut[x & (LUTN - 1)];   // sigmoid LUT
            }
            ow[o >> 2].range((o & 3) * 16 + 15, (o & 3) * 16) = (ap_uint<16>)res;
        }
        for (int w = 0; w < OWORDS; w++) {
#pragma HLS PIPELINE II=1
            out[obase + w] = ow[w];
        }
        obase += OWORDS;
    }
}
