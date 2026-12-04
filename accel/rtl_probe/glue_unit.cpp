// S0.1 资源形状骨架（ShootLooker accel/rtl_probe）——胶水单元 glue_unit
// 目的：探"R@125 位流剩余 Slice 能否装下新单元"用的资源形状，不含精确算法（精确行为 S0.2 定点模拟器定）。
// 功能族（mode 选择，骨架只要形状）：0=requant(int8 mul+shift) 1=concat 按通道偏移拷贝
//   2=maxpool k5s1p2（行缓冲 4 行×128ch） 3=resize nearest×2。全部 64b/拍（8×int8）流水 II=1。
// 乘法套路照抄 conv_engine mode=1 add（L108-109）：乘子拆 16+17 位两段进 DSP48 25×18 口，避免走 LUT。
#include <ap_int.h>

#define GROWS 20
#define GCOLS 16               // 128ch / 8 = 16 字/行
#define MAXW (GROWS * GCOLS)   // maxpool 平面字数

void glue_unit(ap_uint<64>* gin, ap_uint<64>* gout,
               int mode, int nwords, int Ma, int ls, int zo, int za, int offw) {
// 单 bundle（同 conv_engine gmem0 的 in+acc_buf 形态：读 8/64、写 2/8，两口参数必须一致）
#pragma HLS INTERFACE m_axi port=gin  offset=slave bundle=gmem_g depth=65536 num_read_outstanding=8 max_read_burst_length=64 num_write_outstanding=2 max_write_burst_length=8
#pragma HLS INTERFACE m_axi port=gout offset=slave bundle=gmem_g depth=65536 num_read_outstanding=8 max_read_burst_length=64 num_write_outstanding=2 max_write_burst_length=8
#pragma HLS INTERFACE s_axilite port=mode  bundle=ctrl
#pragma HLS INTERFACE s_axilite port=nwords bundle=ctrl
#pragma HLS INTERFACE s_axilite port=Ma    bundle=ctrl
#pragma HLS INTERFACE s_axilite port=ls    bundle=ctrl
#pragma HLS INTERFACE s_axilite port=zo    bundle=ctrl
#pragma HLS INTERFACE s_axilite port=za    bundle=ctrl
#pragma HLS INTERFACE s_axilite port=offw  bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return bundle=ctrl

    // 乘子拆段：与 conv_engine add 相同的 17 位有符号两段（9 位输入 × 17 位 → DSP48 口内）
    const ap_int<17> Ma_lo = (ap_int<17>)(Ma & 0xFFFF);
    const ap_int<17> Ma_hi = (ap_int<17>)((Ma >> 16) & 0x1FFFF);

    if (mode == 0) {
        // requant：每字 8 元素，d=−za、×Ma 两段、>>ls、+zo、饱和 int8
        for (int i = 0; i < nwords; i++) {
#pragma HLS PIPELINE II=1
            ap_uint<64> w = gin[i];
            ap_uint<64> ow = 0;
            for (int u = 0; u < 8; u++) {
#pragma HLS UNROLL
                const ap_int<9> d = (ap_int<9>)((ap_int<8>)w.range(u * 8 + 7, u * 8)) - (ap_int<9>)za;
                const ap_int<40> p = (ap_int<40>)(d * Ma_lo) + ((ap_int<40>)(d * Ma_hi) << 16);
                ap_int<40> r = p >> ls;
                r += zo;
                if (r > 127) r = 127;
                if (r < -128) r = -128;
                ow.range(u * 8 + 7, u * 8) = (ap_uint<8>)r;
            }
            gout[i] = ow;
        }
    } else if (mode == 1) {
        // concat：按字偏移拷贝（通道偏移换算成字偏移由驱动给 offw），纯地址算术 + 直通
        for (int i = 0; i < nwords; i++) {
#pragma HLS PIPELINE II=1
            gout[i + offw] = gin[i];
        }
    } else if (mode == 2) {
        // maxpool k5s1p2：固定 20×20×128ch（GROWS×GCOLS 字）。行缓冲 4 行×16 字（LUTRAM，每行每拍 1 读口
        // → 无 BRAM 复制），窗口 5×5 字 = 每行一条 5 字滑窗移位链（行缓冲读出字移入本行链），
        // 25 路 64b max 树（24×64b 双目 max）。边缘 pad/滞后的精确下标由 S0.2 校，本骨架保结构。
        ap_uint<64> lines[4][GCOLS];
#pragma HLS ARRAY_PARTITION variable=lines complete dim=1
#pragma HLS BIND_STORAGE variable=lines type=ram_2p impl=lutram
        ap_uint<64> w5[5][5];   // [行&3 滚动 5 行][列 5 字滑窗]
#pragma HLS ARRAY_PARTITION variable=w5 complete dim=0
        for (int r = 0; r < GROWS + 4; r++) {
            for (int c = 0; c < GCOLS; c++) {
#pragma HLS PIPELINE II=1
                const int rr = r & 3;
                ap_uint<64> nw;
                if (r < GROWS) { nw = gin[r * GCOLS + c]; lines[rr][c] = nw; }
                else           { nw = lines[rr][c]; }   // 尾部 4 拍只排水，不再读 gmem
                for (int j = 4; j > 0; j--) w5[rr][j] = w5[rr][j - 1];   // 本行滑窗右移一字
                w5[rr][0] = nw;
                if (r >= 4 && c >= 4) {
                    ap_uint<64> m = 0;
                    for (int dr = 0; dr < 5; dr++) {
                        const int rw = (r - dr) & 3;     // 滑窗行 = 最新 5 行（含当前行）
                        for (int dc = 0; dc < 5; dc++) {
#pragma HLS UNROLL
                            const ap_uint<64> v = w5[rw][dc];
                            if (v > m) m = v;            // 无符号字节比最大 = 字比最大
                        }
                    }
                    gout[(r - 4) * GCOLS + (c - 4)] = m;
                }
            }
        }
    } else {
        // resize nearest×2：每输入字按字节复制成水平 2 倍字，输出行 2r 与 2r+1 同内容（垂直复制，地址算术）
        const int iw = GCOLS / 2, ih = GROWS / 2;   // 输入 10×8 字 → 输出 20×16 字
        for (int r = 0; r < ih; r++) {
            for (int c = 0; c < iw; c++) {
#pragma HLS PIPELINE II=1
                ap_uint<64> w = gin[r * iw + c];
                ap_uint<64> dw = 0;
                for (int j = 0; j < 8; j++) {
#pragma HLS UNROLL
                    const ap_uint<8> b = w.range(j * 8 + 7, j * 8);
                    dw.range(j * 16 + 15, j * 16 + 8) = b;
                    dw.range(j * 16 + 7, j * 16) = b;
                }
                const int ro = r * 2, co = c * 2;
                gout[ro * GCOLS + co] = dw;
                gout[ro * GCOLS + co + 1] = dw;
                gout[(ro + 1) * GCOLS + co] = dw;
                gout[(ro + 1) * GCOLS + co + 1] = dw;
            }
        }
    }
}
