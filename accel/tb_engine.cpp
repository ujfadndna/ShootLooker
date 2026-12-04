// conv_engine 的 csim 对拍：读 scripts/gen_engine_vectors.py 导出的逐层向量，逐位比对。
// 向量来自模拟器跑真实图片的中间张量，所以这是整网级联下的逐层对拍。
// v2：头部 15→16 整数（h[15]=acc_mode）。acc_mode=1 的记录 out 槽存的是期望的 int32 部分和，
// acc_mode=2 的记录在比对前把上一次写进 acc 暂存区的部分和读回（驱动/板上同一物理区）。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <map>
#include <ap_int.h>

void conv_engine(ap_uint<256>* in, ap_uint<256>* wp, ap_uint<64>* out,
                 ap_uint<256>* acc_buf, int acc_mode,
                 int cin, int cout, int hin, int win, int hout, int wout,
                 int k, int stride, int pad, int oc_tiles,
                 int has_silu, int zp_in, int zp_mid, int zp_out,
                 int w_off, int p_off,
                 int mode, int nwords, int za, int zb, int Ma, int Mb, int ls, int zo,
                 int P, int ST, int STin, int rpb, int pblk, int lw, int sRn,
                 int plane_words, int cinnw, int resident);

int mode2_ref(int8_t code, int za, int Ma, int ls, int zo) {
    // S0.2 规范 §1 concat requant 的独立 host 实现（不依赖 pl_requant.h，交叉背书）：
    // x=sat32(code−za); xs=sat32(x<<max(ls,0)); ab=xs·q31; SRDHM→RDivPOT(max(−ls,0)); +zo; clamp8
    long long x = (long long)code - za;
    if (x > 2147483647LL) x = 2147483647LL;
    if (x < -2147483648LL) x = -2147483648LL;
    int lup = ls > 0 ? ls : 0;
    long long xs = x << lup;
    if (xs > 2147483647LL) xs = 2147483647LL;
    if (xs < -2147483648LL) xs = -2147483648LL;
    long long ab = xs * (long long)Ma;
    long long num = ab + (ab >= 0 ? (1LL << 30) : (1 - (1LL << 30)));   // SRDHM 半值远离零
    long long mag = num < 0 ? -num : num;
    mag >>= 31;                                                          // 向零截移
    long long h = num < 0 ? -mag : mag;
    int rs = ls < 0 ? -ls : 0;
    long long r = h;
    if (rs > 0) {
        long long mask = (1LL << rs) - 1;
        long long rem = h & mask;
        long long thr = (mask >> 1) + (h < 0 ? 1 : 0);   // gemmlowp 原版：正数阈值 2^(rs−1)−1、负数 2^(rs−1)
        r = (h >> rs) + (rem > thr ? 1 : 0);             // 严格大于才进位
    }
    long long o = r + zo;
    if (o > 127) o = 127;
    if (o < -128) o = -128;
    return (int)o;
}

void tb_mode2_unit() {
    // S2a mode 2 单元向量：8 × 256bit 字 = 256 元素覆盖全部 int8 码，4 组参数（za/ls 正负、q31 边界）。
    // nwords 语义 = 256 位字数（驱动 ceil(w/32)）。黄金 = mode2_ref 逐元素独立实现。
    struct KV { int za, Ma, ls, zo; } kv[4] = {
        {5, (int)0x6F0972CA, 2, -3},      // 正 shift、普通 zp
        {-128, (int)0x5253D2E5, -3, 120}, // 负 shift（走 RDivPOT）、za 下界
        {127, (int)0x40000000, 0, -128},  // q31 下边界、zo 下界、za 上界
        {-13, (int)0x71522C4B, -1, 7},    // 负 shift 单步
    };
    const int NW = 32;                    // 64 位字数 = 256 元素（新合同：nwords = ceil(w/8)）
    std::vector<ap_uint<256> > in2(NW / 4), acc2(8);
    for (int i = 0; i < NW * 8; i++) {
        ap_uint<8> code = (ap_uint<8>)(i - 128);          // 全码覆盖：-128..127
        in2[i / 32].range((i % 32) * 8 + 7, (i % 32) * 8) = code;
    }
    std::vector<ap_uint<64> > out2(NW);
    int total_err = 0;
    for (int t = 0; t < 4; t++) {
        conv_engine(in2.data(), in2.data(), out2.data(), acc2.data(), 0,
                    1, 0, 0, 0, 1, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    2, NW, kv[t].za, 0, kv[t].Ma, 0, kv[t].ls, kv[t].zo,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        int err = 0, first = -1;
        for (int i = 0; i < NW * 8; i++) {
            int got = (int8_t)out2[i / 8].range((i % 8) * 8 + 7, (i % 8) * 8);
            int exp = mode2_ref((int8_t)(i - 128), kv[t].za, kv[t].Ma, kv[t].ls, kv[t].zo);
            if (got != exp) { if (first < 0) first = i; err++; }
        }
        total_err += err;
        printf("MODE2_UNIT t%d za=%d Ma=0x%08X ls=%2d zo=%4d ERR=%d/256 first=%d\n",
               t, kv[t].za, (unsigned)kv[t].Ma, kv[t].ls, kv[t].zo, err, first);
    }
    printf(total_err ? "MODE2_UNIT_FAIL\n" : "MODE2_UNIT_PASS\n");
    if (total_err) exit(1);
}

void tb_mode2_rows_unit() {
    // S2d-1 多行向量：sc=3 通道 × h=2 行 × w=20（nwrow=3），src/dst 行距与通道距含 padding 间隙。
    // 黄金 = mode2_ref 逐元素；只比每行真实 w 字节（行内/行间 padding 不消费）。
    struct KV { int za, Ma, ls, zo; } kv[2] = {
        {5, (int)0x6F0972CA, 2, -3},
        {-13, (int)0x71522C4B, -1, 7},
    };
    const int sc = 3, h = 2, w = 20, nwrow = (w + 7) / 8;      // 3
    const int wout = 1, k = 4, STin = h * wout, P = h * k;     // src rs=32B(1 字)、dst rs=32B(4 字)
    const int src_words = sc * STin, dst_words = sc * P;
    std::vector<ap_uint<256> > in2(src_words), acc2(8);
    for (int i = 0; i < src_words * 32; i++) {
        int v = ((i * 5 - 100) % 256 + 256) % 256 - 128;       // [-128,127] 确定性铺满
        in2[i / 32].range((i % 32) * 8 + 7, (i % 32) * 8) = (ap_uint<8>)v;
    }
    std::vector<ap_uint<64> > out2(dst_words);
    int total_err = 0;
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < dst_words; i++) out2[i] = 0xA5A5A5A5A5A5A5A5ULL;   // 预填毒值
        conv_engine(in2.data(), in2.data(), out2.data(), acc2.data(), 0,
                    sc, 0, 0, 0, h, wout, k, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    2, nwrow, kv[t].za, 0, kv[t].Ma, 0, kv[t].ls, kv[t].zo,
                    P, 0, STin, 0, 0, 0, 0, 0, 0, 0);
        int err = 0, first = -1;
        for (int ch = 0; ch < sc; ch++)
            for (int r = 0; r < h; r++)
                for (int i = 0; i < nwrow; i++)
                    for (int b = 0; b < 8; b++) {
                        const int idx = ch * P + r * k + i;
                        const int bit = idx * 64 + b * 8;
                        const int sb = (ch * STin + r * wout) * 32 + i * 8 + b;
                        const int8_t code = (int8_t)in2[sb / 32].range((sb % 32) * 8 + 7, (sb % 32) * 8);
                        const int got = (int8_t)out2[idx].range(b * 8 + 7, b * 8);
                        const int exp = (b < w - i * 8) ? mode2_ref(code, kv[t].za, kv[t].Ma, kv[t].ls, kv[t].zo) : got;
                        if (got != exp) { if (first < 0) first = bit; err++; }
                    }
        total_err += err;
        printf("MODE2_ROWS t%d za=%d ls=%2d ERR=%d/%d first=%d\n", t, kv[t].za, kv[t].ls, err, sc * h * nwrow * 8, first);
    }
    printf(total_err ? "MODE2_ROWS_FAIL\n" : "MODE2_ROWS_PASS\n");
    if (total_err) exit(1);
}

void tb_mode2_real_unit() {
    // v7 真形状单元：覆盖板上全部 concat 段的 (wout,k,nwords) 组合 + 超 M2_ROWS=128 行的分块路径（h=130）
    // + 行尾半字（w 非 8 的倍数时末字含源行填充字节，只比 w 以内）。黄金 = mode2_ref 逐元素。
    struct Shape { int sc, h, w, wout, k; } sh[4] = {
        {16, 80, 80, 3, 12},    // model.2：rs=96，w=80（10 字恰满）
        {32, 40, 40, 2, 8},     // model.4：rs=64，w=40（5 字恰满）
        {128, 10, 10, 1, 4},    // SPPF/P3：rs=32，w=10（2 字，末字后 6B 为填充）
        {2, 130, 20, 1, 4},     // 超 128 行 → 两块；w=20（3 字，末字后 4B 为填充）
    };
    struct KV { int za, Ma, ls, zo; } kv[2] = { {5, (int)0x6F0972CA, 2, -3}, {-128, (int)0x5253D2E5, -3, 120} };
    int total_err = 0;
    for (int s = 0; s < 4; s++) {
        const int sc = sh[s].sc, h = sh[s].h, w = sh[s].w, wout = sh[s].wout, k = sh[s].k;
        const int nwrow = (w + 7) / 8, STin = h * wout, P = h * k;
        const int src_words = sc * STin, dst_words = sc * P;
        std::vector<ap_uint<256> > in2(src_words), acc2(8);
        std::vector<ap_uint<64> > out2(dst_words);
        for (int i = 0; i < src_words * 32; i++) {
            const int v = ((i * 7 + s * 31) % 256) - 128;     // [-128,127] 确定性铺满
            in2[i / 32].range((i % 32) * 8 + 7, (i % 32) * 8) = (ap_uint<8>)v;
        }
        for (int t = 0; t < 2; t++) {
            for (int i = 0; i < dst_words; i++) out2[i] = 0xA5A5A5A5A5A5A5A5ULL;   // 预填毒值
            conv_engine(in2.data(), in2.data(), out2.data(), acc2.data(), 0,
                        sc, 0, 0, 0, h, wout, k, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        2, nwrow, kv[t].za, 0, kv[t].Ma, 0, kv[t].ls, kv[t].zo,
                        P, 0, STin, 0, 0, 0, 0, 0, 0, 0);
            int err = 0, first = -1, ncmp = 0;
            for (int ch = 0; ch < sc; ch++)
                for (int r = 0; r < h; r++)
                    for (int i = 0; i < nwrow; i++)
                        for (int b = 0; b < 8 && i * 8 + b < w; b++) {
                            const int sb = (ch * STin + r * wout) * 32 + i * 8 + b;
                            const int idx = ch * P + r * k + i;
                            const int got = (int8_t)out2[idx].range(b * 8 + 7, b * 8);
                            const int8_t code = (int8_t)in2[sb / 32].range((sb % 32) * 8 + 7, (sb % 32) * 8);
                            const int exp = mode2_ref(code, kv[t].za, kv[t].Ma, kv[t].ls, kv[t].zo);
                            ncmp++;
                            if (got != exp) { if (first < 0) first = idx * 64 + b * 8; err++; }
                        }
            total_err += err;
            printf("MODE2_REAL s%d sc=%d h=%d w=%d wout=%d k=%d t%d ERR=%d/%d first=%d\n",
                   s, sc, h, w, wout, k, t, err, ncmp, first);
        }
    }
    printf(total_err ? "MODE2_REAL_FAIL\n" : "MODE2_REAL_PASS\n");
    if (total_err) exit(1);
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);
    tb_mode2_unit();
    tb_mode2_rows_unit();
    tb_mode2_real_unit();
    // R3-slim：tb_mode34_unit 已随引擎 mode 3/4 删除（mode 3/4 回 ARM 软件，见 pl_full.cpp glue）。
    // cosim 最小化开关：只跑 mode 2 单元（RTL 仿整网 65 层要数小时；定位板上 mode 2 挂死用）
    if (getenv("ENGINE_TB_MODE2_ONLY")) { printf("MODE2_ONLY_DONE\n"); return 0; }
    // 门4（姿态 78 层）：csim 的工作目录在 HLS 工程子目录里，相对路径落不到仓库根，
    // 所以优先 ENGINE_VECTORS 环境变量（run_csim.tcl 会设为绝对路径）。
    const char* evp = getenv("ENGINE_VECTORS");
    FILE* f = (evp && *evp) ? fopen(evp, "rb") : NULL;
    if (!f) f = fopen("build/pose_engine_vectors.bin", "rb");
    if (!f) f = fopen("build/engine_vectors.bin", "rb");
    if (!f) f = fopen("D:/Yolo_Red/build/engine_vectors.bin", "rb");
    if (!f) { perror("open vectors"); return 1; }
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) { printf("READ_FAIL\n"); return 1; }
    int total_err = 0, layers = 0, total_elems = 0;
    std::vector<ap_uint<256> > acc_scr(1600);   // acc_mode!=0 共用的 DDR 暂存区
    for (uint32_t i = 0; i < n; i++) {
        int h[16], sz[3];
        if (fread(h, 4, 16, f) != 16 || fread(sz, 4, 3, f) != 3) { printf("TRUNC_HDR %u\n", i); return 1; }
        int cin = h[0], cout = h[1], hin = h[2], win = h[3], hout = h[4], wout = h[5];
        int k = h[6], stride = h[7], pad = h[8], tiles = h[9], silu = h[10];
        int zi = h[11], zm = h[12], zo = h[13], nw_in = h[14], acc_mode = h[15];
        int nw_wp = sz[0], nw_out = sz[1], p_off = sz[2];
        std::vector<ap_uint<256> > in(nw_in), wp(nw_wp), exp(nw_out);
        std::vector<ap_uint<64> > out(nw_out * 4);
        if (fread(in.data(), 32, nw_in, f) != (size_t)nw_in ||
            fread(wp.data(), 32, nw_wp, f) != (size_t)nw_wp ||
            fread(exp.data(), 32, nw_out, f) != (size_t)nw_out) { printf("TRUNC_DATA %u\n", i); return 1; }
        // E9-v1.5 L3：形状派生常量（与 conv_engine.cpp 原公式/pl_full.cpp 写入口逐位一致）
        const int IN_MAX_ = 57344, PB_MAX_ = 192;
        const int RSi_ = (win + 31) & ~31, RSo_ = (wout + 31) & ~31;
        int rpb_ = PB_MAX_ / wout;
        const int alt_ = IN_MAX_ / (cin * RSi_);
        if (alt_ < rpb_) rpb_ = alt_;
        if (rpb_ < 1) rpb_ = 1;
        if (k == 3) rpb_ = 1;
        const int P_ = hout * wout, ST_ = hout * RSo_, STin_ = hin * RSi_;
        const int pblk_ = rpb_ * wout, lw_ = (rpb_ * RSi_) >> 5;
        const int sRn_ = stride * (RSi_ >> 5);
        const int plane_words_ = hin * (RSi_ >> 5), cinnw_ = cin * (RSi_ >> 5);
        const int resident_ = (cin * STin_ <= IN_MAX_) ? 1 : 0;
        conv_engine(in.data(), wp.data(), out.data(), acc_scr.data(), acc_mode,
                    cin, cout, hin, win, hout, wout, k, stride, pad, tiles, silu, zi, zm, zo, 0, p_off, 0, 0, 0, 0, 0, 0, 0, 0,
                    P_, ST_, STin_, rpb_, pblk_, lw_, sRn_, plane_words_, cinnw_, resident_);
        int err = 0, first = -1, elems;
        if (acc_mode == 1) {
            // out 不写；比 acc 暂存区（256 位字，每字 8 lane 的 int32）
            for (int w = 0; w < nw_out; w++)
                if (acc_scr[w] != exp[w]) { if (first < 0) first = w; err++; }
            elems = nw_out * 8;
        } else {
            int rs = (wout + 31) & ~31;
            for (int oc = 0; oc < cout; oc++)
                for (int r = 0; r < hout; r++)
                    for (int c = 0; c < wout; c++) {
                        int idx = (oc * hout + r) * rs + c;
                        int8_t g = (int8_t)out[idx / 8].range((idx % 8) * 8 + 7, (idx % 8) * 8);
                        int8_t e = (int8_t)exp[idx / 32].range((idx % 32) * 8 + 7, (idx % 32) * 8);
                        if (g != e) { if (first < 0) first = idx; err++; }
                    }
            elems = cout * hout * wout;
        }
        total_err += err; layers++; total_elems += elems;
        printf("LAYER %2u k%d s%d cin=%3d cout=%3d %3dx%-3d tiles=%d silu=%d am=%d ERR=%d/%d%s\n",
               i, k, stride, cin, cout, hout, wout, tiles, silu, acc_mode, err, elems,
               err ? "  <== FAIL" : "");
        if (err && first >= 0) printf("   first idx=%d\n", first);
    }
    fclose(f);
    printf("ENGINE_CSIM_ERR=%d / %d  layers=%d\n", total_err, total_elems, layers);
    printf(total_err ? "ENGINE_CSIM_FAIL\n" : "ENGINE_CSIM_PASS\n");
    return total_err ? 1 : 0;
}
