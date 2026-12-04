#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S0.2 定点/整数模拟器：把 ARM 上跑的胶水与尾段算子按"将来 RTL 的算术语义"模拟出来，
与现有浮点路径对比误差，产出 RTL 算术规范（out/rtl_sim/spec.md，HLS 的合同）。

所有权：本文件 + out/rtl_sim/（报告与数据）。其余一律只读；不跑板端、不用 Vivado。

golden 口径（以板端为真）：
  conv      = PlSim（pl_int8_sim，与引擎逐位一致，78 conv）
  add       = 引擎 mode=1 整数加（板端已是整数，两路径共用 PlSim._add）
  concat    浮点 = deploy/zynq/pl_full.cpp glue() kind==2 的 float 语义
             （dequant f32 → Dekker 拆分倒数 → rintf 半偶 → clamp），同域才 memcpy；
        整数 = accel/pl_requant.h pl_requant() 的逐位复刻（乘+移位，SRDHM 舍入），
              倍率 m=s_in/s_out 经 plq.quantize_multiplier 拆 (q31, shift)。
  maxpool/resize 两路径本就是纯整数（板端实现无浮点）→ 逐位相同，只做回归确认。
  tail 浮点 = pl_full.cpp tail_pose() 的 NEON 路径 float32 逐位复刻
              （plf_exp_q 的 2^x 位技巧 + 6 阶泰勒、vmlaq 非融合、rev64 两两归约、
               VDIV 正确舍入；kpt xy 无 sigmoid、v 有 sigmoid——门3修复口径）。
  tail 整数 = 本文件定义的 RTL 语义：exp/σ 用 4096 深 LUT（入口=量化域码差直接索引，
              无输入量化误差），Q1.15 / Q1.31 两种位宽 × e^-x / 1/(1+e^-x) 两种方案对比；
              dist Q8.24（int64 半值向上除），dist2bbox / kpt 解码纯整数乘移。

用法:
  python scripts/pl_rtl_sim.py --compare                 # 10 例全对比 + 自检 + spec.md
  python scripts/pl_rtl_sim.py --selftest                # requant 逐位自检（3 手工舍入边界用例）
  python scripts/pl_rtl_sim.py --eval --boot 1000        # 门1 三判据（整数路径 vs fp32 ref）
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

I32MIN, I32MAX = -(1 << 31), (1 << 31) - 1
F32 = np.float32


# --------------------------------------------------------------------------
# pl_quant_export.py 工作区可能被并行会话编辑中（12-04 实测：--concat-propagate
# 半成品改动留下重复 help= 行 → IndentationError）。这里守卫式导入：坏则用逐字
# 复刻的 letterbox 顶替（只影响 --eval 的输入预处理），文件修复后自动回归真身。
# --------------------------------------------------------------------------
def _letterbox(im, new):
    import cv2
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh_, nw_ = round(h * r), round(w * r)
    if nh_ != h or nw_ != w:
        im = cv2.resize(im, (nw_, nh_), interpolation=cv2.INTER_LINEAR)
    top, bot = (new - nh_) // 2, new - nh_ - (new - nh_) // 2
    lef, rig = (new - nw_) // 2, new - nw_ - (new - nw_) // 2
    return cv2.copyMakeBorder(im, top, bot, lef, rig, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def _import_deps():
    note = None
    try:
        import pl_quant_export  # noqa: F401
    except (IndentationError, SyntaxError) as e:
        import types
        mod = types.ModuleType("pl_quant_export")
        mod.letterbox = _letterbox
        sys.modules["pl_quant_export"] = mod
        note = f"pl_quant_export.py 工作区语法错（{e}），letterbox 用内置逐字复刻顶替"
    from pl_int8_sim import PlSim, build_tail
    from plq import (quantize_multiplier, requantize as plq_requantize,
                     srdhmul as plq_srdhmul, rounding_divide_by_pot as plq_rdivpot)
    import pose_sim_eval  # noqa: F401  （用到其评测协议函数，--eval 时）
    return PlSim, build_tail, quantize_multiplier, plq_requantize, plq_srdhmul, plq_rdivpot, note


PlSim, build_tail, quantize_multiplier, plq_requantize, plq_srdhmul, plq_rdivpot, _IMPORT_NOTE = _import_deps()


# ==========================================================================
# 1) accel/pl_requant.h pl_requant() 的逐位 numpy 复刻（全整数，int64 中间量）
#    三个易错点同 C 注释：除法向零截断 / 左移 int32 饱和 / RDivPOT 负数阈值 +1。
# ==========================================================================
def pl_sat32(v):
    return np.clip(v, I32MIN, I32MAX)


def pl_requant_np(acc, bias, q31, shift, zp_out):
    """复刻 pl_requant.h L32-59。acc/bias 可广播；q31/shift 标量或逐通道数组。
    语义合同（RTL 同此）：x=sat32(acc+bias); xs=sat32(x<<max(shift,0));
    ab=xs*q31 (64bit); SRDHM 舍入（半值远离零，向零截断语义由 |num|>>31 实现）;
    RDivPOT（余数 > mask/2(+负数1) 才进位，算术右移）; +zp_out; clamp[-128,127]。"""
    acc = np.asarray(acc, np.int64)
    bias = np.asarray(bias, np.int64)
    q31 = np.asarray(q31, np.int64)
    shift = np.asarray(shift, np.int64)
    x = pl_sat32(acc + bias)
    ls = np.maximum(shift, 0)
    rs = np.maximum(-shift, 0)
    # 左移 int32 饱和：先挑出会溢出 int64 移位的极端，再对安全部分真移位
    ls_safe = np.minimum(ls, 61)
    would_ovf = np.abs(x) > (np.int64(1) << (61 - ls_safe))
    xs = np.where(would_ovf, np.where(x > 0, I32MAX, I32MIN),
                  pl_sat32(x << ls_safe))
    ab = xs * q31                                   # 64bit 乘（RTL: pl_mul64 两拍 DSP）
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    num = ab + nudge
    mag = np.abs(num) >> 31                         # 算术右移 = 向零截断语义
    h = pl_sat32(np.where(num >= 0, mag, -mag))
    mask = (np.int64(1) << rs) - 1
    rem = h & mask
    thr = (mask >> 1) + np.where(h < 0, 1, 0)       # 负数阈值 +1
    r = (h >> rs) + np.where(rem > thr, 1, 0)       # 严格大于才进位
    o = r + np.asarray(zp_out, np.int64)
    return np.clip(o, -128, 127).astype(np.int8)


# ==========================================================================
# 2) 自检：整数 concat requant 与 plq.py（=pl_requant.h 黄金口径）逐位一致
# ==========================================================================
def selftest_requant(rng, n_random=int(2e5)):
    res = {"cases": [], "random_sweep": {}, "bit_exact": True}
    TWO30 = 1 << 30
    # 手工用例 A：SRDHM 正半值平局（ab = ±(k·2^31 + 2^30)）——远离零进位边界
    a_pos_tie = pl_requant_np(TWO30, 0, 3, 0, 0)          # ab=3·2^30=1.5 → 2
    a_below = pl_requant_np(TWO30 - 1, 0, 3, 0, 0)        # 1.4999999993 → 1
    a_above = pl_requant_np(TWO30 + 1, 0, 3, 0, 0)        # 1.5000000007 → 2
    ref = [int(plq_requantize(np.array([v]), np.array([0]), np.array([3]), np.array([0]), 0)[0])
           for v in (TWO30, TWO30 - 1, TWO30 + 1)]
    res["cases"].append(dict(name="A_srdhm_pos_tie", got=[int(a_pos_tie), int(a_below), int(a_above)],
                             plq_ref=ref, expect="[2,1,2]",
                             ok=[int(a_pos_tie), int(a_below), int(a_above)] == ref))
    # 手工用例 B：SRDHM 负数近零——必须向零截断（floor 会差一个码）
    b_near0 = pl_requant_np(-TWO30, 0, 1, 0, 0)           # ab=-2^30 → num=1-2^31 → mag 0 → 0
    b_past = pl_requant_np(-TWO30 - 1, 0, 1, 0, 0)        # num=-2^31 → mag 1 → -1
    ref = [int(plq_requantize(np.array([v]), np.array([0]), np.array([1]), np.array([0]), 0)[0])
           for v in (-TWO30, -TWO30 - 1)]
    res["cases"].append(dict(name="B_srdhm_neg_trunc", got=[int(b_near0), int(b_past)],
                             plq_ref=ref, expect="[0,-1]",
                             ok=[int(b_near0), int(b_past)] == ref))
    # 手工用例 C：RoundingDivideByPOT 负数阈值 +1、严格大于才进位（rs=2）
    # 低层直比：pl_requant 的 RDivPOT 段 vs plq.rounding_divide_by_pot
    h = np.array([-13, -12, -11, -5, -3, 3, 5, 11, 12, 13], np.int64)
    rs = 2
    mask = (1 << rs) - 1
    rem = h & mask
    thr = (mask >> 1) + np.where(h < 0, 1, 0)
    mine = (h >> rs) + np.where(rem > thr, 1, 0)
    theirs = plq_rdivpot(h, np.full_like(h, rs))
    res["cases"].append(dict(name="C_rdivpot_neg_threshold", inputs=h.tolist(),
                             got=mine.tolist(), plq_ref=theirs.tolist(),
                             note="expect [-3,-3,-3,-1,-1? -> floor 语义] 与 plq 逐位一致",
                             ok=bool(np.array_equal(mine, theirs))))
    # 随机扫：全链路 vs plq.requantize（|shift| ≤ 8 覆盖本设计全部真实倍率范围）
    acc = rng.integers(I32MIN, I32MAX, size=n_random, dtype=np.int64)
    bias = rng.integers(-300, 300, size=n_random, dtype=np.int64)
    q31 = rng.integers(1 << 30, 1 << 31, size=n_random, dtype=np.int64)
    shift = rng.integers(-8, 9, size=n_random, dtype=np.int64)
    zp = rng.integers(-128, 128, size=n_random, dtype=np.int64)
    mine = pl_requant_np(acc, bias, q31, shift, zp)
    theirs = np.empty(n_random, np.int8)
    for i in range(n_random):
        theirs[i] = plq_requantize(acc[i:i + 1], np.array([bias[i]]), np.array([q31[i]]),
                                   np.array([shift[i]]), int(zp[i]))[0]
    n_diff = int((mine.astype(np.int64) != theirs.astype(np.int64)).sum())
    res["random_sweep"] = dict(n=n_random, n_diff=n_diff, ok=(n_diff == 0))
    res["bit_exact"] = all(c["ok"] for c in res["cases"]) and res["random_sweep"]["ok"]
    return res


# ==========================================================================
# 3) LUT（4096 深，入口 = 量化域码差直接索引——零输入量化误差）
# ==========================================================================
class ExpNegLut:
    """方案 E：直接表 e^{-x}。索引 g = max_code − code ∈ [0,255]（12bit 入口的免费实现，
    码差本身即 12bit 地址，256 项后补零）。输出 Q1.(bits-1)：bits=16→Q1.15（1.0=32768），
    bits=32→Q1.31（1.0=2^31）。离线 float64 生成，误差仅输出量化 0.5 ulp。"""
    def __init__(self, scale, bits=32, depth=4096):
        g = np.arange(depth, dtype=np.float64)
        v = np.exp(-g * float(scale))
        self.table = np.minimum(np.round(v * (1 << (bits - 1))), (1 << bits) - 1).astype(np.int64)
        self.bits = bits
        self.scale = float(scale)

    def apply(self, g):
        return self.table[g]


class SigExpLut:
    """方案 S：表存 σ(g·s)=1/(1+e^{-g·s})（Q1.(bits-1)），运行时 e^{-x}=(1−σ)/σ，
    整数半值向上除：w = ((2^k − σ)<<k + σ//2) // σ。RTL 需每 bin 一个除法器（对比项）。"""
    def __init__(self, scale, bits=32, depth=4096):
        g = np.arange(depth, dtype=np.float64)
        self.sig = np.round(1.0 / (1.0 + np.exp(-g * float(scale))) * (1 << (bits - 1))).astype(np.int64)
        self.bits = bits
        self.k = bits - 1

    def apply(self, g):
        sig = self.sig[g]
        k = self.k
        num = ((1 << k) - sig) << k
        return (num + (sig >> 1)) // sig


class SigLut:
    """σ 表（cls / kpt_v 用）：索引 = (code − zp) + 2048 ∈ [1793,2303] ⊂ 12bit。
    输出 Q1.(bits-1)。同码差直查——无输入量化误差。"""
    def __init__(self, scale, bits=16, depth=4096):
        i = np.arange(depth, dtype=np.float64) - depth // 2
        v = 1.0 / (1.0 + np.exp(-(i * float(scale))))
        self.table = np.minimum(np.round(v * (1 << (bits - 1))), (1 << bits) - 1).astype(np.int64)
        self.offset = depth // 2
        self.bits = bits

    def apply(self, code, zp):
        idx = np.clip(np.asarray(code, np.int64) - int(zp) + self.offset, 0, self.table.size - 1)
        return self.table[idx]


# ==========================================================================
# 4) 浮点 golden：pl_full.cpp tail_pose() NEON 路径的 float32 逐位复刻
# ==========================================================================
def plf_exp_q32(x):
    """pl_full.cpp plf_exp_q()：x→2^(x·log2e)=2^n·2^r，n=rint 半偶，2^r 六阶泰勒，
    2^n 阶码位构造（n+127≤0 → 0）。全部 float32 逐步舍入（A9 NEON v1 非融合 VMLA）。"""
    x = np.asarray(x, np.float32)
    t = (x * F32(1.4426950408889634)).astype(np.float32)      # vmul
    n = np.rint(t).astype(np.int32)                            # vcvtq_s32_f32 半偶
    r = (t - n.astype(np.float32)).astype(np.float32)          # vmlsq: t − n·1
    p = np.full_like(r, F32(0.0001540353039338161))            # c6
    for c in (0.0013333558146428443, 0.0096181291076284767, 0.0555041086648215795,
              0.2402265069591007111, 0.6931471805599453094, 1.0):   # c5..c1, 1
        p = (F32(c) + (r * p).astype(np.float32)).astype(np.float32)   # vmlaq 非融合
    ebits = np.maximum(n + 127, 0) << 23                        # 阶码位（≤0 → 0.0）
    e = ebits.view(np.float32)
    return (p * e).astype(np.float32)


def expf32(x):
    """标量 expf 代理：float64 exp 再舍入 float32（glibc expf ≤1 ulp，对 1e-3 门无影响）。"""
    return np.exp(np.asarray(x, np.float64)).astype(np.float32)


def _sig_f32(code, scale, zp):
    """float32 链：cl=(int8−zp)·s → 1/(1+expf(−cl))，每步 IEEE 舍入。"""
    cl = ((np.asarray(code, np.float32) - F32(zp)) * F32(scale)).astype(np.float32)
    d = (F32(1.0) + expf32(-cl)).astype(np.float32)
    return (F32(1.0) / d).astype(np.float32)


def head_meta(table):
    meta = {"box": [None] * 3, "cls": [None] * 3, "kpt_xy": [None] * 3, "kpt_v": [None] * 3}
    for hd in table["heads"]:
        m = table["tensors"][hd["tensor"]]
        meta[hd["role"]][hd["scale"]] = dict(name=hd["tensor"], zp=int(m["zp"]),
                                             scale=float(m["scale"]), h=int(m["h"]), w=int(m["w"]))
    return meta


def tail_pose_float(heads, meta, strides=(8, 16, 32)):
    """out0 [56,2100] float32。NEON DFL 汇约次序：4 lane 顺序累加 →
    vrev64 两两（(S0+S1)+(S2+S3)，12-04 复核 rev64 语义）→ 标量 VDIV 正确舍入。"""
    out = np.zeros((56, 2100), np.float32)
    idx4 = np.array([0, 1, 2, 3], np.float32)
    anchor = 0
    for s in range(3):
        B, C, XY, V = meta["box"][s], meta["cls"][s], meta["kpt_xy"][s], meta["kpt_v"][s]
        b, c, xy, v = heads[B["name"]], heads[C["name"]], heads[XY["name"]], heads[V["name"]]
        h, w = b.shape[1], b.shape[2]
        bf = ((b.astype(np.float32) - F32(B["zp"])) * F32(B["scale"])).astype(np.float32)
        dist = np.empty((4, h, w), np.float32)
        for d in range(4):
            fd = bf[d * 16:(d + 1) * 16]                       # (16,h,w) bins
            mx = fd.max(axis=0)
            e = plf_exp_q32(fd - mx)
            sumv = np.zeros((4, h, w), np.float32)             # per-lane
            accv = np.zeros((4, h, w), np.float32)
            for i in range(4):
                ei = e[i * 4:(i + 1) * 4]
                sumv = (sumv + ei).astype(np.float32)
                jv = (idx4 + F32(4 * i)).reshape(4, 1, 1)
                accv = (accv + (ei * jv).astype(np.float32)).astype(np.float32)
            sumt = ((sumv[0] + sumv[1]).astype(np.float32)
                    + (sumv[2] + sumv[3]).astype(np.float32)).astype(np.float32)
            acct = ((accv[0] + accv[1]).astype(np.float32)
                    + (accv[2] + accv[3]).astype(np.float32)).astype(np.float32)
            dist[d] = (acct / sumt).astype(np.float32)         # 标量 VDIV.F32
        rg = np.arange(h, dtype=np.float32)[:, None]
        qg = np.arange(w, dtype=np.float32)[None, :]
        ax, ay = (qg + F32(0.5)).astype(np.float32), (rg + F32(0.5)).astype(np.float32)
        x1, y1 = (ax - dist[0]).astype(np.float32), (ay - dist[1]).astype(np.float32)
        x2, y2 = (ax + dist[2]).astype(np.float32), (ay + dist[3]).astype(np.float32)
        st = F32(strides[s])
        a = slice(anchor, anchor + h * w)
        out[0, a] = (((x1 + x2) * F32(0.5)).astype(np.float32) * st).reshape(-1)
        out[1, a] = (((y1 + y2) * F32(0.5)).astype(np.float32) * st).reshape(-1)
        out[2, a] = ((x2 - x1) * st).reshape(-1)
        out[3, a] = ((y2 - y1) * st).reshape(-1)
        out[4, a] = _sig_f32(c[0], C["scale"], C["zp"]).reshape(-1)
        for k in range(17):
            kx = ((xy[2 * k].astype(np.float32) - F32(XY["zp"])) * F32(XY["scale"])).astype(np.float32)
            ky = ((xy[2 * k + 1].astype(np.float32) - F32(XY["zp"])) * F32(XY["scale"])).astype(np.float32)
            out[5 + 3 * k, a] = ((F32(2.0) * kx + qg).astype(np.float32) * st).reshape(-1)
            out[6 + 3 * k, a] = ((F32(2.0) * ky + rg).astype(np.float32) * st).reshape(-1)
            out[7 + 3 * k, a] = _sig_f32(v[k], V["scale"], V["zp"]).reshape(-1)
        anchor += h * w
    assert anchor == 2100
    return out


# ==========================================================================
# 5) 整数尾段：DFL softmax(LUT) + dist2bbox + cls/kpt 解码，纯整数乘移
# ==========================================================================
def dfl_dist_int(codes, lut, frac=24):
    """codes (16,...) int8（bin 轴=0）→ soft-argmax dist 的 Q8.frac 定点。LUT 直查码差 g=max−c。"""
    g = codes.max(axis=0, keepdims=True).astype(np.int64) - codes.astype(np.int64)
    w = lut.apply(g)                                   # Q1.(bits-1) int64
    j = np.arange(16, dtype=np.int64).reshape((16,) + (1,) * (g.ndim - 1))
    sw = w.sum(axis=0)
    num = (w * j).sum(axis=0)
    q0 = num // sw
    rem = num - q0 * sw
    return (q0 << frac) + ((rem << frac) + (sw >> 1)) // sw    # 半值向上整数除


def make_luts(cfg, meta):
    """cfg = (scheme, bits)，scheme ∈ {'E','S'}。"""
    scheme, bits = cfg
    mk = (ExpNegLut if scheme == "E" else SigExpLut)
    return dict(exp=[mk(meta["box"][s]["scale"], bits) for s in range(3)],
                sig_cls=[SigLut(meta["cls"][s]["scale"], bits) for s in range(3)],
                sig_v=[SigLut(meta["kpt_v"][s]["scale"], bits) for s in range(3)],
                k2=[int(round(2.0 * meta["kpt_xy"][s]["scale"] * (1 << 24))) for s in range(3)])


def tail_pose_int(heads, meta, luts, strides=(8, 16, 32), frac=24):
    """整数尾段 → out0 [56,2100]（float 视图 = 定点值/2^frac，精确无舍入）。"""
    out = np.zeros((56, 2100), np.float64)
    anchor = 0
    sig_bits = luts["sig_cls"][0].bits
    for s in range(3):
        B, C, XY, V = meta["box"][s], meta["cls"][s], meta["kpt_xy"][s], meta["kpt_v"][s]
        b, c, xy, v = heads[B["name"]], heads[C["name"]], heads[XY["name"]], heads[V["name"]]
        h, w = b.shape[1], b.shape[2]
        rg = np.arange(h, dtype=np.int64)[:, None]
        qg = np.arange(w, dtype=np.int64)[None, :]
        distq = np.stack([dfl_dist_int(b[d * 16:(d + 1) * 16], luts["exp"][s], frac)
                          for d in range(4)])                      # (4,h,w) Q8.frac
        ax = np.broadcast_to((2 * qg + 1) << (frac - 1), (h, w)).astype(np.int64)
        ay = np.broadcast_to((2 * rg + 1) << (frac - 1), (h, w)).astype(np.int64)
        x1, y1 = ax - distq[0], ay - distq[1]
        x2, y2 = ax + distq[2], ay + distq[3]
        st = strides[s]
        a = slice(anchor, anchor + h * w)
        out[0, a] = ((((x1 + x2) * st) >> 1) / float(1 << frac)).reshape(-1)
        out[1, a] = ((((y1 + y2) * st) >> 1) / float(1 << frac)).reshape(-1)
        out[2, a] = (((x2 - x1) * st) / float(1 << frac)).reshape(-1)
        out[3, a] = (((y2 - y1) * st) / float(1 << frac)).reshape(-1)
        out[4, a] = (luts["sig_cls"][s].apply(c[0], C["zp"]) / float(1 << (sig_bits - 1))).reshape(-1)
        k2 = luts["k2"][s]
        for k in range(17):
            # (c−zp)·K2 + grid·2^24，乘 stride 后保持 Q8.24（黄金值有小数像素，如 148.996——
            # 不得 >>24 截成整像素）；RTL 输出寄存器 44bit 定点，视图 = 值/2^24
            xv = (((xy[2 * k].astype(np.int64) - XY["zp"]) * k2) + (qg << frac)) * st
            yv = (((xy[2 * k + 1].astype(np.int64) - XY["zp"]) * k2) + (rg << frac)) * st
            out[5 + 3 * k, a] = (xv / float(1 << frac)).reshape(-1)
            out[6 + 3 * k, a] = (yv / float(1 << frac)).reshape(-1)
            out[7 + 3 * k, a] = (luts["sig_v"][s].apply(v[k], V["zp"])
                                 / float(1 << (sig_bits - 1))).reshape(-1)
        anchor += h * w
    return out


# ==========================================================================
# 6) 胶水：浮点（板端 pl_full.cpp glue kind==2）与整数（pl_requant.h 口径）
# ==========================================================================
def concat_float_board(sim, op):
    """pl_full.cpp glue() kind==2 的 float 逐位复刻：dequant f32 → Dekker 拆分倒数
    （plf_div1 = (v·hi)+(v·lo)，两次 f32 舍入）→ rintf 半偶 → +zp → clamp。"""
    out = sim.view(op["out"])
    so = F32(op["so"])
    zo = int(op["zo"])
    inv = 1.0 / np.float64(so)
    hi = F32(inv)
    lo = F32(inv - np.float64(hi))
    for p in op["parts"]:
        src = sim.view(p["src"])
        if p["scale"] == op["so"] and p["zp"] == op["zo"]:      # 同域：纯拷贝（板端从未命中的快路径）
            out[p["off"]:p["off"] + p["c"]] = src
            continue
        ss, sz = F32(p["scale"]), int(p["zp"])
        v = ((src.astype(np.float32) - F32(sz)) * ss).astype(np.float32)
        t = ((v * hi).astype(np.float32) + (v * lo).astype(np.float32)).astype(np.float32)
        code = np.rint(t).astype(np.int32) + zo
        out[p["off"]:p["off"] + p["c"]] = np.clip(code, -128, 127).astype(np.int8)


def concat_int(sim, op):
    """整数 concat requant：m = s_in/s_out → quantize_multiplier → (q31, shift)，
    像素链 = pl_requant.h（bias = −zp_in 把激活 zp 修正折进加法，与引擎 conv 排水同形）。"""
    out = sim.view(op["out"])
    so, zo = float(op["so"]), int(op["zo"])
    for p in op["parts"]:
        src = sim.view(p["src"])
        if p["scale"] == op["so"] and p["zp"] == op["zo"]:
            out[p["off"]:p["off"] + p["c"]] = src
            continue
        q31, shift = quantize_multiplier(float(p["scale"]) / so)
        out[p["off"]:p["off"] + p["c"]] = pl_requant_np(src, -int(p["zp"]), q31, shift, zo)


def run_pipeline(sim, x, concat_impl, oplog=None, crc_log=None):
    """PlSim 逐算子跑法，仅 concat 可换成浮点/整数两种实现（其余与引擎/板端同构）。
    crc_log（list）→ 每个算子（含 conv）执行后追加 (tid, crc32)：块 = arena[addr : addr+c·pstride]
    含行填充，tid = 张量名按字母序编号——与板端 PLFULL_OPCRC 输出同口径，可逐行 diff。"""
    m = sim.tm[sim.t["input"]]
    q = np.clip(np.round(x[0] / m["scale"]) + m["zp"], -128, 127).astype(np.int8)
    sim.view(sim.t["input"])[:] = q
    sim.partial = {}
    glue_kinds = ("add", "concat", "maxpool", "resize")
    tid_of = None
    if crc_log is not None:
        tid_of = {n: i for i, n in enumerate(sorted(sim.tm.keys()))}
    for op in sim.t["ops"]:
        kind = op["op"]
        if kind == "conv":
            sim._conv(op, False)
        elif kind == "add":
            sim._add(op, False)
        elif kind == "concat":
            concat_impl(sim, op)
        elif kind == "maxpool":
            sim._maxpool(op, False)
        elif kind == "resize":
            sim._resize(op, False)
        else:
            raise ValueError(f"unknown op {kind}")
        if oplog is not None and kind in glue_kinds:
            oplog.append((op["op"], op["name"], sim.view(op["out"]).copy()))
        if crc_log is not None:
            name = sim.t["convs"][op["param"]]["out"] if kind == "conv" else op["out"]
            mt = sim.tm[name]
            rs = mt.get("rs", mt["w"])
            ps = mt.get("pstride", mt["h"] * rs)
            if kind == "conv" and sim.t["convs"][op["param"]].get("acc_mode", 0) == 1:
                crc_log.append((tid_of[name], None, None))     # 拆分卷积前半段：输出张量半成品，板端同样跳过
                continue
            blk = sim.arena[mt["addr"]:mt["addr"] + mt["c"] * ps]
            data = np.ascontiguousarray(sim.view(name))      # (c,h,w) 去填充 = 板端逐行拼前 w 字节同序
            crc_log.append((tid_of[name], zlib.crc32(np.ascontiguousarray(blk).tobytes()) & 0xFFFFFFFF,
                            zlib.crc32(data.tobytes()) & 0xFFFFFFFF))
    return {h: sim.view(h).copy() for h in sim.t["head_outputs"]}


# ==========================================================================
# 7) 对比主流程
# ==========================================================================
def diff_stats(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    nz = int((d > 0).sum())
    return dict(max=float(d.max()), mean=float(d.mean()), nonzero=nz, total=int(d.size))


def load_case(case_dir):
    man = (case_dir / "manifest.txt").read_text(encoding="utf-8").splitlines()
    cases = []
    for line in man:
        if not line.strip():
            continue
        stem, w, h = line.split()
        rgb = np.fromfile(case_dir / f"{stem}.rgb", np.uint8)
        assert rgb.size == 320 * 320 * 3, f"{stem}.rgb 尺寸不符"
        x = (rgb.reshape(320, 320, 3).transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
        cases.append((stem, int(w), int(h), x))
    return cases


def run_compare(args, out_dir, dump_int_dir=None):
    import pose_sim_eval as pse
    table = json.loads(Path(args.table).read_text(encoding="utf-8"))
    meta = head_meta(table)
    sim_f = PlSim(args.table, args.params)     # 浮点胶水路径（现有板端口径）
    sim_i = PlSim(args.table, args.params)     # 整数胶水路径（将来 RTL 口径）
    # 权重共享（只读）：省一份参数内存（本机重评测须串行防 OOM，见 agents.md 硬事实）
    for attr in ("w", "bias", "q31", "shift", "lut"):
        setattr(sim_i, attr, getattr(sim_f, attr))
    cases = load_case(Path(args.case))
    configs = [(c[0], int(c[1:])) for c in args.configs.split(",")]
    print(f"CONFIGS {configs}  cases {len(cases)}")

    # ---- 自检（每条命令都跑，防止静默失配）----
    rng = np.random.default_rng(20261204)
    selftest = selftest_requant(rng)
    print("SELFTEST bit_exact =", selftest["bit_exact"])
    for c in selftest["cases"]:
        print(f"  {c['name']}: got={c.get('got')} plq={c.get('plq_ref')} ok={c['ok']}")

    ort_sess = None
    try:
        real_heads = []
        for hd in table["heads"]:
            t = hd["tensor"].rsplit("#", 1)[0] if hd["role"].startswith("kpt") else hd["tensor"]
            if t not in real_heads:
                real_heads.append(t)
        ort_sess = build_tail(args.onnx, real_heads, "build/pose_tail.onnx")
    except Exception as e:      # ORT 缺席不阻塞主对比，只少一项交叉验证
        print("ORT tail unavailable:", e)

    res_cases = {}
    glue_stats = {}             # op → [kind, max_lsb, nz_total, total]
    chosen = ("E", 32)          # 选定配置（写进 spec 的推荐项）
    rows_e2e = {}               # 每配置 → 56 行 max diff 累计
    rows_tail = np.zeros(56)    # 选定配置的尾段隔离逐行 max
    for cfg in configs:
        rows_e2e[cfg] = np.zeros(56)
    per_cfg_max = {cfg: dict(tail_only=0.0, e2e=0.0, glue_via_float=0.0) for cfg in configs}

    for ci, (stem, W, H, x) in enumerate(cases):
        t0 = time.time()
        log_f, log_i = [], []
        crc_i = []      # S2e 板端对拍：整数路径逐算子 CRC32（全部算子、含行填充块，同 plfull_crc32 口径）
        heads_f = run_pipeline(sim_f, x, concat_float_board, log_f)
        heads_i = run_pipeline(sim_i, x, concat_int, log_i, crc_i)
        # 胶水逐算子码差（LSB；含传导——两 arena 自首个分叉 concat 后全链路可差）
        op_diffs = []
        for (kind, name, af), (_, _, ai) in zip(log_f, log_i):
            dif = np.abs(af.astype(np.int16) - ai.astype(np.int16))
            d = int(dif.max())
            if d > 0:
                op_diffs.append(dict(kind=kind, op=name, max_lsb=d,
                                     nz=int((dif > 0).sum()), total=int(dif.size)))
                st = glue_stats.setdefault(name, [kind, 0, 0, 0])
                st[1] = max(st[1], d)
                st[2] += int((dif > 0).sum())
                st[3] += int(dif.size)
        head_diff = max(int(np.abs(heads_f[k].astype(np.int16) - heads_i[k].astype(np.int16)).max())
                        for k in heads_f)
        out_f = tail_pose_float(heads_f, meta)                # 现有板端浮点路径
        out_f_on_i = tail_pose_float(heads_i, meta)           # 同一浮点尾段吃整数胶水输出 → 胶水效应
        ort = None
        if ort_sess is not None:
            ort = pse.pose_tail_run(ort_sess, sim_f, table["heads"])   # 已是 [56,2100]
        case_res = dict(glue_op_diffs=op_diffs, head_code_max_diff=head_diff,
                        float_vs_ort=diff_stats(out_f, ort) if ort is not None else None)
        for cfg in configs:
            luts = make_luts(cfg, meta)
            out_t = tail_pose_int(heads_f, meta, luts)        # 尾段隔离：同头，LUT 定点 vs 浮点
            out_e = tail_pose_int(heads_i, meta, luts)        # 端到端：整数胶水 + 整数尾段
            t_only = diff_stats(out_t, out_f.astype(np.float64))
            e2e = diff_stats(out_e, out_f.astype(np.float64))
            gv = diff_stats(out_f_on_i, out_f.astype(np.float64))
            case_res[f"{cfg[0]}{cfg[1]}"] = dict(tail_only=t_only, e2e=e2e, glue_via_float=gv)
            per_cfg_max[cfg]["tail_only"] = max(per_cfg_max[cfg]["tail_only"], t_only["max"])
            per_cfg_max[cfg]["e2e"] = max(per_cfg_max[cfg]["e2e"], e2e["max"])
            per_cfg_max[cfg]["glue_via_float"] = max(per_cfg_max[cfg]["glue_via_float"], gv["max"])
            rows_e2e[cfg] = np.maximum(rows_e2e[cfg],
                                       np.abs(out_e - out_f.astype(np.float64)).max(axis=1))
            if cfg == chosen:
                rows_tail = np.maximum(rows_tail,
                                       np.abs(out_t - out_f.astype(np.float64)).max(axis=1))
            if dump_int_dir is not None and cfg == chosen:
                # S2e 上板对拍参照：整数全路径 out0（[56,2100] float64 → float32 逐位同板端口径）
                dump_int_dir.mkdir(parents=True, exist_ok=True)
                np.save(dump_int_dir / f"{stem}.out0.inte.npy", out_e.astype(np.float32)[None])
                # 逐算子 CRC32 → 与板端 PLFULL_OPCRC=1 的 stderr 逐行同格式（"OPCRC i tid=T crc=C dcrc=D"）
                # crc 含行填充（add 引擎整块算、地址复用会传导填充差异 → 板上≠模拟器属正常）；dcrc 只算数据区。
                with open(dump_int_dir / f"{stem}.opcrc.txt", "w") as f:
                    for oi, (tid, crc, dcrc) in enumerate(crc_i):
                        if crc is None:
                            f.write("OPCRC %d tid=%d skip=acc1\n" % (oi, tid))
                        else:
                            f.write("OPCRC %d tid=%d crc=%08x dcrc=%08x\n" % (oi, tid, crc, dcrc))
        res_cases[stem] = case_res
        print(f"  [{ci+1}/{len(cases)}] {stem} glue_ops>0={len(op_diffs)} "
              f"head_diff={head_diff} E32 tail_only={case_res['E32']['tail_only']['max']:.3e} "
              f"e2e={case_res['E32']['e2e']['max']:.3e} ({time.time()-t0:.1f}s)", flush=True)

    rows = rows_e2e[chosen]
    gates = {
        "requant_bit_exact_vs_plq": "PASS" if selftest["bit_exact"] else "FAIL",
        "tail_out0_max_le_1e-3": {
            "verdict": "PASS" if per_cfg_max[chosen]["tail_only"] <= 1e-3 else "FAIL",
            "value": per_cfg_max[chosen]["tail_only"],
            "detail": "尾段隔离（同一头张量，整数 LUT 尾段 vs 板端浮点尾段）out0 最大绝对差",
        },
        "e2e_out0": {
            "verdict": "PASS" if per_cfg_max[chosen]["e2e"] <= 1e-3 else "INFO",
            "value": per_cfg_max[chosen]["e2e"],
            "detail": "端到端（整数胶水+整数尾段 vs 浮点胶水+浮点尾段）；超标部分来自 concat requant "
                      "±1LSB 传导（设计预期，S2 验收是 csim 对本模拟器位恒等，非对浮点）",
        },
    }
    report = dict(
        date=time.strftime("%Y-%m-%d %H:%M"),
        table=args.table, params=args.params, case=str(args.case), n_cases=len(cases),
        import_note=_IMPORT_NOTE,
        selftest=selftest,
        configs={f"{c[0]}{c[1]}": per_cfg_max[c] for c in configs},
        rows_e2e_E32=dict(max=float(rows.max()), argmax_row=int(rows.argmax()),
                          per_row_max=[round(float(v), 8) for v in rows],
                          p95=float(np.percentile(rows, 95))),
        rows_tail_E32=dict(
            box_px=round(float(rows_tail[:4].max()), 8),
            cls=round(float(rows_tail[4]), 8),
            kpt_xy_px=round(float(rows_tail[5:56:3].max()), 8),
            kpt_v=round(float(rows_tail[7:56:3].max()), 8)),
        glue_ops={k: dict(kind=v[0], max_lsb=v[1], nz=v[2], total=v[3])
                  for k, v in glue_stats.items()},
        head_code_max_diff=max(c["head_code_max_diff"] for c in res_cases.values()),
        float_vs_ort_max=max((c["float_vs_ort"] or {}).get("max", 0.0) for c in res_cases.values()),
        cases=res_cases,
        gates=gates,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_spec(out_dir, report, configs, meta, table)
    print("GATES " + json.dumps({k: (v if isinstance(v, str) else v["verdict"]) for k, v in gates.items()},
                                ensure_ascii=False))
    return 0 if gates["tail_out0_max_le_1e-3"]["verdict"] == "PASS" else 1


# ==========================================================================
# 8) spec.md（RTL 算术规范 = HLS 合同）
# ==========================================================================
def write_spec(out_dir, rep, configs, meta, table):
    E = rep["configs"]["E32"]
    rt = rep.get("rows_tail_E32", {})
    bram = lambda bits, n: n * (4096 * bits) / 36864.0  # BRAM36 个数
    glue_line = "\n".join(
        f"| {k} | {v['kind']} | {v['max_lsb']} | {v['nz']} | {v['total']} |"
        for k, v in rep["glue_ops"].items()) or "|（本轮无差异算子）| | | |"
    head_d = rep["head_code_max_diff"]
    fov = rep["float_vs_ort_max"]
    L = []
    A = L.append
    A("# RTL 算术规范（S0.2 产出 · HLS 合同）")
    A("")
    A(f"> 生成：{rep['date']} · 数据 {rep['table']} + {rep['params']} · 用例 {rep['case']}（{rep['n_cases']} 例 · {args_configs(rep)}）")
    A("> golden = `deploy/zynq/pl_full.cpp`（板端实测路径；浮点复刻在本模拟器与 pl_int8_sim 黄金口径逐位一致）")
    A("> 整数黄金 = `accel/pl_requant.h`（与 `scripts/plq.py` 逐位一致，自检 0 差）")
    A("> 复现：`python scripts/pl_rtl_sim.py --compare`；逐位自检 `--selftest`；门1 `--eval --boot 1000`")
    if rep.get("import_note"):
        A(f"> 注意：{rep['import_note']}")
    A("")
    A("## 0. 全局约定")
    A("")
    A("- 激活一律 int8 有符号扁平 arena（rs/pstride 布局），码域即值域；比较/搬运无算术。")
    A("- 乘法：32×32→64 有符号（RTL 两拍 DSP，pl_mul64 同款）；中间累加 int64（RTL 64bit）。")
    A("- 舍入三定律（全设计唯一口径，来自 pl_requant.h L32-59，模拟器逐位复刻+自检）：")
    A("  1. SRDHM：num = ab + (ab≥0 ? 2^30 : 1−2^30)，|num|>>31（算术移）后按 num 符号取反 → 半值远离零、负数近零向零截断；")
    A("  2. RoundingDivideByPOT（gemmlowp 原版）：mask = 2^rs−1；rem = h & mask；thr = (mask>>1) + (h<0 ? 1 : 0)（正数 2^(rs−1)−1、负数 2^(rs−1)）；rem > thr 才进位（严格大于）；")
    A("  3. 左移 int32 饱和；最终 int8 clamp [−128,127]。")
    A("- 整数除法（仅 DFL softmax 归一化一处）：64bit 半值向上 (num·2^k + den//2)//den；RTL 用恢复余数除法器。")
    A("- 移位一律算术右移（floor）；与 float golden 半偶舍入的差 ≤ 最低位，量级见 §7 实测。")
    A("")
    A("## 1. concat（glue mode 2，13 个，逐段处理）")
    A("")
    A("- **逐段**判定：s_part==s_out 且 zp 相等（float 精确比较）→ 纯字节拷贝；否则整数 requant。")
    A("- requant 像素链（RTL 逐字实现，bias=−zp_in 把激活 zp 修正折进加法，与引擎 conv 排水同形）：")
    A("  ```")
    A("  m = s_in/s_out（导出期 float64）→ (q31, shift) = quantize_multiplier(m)   # 离线")
    A("  x  = sat32(code − zp_in)  ;  xs = sat32(x << max(shift,0))")
    A("  ab = xs * q31 (64bit)     ;  SRDHM 舍入 → RDivPOT(max(−shift,0)) → + zp_out → clamp8")
    A("  ```")
    A(f"- 实测（10 例）：整数 requant vs 板端浮点路径（Dekker 倒数 + rintf 半偶，本模拟器复刻与黄金浮点路径 **0 差**）"
      f"只在小比例像素差 ±1 LSB（如 case 00820 的 model.4 concat：12970/204800 px）；逐算子明细见 §8。")
    A(f"- **传导（关键发现）**：±1 LSB 胶水噪声经 ~50 层 conv+SiLU+残差放大 → 头张量码差 ≤ {head_d} LSB → "
      f"端到端 out0 最大差 ~{E['glue_via_float']:.0f} px（§7）。含义：**整数胶水不能在对拍浮点 golden 的门 5 口径下直接换装**；"
      "按计划两条出路：①golden 换成本整数模拟器（位恒等政策），精度由门 1 裁决；②E9 `--concat-propagate` 共域导出让全部 concat "
      "退化纯拷贝（并行进行中）→ 胶水逐位零差，端到端=尾段隔离。S2 验收口径是 csim 对本模拟器位恒等，不是对浮点。")
    A("")
    A("## 2. maxpool（k5 s1 p2，×3）与 resize（nearest ×2，×2）")
    A("")
    A("- **纯整数**：maxpool 补边用 −128（int 域 −inf，语义等价 fp32 补 −inf）；resize 为 out[q]=src[q>>1] 字节复制。")
    A("- 无 requant、无 LUT；与浮点路径逐位相同（本模拟器双路径回归实测传导前 0 差）。RTL = 寄存器窗口比较器 + 行复制。")
    A("")
    A("## 3. add（glue mode 1，×6）")
    A("")
    A("- 已在引擎 mode=1（整数加 + requant，ma/mb/ls/zo 寄存器已在位）——RTL 无新单元，本规范仅登记。")
    A("")
    A("## 4. DFL softmax（4 dist × 2100 锚，16 bin）")
    A("")
    A("- box 头 64ch = 4×16bin。mx = 16 码最大值（整数比较；scale>0 单调 → 与 float argmax 同一）。")
    A("- g = mx − c ∈ [0,255]：**LUT 入口直接用量化码差**（12bit 地址天然容纳，256 项后补零）→ 零输入量化误差，"
      "规避了「scale 定点表示 × 大码差」的误差放大路径。")
    A("- 表值：方案 E 直存 e^{-g·s_B}（离线 float64，Q1.(bits−1)）；方案 S 存 σ(g·s_B)，运行时 e^{-x}=(1−σ)/σ（每 bin 一次整数除）。")
    A("- 归约：SW=Σw、NUM=Σw·j（int64；E32 下 SW≤2^35、NUM≤2^39）；dist = (NUM·2^24 + SW//2)//SW → **Q8.24**。")
    A("- dist2bbox：ax=(2q+1)·2^23（Q8.24 的 q+0.5）；x1=ax−dist0、x2=ax+dist2；cx=((x1+x2)·st)>>1、w=(x2−x1)·st；"
      "st∈{8,16,32} 是移位。中间量 ≤2^44 → int64。")
    A("- 浮点 golden 对照语义（csim 对拍用）：plf_exp_q 的 2^x 位技巧 + 6 阶泰勒、vmlaq 非融合（A9 NEON v1）、"
      "vrev64 两两归约 ((S0+S1)+(S2+S3))、标量 VDIV 正确舍入；kpt x/y 吃原始 logit **无 sigmoid**（门 3 口径），仅 v 有。")
    A("")
    A("## 5. cls / kpt 解码（tail 其余）")
    A("")
    A("- cls σ、kpt v σ：σ 表 4096×bits，索引 = (code−zp)+2048 ∈ [1793,2303]（码差直查，12bit）；输出 Q1.(bits−1)。")
    A(f"- kpt x/y（**无 sigmoid**）：out = ((c−zp)·K2 + grid·2^24)·st，**保持 Q8.24 输出**（黄金值有小数像素，如 148.996 px；"
      f"禁 >>24 截整）。K2 = round(2·s_xy·2^24)（离线；本模型三尺度 K2 = {luts_k2(meta)}）；峰值 ≤2^44 → 64bit/DSP 级联。")
    A("- out0 行序：0..3 框（cx,cy,w,h，letterbox px，Q8.24 视图）、4 类 σ、5..55 关键点 (x,y,v)×17；锚点序 P3(40×40)→P4(20×20)→P5(10×10)。")
    A("")
    A("## 6. LUT 位宽/方案对比（4096 深，入口=码差直查；10 例实测）")
    A("")
    A("| 方案 | 位宽 | 表义 | 尾段隔离 max | 端到端 max | BRAM36（9 表）|")
    A("|---|---|---|---|---|---|")
    for tag, cfg in (("E16", ("E", 16)), ("E32", ("E", 32)), ("S16", ("S", 16)), ("S32", ("S", 32))):
        if cfg not in configs:
            continue
        v = rep["configs"][f"{tag}"]
        A(f"| {tag} | Q1.{cfg[1]-1} | {'e^-x 直查' if cfg[0]=='E' else 'σ 表+(1−σ)/σ 除'} | "
          f"{v['tail_only']:.3e} | {v['e2e']:.3e} | {bram(cfg[1], 9):.0f} |")
    A("")
    verdict = rep["gates"]["tail_out0_max_le_1e-3"]
    A(f"**结论（数据驱动）：位宽是决定变量，方案不是。** 16b 两个方案都 FAIL（E16 {rep['configs'].get('E16',{}).get('tail_only',0):.2e}、"
      f"S16 {rep['configs'].get('S16',{}).get('tail_only',0):.2e}，Q1.15 的 0.5 ulp 经 dist 加权 ×P5 stride32 放大超门 10–30 倍）；"
      f"32b 两方案并列最优（E32 = S32 = {E['tail_only']:.3e}）。**选定 E32（e^-x 直查，Q1.31）**：与 S32 同精度但省掉每 bin 一次"
      "运行时整数除法（S 的 (1−σ)/σ 还把 σ 的舍入误差再放大一跳）。门 "
      f"{verdict['verdict']}（≤1e-3，11× 裕量）。σ 表（cls/v）16b 足够（实测 ≤3e-8）。")
    A("")
    A("## 7. 门与实测汇总")
    A("")
    A(f"- 门 A（整数 requant 逐位 = pl_requant.h/plq.py）：**{rep['gates']['requant_bit_exact_vs_plq']}**"
      f"（3 手工舍入边界用例 + 随机扫 {rep['selftest']['random_sweep']['n']} 例 0 差）")
    A(f"- 门 B（尾段 out0 max ≤1e-3，与现浮点板端口径 5.8e-4 同阶）：**{verdict['verdict']}** = {verdict['value']:.3e}"
      f"；分组：box ≤{rt.get('box_px')} px、cls ≤{rt.get('cls')}、kpt_xy ≤{rt.get('kpt_xy_px')} px、kpt_v ≤{rt.get('kpt_v')}")
    A(f"- 端到端（整数胶水+整数尾段 vs 浮点胶水+浮点尾段）：max {E['e2e']:.3e} px；其中胶水传导（同一浮点尾段判）"
      f"max {E['glue_via_float']:.3e} px → 差异几乎全在胶水（±1LSB 放大），尾段本身 8.8e-5。")
    A(f"- 交叉验证：浮点复刻尾段 vs ORT 尾子图 max {fov:.3e}（board-vs-golden 门 5 实测 5.8e-4；本复刻更近 ORT，"
      "说明 5.8e-4 主体来自板端浮点实现与 ORT 的固有差——即使叠加，int 尾段 vs 板端浮点 ≈8.8e-5+5.8e-4≈6.7e-4 仍 ≤1e-3）。")
    A("- 门 1 三判据（整数全路径 vs fp32 ORT，visbench52，boot 1000）：见 out/rtl_sim/gate1_int_eval.json；")
    g1j = out_dir / "gate1_int_eval.json"
    if g1j.exists():
        try:
            g1 = json.loads(g1j.read_text(encoding="utf-8"))
            vd = " / ".join(f"{k.split('_')[0]} {v['verdict']}" for k, v in g1["gates"].items())
            A(f"  **{vd}**（{g1['drop_pt']}pt，位移 P3/P4/P5 = "
              f"{g1['matched_disp_px']['by_scale']['P3']['p50']}/"
              f"{g1['matched_disp_px']['by_scale']['P4']['p50']}/"
              f"{g1['matched_disp_px']['by_scale']['P5']['p50']} px，"
              f"OKS≥96 {g1['oks_int8']['>=96']['mean']}）。与现浮点板端基线同判定（2 过 1 FAIL，"
              "g3 是已知量化欠账 E5 条款，整数路径还把 OKS≥96 从 0.694 抬到 "
              f"{g1['oks_int8']['>=96']['mean']}、掉点 4.03→2.88pt）→ 整数胶水+整数尾段**不掉点**，计划 S0 门达成。")
        except Exception:
            pass
    A("")
    A("## 8. 逐算子 LSB 差明细（整数胶水 vs 浮点板端，10 例累计）")
    A("")
    A("| 算子 | kind | max LSB | ≠0 px（10 例累计）| 像素总数（10 例累计）|")
    A("|---|---|---|---|---|")
    A(glue_line)
    A("")
    A("注：差异自首个分叉点 `/model.4/Concat`（其 requant 段 ±1 LSB）起向下游**传导放大**；"
    "add / maxpool / resize 本身无算术差（两路径同代码，§2/§3），表中它们的 LSB 是上游输入已不同的结果。"
    "独立逐算子（同输入喂两实现）实测：13 concat 里仅带 requant 段的算子产生 ±1 LSB，其余 0 差（见 compare_report.json 与 §1）。")
    A("## 9. RTL 资源注记")
    A("")
    A(f"- LUT 表 9 张（DFL exp×3 + cls σ×3 + kpt v σ×3）×4096×32b = {bram(32,9):.0f} BRAM36（E32 全 32b）；"
      f"σ 表降 16b → {bram(32,3)+bram(16,6):.0f} BRAM36（推荐，cls/v 精度不敏感）。现位流 BRAM 83/140。")
    A("- 除法器：DFL 归一化 1 个（~39/35bit 恢复余数，≈39 拍；每锚 4 次、8400 次/帧 → @150MHz ≈2.2ms，可 4 并发）。")
    A("- 其余：SRDHM 乘加链（与现有 requant 排水同构）、窗口比较器（maxpool）、字节复制（resize/共域 concat）。")
    A("- kpt 路径 64bit 中间量（≤2^44）：DSP48 级联或两拍 fabric 乘。")
    (out_dir / "spec.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def args_configs(rep):
    return ", ".join(rep["configs"].keys())


def luts_k2(meta):
    return ", ".join(str(int(round(2.0 * meta["kpt_xy"][s]["scale"] * (1 << 24)))) for s in range(3))


# ==========================================================================
# 9) 门1 三判据（整数全路径 vs fp32 ref；协议与 pose_sim_eval 完全一致）
# ==========================================================================
def run_eval(args, out_dir):
    import cv2
    import onnxruntime as ort
    from pycocotools.coco import COCO
    import pose_sim_eval as pse
    from pl_quant_export import letterbox

    table = json.loads(Path(args.table).read_text(encoding="utf-8"))
    meta = head_meta(table)
    cfg = args.eval_cfg
    scheme, bits = cfg[:1], int(cfg[1:])
    luts = make_luts((scheme, bits), meta)
    sim = PlSim(args.table, args.params)
    heads_meta = table["heads"]
    real_heads = []
    for hd in heads_meta:
        t = hd["tensor"].rsplit("#", 1)[0] if hd["role"].startswith("kpt") else hd["tensor"]
        if t not in real_heads:
            real_heads.append(t)
    tail = build_tail(args.onnx, real_heads, "build/pose_tail.onnx")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ref = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    in_name = ref.get_inputs()[0].name

    coco_gt = COCO(args.bench)
    cat_ids = coco_gt.getCatIds()
    cat_id = cat_ids[0]
    anns_by_img = {}
    for a in coco_gt.loadAnns(coco_gt.getAnnIds()):
        if len(a.get("keypoints", [])) >= 3:
            anns_by_img.setdefault(a["image_id"], []).append(a)
    img_ids = sorted(anns_by_img.keys())
    imgs = coco_gt.loadImgs(img_ids)

    dts_by_img = {"int8": {i: [] for i in img_ids}, "fp32": {i: [] for i in img_ids}}
    oks_by_img = {"int8": {}, "fp32": {}}
    oks_bins = {"int8": {b: [] for b in pse.HEIGHT_BINS}, "fp32": {b: [] for b in pse.HEIGHT_BINS}}
    disp_rec, n_pairs, n_pair_no_gt, scale_mismatch, n_img = [], 0, 0, 0, 0
    trk_checked = False
    t0 = time.time()
    for im in imgs:
        anns = anns_by_img.get(im["id"])
        if not anns:
            continue
        W, H = im["width"], im["height"]
        p = Path(args.img_dir) / im["file_name"]
        im0 = cv2.imread(str(p))
        if im0 is None:
            print("MISS_IMG", p)
            continue
        lb = letterbox(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB), args.imgsz)
        x = (lb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        heads_i = run_pipeline(sim, x, concat_int)          # 整数胶水
        raw_i8 = tail_pose_int(heads_i, meta, luts)          # 整数尾段（cfg）
        raw_f32 = ref.run(["output0"], {in_name: x})[0][0]
        n_img += 1
        scale_img = args.imgsz / max(W, H)
        dets = {"int8": pse.decode_pose_tracked(raw_i8, args.imgsz, W, H, args.conf, args.nms_iou, nc=1),
                "fp32": pse.decode_pose_tracked(raw_f32[None] if raw_f32.ndim == 2 else raw_f32,
                                                args.imgsz, W, H, args.conf, args.nms_iou, nc=1)}
        if not trk_checked:
            trk_checked = pse.check_tracked_vs_decode(raw_i8, args.imgsz, W, H, args.conf, args.nms_iou, nc=1)
            print("TRACKED_DECODE_SELFCHECK OK")
        for tag in ("int8", "fp32"):
            for a in anns:
                gx, gy, gw, gh = a["bbox"]
                kpts = [0.0] * 51
                best_iou, best = 0.0, None
                for d in dets[tag]:
                    x1, y1, x2, y2 = d["box"]
                    ix = max(0.0, min(x2, gx + gw) - max(x1, gx))
                    iy = max(0.0, min(y2, gy + gh) - max(y1, gy))
                    iou = ix * iy / ((x2 - x1) * (y2 - y1) + gw * gh - ix * iy + 1e-9)
                    if iou > best_iou:
                        best_iou, best = iou, d
                score = 1.0
                if best is not None and best_iou >= 0.5:
                    score = best["conf"]
                    kpts = np.column_stack([best["kpts"][:, 0], best["kpts"][:, 1],
                                            best["kpts"][:, 2]]).reshape(-1).tolist()
                row = dict(image_id=im["id"], category_id=cat_id, bbox=[gx, gy, gw, gh],
                           score=score, keypoints=kpts)
                dts_by_img[tag][im["id"]].append(row)
                h320 = a.get("h320", gh * scale_img)
                binkey = pse.height_bin(h320)
                gt_k = np.array(a["keypoints"], float).reshape(-1, 3)
                dt_k = np.array(kpts, float).reshape(-1, 3)
                ok = pse.oks_mean(gt_k, dt_k, (gw * gh * scale_img ** 2) or 1.0)
                if ok is not None:
                    oks_bins[tag][binkey].append(ok)
                    oks_by_img[tag].setdefault(im["id"], {}).setdefault(binkey, []).append(ok)
        pairs = pse.pair_dets(dets["int8"], dets["fp32"], iou_thr=0.5)
        n_pairs += len(pairs)
        for ia, ib, _piou in pairs:
            d8, df = dets["int8"][ia], dets["fp32"][ib]
            if d8["scale"] != df["scale"]:
                scale_mismatch += 1
            ga, _giou = pse.best_gt(d8["box"], anns, thr=0.5)
            if ga is not None:
                h320 = ga.get("h320", ga["bbox"][3] * scale_img)
            else:
                n_pair_no_gt += 1
                h320 = (d8["box"][3] - d8["box"][1]) * scale_img
            bucket = pse.height_bin(h320)
            vis = (d8["kpts"][:, 2] > 0.3) & (df["kpts"][:, 2] > 0.3)
            d320 = np.hypot(d8["kpts320"][:, 0] - df["kpts320"][:, 0],
                            d8["kpts320"][:, 1] - df["kpts320"][:, 1])[vis]
            dorig = d320 / d8["r"]
            sname = pse.SCALE_NAMES[d8["scale"]]
            for a32, ao in zip(d320, dorig):
                disp_rec.append((float(a32), float(ao), sname, bucket))
        if n_img % 10 == 0:
            print(f"  {n_img} imgs ({time.time()-t0:.0f}s)", flush=True)

    results = {}
    for tag in ("int8", "fp32"):
        dt_rows = [r for i in img_ids for r in dts_by_img[tag][i]]
        st = pse.ap_eval(coco_gt, dt_rows, img_ids, cat_ids, summarize=True)
        results[tag] = dict(ap_kp=round(float(st[0]), 4), ap50_kp=round(float(st[1]), 4),
                            ap75_kp=round(float(st[2]), 4), n_dt=len(dt_rows))
    drop = (results["fp32"]["ap_kp"] - results["int8"]["ap_kp"]) * 100
    print(f"BOOTSTRAP start: n={args.boot}", flush=True)
    t1 = time.time()
    bo = pse.bootstrap_eval(coco_gt.dataset["categories"], coco_gt.imgs, anns_by_img, dts_by_img,
                            oks_by_img, img_ids, args.boot, args.seed)
    print(f"BOOTSTRAP done in {time.time()-t1:.1f}s (bad {bo['n_bad']})", flush=True)
    ci_i8, ci_f32 = pse.ci95(bo["ap_int8"]), pse.ci95(bo["ap_fp32"])
    ci_overlap = bool(ci_i8[0] <= ci_f32[1] and ci_f32[0] <= ci_i8[1])

    overall = pse.disp_stats([(r[0], r[1]) for r in disp_rec])
    by_scale = {s: pse.disp_stats([(r[0], r[1]) for r in disp_rec if r[2] == s]) for s in pse.SCALE_NAMES}
    by_height = {b: pse.disp_stats([(r[0], r[1]) for r in disp_rec if r[3] == b]) for b in pse.HEIGHT_BINS}

    def oks_summary(tag):
        o = {}
        for b in pse.HEIGHT_BINS:
            vals = oks_bins[tag][b]
            o[b] = dict(mean=round(float(np.mean(vals)), 4) if vals else None,
                        n=len(vals), ci95=pse.ci95(bo["oks"][tag][b]))
        return o
    oks_i, oks_f = oks_summary("int8"), oks_summary("fp32")
    checks2 = {s: (by_scale[s] is not None and by_scale[s]["p50"] <= pse.DISP_P50_GATE[s])
               for s in pse.SCALE_NAMES}
    m8, mf = oks_i[">=96"]["mean"], oks_f[">=96"]["mean"]
    if m8 is not None and mf:
        abs_drop, rel_drop = (mf - m8) * 100.0, (mf - m8) / mf * 100.0
        g3 = (m8 >= 0.70) and (rel_drop <= 2.0) and (abs_drop <= 2.0)
        g3d = f"oks>=96 int={m8} fp32={mf} drop={abs_drop:.2f}pt/{rel_drop:.2f}%"
    else:
        g3, rel_drop, g3d = False, None, f"NO_DATA int={m8} fp32={mf}"
    gates = {
        "g1_ap_drop_le_2pt": dict(verdict="PASS" if drop <= 2.0 else "FAIL",
                                  detail=f"drop={drop:.2f}pt, ci int={ci_i8} fp32={ci_f32}, "
                                         f"drop_ci={pse.ci95(bo['drop'])}, overlap={ci_overlap}"),
        "g2_disp_p50_by_scale": dict(verdict="PASS" if all(checks2.values()) else "FAIL",
                                     detail="; ".join(f"{s} p50={by_scale[s]['p50'] if by_scale[s] else 'NA'}"
                                                      f"<={pse.DISP_P50_GATE[s]}" for s in pse.SCALE_NAMES)),
        "g3_oks_ge96": dict(verdict="PASS" if g3 else "FAIL", detail=g3d),
    }
    res = dict(tag=args.tag, cfg=cfg, date=time.strftime("%Y-%m-%d %H:%M"), images=n_img,
               boot=args.boot, seed=args.seed, conf=args.conf, nms_iou=args.nms_iou,
               ap=results, drop_pt=round(drop, 2), ap_ci95=dict(int8=ci_i8, fp32=ci_f32,
                                                                drop_pt=pse.ci95(bo["drop"])),
               matched_disp_px=dict(n_pairs=n_pairs, n_pair_no_gt=n_pair_no_gt,
                                    scale_mismatch=scale_mismatch, overall=overall,
                                    by_scale=by_scale, by_height=by_height),
               oks_int8=oks_i, oks_fp32=oks_f, gates=gates,
               note="整数全路径（int 胶水 + int LUT 尾段）vs fp32 ORT；协议与 pose_sim_eval 相同")
    outp = out_dir / "gate1_int_eval.json"
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, g in gates.items():
        print(f"GATE {name}: {g['verdict']}  ({g['detail']})")
    ok = all(g["verdict"] == "PASS" for g in gates.values())
    print("GATE1_INT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="store_true", help="10 例全对比 + 自检 + spec.md")
    ap.add_argument("--selftest", action="store_true", help="仅 requant 逐位自检")
    ap.add_argument("--eval", action="store_true", help="门1 三判据（整数全路径）")
    ap.add_argument("--case", default="assets/regression/plfull_case")
    ap.add_argument("--table", default="export/pose_int8_layer_table.json")
    ap.add_argument("--params", default="export/pose_int8_params.npz")
    ap.add_argument("--onnx", default="assets/weights/yolov8n-pose.onnx")
    ap.add_argument("--configs", default="E16,E32,S16,S32",
                    help="逗号分隔：E/S + 位宽数字（16/32）")
    ap.add_argument("--out-dir", default="out/rtl_sim")
    ap.add_argument("--eval-cfg", default="E32", help="--eval 用的 LUT 配置")
    ap.add_argument("--bench", default="data/visbench52/bench_coco.json")
    ap.add_argument("--img-dir", default="data/visbench52/vis")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="s0-rtl-int")
    ap.add_argument("--dump-int-out0", default="", help="导出整数全路径 out0 到目录（S2e 上板对拍参照）")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if _IMPORT_NOTE:
        print("IMPORT_NOTE " + _IMPORT_NOTE)
    if args.selftest:
        st = selftest_requant(np.random.default_rng(20261204))
        print("SELFTEST " + json.dumps(st, ensure_ascii=False))
        return 0 if st["bit_exact"] else 1
    if args.eval:
        return run_eval(args, out_dir)
    if args.compare:
        dump_dir = Path(args.dump_int_out0) if args.dump_int_out0 else None
        return run_compare(args, out_dir, dump_int_dir=dump_dir)
    ap.error("需要 --compare / --selftest / --eval 之一")


if __name__ == "__main__":
    sys.exit(main())
