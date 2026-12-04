#!/usr/bin/env python3
"""PL 全量 int8 加速器：量化参数导出 + 层表 + arena 布局。

为什么自做 PTQ 而不抽 ORT int8 图的参数：ORT 的 op_types_to_quantize 只含 Conv，
SiLU/Concat/Add/MaxPool/Resize 全在 fp32 跑，join 处混着不同量化域，
抽出来得不到干净的全 int8 图，零拷贝拼接会落空。本脚本让每个张量都有明确量化域。

两个关键设计（都由图结构推出来）：
  1) 激活 NCHW 平面 int8。Split/Concat 是连续通道切片 → 真零拷贝：
     C2f 的 cv1 写 buffer[0:32]、残差加写 [32:48]，拼接自动成型，不搬一个字节。
  2) 激活逐张量非对称（zp≠0）、权重逐通道对称（zp=0）。zp 修正全部离线折进
     bias_eff 与 zp_out，引擎内部整数数学与 zp=0 时完全相同 → 零额外硬件代价。

SiLU 折进卷积：requant 到中间域后过 256 项 LUT 直接产出下游需要的域，不单独跑一遍激活。

用法: python scripts/pl_quant_export.py --onnx export320n/ir_yolov8n_fp32.onnx \
          --data data/m3fd_person.yaml --imgsz 320 --n 300
产出: export/pl_int8_params.npz + export/pl_layer_table.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import yaml
from onnx import numpy_helper as nh
from onnx import shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plq import act_domain, quantize_multiplier, silu_lut

LANES = 64   # 12-02 C2：第 11 轮降 48 的三重高压里，DSP 94% 有 ~96 个是 FSM 索引乘法（C1 已节食）；
             # 模型：64 路 MAC 地板 310→199ms（−110），96 路只再省 3ms 却超 BRAM（163/140）
             # （四种布线指令均失败，AR #66314）；48 路后全部退到 ≤75%，算力地板 211ms 仍达标
ARENA_BASE = 0x3F000000
ARENA_SIZE = 0x1000000


def letterbox(im, new):
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh_, nw_ = round(h * r), round(w * r)
    if nh_ != h or nw_ != w:
        im = cv2.resize(im, (nw_, nh_), interpolation=cv2.INTER_LINEAR)
    top, bot = (new - nh_) // 2, new - nh_ - (new - nh_) // 2
    lef, rig = (new - nw_) // 2, new - nw_ - (new - nw_) // 2
    return cv2.copyMakeBorder(im, top, bot, lef, rig, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def silu_neg_clip(s_out: float) -> float:
    """SiLU 负半轴能 clip 到哪：|SiLU(x)| 已小于半个输出码，再深的负值输出本来就 ≈0。

    这是中间域变细的关键：pre-SiLU 卷积输出的标定范围常被大负值撑得很宽，
    而 SiLU 只在 0 附近敏感。按输出域精度反推 clip 点，硬件零代价。
    """
    target = s_out * 0.5
    x = -1.278
    while x > -40.0 and abs(x / (1.0 + np.exp(-x))) > target:
        x -= 0.02
    return x


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="export320n/ir_yolov8n_fp32.onnx")
    ap.add_argument("--data", default="data/m3fd_person.yaml")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-prefix", default="export/pl_int8")
    ap.add_argument("--concat-share", action="store_true",
                    help="拼接分支强制共域+零拷贝（域不合并时数值错误，仅对照用）")
    ap.add_argument("--concat-propagate", action="store_true",
                    help="E9：concat 目的域反向传播给源张量（零拷贝且数值正确；细分支量化变粗，需门1裁决）")
    args = ap.parse_args()

    m = shape_inference.infer_shapes(onnx.load(args.onnx))
    g = m.graph
    nodes = list(g.node)
    init = {i.name: nh.to_array(i) for i in g.initializer}
    vi = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}

    def shape(t):
        v = vi.get(t)
        if v is None:
            return None
        return tuple(d.dim_value for d in v.type.tensor_type.shape.dim)

    prod, cons = {}, {}
    for i, n in enumerate(nodes):
        for o in n.output:
            prod[o] = i
        for t in n.input:
            cons.setdefault(t, []).append(i)

    def attr(n, name, default=None):
        for a in n.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return default

    convs = [i for i, n in enumerate(nodes) if n.op_type == "Conv"]
    # SiLU = Mul(conv_out, Sigmoid(conv_out))，折进卷积
    silu_of = {}
    for i, n in enumerate(nodes):
        if n.op_type != "Sigmoid":
            continue
        src = n.input[0]
        if src not in prod or nodes[prod[src]].op_type != "Conv":
            continue
        for j in cons.get(src, []):
            if nodes[j].op_type == "Mul" and n.output[0] in nodes[j].input:
                silu_of[src] = nodes[j].output[0]
    head_finals = [i for i in convs if nodes[i].output[0] not in silu_of
                   and "dfl" not in nodes[i].name]

    # 头角色：/model.22/cv2.0/cv2.0.2/Conv → box@scale0；cv3 → cls；cv4 → 关键点分支（仅姿态模型）
    def _head_role(name):
        m = re.search(r"/cv([234])\.(\d+)/", name)
        return ({"2": "box", "3": "cls", "4": "kpt"}.get(m.group(1)), int(m.group(2))) if m else (None, None)

    roles = [_head_role(nodes[i].name) for i in head_finals]
    assert len(head_finals) in (6, 9) and all(r is not None for r, _ in roles), \
        f"头末端卷积应 6（检测）或 9（姿态）且可识别角色，实得 {len(head_finals)} {roles}"
    pose_mode = any(r == "kpt" for r, _ in roles)
    print(f"CONV_TOTAL={len(convs)} PL_CONV={len(convs) - 1} HEAD_FINALS={len(head_finals)} "
          f"roles={roles} DFL=1(ARM) POSE={pose_mode}")

    # PL 区 = 6 个检测头末端卷积的全部祖先。DFL/softmax/dist2bbox 留 ARM。
    pl, stack = set(), list(head_finals)
    while stack:
        i = stack.pop()
        if i in pl:
            continue
        pl.add(i)
        for t in nodes[i].input:
            if t in prod:
                stack.append(prod[t])
    pl_tensors_all = [o for i in sorted(pl)
                      if nodes[i].op_type not in ("Constant", "Sigmoid")
                      for o in nodes[i].output]
    pl_tensors_all = [t for t in pl_tensors_all if shape(t) is not None and len(shape(t)) == 4]
    in_name = g.input[0].name
    # 有 SiLU 的卷积，其 pre-SiLU 输出只是引擎内部中间域，不落 arena。
    # 姿态关键点头末端卷积的输出（51 通道）将被拆成 xy / v 两条记录（见 kpt_sel），也不落 arena。
    kpt_head_out = {nodes[i].output[0] for i, (r, _s) in zip(head_finals, roles) if r == "kpt"}
    pl_tensors = [t for t in pl_tensors_all if t not in silu_of and t not in kpt_head_out] + [in_name]
    pl_set = set(pl_tensors)

    # 域分组：保值算子强制共域 → 零 requant。
    # Split/MaxPool/Resize 共域是免费的（输出范围=输入范围）；Concat 共域会把细分支量化粗
    # （实测 model.8/Split_output_1 被迫 0.088 步长，自身只需 0.023，粗 3.9 倍），
    # 默认不共域，改由 ARM 做带 requant 的拼接拷贝。--concat-share 可切回零拷贝对照
    # （域不合并→数值错误）；--concat-propagate=E9 修复：目的域锚定合并，零拷贝且数值正确。
    share_ops = ("Split", "MaxPool", "Resize")
    if args.concat_share or args.concat_propagate:
        share_ops += ("Concat",)
    dom = UF()
    for t in pl_tensors:
        dom.find(t)
    for i in sorted(pl):
        n = nodes[i]
        if n.op_type in share_ops:
            ts = [t for t in list(n.input) + list(n.output) if t in pl_set]
            if args.concat_propagate and n.op_type == "Concat" and n.output[0] in pl_set:
                # E9：目的域反向传播——组 scale=组内最大，锚定方向不影响结果，
                # 但必须把 out 并进组（别名后消费方按 out 域读，段域必须一致）
                for t in ts:
                    if t != n.output[0]:
                        dom.union(n.output[0], t)
            else:
                for t in ts[1:]:
                    dom.union(ts[0], t)
    # 内存别名分组：只有同 H,W 且共域的算子能共享缓冲
    ali_ops = ("Split",) + (("Concat",) if (args.concat_share or args.concat_propagate) else ())
    ali = UF()
    for t in pl_tensors:
        ali.find(t)
    for i in sorted(pl):
        n = nodes[i]
        if n.op_type in ali_ops:
            ts = [t for t in list(n.input) + list(n.output) if t in pl_set]
            for t in ts[1:]:
                ali.union(ts[0], t)

    # ---- 标定 ----
    observe = [t for t in pl_tensors_all] + [in_name]
    gm = onnx.ModelProto()
    gm.CopyFrom(m)
    del gm.graph.output[:]
    for t in observe:
        gm.graph.output.append(onnx.helper.ValueInfoProto(name=t))
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(gm.SerializeToString(), so, providers=["CPUExecutionProvider"])

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    img_dir = Path(cfg["path"]) / cfg["train"]
    imgs = sorted(p for p in img_dir.glob("*.png"))
    import random
    rnd = random.Random(args.seed)
    rnd.shuffle(imgs)
    calib = imgs[: args.n]
    assert len(calib) == args.n, f"标定图不足: {len(calib)} < {args.n}"
    lo = {t: np.inf for t in observe}
    hi = {t: -np.inf for t in observe}
    # 关键点头输出按通道记录量程：xy 通道与 v 通道的量纲差一个数量级以上，合并域是量化误差的根源
    lo_ch = {t: (np.full(shape(t)[1], np.inf), np.full(shape(t)[1], -np.inf)) for t in sorted(kpt_head_out)}
    for k, p in enumerate(calib):
        im0 = cv2.imread(str(p))
        lb = letterbox(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB), args.imgsz)
        x = (lb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        outs = sess.run(observe, {in_name: x})
        for t, o in zip(observe, outs):
            if t in lo_ch:
                la, ha = lo_ch[t]
                np.minimum(la, o[0].min(axis=(1, 2)), out=la)
                np.maximum(ha, o[0].max(axis=(1, 2)), out=ha)
                continue
            lo[t] = min(lo[t], float(o.min()))
            hi[t] = max(hi[t], float(o.max()))
        if (k + 1) % 50 == 0:
            print(f"  calib {k + 1}/{len(calib)}")
    print(f"CALIB_DONE n={len(calib)} tensors={len(observe)}")

    # ---- 域参数 ----
    groups = {}
    for t in pl_tensors:
        groups.setdefault(dom.find(t), []).append(t)
    scale, zp = {}, {}
    for root, members in groups.items():
        s, z = act_domain(min(lo[t] for t in members), max(hi[t] for t in members))
        for t in members:
            scale[t], zp[t] = s, z

    # ---- 姿态关键点头：末端 1x1 卷积的 51 个输出通道是 (x0,y0,v0,x1,y1,v1,...) 交错排列。
    # 合并成一个量化域时步长会被撑粗（A4 实测 P4 1.46 px 超门），所以把末端卷积按行拆成
    # xy(2nk) / v(nk) 两条 conv 记录、各自量化域（零 RTL、零精度代价）。
    kpt_sel = {}
    for i, (role, sc) in zip(head_finals, roles):
        if role != "kpt":
            continue
        dst = nodes[i].output[0]
        c = shape(dst)[1]
        assert c % 3 == 0, f"关键点头输出通道 {c} 不是 3 的倍数"
        sel_xy = [j for j in range(c) if j % 3 != 2]
        sel_v = [j for j in range(c) if j % 3 == 2]
        la, ha = lo_ch[dst]
        s_xy, z_xy = act_domain(float(la[sel_xy].min()), float(ha[sel_xy].max()))
        s_v, z_v = act_domain(float(la[sel_v].min()), float(ha[sel_v].max()))
        kpt_sel[dst] = dict(nk=c // 3, scale_idx=sc, sel_xy=sel_xy, sel_v=sel_v,
                            xy_t=dst + "#xy", v_t=dst + "#v",
                            s_xy=s_xy, z_xy=z_xy, s_v=s_v, z_v=z_v,
                            h=shape(dst)[2], w=shape(dst)[3])
    if kpt_sel:
        nk0 = next(iter(kpt_sel.values()))["nk"]
        for dst, info in kpt_sel.items():
            assert info["nk"] == nk0
        print(f"POSE_KPT_HEADS={len(kpt_sel)} nk={nk0}")

    def emit_kpt_split(n):
        """关键点头末端 1x1 卷积：51 个输出通道按 (x0,y0,v0,...) 交错，拆成 xy(2nk)/v(nk) 两条记录。

        两条记录共享同一输入张量（cv4 末端前一层的输出），行子集来自 w/bias 的通道选择；
        各自的 requant 目标域即各自输出张量的域。这与 K>2048 的 cin 拆分正交，末端卷积 K≤51 不会触发。
        """
        nonlocal cursor_w, param_cursor, p_off_cursor
        src, dst = n.input[0], n.output[0]
        info = kpt_sel[dst]
        w = init[n.input[1]].astype(np.float64)
        b = init[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(w.shape[0])
        cout, cin, ky, kx = w.shape
        k = ky
        assert ky == kx and k == 1, f"关键点末端卷积应为 1x1：{n.name} {w.shape}"
        stride = attr(n, "strides", [1, 1])[0]
        assert stride == 1 and len(set(attr(n, "pads", [0] * 4))) == 1 and attr(n, "pads", [0] * 4)[0] == 0
        hin, win = shape(src)[2:]
        hout, wout = shape(dst)[2:]
        s_in, z_in = scale[src], zp[src]
        amax = np.abs(w).reshape(cout, -1).max(axis=1)
        s_w_all = np.maximum(amax, 1e-8) / 127.0
        wq_all = np.clip(np.round(w / s_w_all[:, None, None, None]), -127, 127).astype(np.int8)
        K = cin * k * k
        wflat_all = wq_all.reshape(cout, K)
        bq_all = np.round(b / (s_w_all * s_in)).astype(np.int64)
        KG = (K + 3) // 4
        pcw = LANES * 4
        for role, sel, t_out, s_o, z_o in (("kpt_xy", info["sel_xy"], info["xy_t"], info["s_xy"], info["z_xy"]),
                                           ("kpt_v", info["sel_v"], info["v_t"], info["s_v"], info["z_v"])):
            cout_g = len(sel)
            pad_c = (cout_g + LANES - 1) // LANES * LANES
            wflat = wflat_all[sel]
            s_w = s_w_all[sel]
            bias_eff = bq_all[sel] - z_in * wflat.astype(np.int64).sum(axis=1)
            mult = s_w * s_in / s_o
            qs, shs = zip(*[quantize_multiplier(float(v)) for v in mult])
            oc_tiles = pad_c // LANES
            blk = np.zeros((KG, pad_c, 4), dtype=np.int8)
            for kg in range(KG):
                for j in range(4):
                    kk = 4 * kg + j
                    if kk < K:
                        blk[kg, :cout_g, j] = wflat[:, kk]
            wt_tm = np.stack([blk[:, t2 * LANES:(t2 + 1) * LANES, :] for t2 in range(oc_tiles)], 0)
            W.append(wt_tm.reshape(-1))
            w_off = cursor_w
            cursor_w += wt_tm.size
            pad_arr = lambda a, v: np.concatenate([np.asarray(a), np.full(pad_c - cout_g, v, dtype=np.asarray(a).dtype)])
            BIAS.append(pad_arr(bias_eff, 0))
            Q31.append(pad_arr(np.array(qs, dtype=np.int64), 0))
            SHIFT.append(pad_arr(np.array(shs, dtype=np.int64), 0))
            WS.append(pad_arr(s_w, 1.0))
            LUT.append(np.zeros(256, dtype=np.int8))
            pk = np.concatenate([pad_arr(bias_eff, 0).astype(np.int32).view(np.int8),
                                 pad_arr(np.array(qs, dtype=np.int64), 0).astype(np.int32).view(np.int8),
                                 pad_arr(np.array(shs, dtype=np.int64), 0).astype(np.int32).view(np.int8),
                                 np.zeros(256, dtype=np.int8)])
            assert pk.size % 64 == 0, "参数块须 64 字节对齐"
            PK.append(pk)
            conv_params.append(dict(
                name=f"{n.name}:{role}", src=src, dst=t_out, out=t_out, has_silu=False,
                cin=cin, cout=cout_g, hin=hin, win=win, hout=hout, wout=wout,
                k=k, stride=stride, pad=attr(n, "pads", [0] * 4)[0],
                K=K, oc_tiles=oc_tiles, wstride=KG * pcw, pcw=pcw, kg=KG,
                p_off=p_off_cursor, param_off=param_cursor,
                src_ch_off=0, acc_mode=0, acc_key=None, w_off=w_off,
                s_in=s_in, z_in=z_in, s_mid=s_o, z_mid=z_o, s_out=s_o, z_out=z_o,
                in_addr=arena[src], out_addr=arena[t_out], role=role,
                mac=cout_g * cin * k * k * hout * wout))
            layer_ops.append(dict(op="conv", param=len(conv_params) - 1, name=n.name))
            param_cursor += pk.size
            p_off_cursor += pad_c

    # ---- 别名组内通道偏移（差约束 BFS）----
    agroups = {}
    for t in pl_tensors:
        agroups.setdefault(ali.find(t), []).append(t)
    edges = {}
    for i in sorted(pl):
        n = nodes[i]
        if n.op_type not in ali_ops:
            continue
        if n.op_type == "Concat":
            ins = [t for t in n.input if t in pl_set]
            out = n.output[0]
            cum = 0
            for t in ins:
                c = shape(t)[1]
                edges.setdefault(out, []).append((t, cum))
                edges.setdefault(t, []).append((out, -cum))
                cum += c
        else:
            src = n.input[0]
            cum = 0
            for o in n.output:
                if o not in pl_set:
                    continue
                c = shape(o)[1]
                edges.setdefault(src, []).append((o, cum))
                edges.setdefault(o, []).append((src, -cum))
                cum += c
    off = {}
    for root, members in agroups.items():
        hw = {shape(t)[2:] for t in members}
        assert len(hw) == 1, f"别名组 H,W 不一致: {members}"
        start = members[0]
        off[start] = 0
        queue = [start]
        while queue:
            u = queue.pop()
            for v, d in edges.get(u, []):
                want = off[u] + d
                if v in off:
                    assert off[v] == want, f"别名偏移冲突 {v}: {off[v]} vs {want}"
                else:
                    off[v] = want
                    queue.append(v)
        base = min(off[t] for t in members)
        for t in members:
            off[t] -= base

    # ---- arena 布局 ----
    # 行 stride 向上对齐到 32 字节：引擎按 256 位字读 DDR，行起点与平面起点都必须字对齐。
    # 只对平面对齐不够——win=80 时第 1 行起点 80 不是 32 的倍数，整行数据会错位。
    def rstride(t):
        return (shape(t)[3] + 31) // 32 * 32

    def pstride(t):
        return shape(t)[2] * rstride(t)

    buf_size, buf_base = {}, {}
    cursor = 0
    arena = {}
    for root, members in agroups.items():
        st = pstride(members[0])
        need = max(off[t] + shape(t)[1] for t in members) * st
        buf_base[root] = cursor
        buf_size[root] = need
        cursor += (need + 63) // 64 * 64
    for t in pl_tensors:
        r = ali.find(t)
        arena[t] = buf_base[r] + off[t] * pstride(t)
    act_bytes = cursor
    print(f"ARENA_ACT_BYTES={act_bytes} ({act_bytes / 1e6:.2f} MB) buffers={len(agroups)}")

    # 姿态虚拟张量的缓冲：各占独立 buffer，接在激活区之后（延续 64B 对齐）；同时补上它们的量化域。
    for dst in sorted(kpt_sel):
        info = kpt_sel[dst]
        rs = (info["w"] + 31) // 32 * 32
        ps = info["h"] * rs
        for t, c in ((info["xy_t"], 2 * info["nk"]), (info["v_t"], info["nk"])):
            cursor = (cursor + 63) // 64 * 64
            arena[t] = cursor
            cursor += c * ps
        scale[info["xy_t"]], zp[info["xy_t"]] = info["s_xy"], info["z_xy"]
        scale[info["v_t"]], zp[info["v_t"]] = info["s_v"], info["z_v"]
    act_bytes = cursor

    # ---- 权重 / 偏置 / requant / LUT ----
    W, BIAS, Q31, SHIFT, WS, LUT, PK = [], [], [], [], [], [], []
    woff, pidx = [], []
    layer_ops, tensor_meta = [], {}
    cursor_w = 0
    param_cursor = 0
    p_off_cursor = 0   # bias/q31/shift 的条目偏移，按层累计一次（拆分的两条记录共享同一参数块）
    conv_params = []
    for i in sorted(pl):
        n = nodes[i]
        op = n.op_type
        if op in ("Constant", "Sigmoid", "Mul", "Split"):
            continue
        if op == "Concat" and (args.concat_share or args.concat_propagate):
            continue
        if op == "Concat":
            ins = [t for t in n.input if t in pl_set]
            out = n.output[0]
            cum, parts = 0, []
            so_ = scale[out]
            for t in ins:
                c = shape(t)[1]
                # E9-v1.5 S2（mode 2）：逐段 requant 乘子/移位（s_seg/s_out → q31, shift），
                # 引擎 mode=2 与 pl_requant 同链逐位；同 scale+同 zp 段由驱动走 memcpy 快路径（不耗引擎）。
                same = (scale[t] == so_) and (zp[t] == zp[out])
                if same:
                    ma_i, ls_i = 0, 0
                else:
                    ma_i, ls_i = quantize_multiplier(float(scale[t]) / float(so_))
                parts.append(dict(src=t, addr=arena[t], c=c, off=cum, scale=scale[t], zp=zp[t],
                                  ma=ma_i, ls=ls_i))
                cum += c
            layer_ops.append(dict(op="concat", out=out, name=n.name, out_addr=arena[out],
                                  c=cum, h=shape(out)[2], w=shape(out)[3],
                                  so=scale[out], zo=zp[out], parts=parts))
        elif op == "Conv" and n.output[0] in kpt_sel:
            emit_kpt_split(n)
        elif op == "Conv":
            src, dst = n.input[0], n.output[0]
            has_silu = dst in silu_of
            out_t = silu_of[dst] if has_silu else dst
            w = init[n.input[1]].astype(np.float64)
            b = init[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(w.shape[0])
            cout, cin, ky, kx = w.shape
            k = ky
            assert ky == kx and k in (1, 3)
            stride = attr(n, "strides", [1, 1])[0]
            pads = attr(n, "pads", [0, 0, 0, 0])
            pad = pads[0]
            assert pads == [pad] * 4
            hin, win = shape(src)[2:]
            hout, wout = shape(dst)[2:]
            assert hout == (hin + 2 * pad - k) // stride + 1
            s_in, z_in = scale[src], zp[src]
            # requant 目标域：有 SiLU → 卷积输出中间域（负半轴按输出精度 clip）；无 SiLU → 输出张量所在域
            if has_silu:
                s_mid, z_mid = act_domain(max(lo[dst], silu_neg_clip(scale[out_t])), hi[dst])
            else:
                s_mid, z_mid = scale[out_t], zp[out_t]
            amax = np.abs(w).reshape(cout, -1).max(axis=1)
            s_w = np.maximum(amax, 1e-8) / 127.0
            wq = np.clip(np.round(w / s_w[:, None, None, None]), -127, 127).astype(np.int8)
            K = cin * k * k
            wflat = wq.reshape(cout, K)
            # zp_in 折进偏置：acc = Σ wq*xq - zp_in*Σwq + bq
            bq = np.round(b / (s_w * s_in)).astype(np.int64)
            bias_eff = bq - z_in * wflat.astype(np.int64).sum(axis=1)
            mult = s_w * s_in / s_mid
            qs, shs = zip(*[quantize_multiplier(float(v)) for v in mult])
            pad_c = (cout + LANES - 1) // LANES * LANES
            oc_tiles = pad_c // LANES
            # M3（12-02）k 组打包布局：每 tile 块 = [kg][LANES][4B]，一个 32 位字装同一 lane 的 4 个连续 k
            #（引擎按 256 位字 = 8 lane×4B 装载，一次写 8 个 bank；MAC 环每拍取 4 个 k → KP=4）。
            # k 组定义（引擎的两条数据通路不同）：k=1 → k = 4·kg + j（连续 ic，输入按 ic&3 分 4 bank）；
            # k=3 → kg = ic·3 + r（r=行）、tap = 3r + j（每 ic 平面 3 组 = 3 行，每组 3 真 + 1 无效，无效位权重置 0，
            # 引擎用 xu=0 谓词，乘积恒 0，不进 Σx' 与 Σw'）。3×3 同 ic 平面的 tap 落同一 bank（2 口），每拍只能读 2 个行字 → 每行 3 tap 一拍。权重偏置 w'=w+128 由引擎装载时加，这里仍存有符号 int8。
            # 比字节布局多 ~33%（3×3 的 12 槽装 9 tap），3.09MB→~3.6MB，DDR 流量预算内。
            if k == 1:
                KG = (K + 3) // 4
                kk_of = lambda kg, j: 4 * kg + j
            else:
                KG = cin * 3
                kk_of = lambda kg, j: (kg // 3) * 9 + 3 * (kg % 3) + j if j < 3 else -1   # 每行一组：tap 3g..3g+2，j=3 无效
            pcw = LANES * 4
            wstride_w = KG * pcw
            blk = np.zeros((KG, pad_c, 4), dtype=np.int8)      # 全 tile 合并：[kg, oc(pad_c = oc_tiles·LANES), 4]
            for kg in range(KG):
                for j in range(4):
                    kk = kk_of(kg, j)
                    if 0 <= kk < K:
                        blk[kg, :cout, j] = wflat[:cout, kk]
            # 拆分：K 超过引擎的 K_MAX（2048）时把 cin 对半拆成两次调用 + int32 部分和。
            # 只有 2 个 cin=256 3x3 头层（K=2304）命中。参数块只在第二次调用用到 requant。
            ENG_K_MAX = 2048
            nrec = 2 if K > ENG_K_MAX else 1
            cin1 = (cin + 1) // 2
            # 12-02 F1/M3：tile-major [t][kg][LANES][4]——每 tile 块连续，引擎一次长突发装载；
            # wstride = 每 tile 字节数（KG·256）；消费者按 tile 块 t·wstride 取。
            wt_tm = np.stack([blk[:, t * LANES:(t + 1) * LANES, :] for t in range(oc_tiles)], 0)   # [t, KG, LANES, 4]
            W.append(wt_tm.reshape(-1))
            woff.append(cursor_w)
            cursor_w += wt_tm.size
            pad_arr = lambda a, v: np.concatenate([np.asarray(a), np.full(pad_c - cout, v, dtype=np.asarray(a).dtype)])
            BIAS.append(pad_arr(bias_eff, 0))
            Q31.append(pad_arr(np.array(qs, dtype=np.int64), 0))
            SHIFT.append(pad_arr(np.array(shs, dtype=np.int64), 0))
            WS.append(pad_arr(s_w, 1.0))
            lut = silu_lut(s_mid, z_mid, scale[out_t], zp[out_t]) if has_silu else np.zeros(256, dtype=np.int8)
            # LUT 按 conv_params 记录数追加：模拟器按 op["param"]×256 索引，拆分后记录数 > 层数
            for _ in range(nrec):
                LUT.append(lut)
            pidx.append(len(conv_params))
            po = p_off_cursor
            for r_i in range(nrec):
                cin_r = cin if nrec == 1 else (cin1 if r_i == 0 else cin - cin1)
                conv_params.append(dict(
                    name=n.name if nrec == 1 else f"{n.name}#{r_i + 1}",
                    src=src, dst=dst, out=out_t, has_silu=has_silu,
                    cin=cin_r, cout=cout, hin=hin, win=win, hout=hout, wout=wout,
                    k=k, stride=stride, pad=pad,
                    K=cin_r * k * k, oc_tiles=pad_c // LANES,
                    wstride=wstride_w, pcw=pcw, kg=KG,
                    p_off=po,
                    src_ch_off=0 if r_i == 0 else cin1,
                    acc_mode=0 if nrec == 1 else (1 if r_i == 0 else 2),
                    acc_key=n.name if nrec > 1 else None,
                    w_off=woff[-1] + (r_i * (cin1 * 3) * pcw if r_i else 0),   # M3：第二次调用从 k 组 (cin1·3) 起（k=3 每组 4 tap）
                    s_in=s_in, z_in=z_in, s_mid=s_mid, z_mid=z_mid,
                    s_out=scale[out_t], z_out=zp[out_t],
                    in_addr=arena[src], out_addr=arena[out_t],
                    mac=cout * cin_r * k * k * hout * wout,
                ))
            # 每层参数打包成连续块：bias[pad_c] q31[pad_c] shift[pad_c] lut[256]
            # 引擎只需一个 param 指针，PS 侧每层少写十几个寄存器。
            pk = np.concatenate([pad_arr(bias_eff, 0).astype(np.int32).view(np.int8),
                                 pad_arr(np.array(qs, dtype=np.int64), 0).astype(np.int32).view(np.int8),
                                 pad_arr(np.array(shs, dtype=np.int64), 0).astype(np.int32).view(np.int8),
                                 lut.astype(np.int8)])
            assert pk.size % 64 == 0, "参数块须 64 字节对齐"
            PK.append(pk)
            for r_i in range(nrec):
                conv_params[-nrec + r_i]["param_off"] = param_cursor
            param_cursor += pk.size
            for r_i in range(nrec):
                layer_ops.append(dict(op="conv", param=len(conv_params) - nrec + r_i, name=n.name))
            p_off_cursor += pad_c
        elif op == "Add":
            a, bb, out = n.input[0], n.input[1], n.output[0]
            # M4c（12-02）：add 上 PL——整数口径 golden（与引擎 mode=1 逐位一致）：
            #   acc = ((a−za)·Ma + (b−zb)·Mb) << ls；out = rint_half_away(acc / 2^31) + zo
            #   Ma = round(sa/so·2^31/2^ls)，ls 使 max(sa,sb)/so ≤ 1（乘子装进 int32）；相对精度 2^-31。
            sa_, sb_, so_ = scale[a], scale[bb], scale[out]
            ma_, mb_ = sa_ / so_, sb_ / so_
            ls_ = 0
            while max(ma_, mb_) * 2.0 ** (-ls_) >= 1.0: ls_ += 1
            M = float(1 << 31) / (1 << ls_)
            ma_i = min(int(round(ma_ * M)), (1 << 31) - 1); mb_i = min(int(round(mb_ * M)), (1 << 31) - 1)
            layer_ops.append(dict(op="add", a=a, b=bb, out=out, name=n.name,
                                  a_addr=arena[a], b_addr=arena[bb], out_addr=arena[out],
                                  n=shape(out)[1] * shape(out)[2] * shape(out)[3],
                                  sa=sa_, za=zp[a], sb=sb_, zb=zp[bb], so=so_, zo=zp[out],
                                  engine=1, ma=ma_i, mb=mb_i, ls=ls_))
        elif op == "MaxPool":
            src, out = n.input[0], n.output[0]
            layer_ops.append(dict(op="maxpool", src=src, out=out, name=n.name,
                                  in_addr=arena[src], out_addr=arena[out],
                                  c=shape(out)[1], h=shape(out)[2], w=shape(out)[3],
                                  k=attr(n, "kernel_shape")[0], stride=attr(n, "strides")[0],
                                  pad=attr(n, "pads")[0], scale=scale[out], zp=zp[out]))
        elif op == "Resize":
            src, out = n.input[0], n.output[0]
            assert attr(n, "mode", b"nearest").decode() == "nearest", "只支持最近邻上采样"
            layer_ops.append(dict(op="resize", src=src, out=out, name=n.name,
                                  in_addr=arena[src], out_addr=arena[out],
                                  c=shape(out)[1], h=shape(out)[2], w=shape(out)[3],
                                  scale=scale[out], zp=zp[out]))
        else:
            raise SystemExit(f"未处理的 PL 算子: {op} {n.name}")

    for t in pl_tensors:
        c, h, w = shape(t)[1:]
        tensor_meta[t] = dict(c=c, h=h, w=w, addr=arena[t], scale=scale[t], zp=zp[t],
                              rs=rstride(t), pstride=pstride(t), nbytes=c * pstride(t),
                              producer=nodes[prod[t]].name if t in prod else "input")
    for dst in sorted(kpt_sel):
        info = kpt_sel[dst]
        rs = (info["w"] + 31) // 32 * 32
        ps = info["h"] * rs
        for t, c, s, z in ((info["xy_t"], 2 * info["nk"], info["s_xy"], info["z_xy"]),
                           (info["v_t"], info["nk"], info["s_v"], info["z_v"])):
            tensor_meta[t] = dict(c=c, h=info["h"], w=info["w"], addr=arena[t], scale=s, zp=z,
                                  rs=rs, pstride=ps, nbytes=c * ps, producer=nodes[prod[dst]].name)

    weights = np.concatenate(W)
    wbytes = weights.size
    # 布局：权重 → 参数 → 激活
    p_base = (wbytes + 63) // 64 * 64
    bias_all = np.concatenate(BIAS)
    q31_all = np.concatenate(Q31)
    shift_all = np.concatenate(SHIFT)
    ws_all = np.concatenate(WS)
    lut_all = np.concatenate(LUT)
    off_b = p_base
    off_q = off_b + bias_all.size * 4
    off_s = off_q + q31_all.size * 4
    off_w = off_s + shift_all.size * 4
    off_l = off_w + ws_all.size * 4
    param_blob = np.concatenate(PK)
    off_pb = (off_l + lut_all.size + 63) // 64 * 64
    a_base = (off_pb + param_blob.size + 63) // 64 * 64
    # int32 部分和 scratch：跟在激活区后面；同一层的 A/B 调用共享同一块（按 acc_key），
    # acc_off 相对 act_base（板上 PA = act_base + acc_off，与张量寻址同一基址）
    sc_abs = a_base + act_bytes
    seen = {}
    for c in conv_params:
        if c.get("acc_mode"):
            key = c["acc_key"]
            if key not in seen:
                seen[key] = sc_abs - a_base
                sc_abs += (c["hout"] * c["wout"] * c["oc_tiles"] * LANES * 4 + 63) // 64 * 64
            c["acc_off"] = seen[key]
    scratch_bytes = sc_abs - (a_base + act_bytes)
    total = a_base + act_bytes + scratch_bytes
    print(f"WEIGHT_BYTES={wbytes} PARAM_BYTES={a_base - p_base} ACT_BYTES={act_bytes} SCRATCH_BYTES={scratch_bytes}")
    print(f"ARENA_TOTAL={total} ({total / 1e6:.2f} MB) / {ARENA_SIZE / 1e6:.2f} MB")
    assert total <= ARENA_SIZE, "arena 超出 16 MiB 保留区"

    np.savez(args.out_prefix + "_params.npz",
             weights=weights, bias=bias_all.astype(np.int32), q31=q31_all.astype(np.int32),
             shift=shift_all.astype(np.int32), wscale=ws_all.astype(np.float32),
             lut=lut_all.astype(np.int8), param_blob=np.concatenate(PK))
    # 头元数据：带角色与尺度，C++ 侧按角色取头（ONNX 节点序不保证 box/cls 在前，绝不能按位置猜）
    heads_meta = []
    for i, (role, sc) in zip(head_finals, roles):
        out_t = nodes[i].output[0]
        if role == "kpt":
            info = kpt_sel[out_t]
            heads_meta.append(dict(tensor=info["xy_t"], role="kpt_xy", scale=sc, channels=2 * info["nk"]))
            heads_meta.append(dict(tensor=info["v_t"], role="kpt_v", scale=sc, channels=info["nk"]))
        else:
            heads_meta.append(dict(tensor=out_t, role=role, scale=sc, channels=shape(out_t)[1]))

    table = dict(
        arena_base=ARENA_BASE, arena_size=ARENA_SIZE, lanes=LANES,
        weight_off=0, weight_bytes=wbytes,
        bias_off=off_b, q31_off=off_q, shift_off=off_s, wscale_off=off_w, lut_off=off_l,
        param_blob_off=off_pb, param_blob_bytes=int(param_blob.size),
        act_base=a_base, act_bytes=act_bytes, total_bytes=total,
        input=in_name, input_shape=list(shape(in_name)),
        head_outputs=[h["tensor"] for h in heads_meta],
        heads=heads_meta, pose=pose_mode,
        ops=layer_ops, convs=conv_params, tensors=tensor_meta,
        total_mac=sum(c["mac"] for c in conv_params),
    )
    Path(args.out_prefix + "_layer_table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"PL_CONV_OPS={len(conv_params)} TOTAL_MAC={table['total_mac']}")
    print(f"GLUE_OPS add={sum(1 for o in layer_ops if o['op']=='add')} "
          f"maxpool={sum(1 for o in layer_ops if o['op']=='maxpool')} "
          f"resize={sum(1 for o in layer_ops if o['op']=='resize')}")
    print("EXPORT_OK", args.out_prefix + "_params.npz", args.out_prefix + "_layer_table.json")


if __name__ == "__main__":
    main()