#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""姿态 int8 模拟器 vs fp32 ONNX 的一致性评测（骨架计划的门 1）。

bench 是 COCO 格式（images/annotations 带 keypoints）。协议同 Yolo_Red pose_bench eval：
oracle-box——每个 GT 框当一个检测，取与其 IoU ≥ 0.5 的模型检测的关键点，没有匹配则 v=0。
这样评的是"给定框的关键点质量"，不被检测置信度的抖动干扰。

指标（2026-12-02 修订）：
  1) pycocotools COCOeval keypoints：int8 sim 与 fp32 ref 各自的 AP^kp；按图有放回重采样
     （--boot，≥1000 次）出 95% CI。同一批重采样下两模型都评 → 配对 drop 分布也有 CI。
  2) 匹配后解码关键点位移：int8 与 fp32 各自完整解码（conf 过滤 + NMS）后按检测框 IoU≥0.5
     一对一贪心配对，逐关键点（双方 v>0.3）算欧氏 (x,y) 差。主口径为 320 letterbox 输入像素，
     另报折算回原图的比例值（disp_320 / r，r = imgsz/max(W,H)，逐点按所在图折算）。
     分层两个维度：检测来源尺度（P3/P4/P5，锚点列号反查 STRIDES——out0 每列恰属一个尺度，
     NMS 不改列号，一个检测的关键点来自同一锚点行）× GT 框在 320 下的身高桶
     （<32 / 32–96 / ≥96 px；配对框没有 IoU≥0.5 的 GT 时退用检测框高，单记 n_pair_no_gt）。
     报 P50/P95/max。
  3) 分层 OKS：按 GT 框在 320 输入下的高度 <32 / 32–96 / ≥96 px 分层报 OKS 均值 + bootstrap CI。

  （旧版"raw 锚点行位移"P3/P4/P5 mean/max 已删：背景锚点噪声主导，与检测质量无关；
  旧版不分层的 det_disp 也被 2) 的分层版取代。）

门（三项全 PASS 才算过；见 --out JSON 的 gates 字段与逐行 GATE 打印）：
  G1 ap_drop_le_2pt：AP 掉点 = (fp32 − int8)·100 ≤ 2 pt；同报两模型 CI 是否重叠与配对 drop 95% CI
  G2 disp_p50_by_scale：匹配位移 P50（320 px 口径）P3 ≤ 1.0 / P4 ≤ 1.25 / P5 ≤ 2.5
  G3 oks_ge96：≥96px 桶 int8 OKS ≥ 0.70，且相对 fp32 掉 ≤ 2%（绝对差 ≤2 pt 与相对差 ≤2%
     两个口径都必须过，从严；点估计照旧无 CI）

用法:
  python scripts/pose_sim_eval.py --table export/pose_int8_layer_table.json \
      --params export/pose_int8_params.npz --onnx assets/weights/yolov8n-pose.onnx \
      --bench data/visbench52/bench_coco.json --img-dir data/visbench52/vis \
      --imgsz 320 --tag s2-visbench52 --boot 1000 --seed 42 \
      --out build/instrument/pose_sim_eval_s2.json
"""
import argparse
import contextlib
import io
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_ncnn import decode_pose, nms
from pl_int8_sim import PlSim, build_tail
from pl_quant_export import letterbox

STRIDES = [(0, 1600, 8), (1600, 2000, 16), (2000, 2100, 32)]   # P3/P4/P5 的锚点区间与步长
SCALE_NAMES = ("P3", "P4", "P5")
HEIGHT_BINS = ("<32", "32-96", ">=96")
DISP_P50_GATE = {"P3": 1.0, "P4": 1.25, "P5": 2.5}   # 匹配位移 P50 门（320 letterbox px 口径）
OKS_KPT_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10.0


def pose_tail_run(tail, sim, heads_meta):
    """把 int8 拆分头（kpt_xy / kpt_v）反量化后按 (x0,y0,v0,...) 交错合并回 ONNX 的 51 通道张量，
    与 box/cls 头一起喂 ORT 尾子图，得到与 fp32 同口径的 out0 [56, 2100]。"""
    feeds, kpt = {}, {}
    base_of_scale = {}
    for h in heads_meta:
        m = sim.tm[h["tensor"]]
        v = (sim.view(h["tensor"]).astype(np.float32) - m["zp"]) * m["scale"]
        if h["role"] in ("kpt_xy", "kpt_v"):
            kpt[(h["scale"], h["role"])] = v
            base_of_scale[h["scale"]] = h["tensor"].rsplit("#", 1)[0]
            continue
        feeds[h["tensor"]] = v[None]
    for sc in (0, 1, 2):
        xy = kpt[(sc, "kpt_xy")]       # (2nk, H, W)
        vv = kpt[(sc, "kpt_v")]        # (nk, H, W)
        merged = np.empty((3 * vv.shape[0], xy.shape[1], xy.shape[2]), dtype=np.float32)
        merged[0::3] = xy[0::2]
        merged[1::3] = xy[1::2]
        merged[2::3] = vv
        feeds[base_of_scale[sc]] = merged[None]
    return tail.run(["output0"], feeds)[0][0]


def scale_of_anchor(idx):
    """锚点列号（out0 的 2100 列之一）→ 尺度序号 0/1/2（P3/P4/P5）。"""
    for si, (a, b, _st) in enumerate(STRIDES):
        if a <= idx < b:
            return si
    return -1


def decode_pose_tracked(raw, imgsz, orig_w, orig_h, conf, iou, nc=1, nk=17):
    """decode_ncnn.decode_pose 的信息增强版：conf 过滤、NMS、letterbox 反变换同码
    （nms 直接复用同一函数），另保留每检测的锚点列号（→来源尺度）、320 letterbox 坐标
    关键点与 r=imgsz/max(W,H)，供匹配位移分层。返回 list[dict]：
      box(原图 xyxy) / conf / cls / kpts(17,3 原图) / kpts320(17,2 letterbox px) / anchor / scale / r
    """
    p = raw[0] if raw.ndim == 3 else raw
    boxes_grid = p[:4].T
    cls_row = p[4:4 + nc]
    kpts = p[4 + nc:]
    assert kpts.shape[0] == 3 * nk, f"关键点通道 {kpts.shape[0]} ≠ 3·nk={3 * nk}"
    scores = cls_row.max(axis=0)
    cls = cls_row.argmax(axis=0)
    m = scores > conf
    b = boxes_grid[m]
    s = scores[m]
    kk = kpts[:, m]
    anchors = np.nonzero(m)[0]
    x1 = b[:, 0] - b[:, 2] / 2
    y1 = b[:, 1] - b[:, 3] / 2
    x2 = b[:, 0] + b[:, 2] / 2
    y2 = b[:, 1] + b[:, 3] / 2
    bb = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms(bb, s, iou)
    r = min(imgsz / orig_w, imgsz / orig_h)
    padw = (imgsz - orig_w * r) / 2
    padh = (imgsz - orig_h * r) / 2
    out = []
    for i in keep:
        kp = kk[:, i].reshape(nk, 3)
        korig = np.column_stack([(kp[:, 0] - padw) / r, (kp[:, 1] - padh) / r, kp[:, 2]])
        box = [(bb[i, 0] - padw) / r, (bb[i, 1] - padh) / r,
               (bb[i, 2] - padw) / r, (bb[i, 3] - padh) / r]
        a = int(anchors[i])
        out.append(dict(box=box, conf=float(s[i]), cls=int(cls[i]), kpts=korig,
                        kpts320=kp[:, :2], anchor=a, scale=scale_of_anchor(a), r=r))
    return out


def check_tracked_vs_decode(raw, imgsz, orig_w, orig_h, conf, iou, nc=1):
    """一次性自检：tracked 解码与 decode_ncnn.decode_pose 必须给出同样的检测集合。"""
    ref_dets = decode_pose(raw[None], imgsz=imgsz, orig_w=orig_w, orig_h=orig_h, conf=conf, iou=iou, nc=nc)
    trk_dets = decode_pose_tracked(raw[None], imgsz=imgsz, orig_w=orig_w, orig_h=orig_h, conf=conf, iou=iou, nc=nc)
    assert len(ref_dets) == len(trk_dets), f"自检失败：检测数 {len(trk_dets)} ≠ {len(ref_dets)}"
    for rd, td in zip(ref_dets, trk_dets):
        assert np.allclose(rd[:4], td["box"], atol=1e-9)
        assert abs(rd[4] - td["conf"]) < 1e-9 and rd[5] == td["cls"]
        assert np.allclose(np.asarray(rd[6:], float).reshape(-1, 3), td["kpts"], atol=1e-9)
    return True


def iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + 1e-9)


def pair_dets(dets_a, dets_b, iou_thr=0.5):
    """贪心一对一配对：全部 (IoU, ia, ib) 候选按 IoU 降序，双方都未被占才收。"""
    cand = []
    for ia, da in enumerate(dets_a):
        for ib, db in enumerate(dets_b):
            v = iou_xyxy(da["box"], db["box"])
            if v >= iou_thr:
                cand.append((v, ia, ib))
    cand.sort(key=lambda t: -t[0])
    used_a, used_b, out = set(), set(), []
    for v, ia, ib in cand:
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        out.append((ia, ib, v))
    return out


def oks_mean(gt_kpts, dt_kpts, area):
    """单 GT 人的 OKS 均值（只算 GT v>0 的点）。gt/dt: (17,3)。"""
    g = gt_kpts[:, :2]
    gv = gt_kpts[:, 2]
    d = dt_kpts[:, :2]
    dv = dt_kpts[:, 2] > 0
    vis = (gv > 0) & dv
    if not vis.any():
        return None
    e = ((g[vis] - d[vis]) ** 2).sum(axis=1) / (2 * (2 * OKS_KPT_SIGMAS[vis]) ** 2 * area)
    return float(np.exp(-e).mean())


def height_bin(h320):
    return "<32" if h320 < 32 else ("32-96" if h320 < 96 else ">=96")


def best_gt(det_box, anns, thr=0.5):
    """检测框的最佳 IoU GT（IoU≥thr 才返回），供位移的身高桶分层。"""
    best, bi = 0.0, None
    for a in anns:
        v = iou_xyxy(det_box, [a["bbox"][0], a["bbox"][1],
                               a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
        if v > best:
            best, bi = v, a
    return (bi, best) if bi is not None and best >= thr else (None, best)


def coco_from_dict(dataset):
    """不经文件直接构造 COCO（bootstrap 每次重采样都要一份小标注集；COCO() 构造器只收文件路径）。"""
    c = COCO.__new__(COCO)
    c.dataset = dataset
    c.createIndex()
    return c


def ap_eval(coco_gt, dt_rows, img_ids, cat_ids, summarize=True):
    """全量 COCOeval keypoints，返回 stats。"""
    coco_dt = coco_gt.loadRes(dt_rows)
    ev = COCOeval(coco_gt, coco_dt, "keypoints")
    ev.params.imgIds = list(img_ids)
    ev.params.catIds = list(cat_ids)
    ev.evaluate()
    ev.accumulate()
    if summarize:
        ev.summarize()
    return ev.stats


def bootstrap_eval(cat_meta, img_meta, anns_by_img, dts_by_img, oks_by_img, img_ids, n_boot, seed):
    """按图有放回重采样的配对 bootstrap：同一批重采样下 int8/fp32 各评一次 AP^kp →
    两模型 CI 与配对 drop CI 同源；分层 OKS 的逐图取值也用同一批重采样。"""
    rng = np.random.default_rng(seed)
    aps_i8, aps_f32, drops = [], [], []
    oks_boot = {t: {b: [] for b in HEIGHT_BINS} for t in ("int8", "fp32")}
    n_bad = 0
    cats = json.loads(json.dumps(cat_meta))   # 深拷贝一次，循环里不再动
    for it in range(n_boot):
        pick = rng.integers(0, len(img_ids), size=len(img_ids))
        images, anns, dts = [], [], {"int8": [], "fp32": []}
        aid = 1
        for new_id, k in enumerate(pick, start=1):
            oid = img_ids[k]
            images.append(dict(img_meta[oid], id=new_id))
            for a in anns_by_img[oid]:
                anns.append(dict(id=aid, image_id=new_id, category_id=a["category_id"],
                                 iscrowd=a.get("iscrowd", 0), bbox=list(a["bbox"]), area=a["area"],
                                 num_keypoints=a.get("num_keypoints", 0), keypoints=list(a["keypoints"])))
                aid += 1
            for t in ("int8", "fp32"):
                for d in dts_by_img[t][oid]:
                    dts[t].append(dict(image_id=new_id, category_id=d["category_id"],
                                       bbox=list(d["bbox"]), score=d["score"],
                                       keypoints=list(d["keypoints"])))
        gt = coco_from_dict(dict(images=images, annotations=anns, categories=cats))
        cur = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for t in ("int8", "fp32"):
                dt = gt.loadRes(dts[t])
                ev = COCOeval(gt, dt, "keypoints")
                ev.params.imgIds = [im["id"] for im in images]
                ev.params.catIds = [c["id"] for c in cats]
                ev.evaluate()
                ev.accumulate()
                ev.summarize()      # stats 在 summarize() 里才算，stdout 已被吞掉
                cur[t] = float(ev.stats[0])
        if not (np.isfinite(cur["int8"]) and np.isfinite(cur["fp32"])):
            n_bad += 1
            continue
        aps_i8.append(cur["int8"])
        aps_f32.append(cur["fp32"])
        drops.append((cur["fp32"] - cur["int8"]) * 100.0)
        for t in ("int8", "fp32"):
            for b in HEIGHT_BINS:
                vals = []
                for k in pick:
                    vals.extend(oks_by_img[t].get(img_ids[k], {}).get(b, ()))
                if vals:
                    oks_boot[t][b].append(float(np.mean(vals)))
        if (it + 1) % 200 == 0:
            print(f"  bootstrap {it + 1}/{n_boot}", file=sys.stderr, flush=True)
    return dict(ap_int8=aps_i8, ap_fp32=aps_f32, drop=drops, oks=oks_boot, n_bad=n_bad)


def pct(vals, q, nd=3):
    return round(float(np.percentile(np.asarray(vals, float), q)), nd)


def disp_stats(recs):
    """recs: [(d320, dorig)] → 320px 与原图 px 双口径的 P50/P95/max。"""
    if not recs:
        return None
    a320 = np.asarray([r[0] for r in recs], float)
    ao = np.asarray([r[1] for r in recs], float)
    return dict(n=int(a320.size),
                p50=pct(a320, 50), p95=pct(a320, 95), max=round(float(a320.max()), 3),
                p50_orig=pct(ao, 50), p95_orig=pct(ao, 95), max_orig=round(float(ao.max()), 3))


def ci95(vals, nd=4):
    a = np.asarray(vals, float)
    if a.size == 0:
        return None
    return [round(float(np.percentile(a, 2.5)), nd), round(float(np.percentile(a, 97.5)), nd)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="export/pose_int8_layer_table.json")
    ap.add_argument("--params", default="export/pose_int8_params.npz")
    ap.add_argument("--onnx", default="assets/weights/yolov8n-pose.onnx")
    ap.add_argument("--bench", default="data/visbench52/bench_coco.json")
    ap.add_argument("--img-dir", default="data/visbench52/vis")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--boot", type=int, default=1000, help="按图重采样次数（bootstrap 95%% CI）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="s2")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sim = PlSim(args.table, args.params)
    heads_meta = sim.t["heads"]
    real_heads = []        # ONNX 里的真实头张量（kpt 的 xy/v 去后缀后同名，去重）
    for h in heads_meta:
        t = h["tensor"].rsplit("#", 1)[0] if h["role"].startswith("kpt") else h["tensor"]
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
    oks_by_img = {"int8": {}, "fp32": {}}          # img_id -> {bucket: [oks, ...]}，bootstrap 用
    oks_bins = {"int8": {b: [] for b in HEIGHT_BINS}, "fp32": {b: [] for b in HEIGHT_BINS}}
    disp_rec = []          # 匹配位移记录 (d320, dorig, scale_name, bucket)
    n_pairs = 0
    n_pair_no_gt = 0
    scale_mismatch = 0
    n_img = 0
    trk_checked = False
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
        sim.run(x)
        raw_i8 = pose_tail_run(tail, sim, heads_meta)          # [56, 2100]
        raw_f32 = ref.run(["output0"], {in_name: x})[0][0]
        n_img += 1
        scale_img = args.imgsz / max(W, H)
        dets = {"int8": decode_pose_tracked(raw_i8[None], args.imgsz, W, H, args.conf, args.nms_iou, nc=1),
                "fp32": decode_pose_tracked(raw_f32[None], args.imgsz, W, H, args.conf, args.nms_iou, nc=1)}
        if not trk_checked:
            trk_checked = check_tracked_vs_decode(raw_i8, args.imgsz, W, H, args.conf, args.nms_iou, nc=1)
            print("TRACKED_DECODE_SELFCHECK OK (vs decode_ncnn.decode_pose)")
        # oracle-box：每个 GT 框找最佳 IoU 检测（协议不变，只是数据源换成 tracked 解码）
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
                binkey = height_bin(h320)
                gt_k = np.array(a["keypoints"], float).reshape(-1, 3)
                dt_k = np.array(kpts, float).reshape(-1, 3)
                ok = oks_mean(gt_k, dt_k, (gw * gh * scale_img ** 2) or 1.0)
                if ok is not None:
                    oks_bins[tag][binkey].append(ok)
                    oks_by_img[tag].setdefault(im["id"], {}).setdefault(binkey, []).append(ok)
        # 匹配位移：int8 ↔ fp32 检测一对一配对（IoU≥0.5），双方 v>0.3 的关键点算欧氏差
        pairs = pair_dets(dets["int8"], dets["fp32"], iou_thr=0.5)
        n_pairs += len(pairs)
        for ia, ib, _piou in pairs:
            d8, df = dets["int8"][ia], dets["fp32"][ib]
            if d8["scale"] != df["scale"]:
                scale_mismatch += 1
            ga, _giou = best_gt(d8["box"], anns, thr=0.5)
            if ga is not None:
                h320 = ga.get("h320", ga["bbox"][3] * scale_img)   # 身高桶用 GT 框高（320 口径）
            else:
                n_pair_no_gt += 1
                h320 = (d8["box"][3] - d8["box"][1]) * scale_img   # 无匹配 GT 退用检测框高
            bucket = height_bin(h320)
            vis = (d8["kpts"][:, 2] > 0.3) & (df["kpts"][:, 2] > 0.3)
            d320 = np.hypot(d8["kpts320"][:, 0] - df["kpts320"][:, 0],
                            d8["kpts320"][:, 1] - df["kpts320"][:, 1])[vis]
            dorig = d320 / d8["r"]                                 # 折算回原图的比例值
            sname = SCALE_NAMES[d8["scale"]]
            for a32, ao in zip(d320, dorig):
                disp_rec.append((float(a32), float(ao), sname, bucket))

    # ---- 全量 AP（协议与旧版一致，数值应复现） ----
    results = {}
    for tag in ("int8", "fp32"):
        dt_rows = [r for i in img_ids for r in dts_by_img[tag][i]]
        st = ap_eval(coco_gt, dt_rows, img_ids, cat_ids, summarize=True)
        results[tag] = dict(ap_kp=round(float(st[0]), 4), ap50_kp=round(float(st[1]), 4),
                            ap75_kp=round(float(st[2]), 4), n_dt=len(dt_rows))
    drop = (results["fp32"]["ap_kp"] - results["int8"]["ap_kp"]) * 100

    # ---- bootstrap CI（按图重采样，配对） ----
    print(f"BOOTSTRAP start: n={args.boot} seed={args.seed}", file=sys.stderr, flush=True)
    t0 = time.time()
    bo = bootstrap_eval(coco_gt.dataset["categories"], coco_gt.imgs, anns_by_img, dts_by_img,
                        oks_by_img, img_ids, args.boot, args.seed)
    print(f"BOOTSTRAP done in {time.time() - t0:.1f}s (bad replicates: {bo['n_bad']})",
          file=sys.stderr, flush=True)
    ci_i8_raw = ci95(bo["ap_int8"])
    ci_f32_raw = ci95(bo["ap_fp32"])
    ci_overlap = bool(ci_i8_raw[0] <= ci_f32_raw[1] and ci_f32_raw[0] <= ci_i8_raw[1])

    # ---- 匹配位移分层统计 ----
    overall = disp_stats([(r[0], r[1]) for r in disp_rec])
    by_scale = {s: disp_stats([(r[0], r[1]) for r in disp_rec if r[2] == s]) for s in SCALE_NAMES}
    by_height = {b: disp_stats([(r[0], r[1]) for r in disp_rec if r[3] == b]) for b in HEIGHT_BINS}
    by_scale_x_height = {f"{s}|{b}": disp_stats([(r[0], r[1]) for r in disp_rec
                                                 if r[2] == s and r[3] == b])
                         for s in SCALE_NAMES for b in HEIGHT_BINS}

    # ---- 分层 OKS（点估计 + CI） ----
    def oks_summary(tag):
        out = {}
        for b in HEIGHT_BINS:
            vals = oks_bins[tag][b]
            out[b] = dict(mean=round(float(np.mean(vals)), 4) if vals else None,
                          n=len(vals), ci95=ci95(bo["oks"][tag][b]))
        return out

    oks_i8 = oks_summary("int8")
    oks_f32 = oks_summary("fp32")

    # ---- 门 ----
    g1_detail = (f"drop={drop:.2f}pt (<=2.0), ap_ci95 int8={ci_i8_raw} fp32={ci_f32_raw}, "
                 f"drop_ci95={ci95(bo['drop'])}, ci_overlap={ci_overlap}")
    gates = {
        "g1_ap_drop_le_2pt": dict(verdict="PASS" if drop <= 2.0 else "FAIL", detail=g1_detail),
    }
    checks2 = {}
    for s in SCALE_NAMES:
        st_s = by_scale[s]
        checks2[s] = st_s is not None and st_s["p50"] <= DISP_P50_GATE[s]
    g2_verdict = "PASS" if all(checks2.values()) else "FAIL"
    g2_detail = "; ".join(f"{s} p50={by_scale[s]['p50'] if by_scale[s] else 'NO_DATA'}"
                          f"<={DISP_P50_GATE[s]}" for s in SCALE_NAMES)
    gates["g2_disp_p50_by_scale"] = dict(verdict=g2_verdict, detail=g2_detail)
    m8, mf = oks_i8[">=96"]["mean"], oks_f32[">=96"]["mean"]
    if m8 is not None and mf:
        abs_drop = (mf - m8) * 100.0
        rel_drop = (mf - m8) / mf * 100.0
        g3_pass = (m8 >= 0.70) and (rel_drop <= 2.0) and (abs_drop <= 2.0)
        g3_detail = (f"oks>=96 int8={m8} (>=0.70), fp32={mf}, "
                     f"drop={abs_drop:.2f}pt / {rel_drop:.2f}% (门: abs<=2pt 且 rel<=2%)")
    else:
        g3_pass, rel_drop, g3_detail = False, None, f"NO_DATA int8={m8} fp32={mf}"
    gates["g3_oks_ge96_ge070_drop_le2pct"] = dict(verdict="PASS" if g3_pass else "FAIL", detail=g3_detail)

    res = dict(tag=args.tag, date=time.strftime("%Y-%m-%d"), images=n_img,
               conf=args.conf, nms_iou=args.nms_iou, boot=args.boot, seed=args.seed,
               protocol=dict(oracle_box_iou=0.5,
                             pair_iou=0.5, pair_kpt_vis=0.3,
                             disp_coord="320-letterbox px (+_orig = 折算回原图 px)",
                             height_bins_320=list(HEIGHT_BINS)),
               ap=results, drop_pt=round(drop, 2),
               ap_ci95=dict(int8=ci_i8_raw, fp32=ci_f32_raw, drop_pt=ci95(bo["drop"])),
               ci_overlap=ci_overlap,
               matched_disp_px=dict(n_pairs=n_pairs, n_pair_no_gt=n_pair_no_gt,
                                    scale_mismatch_pairs=scale_mismatch,
                                    overall=overall, by_scale=by_scale,
                                    by_height=by_height, by_scale_x_height=by_scale_x_height),
               oks_by_height_int8=oks_i8,
               oks_by_height_fp32=oks_f32,
               oksg96_rel_drop_pct=round(rel_drop, 2) if rel_drop is not None else None,
               gates=gates)
    print("RESULT " + json.dumps(res, ensure_ascii=False))
    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        if outp.exists():
            bak = outp.with_suffix(outp.suffix + ".bak")
            shutil.copy2(outp, bak)
            print(f"BACKUP {outp} -> {bak}")
        outp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, g in gates.items():
        print(f"GATE {name}: {g['verdict']}  ({g['detail']})")
    ok = all(g["verdict"] == "PASS" for g in gates.values())
    print("POSE_SIM_EVAL", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
