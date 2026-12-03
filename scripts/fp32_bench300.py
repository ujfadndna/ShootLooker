#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E3（PC 半边）：FP32 yolov8n-pose@320 在 COCO person-300 官方真值上的基线。

复用 pose_sim_eval 的协议函数（oracle-box、分层 OKS、bootstrap CI），但只跑 fp32（ORT 直推全模型），
GT 用 COCO 官方标注（比 visbench52 的教师共识更硬）。另报"检测↔GT 可见关键点位移"（域内误差尺）。

用法: python scripts/fp32_bench300.py [--onnx ...] [--bench data/visbench300/bench_coco.json]
产物: build/instrument/fp32_bench300.json + 末行 FP32_BENCH300_DONE
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_quant_export import letterbox
from pose_sim_eval import (HEIGHT_BINS, ap_eval, bootstrap_eval, ci95, decode_pose_tracked,
                           disp_stats, height_bin, oks_mean)

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", default="assets/weights/yolov8n-pose.onnx")
ap.add_argument("--bench", default="data/visbench300/bench_coco.json")
ap.add_argument("--img-dir", default="data/visbench300/images")
ap.add_argument("--imgsz", type=int, default=320)
ap.add_argument("--conf", type=float, default=0.05)
ap.add_argument("--nms-iou", type=float, default=0.45)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="build/instrument/fp32_bench300.json")
a = ap.parse_args()

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
ref = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
in_name = ref.get_inputs()[0].name

coco_gt = COCO(a.bench)
cat_ids = coco_gt.getCatIds()
cat_id = cat_ids[0]
anns_by_img = {}
for an in coco_gt.loadAnns(coco_gt.getAnnIds()):
    if len(an.get("keypoints", [])) >= 3 and an.get("iscrowd", 0) == 0:
        anns_by_img.setdefault(an["image_id"], []).append(an)
img_ids = sorted(anns_by_img.keys())
imgs = coco_gt.loadImgs(img_ids)
print(f"images={len(imgs)} anns={sum(len(v) for v in anns_by_img.values())}", flush=True)

dts_by_img = {i: [] for i in img_ids}
oks_by_img = {}
oks_bins = {b: [] for b in HEIGHT_BINS}
gt_disp = []          # (d320, d_orig, bucket) 对 GT 可见关键点的欧氏位移
n_img = 0
t0 = time.time()
for im in imgs:
    anns = anns_by_img.get(im["id"])
    if not anns:
        continue
    W, H = im["width"], im["height"]
    p = Path(a.img_dir) / im["file_name"]
    im0 = cv2.imread(str(p))
    if im0 is None:
        print("MISS_IMG", p, flush=True)
        continue
    r = a.imgsz / max(W, H)
    pad_x = (a.imgsz - W * r) / 2.0
    pad_y = (a.imgsz - H * r) / 2.0
    scale_img = r
    lb = letterbox(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB), a.imgsz)
    x = (lb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
    raw = ref.run(["output0"], {in_name: x})[0][0]
    dets = decode_pose_tracked(raw[None], a.imgsz, W, H, a.conf, a.nms_iou, nc=1)
    n_img += 1
    for an in anns:
        gx, gy, gw, gh = an["bbox"]
        kpts = [0.0] * 51
        best_iou, best = 0.0, None
        for d in dets:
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
        dts_by_img[im["id"]].append(dict(image_id=im["id"], category_id=cat_id,
                                         bbox=[gx, gy, gw, gh], score=score, keypoints=kpts))
        h320 = gh * scale_img
        binkey = height_bin(h320)
        gt_k = np.array(an["keypoints"], float).reshape(-1, 3)
        dt_k = np.array(kpts, float).reshape(-1, 3)
        ok = oks_mean(gt_k, dt_k, (gw * gh * scale_img ** 2) or 1.0)
        if ok is not None:
            oks_bins[binkey].append(ok)
            oks_by_img.setdefault(im["id"], {}).setdefault(binkey, []).append(ok)
        # 检测↔GT 位移（GT 可见点，检测侧同点置信>0.3）：域内绝对误差尺
        if best is not None and best_iou >= 0.5:
            gt320x = gt_k[:, 0] * r + pad_x
            gt320y = gt_k[:, 1] * r + pad_y
            vis = (gt_k[:, 2] > 0) & (best["kpts"][:, 2] > 0.3)
            if vis.any():
                d320 = np.hypot(best["kpts320"][vis, 0] - gt320x[vis],
                                best["kpts320"][vis, 1] - gt320y[vis])
                for v32 in d320:
                    gt_disp.append((float(v32), float(v32) / r, binkey))
print(f"inference done: {n_img} imgs in {time.time()-t0:.1f}s", flush=True)

dt_rows = [row for i in img_ids for row in dts_by_img[i]]
st = ap_eval(coco_gt, dt_rows, img_ids, cat_ids, summarize=True)
results = dict(ap_kp=round(float(st[0]), 4), ap50_kp=round(float(st[1]), 4),
               ap75_kp=round(float(st[2]), 4), n_dt=len(dt_rows))

bo = bootstrap_eval(coco_gt.dataset["categories"], coco_gt.imgs, anns_by_img,
                    {"fp32": dts_by_img, "int8": dts_by_img},
                    {"fp32": oks_by_img, "int8": oks_by_img}, img_ids, a.boot, a.seed)
results["ap_ci95"] = ci95(bo["ap_fp32"], nd=4)

oks_out = {}
for b in HEIGHT_BINS:
    vals = oks_bins[b]
    oks_out[b] = dict(mean=round(float(np.mean(vals)), 4) if vals else None,
                      n=len(vals), ci95=ci95(vals, nd=4) if len(vals) > 1 else None)

gt_stats = disp_stats([(r32, ro) for r32, ro, _b in gt_disp]) if gt_disp else None
gt_by_bin = {b: disp_stats([(r32, ro) for r32, ro, bb in gt_disp if bb == b]) for b in HEIGHT_BINS}

out = dict(tag="e3-fp32-coco300", date="2026-12-03", onnx=a.onnx, images=n_img,
           anns=sum(len(v) for v in anns_by_img.values()), conf=a.conf, nms_iou=a.nms_iou,
           imgsz=a.imgsz, ap=results, oks_by_height_fp32=oks_out,
           gt_disp_overall=gt_stats, gt_disp_by_height=gt_by_bin,
           n_gt_disp=int(len(gt_disp)))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("ap", "oks_by_height_fp32", "gt_disp_overall")}, ensure_ascii=False))
print("FP32_BENCH300_DONE")
