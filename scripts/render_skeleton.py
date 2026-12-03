#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实机帧骨架渲染：YUYV 帧 → int8 sim + tail → 解码 → 按 pose_view 同款画法渲染骨架 → PNG。

用法: python scripts/render_skeleton.py <in.yuyv> <out.png> [--conf 0.25]
解码与过滤口径 = scripts/pose_sim_eval.decode_pose_tracked（与板端 decode.cpp 同式）。
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_int8_sim import PlSim, build_tail
from pose_sim_eval import decode_pose_tracked, pose_tail_run

IMG = 320
SCALE = 2
KPT_V_TH = 0.5
H_FULL, H_TORSO = 96, 32
EDGES = [
    (5, 6, 0), (11, 12, 0), (5, 11, 0), (6, 12, 0),
    (5, 7, 1), (7, 9, 1), (6, 8, 1), (8, 10, 1),
    (11, 13, 1), (13, 15, 1), (12, 14, 1), (14, 16, 1),
    (1, 2, 2), (0, 1, 2), (0, 2, 2), (1, 3, 2), (2, 4, 2), (3, 5, 2), (4, 6, 2),
]
PALETTE = [(0, 255, 0), (0, 170, 255), (60, 60, 255), (0, 255, 255)]
FONT = cv2.FONT_HERSHEY_SIMPLEX

ap = argparse.ArgumentParser()
ap.add_argument("yuyv")
ap.add_argument("png")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--table", default="export/pose_int8_layer_table.json")
ap.add_argument("--params", default="export/pose_int8_params.npz")
ap.add_argument("--onnx", default="assets/weights/yolov8n-pose.onnx")
a = ap.parse_args()

yuyv = np.frombuffer(Path(a.yuyv).read_bytes(), np.uint8)
SW, SH = 640, 480
img = np.full((320, 320, 3), 114, np.uint8)
content_h = min(320, SH // 2)
y_top = (320 - content_h) // 2
for oy in range(content_h):
    sy = 2 * oy
    row = yuyv[sy * SW * 2: (sy + 1) * SW * 2].reshape(SW, 2)
    Y0 = row[0::2, 0].astype(np.int16)
    U = row[0::2, 1].astype(np.int16) - 128
    V = row[1::2, 1].astype(np.int16) - 128
    r = Y0 + ((719 * V) >> 9)
    g = Y0 - ((176 * U + 366 * V) >> 9)
    b = Y0 + ((908 * U) >> 9)
    dst = img[y_top + oy].reshape(-1)
    dst[0::3] = np.clip(r, 0, 255).astype(np.uint8)
    dst[1::3] = np.clip(g, 0, 255).astype(np.uint8)
    dst[2::3] = np.clip(b, 0, 255).astype(np.uint8)

sim = PlSim(a.table, a.params)
heads = sim.t["heads"]
real = []
for h in heads:
    t = h["tensor"].rsplit("#", 1)[0] if h["role"].startswith("kpt") else h["tensor"]
    if t not in real:
        real.append(t)
tail = build_tail(a.onnx, real, "build/pose_tail.onnx")
x = (img.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
sim.run(x)
raw = pose_tail_run(tail, sim, heads)
dets = decode_pose_tracked(raw[None], 320, 640, 480, a.conf, 0.45, nc=1)

canvas = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
canvas = cv2.resize(canvas, (IMG * SCALE, IMG * SCALE), interpolation=cv2.INTER_NEAREST)


def s(v):
    """解码输出已是原图 640×480 坐标；画布 640×640 = 内容 640×480 居中（上下各 80px）。
    x 不变、y 上移 80px。（旧版把 320 系门×2 直接乘在原图坐标上 → 骨架画到画布外。）"""
    return int(round(v))


def sy(y):
    return int(round(y + 80))


PALETTE_C = [(0, 255, 0), (0, 170, 255), (60, 60, 255)]
for i, d in enumerate(sorted(dets, key=lambda d: -d["conf"])):
    color = PALETTE_C[i % len(PALETTE_C)]
    x1, y1, x2, y2 = s(d["box"][0]), sy(d["box"][1]), s(d["box"][2]), sy(d["box"][3])
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    cv2.putText(canvas, f"P{i} {d['conf']:.2f}", (x1 + 2, max(14, y1 - 6)), FONT, 0.55, color, 1, cv2.LINE_AA)
    # 原图系身高门 = 320 系门 × 2
    box_h = d["box"][3] - d["box"][1]
    if box_h < H_TORSO * 2:
        continue
    max_tier = 2 if box_h >= H_FULL * 2 else 1
    kpts = d["kpts"]
    for aa, bb, tier in EDGES:
        if tier > max_tier:
            continue
        ka, kb = kpts[aa], kpts[bb]
        if ka[2] > KPT_V_TH and kb[2] > KPT_V_TH:
            cv2.line(canvas, (s(ka[0]), sy(ka[1])), (s(kb[0]), sy(kb[1])), color, 2, cv2.LINE_AA)
    dot_from = 0 if max_tier == 2 else 5
    for k in range(dot_from, 17):
        x, y, v = kpts[k]
        if v > KPT_V_TH:
            cv2.circle(canvas, (s(x), sy(y)), 3, color, -1, cv2.LINE_AA)

cv2.imwrite(a.png, canvas)
n_det = len(dets)
vmax = max((k[2] for d in dets for k in d["kpts"]), default=0)
print(f"SKELETON_RENDER {a.png} detections={n_det} kpt_v_max={vmax:.2f}")
