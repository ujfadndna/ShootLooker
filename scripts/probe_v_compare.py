#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E9/E5 探针：同一帧相机原图，FP32 vs INT8 关键点 v 置信度对比（域问题还是量化问题，一测便知）。

输入：build/probe.yuyv（640×480 YUYV 原始帧，pose_live 已停、相机独占抓拍）。
预处理：与 deploy/zynq/pose_live.cpp::yuyv_to_rgb320 逐字同口径（2×降采样 + BT.601 + letterbox 320×320）。
对比：fp32 ONNX 全模型 raw[56,2100] vs int8 PlSim+tail raw；对 v 行（sigmoid 前 logit，行 7+3k）做逐锚点相关与
     sigmoid 后分布；另解码出框与关键点置信。
输出：末行 PROBE_DONE。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_int8_sim import PlSim, build_tail
from pose_sim_eval import pose_tail_run

# 可用环境变量覆盖：PROBE_TABLE / PROBE_PARAMS / PROBE_ONNX / PROBE_IMG
import os
TABLE = os.environ.get("PROBE_TABLE", "export/pose_int8_layer_table.json")
PARAMS = os.environ.get("PROBE_PARAMS", "export/pose_int8_params.npz")
ONNX = os.environ.get("PROBE_ONNX", "assets/weights/yolov8n-pose.onnx")
yuyv = np.frombuffer(Path(os.environ.get("PROBE_IMG", "build/probe.yuyv")).read_bytes(), np.uint8)
SW, SH = 640, 480
img = np.full((320, 320, 3), 114, np.uint8)
content_h = min(320, SH // 2)
y_top = (320 - content_h) // 2
for oy in range(content_h):
    sy = 2 * oy
    row = yuyv[sy * SW * 2: (sy + 1) * SW * 2].reshape(SW, 2)   # YUYV：偶像素=Y+U，奇像素=Y+V
    Y0 = row[0::2, 0].astype(np.int16)
    U = row[0::2, 1].astype(np.int16) - 128
    V = row[1::2, 1].astype(np.int16) - 128
    r = Y0 + ((719 * V) >> 9)
    g = Y0 - ((176 * U + 366 * V) >> 9)
    b = Y0 + ((908 * U) >> 9)
    dst = img[y_top + oy].reshape(-1)   # 320×3 展平；RGB 交错步进写入
    dst[0::3] = np.clip(r, 0, 255).astype(np.uint8)
    dst[1::3] = np.clip(g, 0, 255).astype(np.uint8)
    dst[2::3] = np.clip(b, 0, 255).astype(np.uint8)
cv2.imwrite("out/probe_rgb320.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
x = (img.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
ref = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
raw_f = ref.run(["output0"], {ref.get_inputs()[0].name: x})[0][0]

sim = PlSim(TABLE, PARAMS)
heads = sim.t["heads"]
real = []
for h in heads:
    t = h["tensor"].rsplit("#", 1)[0] if h["role"].startswith("kpt") else h["tensor"]
    if t not in real:
        real.append(t)
tail = build_tail(ONNX, real, "build/pose_tail.onnx")
sim.run(x)
raw_q = pose_tail_run(tail, sim, heads)

# v 行 = 7+3k，cls 行 = 4：output0 里已是 sigmoid 后的值（0–1），**不再叠 sigmoid**
v_rows = [7 + 3 * k for k in range(17)]
vf, vq = raw_f[v_rows].reshape(-1), raw_q[v_rows].reshape(-1)
cf, cq = raw_f[4], raw_q[4]
corr = float(np.corrcoef(vf, vq)[0, 1])
print(f"v FP32: p50={np.percentile(vf,50):.3f} p90={np.percentile(vf,90):.3f} max={vf.max():.3f}  ≥0.5: {(vf>0.5).sum()}/{vf.size}")
print(f"v INT8: p50={np.percentile(vq,50):.3f} p90={np.percentile(vq,90):.3f} max={vq.max():.3f}  ≥0.5: {(vq>0.5).sum()}/{vq.size}")
print(f"逐锚点 v 相关系数 corr={corr:.4f}  最大差={float(np.abs(vf-vq).max()):.4f}")
print(f"cls FP32 max={cf.max():.3f} p50={np.percentile(cf,50):.3f} | INT8 max={cq.max():.3f} p50={np.percentile(cq,50):.3f}")
# 解码级对比：同一 decode 路径（tracked）下 int8/fp32 的人框与关键点 v
from pose_sim_eval import decode_pose_tracked
W, H = 320, 320
for tag, raw in (("FP32", raw_f), ("INT8", raw_q)):
    dets = decode_pose_tracked(raw[None], 320, 640, 480, 0.05, 0.45, nc=1)
    tops = sorted(dets, key=lambda d: -d["conf"])[:2]
    for d in tops:
        vv = sorted((k[2] for k in d["kpts"]), reverse=True)[:6]
        print(f"{tag} decoded: conf={d['conf']:.2f} box_h={d['box'][3]-d['box'][1]:.0f} v_top6={[round(x,2) for x in vv]}")
json.dump(dict(vf_p50=float(np.percentile(vf, 50)), vq_p50=float(np.percentile(vq, 50)),
               vf_max=float(vf.max()), vq_max=float(vq.max()), corr=corr,
               vf_ge05=int((vf > 0.5).sum()), vq_ge05=int((vq > 0.5).sum()),
               cls_f_max=float(cf.max()), cls_q_max=float(cq.max()),
               max_abs_v_diff=float(np.abs(vf - vq).max())),
          open("out/probe_v_compare.json", "w"), indent=2)
print("PROBE_DONE")
