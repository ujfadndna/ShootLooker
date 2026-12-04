#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E10：姿态序列时序质量评测（门 8 的两把尺）。

输入：JSONL，每行一个 pose_live IRYR 载荷（{"boxes": [[x1,y1,x2,y2,conf,cls, 17×(kx,ky,v)...], ...], ...}），
     由 `python tools/host/pose_view.py --save-jsonl out/seq.jsonl` 采集生成。
指标：
  1) Accel——加速度误差（Kanazawa 2019 / SmoothNet 口径）：‖p[t+1]−2p[t]+p[t−1]‖，对每帧每关键点
     （可见 v>0.5）取均值，单位 px/帧²；3D 文献用 mm/帧²，2D 用 px/帧²。
  2) 静态抖动——相邻帧位移 <1 px 的"静止段"里，关键点位置相对段首的偏差 p95（门 ≤2 px）。
匹配：帧间按框 IoU≥0.5 贪心配对（单人/少人场景足够；多人各自成轨迹）。

用法: python scripts/pose_temporal.py <seq.jsonl> [--vis-thr 0.5] [--out out/pose_temporal.json]
末行 POSE_TEMPORAL_DONE。
"""
import argparse
import json
from pathlib import Path

import numpy as np

EDGES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
         (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def load_frames(path):
    frames = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ppl = []
            for b in d.get("boxes", []):
                if len(b) < 6 + 51:
                    continue
                x1, y1, x2, y2, conf = b[:5]
                k = np.array(b[6:6 + 51], float).reshape(17, 3)
                ppl.append(dict(box=(x1, y1, x2, y2), conf=conf, kpts=k))
            if ppl:
                frames.append(ppl)
    return frames


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + 1e-9)


def track(frames, thr=0.5):
    """贪心 IoU 跟踪：返回轨迹列表，每条 = [ {kpts:17×3, box}, ... ]（按帧序）。"""
    tracks = []
    for ppl in frames:
        used = set()
        for tr in tracks:
            best, bi = 0.0, -1
            for i, p in enumerate(ppl):
                if i in used:
                    continue
                v = iou(tr["box"], p["box"])
                if v > best:
                    best, bi = v, i
            if best >= thr:
                p = ppl[bi]
                used.add(bi)
                tr["box"] = p["box"]
                tr["k"].append(p["kpts"])
        for i, p in enumerate(ppl):
            if i not in used:
                tracks.append(dict(box=p["box"], k=[p["kpts"]]))
    return [t["k"] for t in tracks if len(t["k"]) >= 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--vis-thr", type=float, default=0.5)
    ap.add_argument("--static-px", type=float, default=1.0, help="相邻帧中心位移小于该值视为静止段")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    frames = load_frames(a.jsonl)
    seqs = track(frames, 0.5)
    accel, jitters, n_stat = [], [], 0
    for k in seqs:
        K = np.stack(k)                       # [T,17,3]
        vis = K[:, :, 2] > a.vis_thr          # [T,17]
        if len(K) >= 3:
            acc = np.linalg.norm(K[2:] - 2 * K[1:-1] + K[:-2], axis=2)   # [T-2,17]
            m = vis[2:] & vis[1:-1] & vis[:-2]
            accel.extend(acc[m].tolist())
        c = K[:, :, :2].mean(axis=1)          # 每帧质心
        move = np.linalg.norm(np.diff(c, axis=0), axis=1)
        stat = move < a.static_px
        for t in np.flatnonzero(stat):
            d = np.linalg.norm(K[t + 1, :, :2] - K[0, :, :2], axis=1)
            m = (K[t + 1, :, 2] > a.vis_thr) & (K[0, :, 2] > a.vis_thr)
            if m.any():
                jitters.extend(d[m].tolist())
                n_stat += 1

    def p95(v):
        return round(float(np.percentile(v, 95)), 3) if v else None

    out = dict(frames=len(frames), tracks=len(seqs), accel_px=round(float(np.mean(accel)), 3) if accel else None,
               accel_n=len(accel), static_jitter_p95_px=p95(jitters), static_samples=n_stat,
               vis_thr=a.vis_thr, static_px=a.static_px)
    print(json.dumps(out, ensure_ascii=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("POSE_TEMPORAL_DONE")


if __name__ == "__main__":
    main()
