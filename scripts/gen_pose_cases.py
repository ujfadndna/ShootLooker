#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成姿态模型的板端整网对拍用例：letterbox RGB 输入 + 模拟器 golden out0（56×2100）。

与 gen_pl_full_case.py 的差别只在尾部合并（kpt_xy / kpt_v → 51 通道交错）与默认输入集
（visbench52 的可见光图）。产物 .out0.npy 形状 [1,56,2100]，check_pl_full.py 按 56 行自动走姿态解码。
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_int8_sim import PlSim, build_tail
from pl_quant_export import letterbox
from pose_sim_eval import pose_tail_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="export/pose_int8_layer_table.json")
    ap.add_argument("--params", default="export/pose_int8_params.npz")
    ap.add_argument("--onnx", default="assets/weights/yolov8n-pose.onnx")
    ap.add_argument("--img-dir", default="data/visbench52/vis")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--outdir", default="build/pose_case")
    args = ap.parse_args()
    sim = PlSim(args.table, args.params)
    heads_meta = sim.t["heads"]
    real_heads = []
    for h in heads_meta:
        t = h["tensor"].rsplit("#", 1)[0] if h["role"].startswith("kpt") else h["tensor"]
        if t not in real_heads:
            real_heads.append(t)
    tail = build_tail(args.onnx, real_heads, "build/pose_tail.onnx")

    import random
    imgs = sorted(p for p in Path(args.img_dir).glob("*.png"))
    rnd = random.Random(args.seed)
    rnd.shuffle(imgs)
    imgs = imgs[: args.n]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, p in enumerate(imgs):
        im = cv2.imread(str(p))
        if im is None:
            print("MISS", p)
            continue
        H, W = im.shape[:2]
        lb = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), args.imgsz)
        x = (lb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        sim.run(x)
        raw = pose_tail_run(tail, sim, heads_meta)          # [56, 2100]
        stem = f"{i:03d}_{p.stem}"
        (out / (stem + ".rgb")).write_bytes(lb.tobytes())
        np.save(out / (stem + ".out0.npy"), raw[None])
        manifest.append(f"{stem} {W} {H}")
    (out / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"POSE_CASES={len(manifest)} -> {out}")


if __name__ == "__main__":
    main()
