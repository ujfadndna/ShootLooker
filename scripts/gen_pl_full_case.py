#!/usr/bin/env python3
"""生成板端整网对拍用例：letterbox 后的 RGB 输入 + 模拟器 golden out0。

板端 test_pl_full 读 .rgb 跑 PlFull 写 .out0.bin，PC 侧 check_pl_full.py 逐位比对。
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_int8_sim import PlSim, build_tail, load_subset
from pose_sim_eval import pose_tail_run
from pl_quant_export import letterbox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="export/pl_int8_layer_table.json")
    ap.add_argument("--params", default="export/pl_int8_params.npz")
    ap.add_argument("--onnx", default="assets/weights/yolov8n-pose.onnx",
                    help="必须是姿态模型（320 输入）；检测模型无 kpt 头，extract_model 会 KeyError")
    ap.add_argument("--data", default="data/m3fd_person.yaml")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="build/plfull_case")
    args = ap.parse_args()
    sim = PlSim(args.table, args.params)
    # kpt 拆分头的 '#' 别名不是真实 ONNX 名——build_tail 用剥离后的真名，运行时喂同真名
    heads_meta = sim.t["heads"]
    real_heads = []
    for h in heads_meta:
        t = h["tensor"].rsplit("#", 1)[0] if h["role"].startswith("kpt") else h["tensor"]
        if t not in real_heads:
            real_heads.append(t)
    tail = build_tail(args.onnx, real_heads, "build/pl_tail.onnx")
    imgs, lbl, nc = load_subset(args.data, args.n, args.seed)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for p in imgs:
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        lb = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), 320)
        x = (lb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        sim.run(x)
        raw = pose_tail_run(tail, sim, heads_meta)          # [56, 2100]
        (out / (p.stem + ".rgb")).write_bytes(lb.tobytes())
        np.save(out / (p.stem + ".out0.npy"), raw)
        manifest.append(f"{p.stem} {W} {H}")
    (out / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"PLFULL_CASES={len(imgs)} -> {out}")


if __name__ == "__main__":
    main()