#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐 concat 段 dump：跑单 case 整数链，每个 concat op 后把输出张量拉平存 .npy。
用途：与板上 PLFULL_SEGLOG 的 seg_*.bin 对比定位首个分叉段。
用法: python scripts/sim_seglog.py --case build/plfull_case_s2a --stem 01178 --out simseg
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pl_rtl_sim as prs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="build/plfull_case_s2a")
    ap.add_argument("--stem", required=True)
    ap.add_argument("--table", default="export/pose_int8_layer_table_ma.json")
    ap.add_argument("--params", default="export/pose_int8_params.npz")
    ap.add_argument("--out", default="simseg")
    args = ap.parse_args()

    table = json.loads(Path(args.table).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    case_dir = Path(args.case)
    rgb = np.fromfile(case_dir / f"{args.stem}.rgb", np.uint8)
    assert rgb.size == 320 * 320 * 3
    x = (rgb.reshape(320, 320, 3).transpose(2, 0, 1)[None].astype(np.float32)) / 255.0

    sim = prs.PlSim(args.table, args.params)
    oplog = []
    heads = prs.run_pipeline(sim, x, prs.concat_int, oplog)
    seq = 0
    for kind, name, arr in oplog:
        if kind != "concat":
            continue
        np.save(out_dir / f"seg_{seq:03d}_{name.replace('/', '_')}.npy", arr)
        seq += 1
    print(f"SEGLOG_OK concats={seq} out={out_dir}")


if __name__ == "__main__":
    main()
