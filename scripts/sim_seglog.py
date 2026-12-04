#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端 PLFULL_SEGLOG 逐段 dump 对拍：跑单 case 整数链（pl_rtl_sim.concat_int），每个 concat 的
引擎段（跨域且带 ma/ls）按板端同口径切 arena 原始块（sc×h×rs，含行填充），与 seg_%03d_off%d.bin 逐字节比。

用法: python scripts/sim_seglog.py --stem 02645 --board-dir /root/shootlooker/seglog 拉回的目录 [--skip N]
  --skip N  跳过前 N 个文件（旧固件段号跨 case 累加：每 case 23 段，case k 从 23k 起；新固件每帧从 0 起）
判读: DATA-BAD = 数据区（每行前 w 字节）有差 = 真分叉；PAD-ONLY = 只有行填充不同（板上残留 vs 模拟器，无害）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pl_rtl_sim as prs


def engine_parts(table, op):
    """板端驱动同规则：float32 同域判定优先（走 memcpy，不 dump）；否则 ma/ls 非零才上引擎。
    注意 ma≈2^31 的恒等段在 JSON（float64）里是跨域，打包成 float32 后与输出域相等 → 板端 memcpy。"""
    out_t = table["tensors"][op["out"]]
    so32 = np.float32(op["so"])
    for p in op["parts"]:
        if np.float32(p["scale"]) == so32 and p["zp"] == op["zo"]:
            continue
        if not (p.get("ma", 0) or p.get("ls", 0)):
            continue
        yield p, out_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="build/plfull_case_s2a")
    ap.add_argument("--stem", required=True)
    ap.add_argument("--board-dir", required=True)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--table", default="export/pose_int8_layer_table_ma.json")
    ap.add_argument("--params", default="export/pose_int8_params.npz")
    args = ap.parse_args()

    table = json.loads(Path(args.table).read_text(encoding="utf-8"))
    sim = prs.PlSim(args.table, args.params)
    rgb = np.fromfile(Path(args.case) / f"{args.stem}.rgb", np.uint8)
    x = (rgb.reshape(320, 320, 3).transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
    m = sim.tm[sim.t["input"]]
    sim.view(sim.t["input"])[:] = np.clip(np.round(x[0] / m["scale"]) + m["zp"], -128, 127).astype(np.int8)
    sim.partial = {}

    seq = args.skip
    n_bad = n_ok = 0
    first_bad = None
    for op in sim.t["ops"]:
        kind = op["op"]
        if kind == "conv":
            sim._conv(op, False)
        elif kind == "add":
            sim._add(op, False)
        elif kind == "maxpool":
            sim._maxpool(op, False)
        elif kind == "resize":
            sim._resize(op, False)
        elif kind == "concat":
            prs.concat_int(sim, op)
            for p, O in engine_parts(table, op):
                rs, st = O.get("rs", O["w"]), O.get("pstride", O["h"] * O.get("rs", O["w"]))
                a0 = O["addr"] + p["off"] * st
                ref = sim.arena[a0:a0 + p["c"] * st].tobytes()
                path = Path(args.board_dir) / f"seg_{seq:03d}_off{p['off']}.bin"
                if not path.exists():
                    print(f"seg{seq:03d} {op['name']} off={p['off']}: MISSING {path.name}")
                    seq += 1
                    continue
                got = np.fromfile(path, np.uint8)
                exp = np.frombuffer(ref, np.uint8)
                if got.size != exp.size:
                    print(f"seg{seq:03d} {op['name']} off={p['off']}: SIZE {got.size} != {exp.size}")
                    n_bad += 1
                    first_bad = first_bad if first_bad is not None else seq
                else:
                    diff = got != exp
                    in_data = np.arange(got.size) % rs < O["w"]
                    data_bad = int((diff & in_data).sum())
                    tag = "OK" if not diff.any() else ("DATA-BAD" if data_bad else "PAD-ONLY")
                    print(f"seg{seq:03d} {op['name']} off={p['off']:3d} sc={p['c']:3d} h={O['h']:2d} w={O['w']:2d}: "
                          f"{tag} data_bad={data_bad} pad_bad={int(diff.sum()) - data_bad}")
                    if data_bad:
                        n_bad += 1
                        first_bad = first_bad if first_bad is not None else seq
                    else:
                        n_ok += 1
                seq += 1
        else:
            raise ValueError(kind)
    print(f"SEGLOG_RESULT ok={n_ok} bad={n_bad} first_bad={first_bad}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
