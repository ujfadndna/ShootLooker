#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端 PLFULL_OPCRC=1 的 stderr（"OPCRC i tid=T crc=C dcrc=D" / "… skip=acc1"）对模拟器逐算子指纹。

用法: python scripts/check_opcrc.py --board build/board_r6_opcrc.log [--cache build/_sim_opcrc_all.json]
  板端日志每 102 行一个 case（按 manifest 顺序）；缓存命中则不重算模拟器（每例 ~25 s）。
判读: tid 不齐 = ops/blob 与层表不配套；dcrc 不齐 = 该算子数据区真分叉（首个即首分叉算子）；
      整块 crc 不齐但 dcrc 齐 = 只是行填充字节不同（add 引擎整块算、arena 地址复用传导），无害。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pl_rtl_sim as prs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    ap.add_argument("--case", default="build/plfull_case_s2a")
    ap.add_argument("--cache", default="build/_sim_opcrc_all.json")
    ap.add_argument("--table", default="export/pose_int8_layer_table_ma.json")
    ap.add_argument("--params", default="export/pose_int8_params.npz")
    args = ap.parse_args()

    lines = [l.split() for l in Path(args.board).read_text(errors="replace").splitlines() if l.startswith("OPCRC")]
    if not lines:
        print("OPCRC_RESULT no runs"); return 2
    if not any("dcrc=" in f for l in lines for f in l):
        print("OPCRC_RESULT old log format (no dcrc) — 需用带数据区指纹的驱动重跑"); return 2
    stems = [l.split()[0] for l in (Path(args.case) / "manifest.txt").read_text().splitlines() if l.strip()]
    n_ops = len(json.loads(Path(args.table).read_text(encoding="utf-8"))["ops"])
    runs = [lines[i * n_ops:(i + 1) * n_ops] for i in range(len(lines) // n_ops)]
    if not runs:
        print("OPCRC_RESULT no complete case"); return 2
    CACHE_V = 2          # 模拟器指纹口径变更（如 acc1 跳过）时 +1，旧缓存自动作废
    cache = {}
    if Path(args.cache).exists():
        raw = json.loads(Path(args.cache).read_text())
        cache = raw if raw.get("_v") == CACHE_V else {}

    bad_total = 0
    for stem, run in zip(stems, runs):
        if stem not in cache:
            sim = prs.PlSim(args.table, args.params)
            rgb = np.fromfile(Path(args.case) / f"{stem}.rgb", np.uint8)
            x = (rgb.reshape(320, 320, 3).transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
            cache[stem] = []
            prs.run_pipeline(sim, x, prs.concat_int, None, cache[stem])
        s = cache[stem]
        tid_bad = [i for i, l in enumerate(run) if int(l[2].split("=")[1]) != s[i][0]]
        skip_bad = [i for i, l in enumerate(run) if (l[3] == "skip=acc1") != (s[i][1] is None)]
        dcrc_bad = [i for i, l in enumerate(run) if l[3] != "skip=acc1" and int(l[4].split("=")[1], 16) != s[i][2]]
        bad_total += len(tid_bad) + len(skip_bad) + len(dcrc_bad)
        print(f"{stem}: tid_bad={tid_bad} skip_mismatch={skip_bad} data_crc_bad(first={dcrc_bad[:6]}) n={len(dcrc_bad)}")
    Path(args.cache).write_text(json.dumps(dict(cache, _v=CACHE_V)))
    print(f"OPCRC_RESULT cases={len(runs)} ops_per_case={n_ops} mismatches={bad_total}")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
