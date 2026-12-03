#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SPL Open Data（MLSE 罚球动捕）→ 板端 schema JSONL 批量转换（门 9-P 数据入口）。

数据: data/spl-open-data/basketball/freethrow/data/<session>/<participant>/BB_FT_*.json
  （CC BY-NC-SA 4.0，MLSE Sport Performance Lab；数据不入库，结论署名引用）
用法:
  python scripts/shot_spl.py --session 2025-12-18 --participant P0002 --out out/spl/P0002.jsonl
  python scripts/shot_spl.py --all --out out/spl/all.jsonl            # 583 球全部
  python scripts/shot_spl.py --every 22 ...                           # 60fps→2.7fps 模拟板端
选项: --side left|right 覆盖自动侧别；--limit N 只转前 N 个；--fps X 覆盖帧率口径。
末行哨兵: SPL_REPLAY_DONE trials=N frames=M out=...
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shot_metrics.spl_adapter import convert_glob  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/spl-open-data/basketball/freethrow/data")
ap.add_argument("--session", default=None, help="如 2025-12-18")
ap.add_argument("--participant", default=None, help="如 P0002")
ap.add_argument("--all", action="store_true", help="全部场次全部人")
ap.add_argument("--out", required=True)
ap.add_argument("--side", choices=("left", "right"), default=None)
ap.add_argument("--every", type=int, default=1, help="抽帧步长（60fps 每 22 帧≈2.7fps）")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--fps", type=float, default=None, help="覆盖帧率口径（写进每帧 ms）")
a = ap.parse_args()

if a.all:
    pattern = f"{a.root}/*/*/*.json"
else:
    parts = [p for p in (a.session, a.participant) if p]
    if not parts:
        ap.error("需要 --session/--participant 之一，或 --all")
    pattern = f"{a.root}{'/' + '/'.join(parts)}/*.json"

if a.fps is not None:
    import shot_metrics.spl_adapter as sa
    _orig = sa.load_trial

    def load_trial_fps(path):
        d = _orig(path)
        d["sampling_rate"] = a.fps
        return d
    sa.load_trial = load_trial_fps

n_t, n_f = convert_glob(pattern, a.out, side=a.side, every=a.every, limit=a.limit)
print(f"SPL_REPLAY_DONE trials={n_t} frames={n_f} out={a.out}")
