#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""投篮素材离线重放入口（A2 / 门 9-S 素材重放）：已有素材 → int8 逐位模拟器 → 板端同 schema JSONL。

用法:
  python scripts/shot_replay.py --yuyv build/probe.yuyv --out out/replay/probe.jsonl
  python scripts/shot_replay.py --dir data/calib_live/images --out out/replay/calib.jsonl \
      --frames-dir out/replay/calib_frames
  python scripts/shot_replay.py --rgb-dir out/probe_frames --out out/replay/probe.jsonl --limit 20

素材三类：--yuyv（640×480 裸流，可重复给）、--dir（640×480 PNG/JPG 目录）、
--rgb-dir（320×320×3 模型输入 .rgb 目录）。按文件内容 md5 去重（保留排序序第一份）。
--frames-dir 同时落 u%06d.rgb（叠画模块契约）；--limit 只处理前 N 个唯一帧（冒烟）。
末行哨兵: SHOT_REPLAY_DONE n_unique=<int> n_input=<int> out=<path>
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shot_metrics.replay import IMG_SUFS, replay_files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yuyv", action="append", default=[], metavar="PATH",
                    help="640×480 YUYV 裸流文件（可重复）")
    ap.add_argument("--dir", default="", metavar="DIR", help="640×480 PNG/JPG 目录")
    ap.add_argument("--rgb-dir", default="", metavar="DIR", help="320×320×3 .rgb 模型输入目录")
    ap.add_argument("--out", required=True, metavar="PATH", help="输出 JSONL 路径")
    ap.add_argument("--frames-dir", default="", metavar="DIR",
                    help="同时保存 u%%06d.rgb 模型输入帧的目录")
    ap.add_argument("--conf", type=float, default=0.25, help="解码置信度门（板端默认 0.25）")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU（板端默认 0.45）")
    ap.add_argument("--table", default=None, help="覆盖 int8 层表（默认 export/pose_int8_layer_table.json）")
    ap.add_argument("--params", default=None, help="覆盖 int8 参数（默认 export/pose_int8_params.npz）")
    ap.add_argument("--onnx", default=None, help="覆盖 fp32 ONNX（默认 assets/weights/yolov8n-pose.onnx）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 个唯一帧（冒烟用）")
    a = ap.parse_args(argv)

    files = list(a.yuyv)
    if a.dir:
        files += [p for p in Path(a.dir).iterdir() if p.suffix.lower() in IMG_SUFS]
    if a.rgb_dir:
        files += [p for p in Path(a.rgb_dir).iterdir() if p.suffix.lower() == ".rgb"]
    if not files:
        ap.error("没有输入素材：--yuyv / --dir / --rgb-dir 至少给一个")

    s = replay_files(files, a.out, frames_dir=a.frames_dir or None, conf=a.conf, iou=a.iou,
                     progress_every=25, limit=a.limit, table=a.table, params=a.params,
                     onnx=a.onnx)
    print(f"REPLAY_SUMMARY n_input={s['n_input']} n_unique={s['n_unique']} "
          f"n_person_frames={s['n_person_frames']} sim_ms_median={s['sim_ms_median']}")
    print(f"SHOT_REPLAY_DONE n_unique={s['n_unique']} n_input={s['n_input']} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
