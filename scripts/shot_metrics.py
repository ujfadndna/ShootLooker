#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""投篮姿态指标入口（薄封装）：接入→分段→逐次指标→汇总/证据。

输入：板端 schema JSONL（boxes 57 数/人，640×480 原图坐标，ms 阶段耗时；自动去重）。
指标：knee/hip_dip、hip_drop_tl、elbow/shoulder_set、trunk_lean_set（v1-now）+
     elbow_release / hip_rise_tl / t_dip_to_release_ms（research-now）。
用法：
  python scripts/shot_metrics.py check  <jsonl> [--out PATH]        # 门 9-0 前置
  python scripts/shot_metrics.py hold   <jsonl> [--out PATH]        # 门 9b 静态噪声底
  python scripts/shot_metrics.py diff   <a> <b> [--sd-json PATH]    # 门 9c 可分辨
  python scripts/shot_metrics.py report <jsonl> [jsonl2] [--out DIR] # 门 9d 逐次+汇总+叠画
末行 SHOT_METRICS_DONE cmd=<name> result=<PASS|FAIL|REPORT|ERROR>。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shot_metrics.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
