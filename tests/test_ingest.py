# -*- coding: utf-8 -*-
"""A3 接入层：ms 去重 / 周期估计 / 主轨迹 / 投篮侧 / 8 关节有效。"""
import numpy as np
import pytest

import synth
from shot_metrics.ingest import (detect_side, estimate_period, iter_records,
                                 main_track, parse_persons, valid_mask)


@pytest.fixture(scope="module")
def main_jsonl(tmp_path_factory):
    return synth.make_main(tmp_path_factory.mktemp("ing") / "main.jsonl")


def test_dedup(main_jsonl):
    recs = iter_records(main_jsonl)
    n_lines = sum(1 for _ in open(main_jsonl, encoding="utf-8"))
    assert len(recs) == 79                                   # 合成时间线的唯一帧数
    assert n_lines == 3 * len(recs)                          # 每唯一行 3 条（1+2 重复）
    # boxes 同 ms 异的那行保留（pre=369.5 标记），且只出现一次
    marker = [r for r in recs if abs(r["obj"]["ms"]["pre"] - 369.5) < 1e-6]
    assert len(marker) == 1
    # 空 boxes 行也在（读全部行）
    assert any(r["obj"]["boxes"] == [] for r in recs)
    # u 连续
    assert [r["u"] for r in recs] == list(range(len(recs)))


def test_parse_persons(main_jsonl):
    recs = iter_records(main_jsonl)
    ppl = parse_persons(recs[0]["obj"])
    assert len(ppl) == 1
    assert ppl[0]["box"] == (200.0, 60.0, 440.0, 420.0)
    assert ppl[0]["kpts"].shape == (17, 3)
    assert parse_persons({"boxes": []}) == []


def test_estimate_period(main_jsonl):
    recs = iter_records(main_jsonl)
    period, suspect = estimate_period(recs)
    assert period == pytest.approx(370, abs=20)
    assert suspect is False


def test_estimate_period_sim_replay(tmp_path):
    p = synth.make_sim_replay(tmp_path / "sim.jsonl")
    recs = iter_records(p)
    assert any(r["obj"]["dev"] == "sim-replay" for r in recs)
    assert estimate_period(recs) == (None, False)


def test_main_track_picks_figure(main_jsonl):
    recs = iter_records(main_jsonl)
    track, others = main_track(recs)
    assert others == 2                                       # 杂框 2 帧
    # 主轨迹 = 大人：每帧框高 ~360；杂框帧也包含主轨迹的人
    hs = [p["box"][3] - p["box"][1] for _, p in track]
    assert all(h > 300 for h in hs)
    # 杂框没混进主轨迹：腕/踝不落在 (500..545)
    for _, p in track:
        assert p["kpts"][16, 0] < 460


def test_detect_side_right(main_jsonl):
    recs = iter_records(main_jsonl)
    track, _ = main_track(recs)
    assert detect_side(track, hoop_dir=1) == "right"


def test_valid_mask_all_true(main_jsonl):
    recs = iter_records(main_jsonl)
    track, _ = main_track(recs)
    assert valid_mask(track, "right").all()


def test_detect_side_ambiguous(tmp_path):
    # 只有站立帧（腕从不高于肩）→ ambiguous
    p = synth.make_standing(tmp_path / "stand.jsonl")
    track, _ = main_track(iter_records(p))
    assert detect_side(track) == "ambiguous"


def test_estimate_period_fps_override(main_jsonl):
    recs = iter_records(main_jsonl)
    assert estimate_period(recs, fps_override=30) == (1000.0 / 30, False)


def test_iou_copy_ok(main_jsonl):
    # 贪心匹配用 iou 与 scripts/pose_temporal 同式：两相同框 IoU≈1
    from shot_metrics.ingest import _iou
    b = (10.0, 10.0, 50.0, 40.0)
    assert _iou(b, b) > 0.999
    assert _iou(b, (100, 100, 110, 110)) == 0.0
