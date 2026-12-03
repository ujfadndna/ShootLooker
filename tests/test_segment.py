# -*- coding: utf-8 -*-
"""A4 分段：合成 3 次投篮精确计数 / NO_MOTION / no_extension / 阈值可调。"""
import pytest

import synth
from shot_metrics.ingest import detect_side, main_track, iter_records
from shot_metrics.segment import segment_track


@pytest.fixture(scope="module")
def main_track_(tmp_path_factory):
    p = synth.make_main(tmp_path_factory.mktemp("seg") / "main.jsonl")
    tr, _ = main_track(iter_records(p))
    return tr


def test_three_shots_exact(main_track_):
    shots, diag = segment_track(main_track_, "right", hoop_dir=1)
    assert len(shots) == 3
    assert all(s["accepted"] for s in shots)
    assert diag["outcome"] == "OK"
    # dip = crouch 段髋 y 最大帧；t_set < t_ext；时序 t_dip < t_set < t_ext
    for s in shots:
        assert s["t_set"] is not None and s["t_ext"] is not None
        assert s["t_dip"] < s["t_set"] < s["t_ext"]
        assert s["dip_frame_valid"] is True
        assert s["t_ext"] - s["t_dip"] == 3                  # 合成时间线的伸臂窗口
    # 三次投篮 t_dip 间距 = 17 帧（7 相位 + 10 idle）
    assert shots[1]["t_dip"] - shots[0]["t_dip"] == 17
    # diag 有阈值与无拒绝
    assert diag["thr_dip"] == pytest.approx(0.08 * diag["torso_ref"])
    assert diag["rejections"] == {}


def test_no_motion(tmp_path):
    p = synth.make_standing(tmp_path / "stand.jsonl")
    tr, _ = main_track(iter_records(p))
    shots, diag = segment_track(tr, "right")
    assert shots == []
    assert diag["outcome"] == "NO_MOTION"


def test_no_extension(tmp_path):
    p = synth.make_no_extension(tmp_path / "noext.jsonl")
    tr, _ = main_track(iter_records(p))
    shots, diag = segment_track(tr, "right")
    assert len(shots) == 1
    assert shots[0]["accepted"] is False
    assert shots[0]["reason"] == "no_extension"
    assert shots[0]["t_dip"] is not None and shots[0]["t_set"] is None
    assert diag["rejections"] == {"no_extension": 1}
    assert diag["outcome"] == "OK"                           # 有 crouch 尝试就不算 NO_MOTION


def test_thresholds_are_kwargs(main_track_):
    # 阈值调小 → 仍 3 次；调大到蹲深（0.25·torso）以上 → 检不到
    shots_lo, _ = segment_track(main_track_, "right", thr_dip_frac=0.15, thr_rise_frac=0.10)
    assert len(shots_lo) == 3
    shots_hi, diag_hi = segment_track(main_track_, "right", thr_dip_frac=0.30)
    assert shots_hi == []
    assert diag_hi["outcome"] == "NO_MOTION"


def test_rejections_histogram_shape(main_track_):
    _, diag = segment_track(main_track_, "right")
    assert isinstance(diag["rejections"], dict)
    assert diag["n_valid"] == len(main_track_)
