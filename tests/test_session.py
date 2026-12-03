# -*- coding: utf-8 -*-
"""A4 指标：合成火柴人的手算角度对照 / NaN 传播 / 时序指标换算。"""
import math

import numpy as np
import pytest

import synth
from shot_metrics.angles import add_virtual, mask_visibility
from shot_metrics.ingest import iter_records, main_track
from shot_metrics.session import compute_shot_metrics, run_pipeline


def _ang(prox, joint, dist):
    """独立手算：解剖学关节角（伸直=180），与 shot_metrics.angles 无关。"""
    u = np.array(prox, float) - np.array(joint, float)
    v = np.array(dist, float) - np.array(joint, float)
    return math.degrees(math.acos(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))))


def _expected(hip_y, lean, thigh, knee, arm, elb, elbow_of="knee"):
    """按 synth 的构造参数推 mid_hip/mid_shoulder/各关节坐标，手算内角。"""
    hip_c = (synth.HIP_X, hip_y)
    sho_c = synth._limb(hip_c, 180.0 - lean, synth.TORSE_L)
    hipR = (hip_c[0] + synth.HIP_DX, hip_y)
    shoR = (sho_c[0] + synth.SHO_DX, sho_c[1])
    kneeR, ankR = synth._chain(hipR, thigh, knee, synth.THIGH, synth.SHIN)
    elbR, wrR = synth._chain(shoR, arm, elb, synth.UPPER, synth.FORE)
    return dict(mid_hip=hip_c, mid_sho=sho_c, hipR=hipR, shoR=shoR,
                kneeR=kneeR, elbR=elbR, wrR=wrR, ankR=ankR)


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    p = synth.make_main(tmp_path_factory.mktemp("ses") / "main.jsonl")
    return run_pipeline(p)


def test_dip_metrics_hand_computed(pipe):
    res = pipe
    shots = [s for s in res["shots_raw"] if s["accepted"]]
    assert len(shots) == 3
    shot = shots[0]
    m = res["per_shot"][0]["metrics"]
    g = _expected(hip_y=260.0, lean=10.0, thigh=35.0, knee=118.0, arm=75.0, elb=100.0)
    assert m["knee_dip_deg"] == pytest.approx(_ang(g["hipR"], g["kneeR"], g["ankR"]), abs=1.0)
    assert m["hip_dip_deg"] == pytest.approx(_ang(g["mid_sho"], g["hipR"], g["kneeR"]), abs=1.0)
    assert m["hip_drop_tl"] == pytest.approx(30.0 / synth.TORSE_L, abs=0.02)


def test_set_metrics_hand_computed(pipe):
    m = pipe["per_shot"][0]["metrics"]
    g = _expected(hip_y=235.0, lean=6.0, thigh=25.0, knee=150.0, arm=60.0, elb=98.0)
    assert m["elbow_set_deg"] == pytest.approx(98.0, abs=1.0)
    assert m["elbow_set_deg"] == pytest.approx(_ang(g["shoR"], g["elbR"], g["wrR"]), abs=1.0)
    assert m["shoulder_set_deg"] == pytest.approx(
        _ang(g["mid_hip"], g["shoR"], g["elbR"]), abs=1.0)
    assert m["trunk_lean_set_deg"] == pytest.approx(6.0, abs=1.0)


def test_research_metrics(pipe):
    m = pipe["per_shot"][0]["metrics"]
    assert m["elbow_release_deg"] == pytest.approx(168.0, abs=1.0)
    assert m["hip_rise_tl"] == pytest.approx(30.0 / synth.TORSE_L, abs=0.02)
    # (t_ext − t_dip)=3 帧 × 周期 ~370 → ≈1110 ms
    assert m["t_dip_to_release_ms"] == pytest.approx(3 * 370.0, abs=60)


def test_nan_when_wrist_invisible(pipe):
    res = pipe
    shot = res["shots_raw"][0]
    kv2 = res["kpts_kv"].copy()
    kv2[:, 10, :] = np.nan                                    # 投篮侧（右）腕不可见
    m = compute_shot_metrics(kv2, res["diag"]["base"], res["diag"]["torso_ref"],
                             "right", 1, res["summary"]["period_ms"], shot)
    assert np.isnan(m["elbow_set_deg"])                       # NaN = 缺测，不是 0
    assert np.isnan(m["elbow_release_deg"])                   # 肘角族都依赖腕
    assert np.isfinite(m["knee_dip_deg"])                     # dip 角不依赖腕
    assert np.isfinite(m["hip_dip_deg"])
    assert np.isfinite(m["shoulder_set_deg"])                 # 肩角 = 髋-肩-肘，不含腕
    assert np.isfinite(m["hip_drop_tl"])


def test_session_summary(pipe):
    s = pipe["summary"]
    assert s["side"] == "right" and not s["side_ambiguous"]
    assert s["n_accepted"] == 3 and s["n_rejected"] == 0
    assert s["availability"] == pytest.approx(1.0)
    assert s["period_ms"] == pytest.approx(370, abs=20) and not s["fps_suspect"]
    st = pipe["stats"]
    assert st["knee_dip_deg"]["n"] == 3
    assert st["knee_dip_deg"]["sd"] == pytest.approx(0.0, abs=1e-9)   # 三次全同
    assert st["sd_knee_dip_deg"]["sd"] == pytest.approx(0.0, abs=1e-9)
    assert st["elbow_release_deg"]["n"] == 3                  # research 族也出统计
