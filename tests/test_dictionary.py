# -*- coding: utf-8 -*-
import pytest

from shot_metrics import dictionary as D


def test_ids_unique_and_fields_valid():
    ids = [m.id for m in D.METRICS]
    assert len(ids) == len(set(ids))
    for m in D.METRICS:
        assert m.family in D.FAMILIES
        assert m.instant in D.INSTANTS
        assert m.sigma_target > 0
        assert m.tier in D.TIERS
        assert m.definition


def test_joints_resolve_for_both_sides():
    for m in D.METRICS:
        for side in ("left", "right"):
            for j in D.resolve(m.joints, side):
                assert j in D.ALL_POINTS, (m.id, j)


def test_point_lists_are_disjoint():
    names = D.COCO17 + D.EXTRA + D.VIRTUAL
    assert len(names) == len(set(names))
    assert len(D.COCO17) == 17


def test_metric_lookup():
    assert D.metric("knee_dip_deg").unit == "deg"
    with pytest.raises(KeyError):
        D.metric("no_such_metric")


def test_tier_coverage_matches_board_reality():
    """v1-now 恰为当前板端（骨架 only、2.7 FPS）可出的六项 + 对应 sd_*；ball 族必须 nc-now。"""
    v1 = set(D.by_tier("v1-now"))
    assert v1 == {"knee_dip_deg", "hip_dip_deg", "hip_drop_tl", "elbow_set_deg", "shoulder_set_deg",
                  "trunk_lean_set_deg", "sd_knee_dip_deg", "sd_hip_dip_deg", "sd_hip_drop_tl",
                  "sd_elbow_set_deg", "sd_shoulder_set_deg", "sd_trunk_lean_set_deg"}
    for m in D.METRICS:
        if m.family == "ball":
            assert m.tier == "nc-now", m.id
        if m.id.startswith("ball_"):
            assert m.tier == "nc-now", m.id
    for rid in ("elbow_release_deg", "hip_rise_tl", "t_dip_to_release_ms", "sd_ball_release_angle_deg"):
        assert D.metric(rid).tier == "research-now" or D.metric(rid).tier == "nc-now", rid
