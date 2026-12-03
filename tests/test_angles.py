# -*- coding: utf-8 -*-
import numpy as np
import pytest

from shot_metrics import angles as A
from shot_metrics import dictionary as D

IX = {n: i for i, n in enumerate(D.COCO17)}


def _kpts(T):
    return np.zeros((T, 17, 2))


def test_joint_angle_is_anatomical():
    assert A.joint_angle((2, 0), (1, 0), (0, 0)) == pytest.approx(180.0)   # 肩(2,0)→肘(1,0)→腕(0,0)：伸直
    assert A.joint_angle((0, 0), (1, 0), (1, 1)) == pytest.approx(90.0)    # 直角
    assert A.joint_angle((2, 0), (1, 0), (2, 0)) == pytest.approx(0.0)     # 腕折回肩上：对折
    assert np.isnan(A.joint_angle((0, 0), (0, 0), (1, 1)))                 # 零长段
    assert np.isnan(A.joint_angle((np.nan, 0), (1, 0), (2, 0)))            # 不可见点


def test_add_virtual_and_joint_series():
    k = _kpts(3)
    k[:, IX["right_shoulder"]] = (0, 0)
    k[:, IX["right_elbow"]] = (1, 0)
    k[0, IX["right_wrist"]] = (2, 0)
    k[1, IX["right_wrist"]] = (1, 1)
    k[2, IX["right_wrist"]] = (0, 0)
    kv = A.add_virtual(k)
    assert kv.shape == (3, 17 + len(D.VIRTUAL), 2)
    assert A.joint_series(kv, "elbow", "right") == pytest.approx([180.0, 90.0, 0.0])
    assert np.isnan(A.joint_series(kv, "elbow", "left")).all()             # 左臂三点重合 → NaN


def test_mid_hip_and_vertical_series():
    k = _kpts(2)
    k[:, IX["left_hip"]] = (10, 100)
    k[:, IX["right_hip"]] = (14, 110)
    kv = A.add_virtual(k)
    assert A.vertical_series(kv, "mid_hip") == pytest.approx([105.0, 105.0])


def test_trunk_lean_is_signed():
    k = _kpts(3)
    k[:, IX["left_hip"]] = (10, 100)
    k[:, IX["right_hip"]] = (14, 100)
    k[:, IX["left_shoulder"]] = (10, 60)
    k[:, IX["right_shoulder"]] = (14, 60)
    k[1, IX["left_shoulder"]] = (30, 60)       # 肩移向 +x（篮筐方向）→ 正
    k[1, IX["right_shoulder"]] = (34, 60)
    k[2, IX["left_shoulder"]] = (-10, 60)
    k[2, IX["right_shoulder"]] = (-6, 60)
    lean = A.trunk_lean_series(A.add_virtual(k))
    assert lean == pytest.approx([0.0, 26.565, -26.565], abs=1e-3)


def test_add_virtual_rejects_bad_shape():
    with pytest.raises(ValueError):
        A.add_virtual(np.zeros((3, 5, 2)))
    with pytest.raises(ValueError):
        A.add_virtual(np.zeros((3, 17)))


def test_mask_visibility_nans_low_v_points():
    k = np.zeros((2, 17, 2))
    k[0, IX["right_wrist"]] = (5.0, 6.0)
    v = np.ones((2, 17))                    # 其余点全部可见
    v[0, IX["right_wrist"]] = 0.49          # 阈下 → NaN
    v[1, IX["right_wrist"]] = 0.51          # 阈上 → 保留
    m = A.mask_visibility(k, v, thr=0.5)
    assert np.isnan(m[0, IX["right_wrist"]]).all()
    assert m[1, IX["right_wrist"]].tolist() == [0.0, 0.0]
    assert np.isfinite(m[:, IX["right_knee"]]).all()
    with pytest.raises(ValueError):
        A.mask_visibility(k, np.zeros((2, 5)))


def test_torso_series_is_mid_shoulder_hip_distance():
    k = _kpts(2)
    k[:, IX["left_hip"]] = (10, 100)
    k[:, IX["right_hip"]] = (14, 100)
    k[:, IX["left_shoulder"]] = (10, 60)
    k[:, IX["right_shoulder"]] = (14, 60)
    kv = A.add_virtual(k)
    assert A.torso_series(kv) == pytest.approx([40.0, 40.0])
    kv[1, -1] = (np.nan, np.nan)            # mid_shoulder 置 NaN → NaN
    assert np.isnan(A.torso_series(kv)[1])
