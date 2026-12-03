# -*- coding: utf-8 -*-
import numpy as np
import pytest

from shot_metrics import ballistics as B

FPS, PX_PER_M, G = 52.0, 100.0, 9.81          # 100 px/m：1 格 0.04 m 的标定板在 40 px 处的比例


def _truth(n=20, vx=300.0, vy=-600.0):
    t = np.arange(n) / FPS
    return np.stack([vx * t, vy * t + 0.5 * G * PX_PER_M * t ** 2], axis=1)


def test_fit_recovers_release_state_with_noise():
    xy = _truth() + np.random.default_rng(0).normal(0, 1.0, (20, 2))
    fit = B.fit_free_flight(xy, FPS, G * PX_PER_M)
    assert fit["vx"] == pytest.approx(300.0, rel=0.02)
    assert fit["vy"] == pytest.approx(-600.0, rel=0.02)
    assert fit["rms_px"] < 2.0
    assert B.release_angle_deg(fit) == pytest.approx(np.degrees(np.arctan2(600, 300)), abs=1.0)     # 63.4°
    assert B.release_speed_mps(fit, PX_PER_M) == pytest.approx(np.hypot(300, 600) / 100, rel=0.02)


def test_entry_angle_and_unreachable_hoop():
    fit = B.fit_free_flight(_truth(), FPS, G * PX_PER_M)
    t_star = 0.8
    hoop_y = -600.0 * t_star + 0.5 * G * PX_PER_M * t_star ** 2
    assert B.time_at_height(fit, hoop_y) == pytest.approx(t_star, abs=1e-3)
    expected = np.degrees(np.arctan2(-600.0 + G * PX_PER_M * t_star, 300.0))
    assert B.entry_angle_deg(fit, hoop_y) == pytest.approx(expected, abs=1e-6)
    assert B.time_at_height(fit, -10.0 * 1000) is None              # 比最高点还高 → 够不着
    assert B.entry_angle_deg(fit, -10.0 * 1000) is None


def test_fit_rejects_short_segment():
    with pytest.raises(ValueError):
        B.fit_free_flight(np.zeros((3, 2)), FPS, G * PX_PER_M)
