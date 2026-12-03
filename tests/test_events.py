# -*- coding: utf-8 -*-
import numpy as np
import pytest

from shot_metrics import events as E


def test_find_dip_is_lowest_hip():
    hip = np.array([0, 5, 20, 40, 35, 10, -30], float)      # y 向下：40 是最低点
    assert E.find_dip(hip) == 3
    assert E.find_dip(hip, 4) == 4
    assert E.find_dip(hip, 0, 2) == 1


def test_find_dip_ignores_nan_and_raises_when_all_nan():
    assert E.find_dip(np.array([0, np.nan, 30, 10], float)) == 2
    with pytest.raises(ValueError):
        E.find_dip(np.full(4, np.nan))


def test_find_set_point_between_dip_and_release():
    elbow = np.array([170, 150, 120, 90, 80, 100, 140, 172], float)   # dip=1, release=7
    assert E.find_set_point(elbow, 1, 7) == 4
    with pytest.raises(ValueError):
        E.find_set_point(elbow, 3, 5)                                  # (3,5) 只剩 1 帧


def test_find_release_needs_two_frames():
    assert E.find_release(np.array([20, 22, 21, 60, 80, 90], float), 40) == 3
    assert E.find_release(np.array([20, 60, 20, 70, 75], float), 40) == 3      # 第 1 帧的单帧尖峰不算
    assert E.find_release(np.array([20, 22], float), 40) is None
    assert E.find_release(np.array([60, 80], float), 40, t_start=1) is None


def test_find_apex_is_highest_hip():
    hip = np.array([0, 50, 20, -5, 10, 30], float)        # y 向下：-5 是最高点
    assert E.find_apex(hip, 1) == 3
    assert E.find_apex(hip, 1, 4) == 3


def test_find_extension_is_straightest_elbow_after_dip():
    elbow = np.array([170, 150, 100, 90, 80, 110, 140, 172, 0], float)
    # 窗口 [2, 6)（左闭右开）：argmax([100,90,80,110]) = 110 → 帧 5
    assert E.find_extension(elbow, 1, 9) == 5
    assert E.find_extension(elbow, 1, 9, window=3) == 2          # 窗口 [2, 4)：argmax([100,90])
    with pytest.raises(ValueError):
        E.find_extension(elbow, 8, 9)                            # dip 之后没有帧
    with pytest.raises(ValueError):
        E.find_extension(np.full(9, np.nan), 1, 9)
