# -*- coding: utf-8 -*-
"""投篮周期的事件定位：dip（髋部最低点）、set point（出手前肘屈最大）、release（球离手）。

帧号从 0 起。时间分辨率就是帧间隔，所以任何"时刻"都有 ±1 帧的不确定度；调用方按 fps 换算成毫秒时要带上它。
"""
import numpy as np


def _finite_arg(x, func, what):
    x = np.asarray(x, float)
    if not np.isfinite(x).any():
        raise ValueError("%s：区间内没有有限值" % what)
    return int(func(x))


def find_dip(hip_y, t_start=0, t_end=None):
    """mid_hip 竖向坐标（图像 y 向下），在 [t_start, t_end) 内最低（y 最大）的帧。"""
    seg = np.asarray(hip_y, float)[t_start:t_end]
    return t_start + _finite_arg(seg, np.nanargmax, "dip")


def find_set_point(elbow_deg, t_dip, t_release):
    """肘关节角在 (t_dip, t_release) 内最小（屈最重）的帧。区间不足 2 帧则 ValueError。"""
    lo, hi = int(t_dip) + 1, int(t_release)
    if hi - lo < 2:
        raise ValueError("set point：dip 到 release 之间不足 2 帧（%d..%d）" % (lo, hi))
    return lo + _finite_arg(np.asarray(elbow_deg, float)[lo:hi], np.nanargmin, "set point")


def find_release(ball_hand_dist, thresh, t_start=0):
    """球心到投篮侧 wrist 的距离序列 (T,)。返回第一个"连续两帧超阈"的起始帧（球已离手）。

    离手时刻落在 (i-1, i] 之间；找不到（球一直贴手或全程超阈后没有第二帧确认）返回 None。
    """
    d = np.asarray(ball_hand_dist, float)
    for i in range(int(t_start), len(d) - 1):
        if np.isfinite(d[i]) and np.isfinite(d[i + 1]) and d[i] > thresh and d[i + 1] > thresh:
            return i
    return None


def find_apex(hip_y, t_release, t_end=None):
    """腾空段 [t_release, t_end) 内髋部最高（y 最小）的帧，用于 hip_rise。"""
    seg = np.asarray(hip_y, float)[int(t_release):t_end]
    return int(t_release) + _finite_arg(seg, np.nanargmin, "apex")


def find_extension(elbow_deg, t_dip, n, window=5):
    """[t_dip+1, t_dip+window) 内肘角最大（伸最直）的帧——出手帧未被观测时的伸展代理。

    板端 ~2.7 FPS 下伸臂阶段只有 0–1 帧，代理有 ±1 帧（±370 ms）不确定度。区间为空或全 NaN → ValueError。
    """
    lo = int(t_dip) + 1
    hi = min(int(t_dip) + int(window), int(n))
    if hi <= lo:
        raise ValueError("extension：dip 之后没有帧")
    seg = np.asarray(elbow_deg, float)[lo:hi]
    return lo + _finite_arg(seg, np.nanargmax, "extension")
