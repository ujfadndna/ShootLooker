# -*- coding: utf-8 -*-
"""球的弹道：对离手后的自由飞行段做最小二乘拟合，得到出手状态与入篮角。

图像坐标 y 向下，所以竖直方向是 y(t) = y0 + vy·t + ½·g·t²（vy < 0 表示向上）。
g 以像素/秒² 给出（由标定得到的像素/米换算）；拟合时 g 已知，只解 x0, y0, vx, vy 四个线性参数。
"出手状态"取在第一帧自由飞行帧上——真正的离手时刻在它前一帧到它之间（±1 帧）。

当前骨架 only 管线没有球关键点，本模块保留不接线（dictionary 里 ball 族标 nc-now）。
"""
import math

import numpy as np

MIN_FLIGHT_FRAMES = 4


def fit_free_flight(xy, fps, g_px):
    """xy: (N, 2) 球心像素，N ≥ 4。返回 dict(x0, y0, vx, vy, g, rms_px, n)。"""
    xy = np.asarray(xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < MIN_FLIGHT_FRAMES:
        raise ValueError("自由飞行段至少 %d 个 (x, y) 点" % MIN_FLIGHT_FRAMES)
    t = np.arange(len(xy)) / float(fps)
    A = np.stack([np.ones_like(t), t], axis=1)
    x0, vx = np.linalg.lstsq(A, xy[:, 0], rcond=None)[0]
    y0, vy = np.linalg.lstsq(A, xy[:, 1] - 0.5 * g_px * t ** 2, rcond=None)[0]
    pred = np.stack([A @ np.array([x0, vx]), A @ np.array([y0, vy]) + 0.5 * g_px * t ** 2], axis=1)
    return dict(x0=float(x0), y0=float(y0), vx=float(vx), vy=float(vy), g=float(g_px),
                rms_px=float(np.sqrt(np.mean(np.sum((pred - xy) ** 2, axis=1)))), n=len(xy))


def velocity_at(fit, t):
    """t 秒后的速度 (vx, vy)，y 向下。"""
    return fit["vx"], fit["vy"] + fit["g"] * t


def release_angle_deg(fit):
    """出手仰角（度，向上为正）。"""
    return math.degrees(math.atan2(-fit["vy"], fit["vx"]))


def release_speed_mps(fit, px_per_m):
    return math.hypot(fit["vx"], fit["vy"]) / float(px_per_m)


def time_at_height(fit, y):
    """轨迹（拟合段之后也有效）到达竖向坐标 y 的下落段时刻（秒，相对第一帧自由飞行帧）；够不着返回 None。"""
    disc = fit["vy"] ** 2 - 2.0 * fit["g"] * (fit["y0"] - y)
    if disc < 0:
        return None
    return (-fit["vy"] + math.sqrt(disc)) / fit["g"]


def entry_angle_deg(fit, hoop_y):
    """球下落到篮筐平面高度 hoop_y 时，速度方向与水平的夹角（度，恒为正）。"""
    t = time_at_height(fit, hoop_y)
    if t is None:
        return None
    vx, vy = velocity_at(fit, t)
    return math.degrees(math.atan2(vy, abs(vx)))
