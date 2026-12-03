# -*- coding: utf-8 -*-
"""关节角计算：解剖学关节角（伸直 = 180°）。

输入 kpts 为 (T, K, ≥2)：T 帧、K 个关键点，前 17 个按 COCO17 顺序，自定义点按 EXTRA 顺序追加。
图像坐标 y 向下不影响角度值。长度为 0 或含非有限值的段返回 NaN，由调用方按"可见性"处理。
"""
import numpy as np

from .dictionary import COCO17, EXTRA, VIRTUAL

# 关节 → (近端点, 关节点, 远端点)；{side} 取投篮侧
JOINTS = {
    "elbow": ("{side}_shoulder", "{side}_elbow", "{side}_wrist"),
    "knee": ("{side}_hip", "{side}_knee", "{side}_ankle"),
    "shoulder": ("mid_hip", "{side}_shoulder", "{side}_elbow"),   # 躯干 vs 上臂
    "hip": ("mid_shoulder", "{side}_hip", "{side}_knee"),         # 躯干 vs 大腿
}


def add_virtual(kpts):
    """在关键点轴末尾追加 VIRTUAL 点（mid_hip、mid_shoulder），返回 (T, K+len(VIRTUAL), C) float 数组。"""
    k = np.asarray(kpts, float)
    if k.ndim != 3 or k.shape[1] < len(COCO17):
        raise ValueError("kpts 应为 (T, K≥17, C)，实际 %r" % (k.shape,))
    idx = {n: i for i, n in enumerate(COCO17 + EXTRA)}
    hip = k[:, [idx["left_hip"], idx["right_hip"]]]
    sho = k[:, [idx["left_shoulder"], idx["right_shoulder"]]]
    out = np.concatenate([k, hip.mean(axis=1, keepdims=True), sho.mean(axis=1, keepdims=True)], axis=1)
    return out


def mask_visibility(kpts, vis, thr=0.5):
    """把 v < thr 的点坐标置 NaN（后续 joint_angle 会传播 NaN）。kpts: (T,K,2)，vis: (T,K)。返回新数组。"""
    k = np.asarray(kpts, float).copy()
    v = np.asarray(vis, float)
    if k.ndim != 3 or k.shape[:2] != v.shape:
        raise ValueError("kpts (T,K,2) 与 vis (T,K) 形状不匹配：%r vs %r" % (k.shape, v.shape))
    k[v < thr] = np.nan
    return k


def index(name, base_k):
    """点名在 add_virtual 之后数组里的列号；base_k 是虚拟点之前的点数。"""
    if name in VIRTUAL:
        return base_k + VIRTUAL.index(name)
    return (COCO17 + EXTRA).index(name)


def joint_angle(prox, joint, dist):
    """单帧解剖学关节角（度）：伸直 = 180，直角 = 90。任一段长度为 0 或含非有限值 → NaN。"""
    u = np.asarray(prox, float) - np.asarray(joint, float)
    v = np.asarray(dist, float) - np.asarray(joint, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if not (np.isfinite(nu) and np.isfinite(nv)) or nu == 0 or nv == 0:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def joint_series(kpts, joint, side):
    """(T,) 关节角序列。kpts 必须先过 add_virtual。joint 取 JOINTS 的键。"""
    base_k = kpts.shape[1] - len(VIRTUAL)
    names = [n.format(side=side) for n in JOINTS[joint]]
    p = kpts[:, [index(n, base_k) for n in names], :2]       # (T, 3, 2)
    return np.array([joint_angle(p[t, 0], p[t, 1], p[t, 2]) for t in range(p.shape[0])])


def trunk_lean_series(kpts):
    """(T,) 有符号躯干前倾角（度）：0 = 竖直，肩在髋的 +x 一侧为正（约定 +x 指向篮筐）。"""
    base_k = kpts.shape[1] - len(VIRTUAL)
    h = kpts[:, index("mid_hip", base_k), :2]
    s = kpts[:, index("mid_shoulder", base_k), :2]
    d = s - h                                                 # 躯干向量（髋 → 肩）
    lean = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    lean[np.any(~np.isfinite(d), axis=1) | (np.linalg.norm(d, axis=1) == 0)] = np.nan
    return lean


def vertical_series(kpts, point):
    """某个点的竖向坐标序列 (T,)，图像 y 向下。hip_drop / hip_rise 用它做差。"""
    base_k = kpts.shape[1] - len(VIRTUAL)
    return kpts[:, index(point, base_k), 1].copy()


def torso_series(kpts):
    """(T,) 躯干长 ‖mid_shoulder − mid_hip‖（kpts 必须先过 add_virtual）；含 NaN 段 → NaN。"""
    base_k = kpts.shape[1] - len(VIRTUAL)
    h = kpts[:, index("mid_hip", base_k), :2]
    s = kpts[:, index("mid_shoulder", base_k), :2]
    d = s - h
    n = np.linalg.norm(d, axis=1)
    n[np.any(~np.isfinite(d), axis=1)] = np.nan
    return n
