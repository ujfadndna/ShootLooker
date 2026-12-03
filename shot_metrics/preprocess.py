#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""已拍素材 → 320×320 模型输入的预处理（与板端逐位同口径，A2）。

- yuyv_to_rgb320：640×480 YUYV → 定点 BT.601 → RGB，最近邻 2× 抽点（行 0::2、列 0::2），
  240 行内容居中放进 320×320（上下各 40 行填 114）。算式与板端 pose_live.cpp
  yuyv_to_rgb320 / scripts/render_skeleton.py 同式：整数乘 + 算术右移 9，不用浮点。
  （板端用 C int 32 位运算；这里用 int32 数组保持同一语义——render_skeleton.py 里
  int16 数组在极端色度 |V|>45 时会静默回绕，属 numpy dtype 副作用，非口径。）
- png480_to_rgb320：已是 RGB 的 640×480 图 → 行列 0::2 抽点 + pad。
- rgb320_from_file：按后缀分发 .yuyv / .rgb（裸 320×320×3）/ .png .jpg .jpeg。
"""
from pathlib import Path

import cv2
import numpy as np

RGB320_BYTES = 320 * 320 * 3
PAD_GRAY = 114          # letterbox 灰
SRC_W, SRC_H = 640, 480


def yuyv_to_rgb320(buf, width=SRC_W, height=SRC_H):
    """640×480 YUYV 裸流 → (320,320,3) uint8（内容 240 行居中，pad 114）。"""
    n = width * height * 2
    if len(buf) != n:
        raise ValueError(f"YUYV 缓冲大小 {len(buf)} ≠ {width}×{height}×2 = {n}")
    raw = np.frombuffer(buf, np.uint8).reshape(height, width, 2)
    # 只取偶数源行（2× 降采样）；列 0::2 取 Y，U 在偶像素对的第 2 字节、V 在奇像素对的第 2 字节
    Y0 = raw[0::2, 0::2, 0].astype(np.int32)
    U = raw[0::2, 0::2, 1].astype(np.int32) - 128
    V = raw[0::2, 1::2, 1].astype(np.int32) - 128
    r = Y0 + ((719 * V) >> 9)            # ≈1.402·V
    g = Y0 - ((176 * U + 366 * V) >> 9)  # ≈0.344·U + 0.714·V
    b = Y0 + ((908 * U) >> 9)            # ≈1.772·U
    content_h = min(320, height // 2)
    content_w = min(320, width // 2)
    y_top = (320 - content_h) // 2
    x_left = (320 - content_w) // 2
    out = np.full((320, 320, 3), PAD_GRAY, np.uint8)
    out[y_top:y_top + content_h, x_left:x_left + content_w, 0] = np.clip(r, 0, 255).astype(np.uint8)
    out[y_top:y_top + content_h, x_left:x_left + content_w, 1] = np.clip(g, 0, 255).astype(np.uint8)
    out[y_top:y_top + content_h, x_left:x_left + content_w, 2] = np.clip(b, 0, 255).astype(np.uint8)
    return out


def png480_to_rgb320(img_rgb):
    """640×480 RGB 图 → (320,320,3) uint8：行列 0::2 抽点，240 行内容居中，pad 114。"""
    img = np.asarray(img_rgb)
    if img.shape != (SRC_H, SRC_W, 3):
        raise ValueError(f"输入图 shape {img.shape} ≠ ({SRC_H}, {SRC_W}, 3)")
    out = np.full((320, 320, 3), PAD_GRAY, np.uint8)
    out[40:280] = img[0::2, 0::2]
    return out


def rgb320_from_file(path):
    """按后缀读素材 → (320,320,3) uint8 模型输入。未知后缀 / 大小不对 / 不可读 → ValueError。"""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".yuyv":
        return yuyv_to_rgb320(p.read_bytes())
    if suf == ".rgb":
        b = p.read_bytes()
        if len(b) != RGB320_BYTES:
            raise ValueError(f".rgb 大小 {len(b)} ≠ {RGB320_BYTES}: {p}")
        return np.frombuffer(b, np.uint8).reshape(320, 320, 3).copy()
    if suf in (".png", ".jpg", ".jpeg"):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"图片读取失败: {p}")
        return png480_to_rgb320(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    raise ValueError(f"不支持的素材后缀 {suf!r}: {p}")
