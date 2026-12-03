# -*- coding: utf-8 -*-
"""preprocess 单元测试（纯 numpy/cv2，不需要模型）。"""
import numpy as np
import pytest
import cv2

from shot_metrics.preprocess import RGB320_BYTES, png480_to_rgb320, rgb320_from_file, yuyv_to_rgb320


def _yuyv(y=180, u=128, v=128, width=640, height=480):
    """合成 YUYV：所有像素 Y=y；U/V 可分别设（偶像素对第 2 字节=U，奇=V）。"""
    raw = np.empty((height, width, 2), np.uint8)
    raw[..., 0] = y
    raw[..., 1] = u
    raw[:, 1::2, 1] = v
    return raw.tobytes()


def test_yuyv_gray180_content_and_pad():
    img = yuyv_to_rgb320(_yuyv(y=180, u=128, v=128))    # 色度 0 → RGB 全等于 Y
    assert img.shape == (320, 320, 3) and img.dtype == np.uint8
    assert (img[:40] == 114).all()                       # 上下 pad
    assert (img[280:] == 114).all()
    assert (img[40:280] == 180).all()                    # 内容 240 行 = 灰 180


def test_yuyv_chroma_channels():
    img = yuyv_to_rgb320(_yuyv(y=128, u=228, v=128))     # U=+100, V=0
    c = img[40:280]
    assert (c[..., 0] == 128).all()                                    # r 不受 U 影响
    assert (c[..., 1] == 128 - ((176 * 100) >> 9)).all()               # g = 128-34 = 94
    assert (c[..., 2] == 255).all()                                    # b = 128+177 → clip 255


def test_yuyv_wrong_size_raises():
    with pytest.raises(ValueError):
        yuyv_to_rgb320(b"\x00" * 100)
    with pytest.raises(ValueError):
        yuyv_to_rgb320(b"\x00" * (640 * 480 * 2 + 1))


def test_png480_geometry_and_pad():
    img = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)
    out = png480_to_rgb320(img)
    assert out.shape == (320, 320, 3) and out.dtype == np.uint8
    assert (out[:40] == 114).all() and (out[280:] == 114).all()
    assert (out[40:280] == img[0::2, 0::2]).all()        # 行列各 2× 最近邻抽点


def test_png480_wrong_shape_raises():
    with pytest.raises(ValueError):
        png480_to_rgb320(np.zeros((480, 640), np.uint8))
    with pytest.raises(ValueError):
        png480_to_rgb320(np.zeros((320, 320, 3), np.uint8))


def test_rgb320_from_file_passthrough(tmp_path):
    data = (np.arange(RGB320_BYTES, dtype=np.uint8) * 7 + 3).astype(np.uint8)
    p = tmp_path / "f0001.rgb"
    p.write_bytes(data.tobytes())
    out = rgb320_from_file(p)
    assert out.shape == (320, 320, 3) and out.dtype == np.uint8
    assert (out == data.reshape(320, 320, 3)).all()


def test_rgb320_from_file_bad_rgb_size(tmp_path):
    p = tmp_path / "bad.rgb"
    p.write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError):
        rgb320_from_file(p)


def test_rgb320_from_file_png_dispatch(tmp_path):
    img = np.zeros((480, 640, 3), np.uint8)
    img[10:20, 30:40] = (1, 2, 3)
    p = tmp_path / "im.PNG"                              # 大写后缀也要认
    cv2.imwrite(str(p), img)                             # imwrite 按 BGR 解释
    out = rgb320_from_file(p)
    expect = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)        # 读回 + BGR2RGB 后的原图
    assert out[40 + 5, 15, 0] == expect[10, 30, 0] == 3  # 通道序确实转过（BGR2RGB 没漏）
    assert (out[:40] == 114).all() and (out[280:] == 114).all()
    assert (out[40:280] == expect[0::2, 0::2]).all()


def test_rgb320_from_file_unknown_suffix_raises(tmp_path):
    p = tmp_path / "x.bmp"
    p.write_bytes(b"x")
    with pytest.raises(ValueError):
        rgb320_from_file(p)
