# -*- coding: utf-8 -*-
"""相机标定：ChArUco 板求内参、单帧求板位姿、平面单应把像素映射到球场坐标（米）。

用法（PC 上）:
  python -m tools.calib.calibrate board --squares 5x7 --square 0.04 --marker 0.02 --out board.png
  python -m tools.calib.calibrate intrinsics <板图目录> --squares 5x7 --square 0.04 --marker 0.02 --out calib.json
  python -m tools.calib.calibrate homography <像素坐标csv> <球场坐标csv> --out H.json
csv 每行 "x y"（至少 4 对点）。只依赖 OpenCV ≥ 4.7（CharucoBoard / CharucoDetector 新式接口）。
"""
import argparse
import json
import sys

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_4X4_50


def make_board(squares_x, squares_y, square_m, marker_m):
    return cv2.aruco.CharucoBoard((squares_x, squares_y), float(square_m), float(marker_m),
                                  cv2.aruco.getPredefinedDictionary(DICTIONARY))


def render_board(board, px_per_square=100):
    """出一张可打印的板图：每格 px_per_square 像素。打印时把宽度设为 squares_x × square_m（米）×1000 毫米。"""
    sx, sy = board.getChessboardSize()
    img = board.generateImage((sx * px_per_square, sy * px_per_square))
    return cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)   # 白边：贴纸定位用


def detect_charuco(img, board):
    """返回 (角点 Nx1x2 float32, id N)；检出不足 4 个角点时返回 (None, None)。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ch_corners, ch_ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ch_corners is None or len(ch_corners) < 4:
        return None, None
    return ch_corners, ch_ids.ravel()


def calibrate_intrinsics(images, board, min_corners=12):
    """images: BGR 图列表。返回 dict(K, dist, rms_px, views, used_views)。"""
    obj = np.asarray(board.getChessboardCorners(), np.float32)      # OpenCV 4.10 的标定函数只收 float32
    obj_pts, img_pts = [], []
    for im in images:
        corners, ids = detect_charuco(im, board)
        if corners is None or len(ids) < min_corners:
            continue
        obj_pts.append(obj[ids])
        img_pts.append(corners.reshape(-1, 2))
    if len(obj_pts) < 3:
        raise ValueError("有效视角不足 3 个（检出 %d 个）" % len(obj_pts))
    h, w = images[0].shape[:2]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None)
    return dict(K=K, dist=dist, rms_px=float(rms), views=len(images), used_views=len(obj_pts))


def board_pose(img, board, K, dist):
    """单帧里板的位姿 (rvec, tvec)，板坐标单位与 make_board 的 square_m 一致。"""
    corners, ids = detect_charuco(img, board)
    if corners is None:
        return None
    obj = np.asarray(board.getChessboardCorners(), np.float32)[ids]
    ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist)
    return (rvec.ravel(), tvec.ravel()) if ok else None


def plane_homography(src_px, dst_m):
    """平面单应 H：像素 (u, v, 1) ↦ 球场 (X, Y, 1)。至少 4 对点。"""
    src, dst = np.asarray(src_px, float).reshape(-1, 2), np.asarray(dst_m, float).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("至少 4 对一一对应的点")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("点共线或退化，求不出单应")
    return H


def to_court(H, pts_px):
    """把 (N, 2) 像素点经单应映射到球场坐标 (N, 2)。"""
    p = np.asarray(pts_px, float).reshape(-1, 2)
    out = cv2.perspectiveTransform(p.reshape(-1, 1, 2), H).reshape(-1, 2)
    return out


def _load_pts(path):
    return np.loadtxt(path, delimiter=None, ndmin=2, dtype=float)[:, :2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("board")
    p.add_argument("--squares", default="5x7")
    p.add_argument("--square", type=float, required=True)
    p.add_argument("--marker", type=float, required=True)
    p.add_argument("--px-per-square", type=int, default=100)
    p.add_argument("--out", required=True)
    p = sub.add_parser("intrinsics")
    p.add_argument("image_dir")
    p.add_argument("--squares", default="5x7")
    p.add_argument("--square", type=float, required=True)
    p.add_argument("--marker", type=float, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("homography")
    p.add_argument("pixel_csv")
    p.add_argument("court_csv")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "board":
        sx, sy = (int(v) for v in a.squares.lower().split("x"))
        cv2.imwrite(a.out, render_board(make_board(sx, sy, a.square, a.marker), a.px_per_square))
        print("BOARD %dx%d -> %s（打印宽度 = %.1f mm，打印后用尺量一格应为 %.1f mm）" % (
            sx, sy, a.out, sx * a.square * 1000.0, a.square * 1000.0))
        return 0
    if a.cmd == "intrinsics":
        from pathlib import Path
        sx, sy = (int(v) for v in a.squares.lower().split("x"))
        board = make_board(sx, sy, a.square, a.marker)
        files = sorted(p for p in Path(a.image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        images = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]
        images = [im for im in images if im is not None]
        res = calibrate_intrinsics(images, board)
        payload = dict(res, squares=[sx, sy], square_m=a.square, marker_m=a.marker, dictionary="DICT_4X4_50")
        json.dump({"K": payload["K"].tolist(), "dist": payload["dist"].tolist(), "rms_px": payload["rms_px"],
                   "views": payload["views"], "used_views": payload["used_views"], "squares": payload["squares"],
                   "square_m": payload["square_m"], "marker_m": payload["marker_m"], "dictionary": payload["dictionary"]},
                  open(a.out, "w"), indent=2)
        print("CALIB rms=%.3f px views=%d/%d -> %s" % (payload["rms_px"], payload["used_views"], payload["views"], a.out))
        return 0
    H = plane_homography(_load_pts(a.pixel_csv), _load_pts(a.court_csv))
    json.dump(H.tolist(), open(a.out, "w"), indent=2)
    print("HOMOGRAPHY_OK -> %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
