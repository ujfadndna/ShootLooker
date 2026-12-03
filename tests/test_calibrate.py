# -*- coding: utf-8 -*-
import cv2
import numpy as np
import pytest

from tools.calib import calibrate as C

SQ, MK, W, H = 0.04, 0.02, 960, 720


def _frontal_view(board):
    """正视合成图：板贴在 Z0 = 0.6 m，一格 60 px ↔ f = 900（f·SQ/Z0 = 60）。"""
    f, Z0, s_px = 900.0, 0.6, 60
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    front = np.zeros((H, W), np.uint8)
    x0, y0 = (W - 5 * s_px) // 2, (H - 7 * s_px) // 2
    front[y0:y0 + 7 * s_px, x0:x0 + 5 * s_px] = board.generateImage((5 * s_px, 7 * s_px))
    return K, f, Z0, front


def test_synthetic_views_recover_focal_length():
    board = C.make_board(5, 7, SQ, MK)
    K, f, Z0, front = _frontal_view(board)
    corners, ids = C.detect_charuco(front, board)
    assert corners is not None and len(ids) >= 12
    px = corners.reshape(-1, 2)
    # 以正视相机系为世界系：板上的点 X = (u−cx)·Z0/f，Y = (v−cy)·Z0/f
    obj = np.stack([(px[:, 0] - K[0, 2]) * Z0 / f, (px[:, 1] - K[1, 2]) * Z0 / f, np.zeros(len(px))], axis=1).astype(np.float32)
    views = [(obj, px)]
    for rv in ((0.20, 0.08, 0.02), (-0.15, -0.20, 0.0), (0.04, -0.18, 0.25), (-0.22, 0.14, -0.15)):
        R, _ = cv2.Rodrigues(np.array(rv))                # 绕光心纯旋转 → 像是单应 K·R·K⁻¹
        img = cv2.warpPerspective(front, K @ R @ np.linalg.inv(K), (W, H))
        c2, id2 = C.detect_charuco(img, board)
        assert c2 is not None
        common, ia, ib = np.intersect1d(ids, id2, return_indices=True)
        assert len(common) >= 12
        views.append((obj[ia], c2.reshape(-1, 2)[ib]))
    rms, K_est, _, _, _ = cv2.calibrateCamera([v[0] for v in views], [v[1] for v in views], (W, H), K, None)
    assert K_est[0, 0] == pytest.approx(f, rel=0.03)
    assert K_est[1, 1] == pytest.approx(f, rel=0.03)
    assert rms < 1.5


def test_board_pose_reprojects_detected_corners():
    board = C.make_board(5, 7, SQ, MK)
    K, _, _, front = _frontal_view(board)
    pose = C.board_pose(front, board, K, np.zeros(5))
    assert pose is not None
    corners, ids = C.detect_charuco(front, board)
    proj, _ = cv2.projectPoints(np.asarray(board.getChessboardCorners())[ids], pose[0], pose[1], K, np.zeros(5))
    assert np.abs(proj.reshape(-1, 2) - corners.reshape(-1, 2)).max() < 0.5


def test_render_board_is_detectable():
    board = C.make_board(5, 7, SQ, MK)
    img = C.render_board(board, px_per_square=60)
    assert img.shape == (7 * 60 + 40, 5 * 60 + 40)
    corners, ids = C.detect_charuco(img, board)
    assert corners is not None and len(ids) >= 12


def test_homography_maps_pixels_to_court():
    H_true = np.array([[0.01, 0.002, 1.0], [-0.001, 0.012, 2.0], [1e-5, -2e-5, 1.0]])
    px = np.array([[0, 0], [640, 0], [640, 480], [0, 480], [320, 240], [100, 400]], float)
    court = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H_true).reshape(-1, 2)
    Hm = C.plane_homography(px[:4], court[:4])
    assert np.allclose(C.to_court(Hm, px[4:]), court[4:], atol=1e-6)
    with pytest.raises(ValueError):
        C.plane_homography(px[:3], court[:3])
