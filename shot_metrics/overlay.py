# -*- coding: utf-8 -*-
"""三关键帧叠画（dip / set / ext）→ 单张 640×640×3 联 PNG。

背景：frames_dir 给定时加载 u{u:06d}.rgb（320×320×3 原始 RGB，模型输入）最近邻 ×2；
否则黑底。原图 640×480 坐标 → 画布：canvas_x = x，canvas_y = y + 80
（letterbox r=0.5、padh=40，内容占画布第 80..560 行）。边/配色常量与 tools/host/pose_view.py 同值
（拷贝自那里，不 import host 代码）。中文/° 在 cv2 默认字体里渲染不了，面板文字用 ASCII。
"""
from pathlib import Path

import cv2
import numpy as np
# 与 tools/host/pose_view.py 同值：19 条边（YOLO-pose 标准），层级 0=躯干框 1=四肢 2=头颈
EDGES = [
    (5, 6, 0), (11, 12, 0), (5, 11, 0), (6, 12, 0),
    (5, 7, 1), (7, 9, 1), (6, 8, 1), (8, 10, 1),
    (11, 13, 1), (13, 15, 1), (12, 14, 1), (14, 16, 1),
    (1, 2, 2), (0, 1, 2), (0, 2, 2), (1, 3, 2), (2, 4, 2),
    (3, 5, 2), (4, 6, 2),
]
PALETTE = [  # BGR
    (0, 255, 0), (0, 170, 255), (60, 60, 255), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (0, 120, 255), (180, 255, 180),
]
CANVAS = 640
PAD_Y = 80                      # 320 空间 padh=40 × 2
VIS_THR = 0.5


def _load_bg(path):
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != 320 * 320 * 3:
        return None
    img = raw.reshape(320, 320, 3)                       # RGB
    return cv2.cvtColor(cv2.resize(img, (CANVAS, CANVAS), interpolation=cv2.INTER_NEAREST),
                        cv2.COLOR_RGB2BGR)


def _panel(person, title, lines, color, frames_path=None):
    if frames_path is not None:
        bg = _load_bg(frames_path)
        canvas = bg if bg is not None else np.zeros((CANVAS, CANVAS, 3), np.uint8)
    else:
        canvas = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    if person is not None:
        kpts = np.asarray(person["kpts"], float)
        box = person["box"]
        p1 = (int(round(box[0])), int(round(box[1]) + PAD_Y))
        p2 = (int(round(box[2])), int(round(box[3]) + PAD_Y))
        cv2.rectangle(canvas, p1, p2, color, 1)
        for a, b, tier in EDGES:
            ka, kb = kpts[a], kpts[b]
            if ka[2] > VIS_THR and kb[2] > VIS_THR:
                pa = (int(round(ka[0])), int(round(ka[1]) + PAD_Y))
                pb = (int(round(kb[0])), int(round(kb[1]) + PAD_Y))
                cv2.line(canvas, pa, pb, color, 2)
        for i, k in enumerate(kpts):
            if k[2] > VIS_THR:
                cv2.circle(canvas, (int(round(k[0])), int(round(k[1]) + PAD_Y)), 3, color, -1)
    y = 20
    cv2.putText(canvas, title, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    y += 26
    for ln in lines:
        cv2.putText(canvas, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        y += 22
    return canvas


def _fmt(x, nd=1):
    return ("NaN" if x is None or not np.isfinite(x) else f"{x:.{nd}f}")


def shot_sheet(shot, track, out_png, frames_dir=None, src_base=None):
    """一次投篮的三联 PNG。shot: session.per_shot 条目（含 t_*、u_*、metrics）；
    track: ingest.main_track 的 [(u, person), ...]。t_set 为 None 时只画两联。
    无 frames_dir 时黑底；某帧缺人（越界）则该联空面板。"""
    panels = []
    frames_dir = Path(frames_dir) if frames_dir else None
    if frames_dir is not None and not frames_dir.is_absolute() and src_base:
        frames_dir = Path(src_base) / frames_dir
    events = [("dip", shot.get("u_dip"), shot.get("t_dip"),
               ["dip knee={k} hip={h}".format(k=_fmt(shot["metrics"].get("knee_dip_deg")),
                                              h=_fmt(shot["metrics"].get("hip_dip_deg"))),
                "drop={}tl".format(_fmt(shot["metrics"].get("hip_drop_tl"), 2))]),
              ("set", shot.get("u_set"), shot.get("t_set"),
               ["set elbow={e} shoulder={s}".format(e=_fmt(shot["metrics"].get("elbow_set_deg")),
                                                    s=_fmt(shot["metrics"].get("shoulder_set_deg"))),
                "lean={l}deg".format(l=_fmt(shot["metrics"].get("trunk_lean_set_deg")))]),
              ("ext", shot.get("u_ext"), shot.get("t_ext"),
               ["ext elbow={e}".format(e=_fmt(shot["metrics"].get("elbow_release_deg"))),
                "rise={}tl".format(_fmt(shot["metrics"].get("hip_rise_tl"), 2))])]
    persons = {u: p for u, p in track}
    for tag, u, t, lines in events:
        if t is None:
            continue                                          # t_set 未解析 → 跳过该联
        person = persons.get(u)
        fp = frames_dir / f"u{u:06d}.rgb" if frames_dir is not None else None
        color = PALETTE[(shot.get("shot", 0) - 1) % len(PALETTE)]
        panels.append(_panel(person, f"shot {shot.get('shot', '?')} {tag} u={u} t={t}",
                             lines, color, fp))
    if not panels:
        raise ValueError("shot_sheet：没有可画的帧（t_dip 缺失）")
    sheet = np.hstack(panels)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return out_png
