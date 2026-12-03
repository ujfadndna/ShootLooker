# -*- coding: utf-8 -*-
"""SPL Open Data（MLSE 罚球动捕）→ 板端同 schema JSONL 适配器（动捕驱动）。

输入：data/spl-open-data/basketball/freethrow/data/<session>/<participant>/BB_FT_*.json
  {sampling_rate, participant_id, trial_id, result: made|missed, landing_x/y(英寸),
   entry_angle(度), tracking: [{frame, time(ms), data: {ball:[x,y,z]|NaN, player:{NAME:[x,y,z]}×69}}]}
  坐标为英尺、球场系（z 竖直向上，原点场地中心；x 朝篮筐方向的符号逐 trial 用球飞行方向实测）。

翻译五步：①点名→COCO-17（按名字映射，见 SPL2COCO）②矢状面投影（朝篮筐=u，竖直=v，丢左右轴）
  ③y 取负（图像向下习惯）④投篮侧=出手前球-腕距离最近的一侧 ⑤帧率口径 sampling_rate。
输出：每帧一行板端 schema JSONL（单人多帧），dev="spl-replay"，conf=1.0，v=有限值1.0/NaN 0.0，
  附加 _trial/_participant/_result/_entry_angle/_landing_x/_landing_y/_side_ball/_u/_src。
投影为虚拟 640×480 侧视相机：FT2PX=72 px/ft（6ft 人 ≈ 430 px，满足 ≥384 尺度门）。
注意许可：CC BY-NC-SA 4.0——数据本身不入库（.gitignore），衍生结论需署名并同方式共享。
"""
import glob
import json
import math
from pathlib import Path

import numpy as np

# SPL 点名 → COCO-17（名字映射，来源：basketball/freethrow/README.md 关键点表）
SPL2COCO = [
    ("nose", "NOSE"), ("left_eye", "LEFT_EYE"), ("right_eye", "RIGHT_EYE"),
    ("left_ear", "LEFT_EAR"), ("right_ear", "RIGHT_EAR"),
    ("left_shoulder", "LEFT_SHOULDER"), ("right_shoulder", "RIGHT_SHOULDER"),
    ("left_elbow", "LEFT_ELBOW"), ("right_elbow", "RIGHT_ELBOW"),
    ("left_wrist", "LEFT_WRIST"), ("right_wrist", "RIGHT_WRIST"),
    ("left_hip", "LEFT_HIP"), ("right_hip", "RIGHT_HIP"),
    ("left_knee", "LEFT_KNEE"), ("right_knee", "RIGHT_KNEE"),
    ("left_ankle", "LEFT_ANKLE"), ("right_ankle", "RIGHT_ANKLE"),
]
FT2PX = 64.0                 # 虚拟相机比例：px per foot（6.5ft 动作幅度 ≈ 416px，留出画框）
MARGIN_PX = 40.0             # 人框外扩余量


def load_trial(path):
    """读一个 trial JSON → dict（原样，含 sampling_rate/result/tracking）。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _finite3(v):
    return (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(c, (int, float)) and math.isfinite(c) for c in v))


def hoop_axis(tracking):
    """用球的水平飞行方向实测朝篮筐的轴与符号：返回 (axis ∈ 'x'|'y', sign ∈ +1|-1)。"""
    pts = [f["data"]["ball"] for f in tracking if _finite3(f["data"].get("ball"))]
    if len(pts) < 2:
        return "x", 1                                          # 无球数据时默认 +x
    dx = pts[-1][0] - pts[0][0]
    dy = pts[-1][1] - pts[0][1]
    if abs(dy) > abs(dx):
        return "y", (1 if dy >= 0 else -1)
    return "x", (1 if dx >= 0 else -1)


def side_by_ball(tracking, axis, sign):
    """出手前球离哪只手腕最近 → 投篮侧（'left'/'right'；无有效球帧 → None）。"""
    dist = {"left": 0.0, "right": 0.0}
    n = 0
    for f in tracking:
        b = f["data"].get("ball")
        p = f["data"].get("player", {})
        if not _finite3(b):
            continue
        lw, rw = p.get("LEFT_WRIST"), p.get("RIGHT_WRIST")
        if _finite3(lw):
            dist["left"] += math.dist(b, lw)
            n += 1
        if _finite3(rw):
            dist["right"] += math.dist(b, rw)
    if n == 0 or dist["left"] + dist["right"] == 0:
        return None
    return "left" if dist["left"] < dist["right"] else "right"


def project_trial(trial):
    """全部帧投影到虚拟 640×480 矢状面相机。返回 (frames, meta)。

    frames: [{u, t_ms, kpts:(17,3)=x,y,v, ball:(x,y)|None}]；meta 含轴/符号/侧别/边界。
    """
    tracking = trial["tracking"]
    axis, sign = hoop_axis(tracking)
    ai = 0 if axis == "x" else 1
    us, zs = [], []
    for f in tracking:
        p = f["data"].get("player", {})
        for _, nm in SPL2COCO:
            v = p.get(nm)
            if _finite3(v):
                us.append(v[ai] * sign)
                zs.append(v[2])
    if not us:
        return [], dict(reason="no_finite_pose")
    u0, u1 = min(us), max(us)
    zmin, ztop = min(zs), max(zs) + 1.0                     # 头顶留 1ft 余量
    cx = (u0 + u1) / 2.0
    span_px = (ztop - zmin) * FT2PX
    oy = (480.0 - span_px) / 2.0

    def to_px(u_ft, v_ft):
        x = (u_ft - cx) * FT2PX + 320.0                     # 水平居中
        y = (ztop - v_ft) * FT2PX + oy                      # z 高→y 小（图像向下）✓
        return x, y

    side = side_by_ball(tracking, axis, sign)
    frames = []
    for i, f in enumerate(tracking):
        p = f["data"].get("player", {})
        kpts = []
        for _, nm in SPL2COCO:
            v = p.get(nm)
            if _finite3(v):
                x, y = to_px(v[ai] * sign, v[2])
                kpts.append((x, y, 1.0))
            else:
                kpts.append((0.0, 0.0, 0.0))
        b = f["data"].get("ball")
        ball = None
        if _finite3(b):
            bx, by = to_px(b[ai] * sign, b[2])
            ball = (bx, by)
        frames.append(dict(u=i, t_ms=float(f.get("time", i * 1000.0 / trial.get("sampling_rate", 30))),
                           kpts=np.array(kpts, float).reshape(17, 3), ball=ball))
    meta = dict(axis=axis, sign=sign, side_ball=side, u_range=(u0, u1),
                z_range=(min(zs), max(zs)))
    return frames, meta


def frames_to_board_lines(frames, trial, src_name, side=None):
    """投影帧 → 板端 schema JSONL 行（每帧一行，单人）。side 覆盖球判定侧别。"""
    sr = float(trial.get("sampling_rate", 30))
    per = 1000.0 / sr
    lines = []
    for fr in frames:
        k = fr["kpts"]
        vis = k[:, 2] >= 0.5
        pts = k[vis, :2]
        if vis.any():
            x1, y1 = pts[:, 0].min() - MARGIN_PX, pts[:, 1].min() - MARGIN_PX
            x2, y2 = pts[:, 0].max() + MARGIN_PX, pts[:, 1].max() + MARGIN_PX
        else:
            x1 = y1 = x2 = y2 = 0.0
        row = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), 1.0, 0]
        for j in range(17):
            v = 1.0 if vis[j] else 0.0
            row += [round(float(k[j, 0]), 1), round(float(k[j, 1]), 1), round(v, 2)]
        obj = {
            "boxes": [row],
            "ms": {"cap": round(per, 1), "pre": 0.0, "infer": 0.0, "post": 0.0,
                   "conv": 0.0, "glue": 0.0, "tail": 0.0},
            "dev": "spl-replay", "pose": True,
            "conf": 0.25, "iou": 0.45, "w": 320, "h": 320, "src_w": 640, "src_h": 480,
            "cam_ok": True, "_u": fr["u"], "_src": f"{src_name}#f{int(fr['u'])}",
            "_trial": trial.get("trial_id"), "_participant": trial.get("participant_id"),
            "_result": trial.get("result"), "_fps": sr, "_side_ball": side,
            "_entry_angle": trial.get("entry_angle"),
            "_landing_x": trial.get("landing_x"), "_landing_y": trial.get("landing_y"),
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    return lines


def convert_trial(path, side=None):
    """单个 trial → (jsonl 行列表, meta)。"""
    trial = load_trial(path)
    frames, meta = project_trial(trial)
    if not frames:
        return [], meta
    side_eff = side or meta.get("side_ball")
    lines = frames_to_board_lines(frames, trial, Path(path).name, side=side_eff)
    meta["n_frames"] = len(frames)
    meta["sampling_rate"] = trial.get("sampling_rate")
    meta["result"] = trial.get("result")
    return lines, meta


def convert_glob(pattern, out_path, side=None, every=1, limit=None):
    """批量转换：glob → 单个 JSONL（trial 之间无分隔，_u 各 trial 从 0 起）。"""
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"REPLAY_WARN glob 没匹配到文件: {pattern}")
    if limit:
        files = files[:limit]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_t, n_f = 0, 0
    with out.open("w", encoding="utf-8") as fh:
        for p in files:
            try:
                lines, _ = convert_trial(p, side=side)
            except Exception as exc:
                print(f"REPLAY_SKIP {Path(p).name}: {type(exc).__name__}: {exc}")
                continue
            if not lines:
                continue
            if every > 1:
                lines = lines[::every]
            for ln in lines:
                fh.write(ln + "\n")
            n_t += 1
            n_f += len(lines)
            if n_t % 50 == 0:
                print(f"REPLAY trials={n_t} frames={n_f}")
    print(f"REPLAY_SUMMARY trials={n_t} frames={n_f} out={out}")
    return n_t, n_f
