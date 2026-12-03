# -*- coding: utf-8 -*-
"""接入层：板端 JSONL → 唯一帧序列 → 主轨迹 / 投篮侧。

- 去重键 = json.dumps(obj["ms"], sort_keys=True)，与上一行比较（发送线程每 120 ms 推快照，
  一次推理 2–3 条相同行；ms 同而 boxes 异的情况 9.5k 行实测 0 例）。sim-replay 重放无重复。
- 坐标：xy 在原图 640×480 像素，y 向下；v 为 sigmoid 置信度，可见阈值 0.5。
"""
import json

import numpy as np

VIS_THR = 0.5
SEND_CYCLE_MS = 120.0          # pose_live 发送线程推快照的周期


def iter_records(path):
    """读 JSONL 全部行（含空 boxes），按 ms 去重（只与上一行比较）。

    返回 [{u: 唯一帧序号 0.., obj: 原始 dict, line_i: 原始行号}, ...]。
    """
    out = []
    prev_key = None
    line_i = -1
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            line_i += 1
            obj = json.loads(line)
            if obj.get("dev") in ("spl-replay", "nba-clip"):
                # 重放源：一行=一帧真实采样，ms 恒定不构成"发送重复"，不去重
                out.append(dict(u=len(out), obj=obj, line_i=line_i))
                continue
            key = json.dumps(obj.get("ms"), sort_keys=True)
            if key is not None and key == prev_key:
                continue                                    # 同一次推理的重复快照
            prev_key = key
            out.append(dict(u=len(out), obj=obj, line_i=line_i))
    return out


def parse_persons(obj):
    """一行 → [{box:(x1,y1,x2,y2), conf, kpts:(17,3)}, ...]；boxes 缺失/空 → []。"""
    persons = []
    for b in obj.get("boxes", []) or []:
        if len(b) < 6 + 51:
            continue
        persons.append(dict(box=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                            conf=float(b[4]), kpts=np.array(b[6:6 + 51], float).reshape(17, 3)))
    return persons


def estimate_period(frames, fps_override=None):
    """(period_ms, fps_suspect)。

    - fps_override 给定 → (1000/fps, False)。
    - 任一帧 dev == "sim-replay" → (None, False)：周期未知，时序指标按帧序。
    - 否则 period_ms = median(cap+pre+post)（有 ms 的唯一帧上）；另算发送周期口径
      0.12 s ·(总行数/唯一帧数)（总行数由 line_i 还原，重复行已计入），两口径偏离
      ×[0.7,1.3] 之外 → fps_suspect=True。
    """
    if fps_override:
        return 1000.0 / float(fps_override), False
    devs = {f["obj"].get("dev") for f in frames}
    if devs & {"spl-replay", "nba-clip"}:
        # 重放源：一行=一帧真实采样，无发送重复 → 周期直接取 ms，不做交叉校验
        vals = [m["cap"] + m["pre"] + m["post"] for f in frames if (m := f["obj"].get("ms"))]
        return (float(np.median(vals)), False) if vals else (None, False)
    if "sim-replay" in devs:
        return None, False
    vals = [m["cap"] + m["pre"] + m["post"] for f in frames if (m := f["obj"].get("ms"))]
    if not vals or not frames:
        return None, True
    period = float(np.median(vals))
    n_lines = frames[-1]["line_i"] + 1                   # 全部非空行（含重复）
    cycle = SEND_CYCLE_MS * n_lines / len(frames) if len(frames) else 0.0
    suspect = cycle <= 0 or not (0.7 <= period / cycle <= 1.3)
    return period, bool(suspect)


def _iou(a, b):
    # 与 scripts/pose_temporal.iou 同式（贪心 IoU 匹配用）
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + 1e-9)


def main_track(frames, iou_thr=0.5):
    """唯一帧上贪心 IoU 跟踪。tracks 不过期；人加入 IoU 最大且 ≥thr 的轨迹，否则新轨迹。

    返回 (main, others_count)：main = [(u, person), ...]（按帧序，丢帧索引不复用），
    主轨迹 = 框面积和最大的轨迹；others_count = 其余轨迹的人数。
    """
    tracks = []                                            # [{area, items:[(u, person)]}]
    for f in frames:
        ppl = parse_persons(f["obj"])
        used = set()
        for tr in tracks:
            last = tr["items"][-1][1]["box"]
            best, bi = 0.0, -1
            for i, p in enumerate(ppl):
                if i in used:
                    continue
                v = _iou(last, p["box"])
                if v > best:
                    best, bi = v, i
            if best >= iou_thr and bi >= 0:
                used.add(bi)
                p = ppl[bi]
                tr["area"] += (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
                tr["items"].append((f["u"], p))
        for i, p in enumerate(ppl):
            if i not in used:
                tracks.append(dict(area=(p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]),
                                   items=[(f["u"], p)]))
    if not tracks:
        return [], 0
    tracks.sort(key=lambda t: t["area"], reverse=True)
    main = tracks[0]["items"]
    return main, sum(len(t["items"]) for t in tracks[1:])


def track_arrays(track):
    """主轨迹 → (us, kpts (T,17,3))，按帧序堆叠。"""
    us = [u for u, _ in track]
    kpts = np.stack([p["kpts"] for _, p in track]) if track else np.zeros((0, 17, 3))
    return us, kpts


def valid_mask(track, side, thr=VIS_THR):
    """(T,) bool：双肩(5,6)+双髋(11,12)+投篮侧肘/腕/膝/踝 共 8 点 v ≥ thr。side: left/right。"""
    _, kpts = track_arrays(track)
    v = kpts[:, :, 2]
    need = [5, 6, 11, 12]
    e = 7 if side == "left" else 8
    w = 9 if side == "left" else 10
    k = 13 if side == "left" else 14
    a = 15 if side == "left" else 16
    need += [e, w, k, a]
    return (v[:, need] >= thr).all(axis=1)


def detect_side(track, hoop_dir=1):
    """"left"|"right"|"ambiguous"：统计腕高于同侧肩且偏向 hoop_dir 的帧数，左右差 <20% → ambiguous。

    ambiguous 时不再盲选：按两侧肢体点（肘/腕/膝/踝）的平均可见度 v 决胜——侧身时近侧明显更清晰；
    可见度也打平（正面对称）才返回 ambiguous。
    """
    _, kpts = track_arrays(track)
    counts = {}
    for side in ("left", "right"):
        sh = 5 if side == "left" else 6
        wr = 9 if side == "left" else 10
        dy = kpts[:, wr, 1] - kpts[:, sh, 1]               # y 向下：腕高于肩 → 负
        dx = (kpts[:, wr, 0] - kpts[:, sh, 0]) * hoop_dir
        counts[side] = int(np.sum((dy < 0) & (dx > 0)))
    n1, n2 = counts["left"], counts["right"]
    if n1 + n2 == 0 or abs(n1 - n2) / (n1 + n2) < 0.2:
        limbs = {"left": [7, 9, 13, 15], "right": [8, 10, 14, 16]}
        lv = float(np.mean([kpts[:, j, 2].mean() for j in limbs["left"]]))
        rv = float(np.mean([kpts[:, j, 2].mean() for j in limbs["right"]]))
        if abs(lv - rv) > 0.05:
            return "left" if lv > rv else "right"
        return "ambiguous"
    return "left" if n1 > n2 else "right"
