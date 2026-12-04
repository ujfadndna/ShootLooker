#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实时标注工作台（pose_studio）：连板端 pose_live，骨架 + 实时切球 + 逐球三联回放 + SPL 对色。

链路启动（3 步，COM12 串口独占期勿并行其他串口消费者）：
  1. ping 192.168.1.100 不通 → python tools/boot_linux.py
  2. python tools/bssh.py --script out/board_restart.sh   # 板端拉起 pose_live :5000
  3. python tools/host/pose_studio.py                           # 本窗口（与 pose_view 互斥：单客户端）

布局：单窗口 1000×640 = 左主画面 640×640（pose_view.render 同款骨架叠画）
     + 右栏 360×640（实时角度 vs SPL p10–p90 对色 / 膝角曲线 / 球数与可用率）。
事件条：主画面顶部 14px，dip=青 / set=黄 / ext=绿 / 拒绝=灰红，最近 8 个按帧龄排。
回放面板：一球接受 → 主画面中央弹 dip/set/ext 三联（帧图读盘）+ 指标；N/P 翻球，Esc 关闭；
     伪值（elbow_set<10° 或 dip 帧无效）面板边框标黄——对应 12-03 审计发现的 0.0° 坏帧。

分析链与离线口径逐位一致：收流 → ms 键去重（同 ingest.iter_records）→ ingest.main_track →
segment.segment_track(ext_window=9) → session.compute_shot_metrics。落盘 out/live_<ts>.jsonl +
同名 _frames/（口径=shot_capture：ms 变化才算新帧、只落首份帧；重推行照写、无 _u）。
用法:
  python tools/host/pose_studio.py [--host 192.168.1.100] [--port 5000]
                             [--replay-jsonl out/airshots_s2.jsonl [--replay-speed 0]]
                             [--ext-window 9] [--demo]
交互: q/ESC 退出（回放面板开着时先关面板）；R 开/关 avi 录制；N/P 翻历史球。
无头自检: POSE_STUDIO_HEADLESS=1 python tools/host/pose_studio.py --demo   # 落 out/pose_studio_demo.png
"""
import argparse
import json
import os
import socket
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "host"))
import protocol  # noqa: E402
import pose_view as pv  # noqa: E402
from shot_metrics import angles as ang  # noqa: E402
from shot_metrics import ingest as ing  # noqa: E402
from shot_metrics import segment as seg_m  # noqa: E402
from shot_metrics import session as sess_m  # noqa: E402

IMG = pv.IMG                      # 320：板端画布口径
MAIN_W = IMG * pv.SCALE           # 640 主画面
PANEL_W = 360                     # 右栏
CANVAS_H = MAIN_W                 # 640
WIN = "ShootLooker studio"
REPLAY_FRAME_PERIOD_S = 0.37      # replay 模式默认节奏（≈板端推理周期）
SPL_JSON_DEFAULT = ROOT / "build/instrument/gate9P_eval.json"
# SPL 带降级常量（来源 gate9P_eval.json bands，582 球；文件缺失时用）
FALLBACK_BANDS = {
    "knee_dip_deg": (120.0, 175.0, 126.0), "hip_dip_deg": (123.0, 174.0, 144.0),
    "elbow_set_deg": (59.0, 128.0, 79.0), "shoulder_set_deg": (16.0, 110.0, 81.0),
    "trunk_lean_set_deg": (-14.0, 3.0, -11.0), "hip_drop_tl": (0.0, 0.0, 0.0),
}
BAND_METRICS = (  # (metric_id, 右栏标签, 小数位)
    ("knee_dip_deg", "knee dip", 1), ("hip_dip_deg", "hip dip", 1),
    ("elbow_set_deg", "elbow set", 1), ("shoulder_set_deg", "sho set", 1),
    ("trunk_lean_set_deg", "lean", 1), ("hip_drop_tl", "drop tl", 2),
)
EV_COLOR = {"dip": (255, 255, 0), "set": (0, 255, 255), "ext": (80, 255, 80),
            "rej": (140, 140, 210)}                       # BGR
GREEN, RED, GRAY, YELLOW = (80, 220, 80), (80, 80, 230), (170, 170, 170), (0, 230, 230)


def load_bands(path):
    """gate9P_eval.json bands → {metric_id: (p10, p90, p50)}；缺失项用 FALLBACK_BANDS。"""
    bands = dict(FALLBACK_BANDS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8")).get("bands", {})
        for mid in FALLBACK_BANDS:
            b = data.get(mid)
            if b:
                bands[mid] = (b["p10"], b["p90"], b["p50"])
    except (OSError, KeyError, ValueError) as e:
        print(f"SPL bands 读取失败（用内置常量降级）: {e}")
    return bands


def analyze(frames, ext_window):
    """内存版 run_pipeline（对照 shot_metrics/session.py::run_pipeline，口径逐位一致）。"""
    period_ms, fps_suspect = ing.estimate_period(frames)
    track, others = ing.main_track(frames)
    side = ing.detect_side(track)
    side_final = side if side in ("left", "right") else "right"
    _, kpts = ing.track_arrays(track)
    kv3 = ang.add_virtual(kpts)
    kv = ang.mask_visibility(kv3[:, :, :2], kv3[:, :, 2])
    shots_raw, diag = seg_m.segment_track(track, side_final, period_ms=period_ms,
                                          ext_window=ext_window)
    torso = ang.torso_series(kv)
    valid = ing.valid_mask(track, side_final)
    tv = torso[valid & np.isfinite(torso)]
    torso_ref = diag.get("torso_ref") or (float(np.median(tv)) if tv.size else float("nan"))
    base = diag.get("base")
    us = [u for u, _ in track]
    per_shot = []
    for si, sh in enumerate(shots_raw):
        mm = (sess_m.compute_shot_metrics(kv, base, torso_ref, side_final, 1, period_ms, sh)
              if sh["t_dip"] is not None else {})
        entry = dict(shot=si + 1,
                     u_dip=us[sh["t_dip"]] if sh["t_dip"] is not None else None,
                     u_set=us[sh["t_set"]] if sh["t_set"] is not None else None,
                     u_ext=us[sh["t_ext"]] if sh["t_ext"] is not None else None,
                     t_dip=sh["t_dip"], t_set=sh["t_set"], t_ext=sh["t_ext"],
                     reason=sh["reason"], accepted=sh["accepted"],
                     dip_frame_valid=sh["dip_frame_valid"],
                     metrics={k: sess_m._f(v) for k, v in mm.items()})
        per_shot.append(entry)
    series = {name: ang.joint_series(kv, name, side_final)
              for name in ("knee", "hip", "elbow", "shoulder")}
    series["lean"] = ang.trunk_lean_series(kv)
    series["hip_y"] = ang.vertical_series(kv, "mid_hip")
    return dict(track=track, us=us, others=others, side=side_final, diag=diag,
                base=base, torso_ref=torso_ref, period_ms=period_ms,
                shots_raw=shots_raw, per_shot=per_shot, series=series,
                fps_suspect=fps_suspect)


def last_finite(arr):
    """序列里最后一个有限值（None=全 NaN）。"""
    a = np.asarray(arr, float)
    for v in a[::-1]:
        if np.isfinite(v):
            return float(v)
    return None


class Studio:
    """收流 → 去重 → 分析 → 渲染 → 落盘。live/replay/demo 三模式共用 on_packet/analyze/render。"""

    def __init__(self, ext_window=9, spl_json="", live_out_dir="out",
                 frames_dir=None, headless=False, verbose=True):
        self.ext_window = ext_window
        self.headless = headless
        self.verbose = verbose
        self.bands = load_bands(spl_json or SPL_JSON_DEFAULT)
        self.frames_dir = Path(frames_dir) if frames_dir else None
        self.rows = 0                  # 已收总行数（含重推；line_i 口径）
        self.u = -1                    # 唯一帧号（ms 键变化才递增）
        self.prev_key = None
        self.frames = []               # [{u,obj,line_i}]，analyze 的输入
        self.state = None              # analyze() 的输出
        self.knee_curve = deque(maxlen=90)   # (u, knee_deg or None)
        self.n_events_seen = 0         # 已打印过的事件数（shots_raw 展平）
        self.n_accepted_seen = 0
        self.popup_idx = -1            # 三联面板当前球（accepted 列表下标），-1=关
        self.popup_until = 0.0
        self.last_obj = None
        self.last_frame = None
        self.frames_count = 0          # 渲染包计数（HUD #n）
        # 自动落盘（live 模式由 run_live 打开）
        self.out_dir = Path(live_out_dir)
        self.jsonl = None
        self.rec_writer = self.rec_jsonl = None
        self.recording = False
        self.rec_stem = ""

    # ---------- 数据面 ----------

    def _open_live_out(self):
        ts = time.strftime("%Y%m%d-%H%M%S")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"live_{ts}.jsonl"
        self.jsonl = path.open("a", encoding="utf-8")
        self.frames_dir = self.out_dir / f"live_{ts}_frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        print(f"AUTO-SAVE {path} + {self.frames_dir.name}/")

    def on_packet(self, obj, frame_bytes):
        """每收到一行 IRYR 调一次。返回 True 表示这是新推理拍（分析需要重算）。"""
        self.rows += 1
        key = json.dumps(obj.get("ms"), sort_keys=True)
        replay_src = obj.get("dev") in ("spl-replay", "nba-clip")
        first = replay_src or (key is not None and key != self.prev_key)
        if first:
            self.prev_key = key
            self.u += 1
            obj["_u"] = self.u
            if self.frames_dir is not None and frame_bytes and len(frame_bytes) == IMG * IMG * 3:
                Path(self.frames_dir, "u%06d.rgb" % self.u).write_bytes(frame_bytes)
            self.frames.append(dict(u=self.u, obj=obj, line_i=self.rows - 1))
        if self.jsonl:
            self.jsonl.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.last_obj, self.last_frame = obj, frame_bytes
        return first

    def reanalyze(self):
        """唯一帧后重跑分析链（全量重算，口径与离线一致）。打印新增事件。"""
        self.state = analyze(self.frames, self.ext_window)
        st = self.state
        knee = last_finite(st["series"]["knee"])
        self.knee_curve.append((self.u, knee))
        marks = self._event_marks()
        # 事件打印：按 (kind, 球号, u) 三元组去重，滑窗滑动不重印
        seen = getattr(self, "_printed_marks", None)
        if seen is None:
            seen = set()
            self._printed_marks = seen
        fresh = [m for m in marks if (m[0], m[1], m[3]) not in seen]
        for m in fresh:
            seen.add((m[0], m[1], m[3]))
        if fresh and self.verbose:
            for m in fresh:
                print("EVENT shot%d %s u=%s%s" % (m[1], m[0].upper(), m[3],
                                                  "" if m[2] else "  [rejected]"))
        acc = [p for p in st["per_shot"] if p["accepted"]]
        if len(acc) > self.n_accepted_seen:
            new = acc[self.n_accepted_seen]
            self.popup_idx = len(acc) - 1
            self.popup_until = time.time() + 5.0
            if self.verbose:
                m = new["metrics"]
                print("SHOT %d ACCEPTED  knee=%.1f elbow_set=%s lean=%s" %
                      (new["shot"], m.get("knee_dip_deg") or float("nan"),
                       m.get("elbow_set_deg"), m.get("trunk_lean_set_deg")))
            self.n_accepted_seen = len(acc)
        return st

    def availability(self):
        st = self.state
        if st is None:
            return None, 0, 0
        acc = [p for p in st["per_shot"] if p["accepted"]]
        rej = [p for p in st["per_shot"] if not p["accepted"]]
        hist = st["diag"].get("rejections", {})
        with_crouch = len(rej) + hist.get("static_crouch", 0) + hist.get("lost_track", 0)
        denom = len(acc) + with_crouch
        return ((len(acc) / denom) if denom else None), len(acc), len(rej)

    def _event_marks(self):
        """shots_raw → [(kind, shot_no, accepted, u)] 展平事件（限最近 4 球、8 条，旧→新）。球号=绝对序号。"""
        st = self.state
        if st is None:
            return []
        marks = []
        n_all = len(st["shots_raw"])
        for si, sh in enumerate(st["shots_raw"][-4:]):
            no = n_all - len(st["shots_raw"][-4:]) + si + 1   # 1-based 绝对球号
            for kind, t in (("dip", sh["t_dip"]), ("set", sh["t_set"]), ("ext", sh["t_ext"])):
                if t is None:
                    continue
                u = st["us"][t] if st["us"] and t < len(st["us"]) else None
                marks.append((("rej" if not sh["accepted"] else kind), no,
                              bool(sh["accepted"]), u))
        return marks[-8:]

    # ---------- 渲染面 ----------

    def _draw_event_bar(self, main):
        marks = self._event_marks()
        if not marks:
            return
        slot = MAIN_W // 8
        for i, (kind, shot_no, acc, _u) in enumerate(marks):
            x0 = i * slot
            cv2.rectangle(main, (x0, 0), (x0 + slot - 2, 13), EV_COLOR[kind], -1)
            pv.put_label(main, f"{kind[:3]}{shot_no if acc else '!'}", (x0 + 3, 44),
                         EV_COLOR[kind])

    def _fmt_metric(self, mid, dec):
        st = self.state
        if st is None:
            return None, GRAY
        ser_map = {"knee_dip_deg": "knee", "hip_dip_deg": "hip", "elbow_set_deg": "elbow",
                   "shoulder_set_deg": "shoulder", "trunk_lean_set_deg": "lean"}
        if mid in ser_map:
            v = last_finite(st["series"][ser_map[mid]])
            if mid == "trunk_lean_set_deg" and v is not None:
                v *= 1.0
        else:  # hip_drop_tl：当前帧相对 rolling base
            hy = last_finite(st["series"]["hip_y"])
            b = st["base"]
            v = None
            if hy is not None and b is not None and np.isfinite(st["torso_ref"]):
                bb = b[-1] if len(b) else None
                if bb is not None and np.isfinite(bb):
                    v = (hy - bb) / st["torso_ref"]
        if v is None:
            return "--", GRAY
        lo, hi, _p50 = self.bands.get(mid, (None, None, None))
        in_band = lo is not None and lo <= v <= hi
        return f"{v:.{dec}f}", (GREEN if in_band else RED)

    def _draw_panel(self, canvas):
        """右栏 360×640。"""
        panel = np.full((CANVAS_H, PANEL_W, 3), (38, 38, 38), np.uint8)
        cv2.putText(panel, "LIVE ANGLES (SPL p10-p90)", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        y = 52
        for mid, label, dec in BAND_METRICS:
            v, color = self._fmt_metric(mid, dec)
            lo, hi, p50 = self.bands.get(mid, (None, None, None))
            band_txt = f"{lo:.0f}~{hi:.0f}" if lo is not None else "--"
            cv2.putText(panel, f"{label:<10}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(panel, v, (118, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            cv2.putText(panel, band_txt, (185, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                        GRAY, 1, cv2.LINE_AA)
            y += 28
        # 膝角曲线（最近 90 唯一帧）
        y += 8
        cv2.putText(panel, "knee curve (last 90)", (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (200, 200, 200), 1, cv2.LINE_AA)
        y += 6
        ch = 90
        cv2.rectangle(panel, (12, y), (PANEL_W - 12, y + ch), (60, 60, 60), 1)
        pts = list(self.knee_curve)
        if len(pts) >= 2:
            vals = [v for _, v in pts if v is not None]
            lo = min(vals) if vals else 0
            hi = max(vals) if vals else 1
            span = max(hi - lo, 5.0)
            prev = None
            for i, (_u, v) in enumerate(pts):
                if v is None:
                    prev = None
                    continue
                px = 12 + int(i / max(len(pts) - 1, 1) * (PANEL_W - 26)) + 2
                pyv = y + ch - int((v - lo) / span * (ch - 12)) - 6
                if prev is not None:
                    cv2.line(panel, prev, (px, pyv), GREEN, 1, cv2.LINE_AA)
                prev = (px, pyv)
        y += ch + 24
        avail, n_acc, n_rej = self.availability()
        st = self.state
        side = st["side"] if st else "--"
        torso_ref = st["torso_ref"] if st else None
        tr_txt = f"{torso_ref:.0f}px" if torso_ref and np.isfinite(torso_ref) else "--"
        rows = [("shots", f"{n_acc} ok / {n_rej} rej"),
                ("availability", f"{avail * 100:.0f}%" if avail is not None else "--"),
                ("side / torso", f"{side} / {tr_txt}"),
                ("frames u=", str(self.u)),
                ("others_count", str(st["others"] if st else 0))]
        for k, v in rows:
            cv2.putText(panel, f"{k:<14}{v}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (210, 210, 210), 1, cv2.LINE_AA)
            y += 24
        if st and st.get("fps_suspect"):
            cv2.putText(panel, "fps suspect!", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        YELLOW, 1, cv2.LINE_AA)
        canvas[:, MAIN_W:] = panel

    def _triptych(self, entry):
        """accepted 球的三联面板（200×600），返回 BGR 或 None。"""
        tags = (("dip", entry["u_dip"],
                 ["knee={:.1f} hip={:.1f}".format(entry["metrics"].get("knee_dip_deg") or float("nan"),
                                                  entry["metrics"].get("hip_dip_deg") or float("nan")),
                  "drop={:.2f}tl".format(entry["metrics"].get("hip_drop_tl") or float("nan"))]),
                ("set", entry["u_set"],
                 ["elbow={:.1f} sho={:.1f}".format(entry["metrics"].get("elbow_set_deg") or float("nan"),
                                                   entry["metrics"].get("shoulder_set_deg") or float("nan")),
                  "lean={:.1f}deg".format(entry["metrics"].get("trunk_lean_set_deg") or float("nan"))]),
                ("ext", entry["u_ext"],
                 ["elbow={:.1f}".format(entry["metrics"].get("elbow_release_deg") or float("nan")),
                  "rise={:.2f}tl".format(entry["metrics"].get("hip_rise_tl") or float("nan"))]))
        susp = ((entry["metrics"].get("elbow_set_deg") is not None and entry["metrics"]["elbow_set_deg"] < 10)
                or not entry["dip_frame_valid"])
        border = YELLOW if susp else GRAY
        cells = []
        st = self.state
        for tag, u_val, lines in tags:
            if u_val is None:
                continue
            cell = np.zeros((200, 200, 3), np.uint8)
            fp = self.frames_dir / f"u{u_val:06d}.rgb" if self.frames_dir else None
            if fp and fp.exists():
                img = np.frombuffer(fp.read_bytes(), np.uint8).reshape(IMG, IMG, 3)
                cell = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (200, 200),
                                  interpolation=cv2.INTER_NEAREST)
            # 骨架：该 u 的主轨迹人物
            if st is not None:
                us = st["us"]
                if u_val in us:
                    t = us.index(u_val)
                    _, person = st["track"][t]
                    k = person["kpts"] if isinstance(person, dict) else person.kpts
                    for a, b, _tier in pv.EDGES:
                        xa, ya, va = k[a]
                        xb, yb, vb = k[b]
                        if va > pv.KPT_V_TH and vb > pv.KPT_V_TH:
                            cv2.line(cell, (int(xa / 2 * 200 / IMG), int((ya / 2 + 40) * 200 / IMG)),
                                     (int(xb / 2 * 200 / IMG), int((yb / 2 + 40) * 200 / IMG)),
                                     (80, 255, 80), 1, cv2.LINE_AA)
            cv2.putText(cell, f"s{entry['shot']:02d} {tag}", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            yy = 32
            for ln in lines:
                cv2.putText(cell, ln, (4, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, YELLOW, 1, cv2.LINE_AA)
                yy += 16
            cv2.rectangle(cell, (0, 0), (199, 199), border, 2)
            cells.append(cell)
        return np.hstack(cells) if cells else None

    def _overlay_popup(self, main):
        if self.popup_idx < 0 or time.time() > self.popup_until:
            return
        acc = [p for p in self.state["per_shot"] if p["accepted"]] if self.state else []
        if not acc:
            return
        idx = min(self.popup_idx, len(acc) - 1)
        sheet = self._triptych(acc[idx])
        if sheet is None:
            return
        h, w = sheet.shape[:2]
        y0 = max(60, (MAIN_W - h) // 2 - 40)
        x0 = (MAIN_W - w) // 2
        main[y0:y0 + h, x0:x0 + w] = sheet
        pv.put_label(main, f"[{idx + 1}/{len(acc)}] N/P browse, Esc close",
                     (x0, y0 + h + 16), (230, 230, 230))

    def render(self):
        obj, frame = self.last_obj, self.last_frame
        main = pv.render(obj, None if obj is None else frame,
                         self.frames_count, self._fps(), self._e2e(obj))
        main = main[:CANVAS_H, :MAIN_W]
        self._draw_event_bar(main)
        self._overlay_popup(main)
        canvas = np.zeros((CANVAS_H, MAIN_W + PANEL_W, 3), np.uint8)
        canvas[:, :MAIN_W] = main
        self._draw_panel(canvas)
        if self.recording:
            cv2.circle(canvas, (24, 52), 7, (0, 0, 255), -1, cv2.LINE_AA)
            pv.put_label(canvas, "REC", (38, 58), (0, 0, 255))
        return canvas

    def _e2e(self, obj):
        ms = (obj or {}).get("ms", {})
        return sum(float(ms.get(k, 0.0)) for k in ("cap", "pre", "infer", "post"))

    def _fps(self):
        ts = getattr(self, "recv_ts", None)
        if not ts or len(ts) < 2 or ts[-1] - ts[0] <= 0:
            return 0.0
        return (len(ts) - 1) / (ts[-1] - ts[0])

    # ---------- 录制 ----------

    def _rec_toggle(self, canvas_size):
        if self.recording:
            if self.rec_writer:
                self.rec_writer.release()
                print(f"SAVED {self.rec_stem}.avi")
            if self.rec_jsonl:
                self.rec_jsonl.close()
                print(f"SAVED {self.rec_stem}.jsonl")
            self.rec_writer = self.rec_jsonl = None
            self.recording = False
            return
        stem = str(self.out_dir / time.strftime("rec_%Y%m%d-%H%M%S"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self.rec_writer = cv2.VideoWriter(stem + ".avi", fourcc, pv.RECORD_FPS, canvas_size)
        if not self.rec_writer.isOpened():
            print("VideoWriter 打开失败，放弃录像")
            self.rec_writer = None
            return
        self.rec_jsonl = open(stem + ".jsonl", "a", encoding="utf-8")
        self.rec_stem, self.recording = stem, True
        print(f"RECORDING {stem}.avi")

    # ---------- 主循环 ----------

    def _quit_key(self, delay, popup_open):
        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("n"), ord("p")) and popup_open:
            return False, key
        if key in (ord("q"), 27):
            if popup_open and key == 27:
                self.popup_idx = -1
                return False, key
            if self.headless:
                raise KeyboardInterrupt
            return True, key
        if not self.headless and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            return True, key
        return False, key

    def run_live(self, host, port, smoke_seconds=0.0, auto_record=False):
        self._open_live_out()
        self.pending_record = bool(auto_record)
        self.recv_ts = deque(maxlen=32)
        sock = None
        t_start = time.time()
        print(f"CONNECTING {host}:{port} ...")
        try:
            cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        except cv2.error as e:
            print(f"窗口创建失败（无显示环境？加 POSE_STUDIO_HEADLESS=1 或 --demo）: {e}")
            return 1
        try:
            while True:
                try:
                    sock = socket.create_connection((host, port), timeout=5)
                except OSError as e:
                    print(f"CONNECT_FAIL {e} —— 3s 后重试（Ctrl+C 退出）")
                    if self._nap():
                        break
                    continue
                print(f"CONNECTED {host}:{port}")
                try:
                    quit_ = False
                    while True:
                        obj = protocol.recv_response(sock)
                        try:
                            frame = protocol.recv_frame(sock)
                        except protocol.ProtocolError:
                            frame = None
                        self.recv_ts.append(time.time())
                        is_new = self.on_packet(obj, frame)
                        self.frames_count += 1
                        if is_new:
                            self.reanalyze()
                        canvas = self.render()
                        if self.pending_record:
                            self.pending_record = False
                            self._rec_toggle((canvas.shape[1], canvas.shape[0]))
                        if self.recording and self.rec_writer:
                            self.rec_writer.write(canvas)
                            if self.rec_jsonl:
                                self.rec_jsonl.write(json.dumps(obj, ensure_ascii=False) + "\n")
                        cv2.imshow(WIN, canvas)
                        if smoke_seconds and time.time() - t_start > smoke_seconds:
                            print(f"SMOKE_DONE {smoke_seconds:.0f}s elapsed")
                            break
                        popup_open = self.popup_idx >= 0
                        quit_, key = self._quit_key(1, popup_open)
                        if key in (ord("n"), ord("p")):
                            acc_n = len([p for p in self.state["per_shot"] if p["accepted"]]) if self.state else 0
                            if acc_n:
                                self.popup_idx = (self.popup_idx + (1 if key == ord("n") else -1)) % acc_n
                                self.popup_until = time.time() + 30.0
                        elif key in (ord("r"), ord("R")):
                            self._rec_toggle((canvas.shape[1], canvas.shape[0]))
                        if quit_:
                            break
                except (protocol.ProtocolError, OSError, socket.timeout) as e:
                    print(f"DISCONNECTED {e} —— 3s 后重连（Ctrl+C 退出）")
                finally:
                    if sock:
                        try:
                            sock.close()
                        except OSError:
                            pass
                    self.recv_ts.clear()
                if smoke_seconds:
                    break                       # 冒烟模式：到时即整体退出，不重连
                if self._nap():
                    break
        except KeyboardInterrupt:
            print("\nCtrl+C，退出")
        finally:
            if self.recording:
                self._rec_toggle((MAIN_W + PANEL_W, CANVAS_H))
            if self.jsonl:
                self.jsonl.close()
                print("AUTO-SAVE closed")
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        return 0

    def _nap(self):
        end = time.time() + 3.0
        while time.time() < end:
            if self.headless or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                return True
            cv2.waitKey(50)
        return False


# ---------------- replay / demo ----------------

def run_replay(st, path, speed):
    """历史 jsonl 喂同一 on_packet/analyze/render 路径。HEADLESS 全速出统计。"""
    frames_dir = Path(str(path).rsplit(".jsonl", 1)[0] + "_frames")
    if frames_dir.is_dir() and not st.frames_dir:
        st.frames_dir = frames_dir
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    t0 = time.time()
    for obj in rows:
        is_new = st.on_packet(obj, None)
        if is_new:
            st.reanalyze()
            if not st.headless:
                cv2.imshow(WIN, st.render())
            if speed > 0:
                time.sleep(REPLAY_FRAME_PERIOD_S / speed)
            key = cv2.waitKey(1) & 0xFF if not st.headless else -1
            if key in (ord("q"), 27):
                break
    st.frames_count = len(rows)
    print("REPLAY_DONE rows=%d unique=%d elapsed=%.1fs" % (len(rows), st.u + 1, time.time() - t0))
    _print_summary(st)
    if st.headless:
        png = st.out_dir / "pose_studio_replay.png"
        st.out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(png), st.render())
        print("REPLAY_PNG %s" % png)
    return 0


def _print_summary(st):
    """per_shot 摘要（回归比对用：与 session.run_pipeline 输出同构）。"""
    st.state = st.state or analyze(st.frames, st.ext_window)
    s = st.state
    avail, n_acc, n_rej = st.availability()
    out = dict(n_frames_unique=len(st.frames), n_track_frames=len(s["track"]),
               others_count=s["others"], side=s["side"], torso_ref=s["torso_ref"],
               period_ms=s["period_ms"], n_accepted=n_acc, n_rejected=n_rej,
               availability=avail,
               per_shot=[dict(shot=p["shot"], u_dip=p["u_dip"], u_set=p["u_set"],
                              u_ext=p["u_ext"], reason=p["reason"], accepted=p["accepted"],
                              dip_frame_valid=p["dip_frame_valid"], metrics=p["metrics"])
                         for p in s["per_shot"]])
    print("SUMMARY_JSON " + json.dumps(out, ensure_ascii=False))


def run_demo(st):
    """12 帧下蹲→举球→伸臂假序列驱动完整分析链（不连网）。

    假人朝 +x（画面右），COCO 左侧=前侧；双臂/双腿近似镜像——detect_side 判哪侧角度序列都一致。
    """
    def pose(hip_y, knee_dx, knee_dy, ank_dx, ank_dy, elb_dx, elb_dy, wr_dx, wr_dy, ms_cap):
        sx = 206                                        # 肩线（轻微前倾：肩在髋 +x 侧）
        sho_fx, sho_bx = sx + 16, sx - 16               # 前/后肩 x（前=COCO left：5/7/9/11/13/15）
        hx = sx - 6
        hip_fx, hip_bx = hx + 14, hx - 14

        k = [[0.0] * 3 for _ in range(17)]
        # 头（0-4）
        k[0] = [sx + 24, hip_y - 172, 0.9]
        k[1], k[2] = [sx + 18, hip_y - 176, 0.9], [sx + 30, hip_y - 176, 0.9]
        k[3], k[4] = [sx + 12, hip_y - 168, 0.9], [sx + 36, hip_y - 168, 0.9]
        # 肩
        k[5], k[6] = [sho_fx, hip_y - 150, 0.9], [sho_bx, hip_y - 150, 0.9]
        # 双臂（镜像，后臂偏移 -6,+2）
        k[7] = [sho_fx + elb_dx, hip_y - 150 + elb_dy, 0.9]
        k[9] = [sho_fx + elb_dx + wr_dx, hip_y - 150 + elb_dy + wr_dy, 0.9]
        k[8] = [sho_bx + elb_dx - 6, hip_y - 148 + elb_dy, 0.9]
        k[10] = [sho_bx + elb_dx + wr_dx - 6, hip_y - 148 + elb_dy + wr_dy, 0.9]
        # 髋
        k[11], k[12] = [hip_fx, hip_y, 0.9], [hip_bx, hip_y, 0.9]
        # 双腿（镜像，后腿偏移 -4,0）
        k[13] = [hip_fx + knee_dx, hip_y + knee_dy, 0.9]
        k[15] = [hip_fx + knee_dx + ank_dx, hip_y + knee_dy + ank_dy, 0.9]
        k[14] = [hip_bx + knee_dx - 4, hip_y + knee_dy, 0.9]
        k[16] = [hip_bx + knee_dx + ank_dx - 4, hip_y + knee_dy + ank_dy, 0.9]
        flat = [c for p in k for c in p]
        xs = [p[0] for p in k]
        ys = [p[1] for p in k]
        box = [min(xs) - 10, min(ys) - 10, max(xs) + 10, max(ys) + 10, 0.92, 0]
        return {"boxes": [box + flat],
                "ms": {"cap": ms_cap, "pre": 370.0, "infer": 0.0, "post": 2.0,
                       "conv": 165.0, "glue": 130.0, "tail": 50.0},
                "dev": "shootlooker-demo", "pose": True, "conf": 0.15, "iou": 0.45,
                "w": IMG, "h": IMG, "src_w": 640, "src_h": 480, "cam_ok": True}

    # 站立：腿近直（膝~180），肘~170（手持球胸前）
    stand = dict(hip_y=330, knee_dx=4, knee_dy=70, ank_dx=4, ank_dy=70,
                 elb_dx=20, elb_dy=18, wr_dx=18, wr_dy=17)
    # 下蹲：膝前顶脚回收（膝~140），肘弯加大（~110）
    crouch = dict(hip_y=356, knee_dx=30, knee_dy=52, ank_dx=-10, ank_dy=56,
                  elb_dx=30, elb_dy=26, wr_dx=-8, wr_dy=26)
    # 举球：肘折最重（前臂上折，肘~60）
    setpose = dict(hip_y=354, knee_dx=30, knee_dy=52, ank_dx=-10, ank_dy=56,
                   elb_dx=30, elb_dy=28, wr_dx=10, wr_dy=-34)
    # 出手：手臂同向共线上举（肘~180），髋回升（高于基线 thr_rise）
    ext = dict(hip_y=316, knee_dx=4, knee_dy=70, ank_dx=4, ank_dy=70,
               elb_dx=16, elb_dy=-12, wr_dx=16, wr_dy=-12)
    seq = [stand, stand, stand,
           crouch, crouch, crouch, setpose, setpose, setpose,
           ext, ext, ext]
    for i, p in enumerate(seq):
        obj = pose(**p, ms_cap=3.5 + i * 0.1)
        st.on_packet(obj, None)
        st.frames_count = i + 1
        st.reanalyze()
    print("DEMO unique=%d accepted=%d rejected=%d" %
          (len(st.frames), st.availability()[1], st.availability()[2]))
    _print_summary(st)
    st.popup_idx = 0 if st.availability()[1] else -1
    st.popup_until = time.time() + 1e9
    canvas = st.render()
    st.out_dir.mkdir(parents=True, exist_ok=True)
    png = st.out_dir / "pose_studio_demo.png"
    if not cv2.imwrite(str(png), canvas):
        print(f"PNG 写入失败: {png}")
        return 1
    print(f"DEMO_PNG {png} size={canvas.shape[1]}x{canvas.shape[0]}")
    if st.headless:
        return 0
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(WIN, canvas)
    except cv2.error as e:
        print(f"无显示环境，跳过窗口: {e}")
        return 0
    print("demo 窗口已打开，按 q/ESC 关闭")
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ShootLooker 实时标注工作台（连板端 pose_live）")
    ap.add_argument("--host", default="192.168.1.100", help="板端 IP")
    ap.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
    ap.add_argument("--replay-jsonl", default="", help="历史 jsonl 回放（同一路径离线验证）")
    ap.add_argument("--replay-speed", type=float, default=1.0, help="回放倍速；0=全速")
    ap.add_argument("--ext-window", type=int, default=9, help="segment_track ext_window（门9d 口径）")
    ap.add_argument("--spl-json", default="", help="SPL 带来源（默认 build/instrument/gate9P_eval.json）")
    ap.add_argument("--out-dir", default="out", help="自动落盘/截图目录")
    ap.add_argument("--demo", action="store_true", help="不连网：12 帧假序列验证分析+渲染")
    ap.add_argument("--smoke-seconds", type=float, default=0.0,
                    help="实时模式 N 秒后自动退出（无人值守冒烟；0=一直跑）")
    ap.add_argument("--record", action="store_true",
                    help="启动即录：out/rec_<时间戳>.avi（标注画面）+ 同名 .jsonl；运行中按 R 也可开关")
    a = ap.parse_args()
    headless = bool(os.environ.get("POSE_STUDIO_HEADLESS"))
    st = Studio(ext_window=a.ext_window, spl_json=a.spl_json, live_out_dir=a.out_dir,
                headless=headless)
    if a.demo:
        return run_demo(st)
    if a.replay_jsonl:
        return run_replay(st, a.replay_jsonl, a.replay_speed)
    if headless:
        print("HEADLESS 只支持 --demo / --replay-jsonl（实时模式需要窗口）")
        return 1
    return st.run_live(a.host, a.port, smoke_seconds=a.smoke_seconds, auto_record=a.record)


if __name__ == "__main__":
    sys.exit(main())
