#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可见光骨架实时上位机（工程项 E8）：连板端 `pose_live`（TCP :5000），画 COCO-17 骨架。

协议见 tools/host/protocol.py，板端见 deploy/zynq/pose_live.cpp：
  每个节拍收 IRYR(JSON) + IRYF(320×320 RGB 原始帧，相机实时模式跟在 IRYR 后)。
  JSON.boxes 每框 6+51 数 = [x1,y1,x2,y2,conf,cls, k0x,k0y,k0v, ... k16x,k16y,k16v]，
  坐标一律**源图 640×480 系**（板端 decode 已做 letterbox 逆变换；12-03 实锤修正，
  旧注释误写 320 letterbox 系），框是角点格式（非 xywh）。
  画布 640×640 = 内容 640×480 居中：x 1:1、y +80（与 scripts/render_skeleton.py 同映射）。
用法:
  python tools/host/pose_view.py [--host 192.168.1.100] [--port 5000] [--no-frame]
                           [--record | --save out/pose_view_capture.avi] [--save-jsonl out/seq.jsonl]
  python tools/host/pose_view.py --demo          # 不连网：内置假 JSON + 渐变假帧，验证画骨架
交互: q / ESC 退出；R 开/关录制（out/rec_时间戳.avi + 同名 .jsonl，pose_temporal.py 可直接吃）；断线每 3 s 自动重连；Ctrl+C 干净退出。
无头自检: POSE_VIEW_HEADLESS=1 python tools/host/pose_view.py --demo   # 跳过 imshow，只写 out/pose_view_demo.png
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402

IMG = 320                  # 板端出框与本程序所有坐标的画布尺寸
SCALE = 2                  # 显示/录像放大倍数
WIN = "ShootLooker pose"
RECONNECT_SEC = 3.0        # 断线重连间隔
RECV_TIMEOUT = 5.0         # 单次 recv 阻塞上限（板端 ~8Hz 推送，超时即链路静默）
KPT_V_TH = 0.5             # 关键点可见度门：v>0.5 才画点 / 参与连边
H_FULL, H_TORSO = 192, 64  # 身高门（源图 640×480 系框高 y2-y1；320 系门 96/32 × 2）：
                           # ≥192 全骨架 / 64–192 躯干+四肢主干 / <64 只画框
RECORD_FPS = 8.0           # 录像帧率：板端 usleep(120ms) ≈ 8Hz 下发（pose_live.cpp）

# COCO-17：0鼻 1/2左右眼 3/4左右耳 5/6左右肩 7/8左右肘 9/10左右腕 11/12左右髋 13/14左右膝 15/16左右踝
# 19 条边（YOLO-pose 标准），层级：0=躯干框 1=四肢主干 2=头颈（鼻→双眼→双耳→肩颈近似）
EDGES = [
    (5, 6, 0), (11, 12, 0), (5, 11, 0), (6, 12, 0),         # 躯干框（双肩-双髋）
    (5, 7, 1), (7, 9, 1), (6, 8, 1), (8, 10, 1),            # 双臂
    (11, 13, 1), (13, 15, 1), (12, 14, 1), (14, 16, 1),     # 双腿
    (1, 2, 2), (0, 1, 2), (0, 2, 2), (1, 3, 2), (2, 4, 2),  # 头部（鼻→双眼→双耳）
    (3, 5, 2), (4, 6, 2),                                   # 耳→肩（颈的近似）
]
PALETTE = [  # 多人配色（BGR），按框序号取
    (0, 255, 0), (0, 170, 255), (60, 60, 255), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (0, 120, 255), (180, 255, 180),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_person(box):
    """boxes 里的一框 → dict(x1/y1/x2/y2/conf/kpts)；6+51 数不全则丢弃（协议容错）。"""
    if not isinstance(box, (list, tuple)) or len(box) < 6 + 17 * 3:
        return None
    return {
        "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
        "conf": float(box[4]),
        "kpts": [[float(box[6 + 3 * k]), float(box[7 + 3 * k]), float(box[8 + 3 * k])] for k in range(17)],
    }


def put_label(img, text, org, color):
    """带黑描边的 ASCII 叠字（cv2.putText 出不了中文，叠加信息全用英文）。"""
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), FONT, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, 0.55, color, 1, cv2.LINE_AA)


def draw_person(img, p, color, idx):
    """一个人：框 + 按框高分层的骨架。源 640×480 坐标 → 640×640 画布（x 1:1、y +80）。"""
    def sx(v):
        return int(round(v))

    def sy(v):
        return int(round(v)) + 80

    x1, y1, x2, y2 = sx(p["x1"]), sy(p["y1"]), sx(p["x2"]), sy(p["y2"])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    put_label(img, f"P{idx} {p['conf']:.2f}", (x1 + 2, max(14, y1 - 6)), color)
    box_h = p["y2"] - p["y1"]
    if box_h < H_TORSO:
        return  # 太小：只画框
    max_tier = 2 if box_h >= H_FULL else 1
    kpts = p["kpts"]
    for a, b, tier in EDGES:
        if tier > max_tier:
            continue
        ka, kb = kpts[a], kpts[b]
        if ka[2] > KPT_V_TH and kb[2] > KPT_V_TH:  # 边两端点都要 v>0.5 才画
            cv2.line(img, (sx(ka[0]), sy(ka[1])), (sx(kb[0]), sy(kb[1])), color, 2, cv2.LINE_AA)
    dot_from = 0 if max_tier == 2 else 5  # 中框档：五官点不画，只留躯干/四肢关节
    for k in range(dot_from, 17):
        x, y, v = kpts[k]
        if v > KPT_V_TH:
            cv2.circle(img, (sx(x), sy(y)), 3, color, -1, cv2.LINE_AA)


def draw_compass(img, persons):
    """导航式方向指示器：罗盘(N/E/S/W) + 红针 = 最高置信人的"髋中点→鼻"头朝向。
    摄像头转正（人正常站立）时红针指北；歪 90° 红针横躺——用于物理对准相机方向。"""
    cx, cy, R = img.shape[1] - 86, 90, 38
    cv2.circle(img, (cx, cy), R, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.line(img, (cx - R + 6, cy), (cx + R - 6, cy), (170, 170, 170), 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - R + 6), (cx, cy + R - 6), (170, 170, 170), 1, cv2.LINE_AA)
    for dx, dy, lab in ((0, -1, "N"), (1, 0, "E"), (0, 1, "S"), (-1, 0, "W")):
        px, py = cx + int(dx * (R + 14)), cy + int(dy * (R + 14))
        (tw, th), _ = cv2.getTextSize(lab, FONT, 0.5, 1)
        put_label(img, lab, (px - tw // 2, py + th // 2), (0, 0, 255) if lab == "N" else (200, 200, 200))

    def sx(v):
        return int(round(v))

    def sy(v):
        return int(round(v)) + 80

    cand = None
    for p in persons:
        k = p["kpts"]
        if k[0][2] > KPT_V_TH and k[11][2] > KPT_V_TH and k[12][2] > KPT_V_TH:
            if cand is None or p["conf"] > cand["conf"]:
                cand = p
    if cand is None:
        put_label(img, "NO SIG", (cx - R - 6, cy + R + 26), (160, 160, 160))
        return
    k = cand["kpts"]
    hx, hy = sx(k[0][0]), sy(k[0][1])                          # 鼻（头）
    bxx, bxy = sx((k[11][0] + k[12][0]) / 2), sy((k[11][1] + k[12][1]) / 2)  # 双髋中点
    vx, vy = hx - bxx, hy - bxy
    if abs(vx) + abs(vy) < 3:
        put_label(img, "HEAD --", (cx - R - 6, cy + R + 26), (160, 160, 160))
        return
    ang = math.degrees(math.atan2(vx, -vy))                  # 0 = 画面上方(北)，顺时针为正
    a = math.radians(ang)
    ex, ey = cx + int(round(math.sin(a) * R * 0.85)), cy - int(round(math.cos(a) * R * 0.85))
    cv2.arrowedLine(img, (cx, cy), (ex, ey), (0, 0, 255), 3, cv2.LINE_AA, 0, 0.3)
    put_label(img, f"HEAD {ang:.0f}", (cx - R - 6, cy + R + 26), (0, 0, 255))


def render(obj, frame_bytes, frames, fps, e2e_ms):
    """IRYR + IRYF → BGR 画布（640×640）：帧/黑底 + 骨架 + 左上节奏 + 右下帧号。"""
    if frame_bytes and len(frame_bytes) == IMG * IMG * 3:
        rgb = np.frombuffer(frame_bytes, np.uint8).reshape(IMG, IMG, 3)
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        canvas = np.zeros((IMG, IMG, 3), np.uint8)  # --no-frame / 帧缺失：黑底画骨架
    canvas = cv2.resize(canvas, (IMG * SCALE, IMG * SCALE), interpolation=cv2.INTER_NEAREST)
    persons = [p for p in (parse_person(b) for b in obj.get("boxes", [])) if p]
    for i, p in enumerate(persons):
        draw_person(canvas, p, PALETTE[i % len(PALETTE)], i)
    draw_compass(canvas, persons)
    fps_txt = f"{fps:.1f}" if fps else "--"
    put_label(canvas, f"recv {fps_txt} FPS | e2e {e2e_ms:.0f} ms", (8, 22), (0, 255, 0))
    num = f"#{frames}"
    (tw, _), _ = cv2.getTextSize(num, FONT, 0.55, 1)
    put_label(canvas, num, (canvas.shape[1] - tw - 10, canvas.shape[0] - 10), (0, 255, 0))
    return canvas


# ---------------- demo：不连网的假数据 ----------------

def _kpts(pairs, v):
    """[(x,y),...] → 线上口径的 51 数（x,y,v ×17）。"""
    flat = []
    for x, y in pairs:
        flat += [x, y, v]
    return flat


def demo_json():
    """三人假包：大框(全骨架)/中框(躯干+四肢主干)/小框(只画框)，覆盖三档身高门。
    坐标口径与板端一致 = 源图 640×480 系（假 kpt 由 320 系模板 ×2 放大）。字段名与 pose_live.cpp 一致。"""
    big = [120, 40, 320, 440, 0.91, 0] + _kpts(
        [(210, 80), (194, 72), (226, 72), (184, 80), (236, 80),
         (170, 124), (250, 124), (144, 190), (276, 190), (132, 252), (288, 252),
         (180, 260), (240, 260), (176, 344), (244, 344), (172, 424), (248, 424)], 0.92)
    mid = [380, 240, 480, 400, 0.74, 0] + _kpts(
        [(430, 252), (422, 248), (438, 248), (416, 252), (444, 252),
         (396, 276), (464, 276), (388, 316), (472, 316), (384, 356), (476, 356),
         (412, 324), (448, 324), (408, 364), (452, 364), (404, 392), (456, 392)], 0.70)
    small = [500, 120, 556, 172, 0.55, 0] + [0.0] * 51
    return {
        "boxes": [big, mid, small],
        "ms": {"cap": 1.2, "pre": 18.4, "infer": 0.0, "post": 2.2, "conv": 12.5, "glue": 3.2, "tail": 2.7},
        "dev": "shootlooker-demo", "pose": True, "conf": 0.25, "iou": 0.45,
        "w": IMG, "h": IMG, "src_w": 640, "src_h": 480, "cam_ok": True,
    }


def demo_frame_bytes():
    """渐变假帧：与板端 letterbox 同构（内容 320×240 居中，上下各 40 行填 114）。"""
    yy, xx = np.mgrid[40:280, 0:320]
    g = yy * 0.5 + xx * 0.35
    content = np.stack([np.clip(g * 0.8 + 40, 0, 255),
                        np.clip(240 - g * 0.5, 0, 255),
                        np.clip(g * 0.45 + 90, 0, 255)], axis=-1).astype(np.uint8)
    img = np.full((IMG, IMG, 3), 114, np.uint8)
    img[40:280] = content
    return img.tobytes()  # 线上口径是 RGB，这里构造即 RGB


def run_demo(headless):
    obj = demo_json()
    ms = obj["ms"]
    e2e = sum(float(ms.get(k, 0.0)) for k in ("cap", "pre", "infer", "post"))
    canvas = render(obj, demo_frame_bytes(), frames=42, fps=8.0, e2e_ms=e2e)
    Path("out").mkdir(parents=True, exist_ok=True)
    png = Path("out") / "pose_view_demo.png"
    if not cv2.imwrite(str(png), canvas):
        print(f"PNG 写入失败: {png}")
        return 1
    print(f"DEMO_PNG {png} size={canvas.shape[1]}x{canvas.shape[0]}")
    if headless:
        print("HEADLESS 跳过 imshow")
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


# ---------------- 实时模式：连板端 ----------------

class PoseView:
    """连板端 pose_live：收 IRYR+IRYF、渲染、录像；断线 3 s 重连。"""

    def __init__(self, host, port, no_frame=False, save="", save_jsonl="", auto_record=False, save_frames=""):
        self.host, self.port = host, port
        self.no_frame = no_frame
        self.save_frames = save_frames
        if save_frames:
            Path(save_frames).mkdir(parents=True, exist_ok=True)
        self.save = save          # 旧语义：固定路径、启动即录
        self.save_jsonl = save_jsonl
        self.jsonl = None
        if save_jsonl:
            Path(save_jsonl).parent.mkdir(parents=True, exist_ok=True)
            self.jsonl = open(save_jsonl, "a", encoding="utf-8")
        # R 键录制会话状态（rec_*）：时间戳命名 avi + 同名 jsonl 成对开关
        self.recording = False
        self.rec_writer = None
        self.rec_jsonl = None
        self.rec_stem = ""
        self.rec_t0 = 0.0
        self.sock = None
        self.writer = None
        self.frames = 0
        self.recv_ts = deque(maxlen=32)  # 收包节奏（滑窗 FPS）
        if auto_record:
            self._rec_open(time.strftime("out/rec_%Y%m%d-%H%M%S"))

    def connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=RECV_TIMEOUT)

    def recv_one(self):
        """IRYR 必收；IRYF 也必收（板端每拍都发，跳读会串流），--no-frame 时只是不拿去画。"""
        obj = protocol.recv_response(self.sock)
        frame = None
        try:
            frame = protocol.recv_frame(self.sock)
        except protocol.ProtocolError:
            pass  # 帧缺失不致命：黑底画骨架
        return obj, frame

    def fps(self):
        ts = self.recv_ts
        if len(ts) < 2 or ts[-1] - ts[0] <= 0:
            return 0.0
        return (len(ts) - 1) / (ts[-1] - ts[0])

    def _rec_open(self, stem):
        """开一段 R 键录制会话：stem.avi（MJPG）+ stem.jsonl（IRYR 逐帧）。"""
        Path(stem).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self.rec_writer = cv2.VideoWriter(stem + ".avi", fourcc, RECORD_FPS, (IMG * SCALE, IMG * SCALE))
        if not self.rec_writer.isOpened():
            print(f"VideoWriter 打开失败，放弃录像: {stem}.avi")
            self.rec_writer = None
            return False
        self.rec_jsonl = open(stem + ".jsonl", "a", encoding="utf-8")
        self.rec_stem = stem
        self.rec_t0 = time.time()
        self.recording = True
        print(f"RECORDING {stem}.avi @{RECORD_FPS:.0f}fps（同名 .jsonl 同步）")
        return True

    def _rec_close(self):
        if self.rec_writer is not None:
            self.rec_writer.release()
            print(f"SAVED {self.rec_stem}.avi")
        if self.rec_jsonl is not None:
            self.rec_jsonl.close()
            print(f"SAVED {self.rec_stem}.jsonl")
        self.rec_writer = None
        self.rec_jsonl = None
        self.recording = False

    def _toggle_record(self):
        if self.recording:
            self._rec_close()
        else:
            self._rec_open(time.strftime("out/rec_%Y%m%d-%H%M%S"))

    def _record(self, canvas):
        """R 键会话写帧（rec_*）；兼容旧 --save 固定路径、启动即录。"""
        if self.recording:
            if self.rec_writer is not None:
                self.rec_writer.write(canvas)
            return
        if self.writer is None and self.save:
            Path(self.save).parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*("MJPG" if Path(self.save).suffix.lower() == ".avi" else "mp4v"))
            self.writer = cv2.VideoWriter(self.save, fourcc, RECORD_FPS, (canvas.shape[1], canvas.shape[0]))
            if not self.writer.isOpened():
                print(f"VideoWriter 打开失败，放弃录像: {self.save}")
                self.writer.release()
                self.writer, self.save = None, ""
                return
            print(f"RECORDING {self.save} @{RECORD_FPS:.0f}fps")
        if self.writer is not None:
            self.writer.write(canvas)

    def _quit_key(self, delay):
        key = cv2.waitKey(delay) & 0xFF
        return key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1

    def _serve(self):
        """连接存活期的收包-渲染循环。返回 False 表示用户要退出。"""
        while True:
            try:
                obj, frame = self.recv_one()
            except socket.timeout:
                if self._quit_key(30):  # 板端静默也让窗口保持响应
                    return False
                continue
            self.frames += 1
            self.recv_ts.append(time.time())
            if self.save_frames and frame and self.frames % 10 == 0:
                Path(self.save_frames, f"f{self.frames:05d}.rgb").write_bytes(frame)  # 原始模型输入帧
            if self.jsonl:
                self.jsonl.write(json.dumps(obj, ensure_ascii=False) + "\n")
            if self.rec_jsonl:
                self.rec_jsonl.write(json.dumps(obj, ensure_ascii=False) + "\n")
            ms = obj.get("ms", {})
            e2e = sum(float(ms.get(k, 0.0)) for k in ("cap", "pre", "infer", "post"))  # 板端整帧节奏
            canvas = render(obj, None if self.no_frame else frame, self.frames, self.fps(), e2e)
            self._record(canvas)
            if self.recording:
                dur = time.time() - self.rec_t0
                cv2.circle(canvas, (24, 52), 7, (0, 0, 255), -1, cv2.LINE_AA)
                put_label(canvas, f"REC {dur:.1f}s", (38, 58), (0, 0, 255))
            cv2.imshow(WIN, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key in (ord("r"), ord("R")):
                self._toggle_record()

    def _nap(self):
        """重连间隔；窗口若被关掉立刻返回要退出。"""
        end = time.time() + RECONNECT_SEC
        while time.time() < end:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                return True
            cv2.waitKey(50)
        return False

    def _close_sock(self):
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _cleanup(self):
        self._close_sock()
        if self.recording or self.rec_writer is not None:
            self._rec_close()
        if self.writer is not None:
            self.writer.release()
            print(f"SAVED {self.save}")
        if self.jsonl is not None:
            self.jsonl.close()
            print(f"SAVED {self.save_jsonl}")
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def run(self):
        print(f"CONNECTING {self.host}:{self.port} ...")
        try:
            try:
                cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
            except cv2.error as e:
                print(f"窗口创建失败（无显示环境？可跑 --demo）: {e}")
                return 1
            while True:
                try:
                    self.connect()
                except OSError as e:
                    print(f"CONNECT_FAIL {e} —— {RECONNECT_SEC:.0f}s 后重试（Ctrl+C 退出）")
                    if self._nap():
                        break
                    continue
                print(f"CONNECTED {self.host}:{self.port}")
                try:
                    if not self._serve():
                        break
                except (protocol.ProtocolError, OSError) as e:
                    print(f"DISCONNECTED {e} —— {RECONNECT_SEC:.0f}s 后重连（Ctrl+C 退出）")
                finally:
                    self._close_sock()
                    self.recv_ts.clear()
                if self._nap():
                    break
        except KeyboardInterrupt:
            print("\nCtrl+C，退出")
        finally:
            self._cleanup()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ShootLooker 可见光骨架实时查看器（连板端 pose_live）")
    ap.add_argument("--host", default="192.168.1.100", help="板端 IP")
    ap.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
    ap.add_argument("--no-frame", action="store_true", help="不画 IRYF 帧，骨架画在黑底 320×320（仍收帧保持流同步）")
    ap.add_argument("--save", default="", help="录像路径（.avi→MJPG / 其他→mp4v），如 out/pose_view_capture.avi；启动即录")
    ap.add_argument("--record", action="store_true", help="启动即录，时间戳命名 out/rec_*.avi + 同名 .jsonl；运行中按 R 也可开关")
    ap.add_argument("--save-jsonl", default="", help="逐帧 IRYR JSON 落盘（scripts/pose_temporal.py 的输入），如 out/seq.jsonl")
    ap.add_argument("--save-frames", default="", help="把板端送进模型的原始 IRYF 帧(320×320 RGB)落盘到目录（每 10 帧 1 帧，诊断用）")
    ap.add_argument("--demo", action="store_true", help="不连网，用内置假数据验证画骨架")
    a = ap.parse_args()
    if a.demo:
        return run_demo(headless=bool(os.environ.get("POSE_VIEW_HEADLESS")))
    return PoseView(a.host, a.port, no_frame=a.no_frame, save=a.save, save_jsonl=a.save_jsonl,
                   auto_record=a.record, save_frames=a.save_frames).run()


if __name__ == "__main__":
    sys.exit(main())
