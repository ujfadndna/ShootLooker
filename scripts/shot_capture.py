#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端实况采集：连 pose_live，同拍存 IRYR(JSON) + IRYF(320×320×3 模型输入帧)——门 9 的采集入口。

与 out/live_probe.py（根因探针）的差别：--out/--frames-dir 自定义路径、唯一拍号 _u（ms 变化时
递增；发送线程每 120 ms 重推同一拍 2–3 次，只有首份落帧——该帧即此次推理的输入）、
末行哨兵 SHOT_CAPTURE_DONE。采集后送 scripts/shot_metrics.py check/report（门 9-0/9b/9c/9d）。

用法: python scripts/shot_capture.py --n 200 --out out/shot_1210.jsonl [--frames-dir out/shot_1210_frames]
板端需已跑修复后二进制的 pose_live（默认 192.168.1.100:5000，串口已进 Linux）。
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools/host")
import protocol

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="192.168.1.100")
ap.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
ap.add_argument("--n", type=int, default=200, help="最多接收的 IRYR 行数（含发送重复）")
ap.add_argument("--out", default=None, help="JSONL 输出路径，默认 out/shot_<时间戳>.jsonl")
ap.add_argument("--frames-dir", default=None, help="320×320×3 .rgb 帧目录，默认 <out 同名>_frames")
ap.add_argument("--delay", type=float, default=0.0, help="连接后先等待的秒数（摆姿势用：延时结束后才开始收帧）")
a = ap.parse_args()

ts = time.strftime("%Y%m%d-%H%M%S")
out = Path(a.out) if a.out else Path("out/shot_%s.jsonl" % ts)
fdir = Path(a.frames_dir) if a.frames_dir else out.with_name(out.stem + "_frames")
out.parent.mkdir(parents=True, exist_ok=True)
fdir.mkdir(parents=True, exist_ok=True)

if a.delay > 0:
    print("%d 秒后开始采集（请摆好姿势并保持）..." % int(a.delay))
    time.sleep(a.delay)                 # 延时放在连接前：板端单客户端服务，空闲连接会被掐
sock = socket.create_connection((a.host, a.port), timeout=5)
print("CONNECTED %s:%d，收 %d 行 ..." % (a.host, a.port, a.n))
n = 0
u = -1
prev_key = None
t0 = time.time()
with out.open("w", encoding="utf-8") as jf:
    while n < a.n:
        try:
            obj = protocol.recv_response(sock)
            frame = protocol.recv_frame(sock)
        except (protocol.ProtocolError, socket.timeout) as e:
            print("recv stop:", e)
            break
        key = json.dumps(obj.get("ms"), sort_keys=True)
        first = key != prev_key
        prev_key = key
        if first:
            u += 1
            obj["_u"] = u
            Path(fdir, "u%06d.rgb" % u).write_bytes(frame)   # 只有首份落帧
        jf.write(json.dumps(obj, ensure_ascii=False) + "\n")
        bx = obj.get("boxes", [])
        if bx:
            b = bx[0]
            k = b[6:9]
            print("u=%d box=[%.0f,%.0f,%.0f,%.0f] conf=%.2f nose_v=%.2f" % (u, b[0], b[1], b[2], b[3], b[4], k[2]))
        else:
            print("u=%d (no box)" % u)
        n += 1
print("SHOT_CAPTURE_DONE lines=%d unique=%d jsonl=%s frames=%s elapsed=%.1fs" % (n, u + 1, out, fdir, time.time() - t0))
