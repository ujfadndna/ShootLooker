#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""素材离线重放：320×320 模型输入 → PL int8 逐位模拟器 + ORT 尾子图 → 解码 → 板端同 schema JSONL（A2）。

管线复用 scripts/ 的 PlSim / build_tail / pose_tail_run / decode_pose_tracked（与
scripts/render_skeleton.py 完全同一代码路径）。输出一行一帧、与板端 pose_live.cpp
同 schema：boxes 每人 57 个数（xy 0.1 px / conf 0.001 / v 0.02），ms.cap 填模拟耗时、
其余阶段 0，dev="sim-replay"，附 _seq（唯一帧序号）与 _src（源文件名）。重放 JSONL
无重复行（每行 _seq 唯一），接入层的 ms 去重对它是空操作。
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pl_int8_sim import PlSim, build_tail
from pose_sim_eval import decode_pose_tracked, pose_tail_run

from .preprocess import RGB320_BYTES, SRC_H, SRC_W, png480_to_rgb320, yuyv_to_rgb320

DEFAULT_TABLE = "export/pose_int8_layer_table.json"
DEFAULT_PARAMS = "export/pose_int8_params.npz"
DEFAULT_ONNX = "assets/weights/yolov8n-pose.onnx"
DEFAULT_TAIL = "build/pose_tail.onnx"
IMGSZ = 320
IMG_SUFS = (".png", ".jpg", ".jpeg")


def dets_to_rows(dets):
    """decode 出的 det 列表 → 板端 boxes 行（每人 57 个数，conf 降序）。

    行 = [x1, y1, x2, y2, conf, cls=0] + 17×[kx, ky, v]；
    xy 0.1 px、conf 0.001、v 0.02，同板端 snprintf %.1f/%.3f/%.2f。
    """
    rows = []
    for d in sorted(dets, key=lambda d: -float(d["conf"])):
        x1, y1, x2, y2 = d["box"]
        row = [round(float(x1), 1), round(float(y1), 1),
               round(float(x2), 1), round(float(y2), 1),
               round(float(d["conf"]), 3), 0]
        for kx, ky, kv in d["kpts"]:
            row += [round(float(kx), 1), round(float(ky), 1), round(float(kv), 2)]
        rows.append(row)
    return rows


def img320_from_bytes(name, buf):
    """按文件名后缀从字节缓冲解出 (320,320,3) uint8（md5 去重后不再重读文件）。"""
    suf = Path(name).suffix.lower()
    if suf == ".yuyv":
        return yuyv_to_rgb320(buf)
    if suf == ".rgb":
        if len(buf) != RGB320_BYTES:
            raise ValueError(f".rgb 大小 {len(buf)} ≠ {RGB320_BYTES}: {name}")
        return np.frombuffer(buf, np.uint8).reshape(IMGSZ, IMGSZ, 3)
    if suf in IMG_SUFS:
        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"图片解码失败: {name}")
        return png480_to_rgb320(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    raise ValueError(f"不支持的素材后缀 {suf!r}: {name}")


class Replayer:
    """int8 逐位模拟器 + tail 会话，构建一次、逐帧重放。"""

    def __init__(self, table=DEFAULT_TABLE, params=DEFAULT_PARAMS,
                 onnx=DEFAULT_ONNX, tail_out=DEFAULT_TAIL):
        self.sim = PlSim(table, params)
        self.heads = self.sim.t["heads"]
        real = []      # ONNX 真实头张量（kpt 的 xy/v 去后缀后同名，去重）
        for h in self.heads:
            t = h["tensor"].rsplit("#", 1)[0] if h["role"].startswith("kpt") else h["tensor"]
            if t not in real:
                real.append(t)
        self.tail = build_tail(onnx, real, tail_out)

    def run_frame(self, img320, conf=0.25, iou=0.45, seq=None, src=""):
        """一帧 (320,320,3) uint8 → (板端 schema dict, sim_ms)。

        sim_ms = sim.run + pose_tail_run 的墙钟耗时（ms，0.1 精度）；
        解码 conf/iou 与坐标反变换同板端（640×480 原图 px）。
        """
        x = (img320.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        t0 = time.perf_counter()
        self.sim.run(x)
        raw = pose_tail_run(self.tail, self.sim, self.heads)
        sim_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        dets = decode_pose_tracked(raw[None], IMGSZ, SRC_W, SRC_H, conf, iou, nc=1)
        obj = {
            "boxes": dets_to_rows(dets),
            "ms": {"cap": sim_ms, "pre": 0.0, "infer": 0.0, "post": 0.0,
                   "conv": 0.0, "glue": 0.0, "tail": 0.0},
            "dev": "sim-replay",
            "pose": True,
            "conf": float(f"{conf:.2f}"),
            "iou": float(f"{iou:.2f}"),
            "w": IMGSZ, "h": IMGSZ, "src_w": SRC_W, "src_h": SRC_H,
            "cam_ok": True,
            "_seq": seq,
            "_src": src,
        }
        return obj, sim_ms


def replay_files(files, out_jsonl, frames_dir=None, conf=0.25, iou=0.45,
                 progress_every=25, limit=None, replayer=None,
                 table=None, params=None, onnx=None):
    """素材文件列表 → 板端同 schema JSONL（+可选 u%06d.rgb 模型输入帧目录）。

    - 按（文件名, 全路径）排序后按文件内容 md5 去重，保留排序序里的第一份；
    - limit：只处理前 N 个唯一帧（冒烟）；n_input 仍计全部输入文件数；
    - replayer：可注入替身（测试用），默认按 table/params/onnx（None=默认产物）构建一次；
    - 返回 dict(n_input, n_unique, n_person_frames, sim_ms_median)。
    """
    paths = sorted((Path(f) for f in files), key=lambda p: (p.name, str(p)))
    uniq, seen = [], set()
    for p in paths:
        b = p.read_bytes()
        h = hashlib.md5(b).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        uniq.append((p, b))
    if limit is not None:
        uniq = uniq[:limit]

    if replayer is None:
        kw = {}
        if table is not None:
            kw["table"] = table
        if params is not None:
            kw["params"] = params
        if onnx is not None:
            kw["onnx"] = onnx
        replayer = Replayer(**kw)

    outp = Path(out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fdir = Path(frames_dir) if frames_dir else None
    if fdir:
        fdir.mkdir(parents=True, exist_ok=True)

    n_person_frames, sim_ms_all = 0, []
    with outp.open("w", encoding="utf-8", newline="\n") as fh:
        for u, (p, b) in enumerate(uniq):
            img320 = img320_from_bytes(p.name, b)
            obj, sim_ms = replayer.run_frame(img320, conf, iou, seq=u, src=p.name)
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            if fdir:
                (fdir / f"u{u:06d}.rgb").write_bytes(img320.tobytes())
            n_person_frames += bool(obj["boxes"])
            sim_ms_all.append(sim_ms)
            if progress_every and (u + 1) % progress_every == 0:
                print(f"REPLAY u={u} src={p.name} persons={len(obj['boxes'])} sim_ms={sim_ms}",
                      flush=True)
    return dict(n_input=len(paths), n_unique=len(uniq), n_person_frames=n_person_frames,
                sim_ms_median=round(float(np.median(sim_ms_all)), 1) if sim_ms_all else None)
