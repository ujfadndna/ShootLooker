#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""篮球比赛片段 → FP32 姿态（PC ultralytics）→ 板端 schema JSONL（门 9-P6 数据入口）。

流程：cv2 抽帧（默认降到 ~2.7fps 模拟板端节拍）→ yolov8n-pose FP32（原图分辨率，
keypoint 精度远高于板端 320 输入）→ 全部人转 57 元组行（含每点 v 置信）→
dev="nba-clip" JSONL（主射手由 shot_metrics.ingest.main_track 按框面积和自动选）。
来源：HuggingFace leharris3/basketball-shot-test-dataset（画面为 NBA 版权——仅限内部研究，
数据不入库，不得分发）。末行哨兵: CLIP_REPLAY_DONE。
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def convert_clip(clip_path, out_path, model_path="yolov8n-pose.pt", target_fps=2.7,
                 conf=0.25, iou=0.45, device=None, label=None, model=None):
    from ultralytics import YOLO
    if model is None:
        model = YOLO(model_path)
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise ValueError(f"打不开视频: {clip_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / float(target_fps))))
    ok, frame = cap.read()
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_written = 0
    u = 0
    lines = []
    per = 1000.0 * stride / fps
    name = Path(clip_path).name
    while ok:
        res = model.predict(frame, conf=conf, iou=iou, verbose=False,
                            device=device if device is not None else None)
        r = res[0]
        rows = []
        if r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            kpts = r.keypoints.data.cpu().numpy()          # (n,17,3) x,y,conf 原图像素
            for bi in range(len(boxes)):
                x1, y1, x2, y2 = boxes[bi]
                row = [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1),
                       round(float(y2), 1), round(float(confs[bi]), 3), 0]
                for kj in range(17):
                    kx, ky, kv = kpts[bi, kj]
                    row += [round(float(kx), 1), round(float(ky), 1), round(float(kv), 2)]
                rows.append(row)
        obj = {
            "boxes": rows,
            "ms": {"cap": round(per, 1), "pre": 0.0, "infer": 0.0, "post": 0.0,
                   "conv": 0.0, "glue": 0.0, "tail": 0.0},
            "dev": "nba-clip", "pose": True, "conf": conf, "iou": iou,
            "w": 320, "h": 320, "src_w": src_w, "src_h": src_h, "cam_ok": True,
            "_u": u, "_src": f"{name}#f{u * stride}", "_fps": round(fps / stride, 2),
        }
        if label:
            obj["_label"] = label
        lines.append(json.dumps(obj, ensure_ascii=False))
        n_written += 1
        u += 1
        for _ in range(stride - 1):
            ok, _ = cap.read()
        ok, frame = cap.read()
    cap.release()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_written, src_w, src_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolov8n-pose.pt")
    ap.add_argument("--target-fps", type=float, default=2.7)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--label", default=None, help="make/miss（从路径自动推断，可覆盖）")
    a = ap.parse_args()
    label = a.label
    if label is None:
        pl = str(a.clip).lower()
        label = "make" if "make" in pl else ("miss" if "miss" in pl else None)
    n, w, h = convert_clip(a.clip, a.out, model_path=a.model, target_fps=a.target_fps,
                           conf=a.conf, label=label)
    print(f"CLIP_REPLAY_DONE frames={n} src={w}x{h} out={a.out}")


if __name__ == "__main__":
    main()
