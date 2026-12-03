#!/usr/bin/env python3
"""比对板端 PlFull 输出与模拟器 golden：逐位一致性 + 解码后 mAP。

板端 out0 与模拟器同口径（fp32 尾部），差异只应来自 ARM 侧 expf/rintf 与 numpy 的浮点尾数，
量级应在 1e-4 以下；若出现整数码级差异说明编排/布局有 bug。

mAP 评审标注按用例类型取：
  - 检测用例（out0 第 1 维 5 行）：data/m3fd_person.yaml 的 YOLO 标签；
  - 姿态用例（56 行）：--bench 的 COCO 标注（visbench52，person bbox）。
    12-03 前姿态用例也误用 m3fd 标签 → 图片对不上、两边 mAP 恒 0（主判据是 out0 门，不受影响）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_ncnn import decode, decode_pose
from map_eval import evaluate_mAP50


def load_bench_gts(path):
    """COCO 标注 → {file_name: [[cls, cx, cy, w, h](YOLO 归一化), ...]}，供 evaluate_mAP50 用。"""
    b = json.loads(Path(path).read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in b["images"]}
    gts = {}
    for a in b["annotations"]:
        im = imgs[a["image_id"]]
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        gts.setdefault(im["file_name"], []).append(
            [0.0, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H])
    return gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="build/plfull_case")
    ap.add_argument("--board", default="build/plfull_board")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default="")
    ap.add_argument("--bench", default="data/visbench52/bench_coco.json",
                    help="姿态用例（56 行 out0）的 COCO 标注；检测用例不受影响")
    args = ap.parse_args()
    case, board = Path(args.case), Path(args.board)
    man = (case / "manifest.txt").read_text(encoding="utf-8").splitlines()
    diffs, exact, missing = [], 0, 0
    pb, pg, sizes, pose_stems = {}, {}, {}, set()
    bench_gts = None
    import yaml
    cfg = yaml.safe_load(Path("data/m3fd_person.yaml").read_text(encoding="utf-8"))
    lbl = Path(cfg["path"]) / "images/test"
    lbl = Path(str(lbl).replace("images", "labels"))
    for line in man:
        if not line.strip():
            continue
        stem, W, H = line.split()
        W, H = int(W), int(H)
        gp = case / (stem + ".out0.npy")
        bp = board / (stem + ".out0.bin")
        if not bp.exists():
            missing += 1
            continue
        g = np.load(gp)
        b = np.fromfile(bp, dtype=np.float32).reshape(g.shape)
        d = float(np.abs(g - b).max())
        diffs.append(d)
        if np.array_equal(g, b):
            exact += 1
        dec = decode_pose if g.shape[1] == 56 else decode   # 姿态 out0 = 4 框 + 1 类 + 51 关键点（通道维）
        if g.shape[1] == 56:
            pose_stems.add(stem)
            if bench_gts is None:
                bench_gts = load_bench_gts(args.bench)
        pb[stem] = dec(b, imgsz=args.imgsz, orig_w=W, orig_h=H, conf=args.conf, nc=1)
        pg[stem] = dec(g, imgsz=args.imgsz, orig_w=W, orig_h=H, conf=args.conf, nc=1)
        sizes[stem] = (W, H)
    gts = {}
    for stem in pg:
        if stem in pose_stems:
            # 姿态：bench_coco.json 按原图文件名（case stem 去掉序号前缀）
            fname = stem.split("_", 1)[1] + ".png"
            gts[stem] = bench_gts.get(fname, [])
        else:
            lp = lbl / (stem + ".txt")
            gts[stem] = [[float(v) for v in l.split()] for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
    mb, _ = evaluate_mAP50(pb, gts, sizes, 1) if pg else (0.0, {})
    mg, _ = evaluate_mAP50(pg, gts, sizes, 1) if pg else (0.0, {})
    res = {"cases": len(diffs), "missing": missing, "bit_exact": exact,
           "out0_max_abs_diff": round(max(diffs), 8) if diffs else None,
           "board_mAP50": round(mb, 4), "sim_mAP50": round(mg, 4),
           "gate_bit_exact_or_lt_1e3": "PASS" if diffs and max(diffs) < 1e-3 else "FAIL"}
    print("RESULT " + json.dumps(res, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if res["gate_bit_exact_or_lt_1e3"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
