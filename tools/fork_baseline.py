#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从参考项目 D:/Yolo_Red 复制骨架计划要用的源码 / 位流 / 权重 / 回归产物到 ShootLooker，
并生成 docs/provenance.md（来源 HEAD、每个文件的大小 / sha256 / 修改时间）。

用法:
  python tools\\fork_baseline.py            # 复制 + 生成 provenance
  python tools\\fork_baseline.py --check    # 只校验现有副本与 provenance 里的哈希一致

参考项目只读：本脚本只读它，不写它。重复执行安全（覆盖副本、重写 provenance）。
"""
import argparse
import datetime
import hashlib
import os
import subprocess
import sys
from pathlib import Path

SRC_ROOT = Path(os.environ.get("YOLOR_RED_ROOT", "D:/Yolo_Red"))
DST_ROOT = Path(__file__).resolve().parents[1]

# (来源相对路径, 目的相对路径)
FILES = [
    # 导出 / 量化 / 模拟 / 校验 / 部署辅助脚本
    *[(f"scripts/{n}", f"scripts/{n}") for n in (
        "plq.py", "pl_quant_export.py", "pl_int8_sim.py", "gen_board_blob.py", "gen_pl_full_case.py",
        "gen_engine_vectors.py", "check_pl_full.py", "check_ort_conv.py", "bit_byteswap.py", "decode_ncnn.py",
        "map_eval.py")],
    # m3fd_person 数据 yaml（check_pl_full 用）；标注树走 TREES
    ("data/m3fd_person.yaml", "data/m3fd_person.yaml"),
    # 可见光姿态小基准（52 张 vis 图 + 双教师共识标注 + QC 结果）——COCO 到位前的过渡尺子
    ("data/pose_bench/bench_coco.json", "data/visbench52/bench_coco.json"),
    ("data/pose_bench/qc_flags.json", "data/visbench52/qc_flags.json"),
    ("data/pose_bench/qc_auto_stats.json", "data/visbench52/qc_auto_stats.json"),
    # 板端 C++（引擎编排 / 解码 / 采集 / 预处理统计）与构建
    *[(f"deploy/zynq/{n}", f"deploy/zynq/{n}") for n in (
        "pl_full.h", "pl_full.cpp", "decode.h", "decode.cpp", "v4l2_cap.h", "v4l2_cap.cpp",
        "pl_dma.h", "pl_dma.cpp", "preproc_stats.h", "armv7.toolchain.cmake", "run_native_tests.sh",
        "test_pl_full.cpp", "test_pl_full_native.cpp", "test_decode_native.cpp", "test_pl_dma_native.cpp",
        "test_preproc_stats_native.cpp", "CMakeLists.txt")],
    # 位流部署脚本
    *[(f"deploy/pl/{n}", f"deploy/pl/{n}") for n in ("engine_deploy.sh", "conv_bringup.sh")],
    # HLS 引擎源（只读参考：RTL 冻结不改，但 csim 向量要用）
    *[(f"accel/{n}", f"accel/{n}") for n in (
        "conv_engine.cpp", "pl_requant.h", "tb_engine.cpp", "run_engine.tcl", "engine_driver.c")],
    # 上位机协议与查看器
    *[(f"host/{n}", f"host/{n}") for n in ("protocol.py", "live_view.py")],
    # 位流（R@125，引擎不动就一直在用）
    ("build/backup_R125/bitR_125.bit", "assets/bitstream/engine_R125.bit"),
    # 权重（不改动，但拷过来保证自包含）
    ("yolov8n-pose.pt", "assets/weights/yolov8n-pose.pt"),
    ("yolov8x-pose.pt", "assets/weights/yolov8x-pose.pt"),
    ("build/pose/rtmpose_l_coco.pth", "assets/weights/rtmpose_l_coco.pth"),
    # 回归对照产物（现有 6 头检测网络的引擎输入/期望输出）
    ("build/pl_blob.bin", "assets/regression/pl_blob.bin"),
    ("build/pl_ops.bin", "assets/regression/pl_ops.bin"),
    ("build/engine_vectors.bin", "assets/regression/engine_vectors.bin"),
]


# 目录树整体复制（provenance 里记一行汇总）
TREES = [
    ("build/plfull_case", "assets/regression/plfull_case"),
    ("data/m3fd_person/labels", "data/m3fd_person/labels"),   # check_pl_full 的 GT 标注（小文本）
    ("data/pose_bench/images", "data/visbench52/images"),     # 可见光小基准：红外测试图（基准协议用其框）
    ("data/pose_bench/vis", "data/visbench52/vis"),           # 配准的可见光图（教师输入）
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_all(records, force=False):
    """复制；目的文件已存在且与来源不同 = 我们本地改过它 → 默认跳过（12-02 实锤：重跑 fork 会
    把 pl_quant_export.py 的姿态改造覆盖回检测版）。--force 才允许覆盖。"""
    skipped = []
    for src, dst in records:
        s, d = SRC_ROOT / src, DST_ROOT / dst
        if not s.is_file():
            print("MISS", src)
            continue
        if d.is_file() and not force and sha256(d) != sha256(s):
            skipped.append(dst)
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        with open(s, "rb") as fi, open(d, "wb") as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                fo.write(chunk)
    for d in skipped:
        print("KEEP_LOCAL", d, "（与来源不同，疑似本地改造，未覆盖；--force 可强制）")


def copy_tree(rel_dir, dst_root):
    """目录整体复制（回归用例 plfull_case）。返回 (文件数, 字节数)。"""
    src = SRC_ROOT / rel_dir
    if not src.is_dir():
        print("MISS_DIR", rel_dir)
        return 0, 0
    n = b = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        d = DST_ROOT / dst_root / p.relative_to(src)
        d.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "rb") as fi, open(d, "wb") as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                fo.write(chunk)
        n += 1
        b += p.stat().st_size
    return n, b


def git_head():
    try:
        out = subprocess.run(["git", "-C", str(SRC_ROOT), "log", "-1", "--format=%H %ci %s"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or "(git 不可用)"
    except Exception as exc:  # noqa: BLE001
        return "(git 不可用: %r)" % exc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="只校验副本与 provenance 一致")
    ap.add_argument("--force", action="store_true", help="覆盖本地已修改的副本（默认保留本地改动）")
    a = ap.parse_args()

    if a.check:
        lines = (DST_ROOT / "docs" / "provenance.md").read_text(encoding="utf-8").splitlines()
        bad = 0
        for line in lines:
            if not line.startswith("| `"):
                continue
            if "（目录树）" in line:
                continue
            dst, size, sha, _mt, _src = [c.strip() for c in line.split("|")[1:6]]
            p = DST_ROOT / dst.strip("`")
            if not p.is_file():
                print("CHECK_FAIL 缺失", dst)
                bad += 1
            elif p.stat().st_size != int(size.replace(" ", "")) or sha256(p) != sha:
                print("CHECK_FAIL 哈希", dst)
                bad += 1
        print("PROVENANCE_CHECK", "PASS" if bad == 0 else "FAIL(%d)" % bad)
        return 1 if bad else 0

    records = [(s, d) for s, d in FILES if (SRC_ROOT / s).is_file()]
    copy_all(records, force=a.force)
    tree_stats = [(s, d, *copy_tree(s, d)) for s, d in TREES]

    rows = ["# 来源与完整性（provenance）", "",
            "本仓库的导出链 / 板端驱动 / 位流复制自参考项目 `D:/Yolo_Red`（骨架计划批准时决定：复制一份再改，原仓库不动）。",
            "改动只发生在 ShootLooker 侧；对应原始设计见 `docs/superpowers/plans/2026-12-02-visible-light-skeleton.md`。", "",
            "- 来源仓库 HEAD：`%s`" % git_head(),
            "- 复制时间：%s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "- 复制脚本：`tools/fork_baseline.py`（`--check` 可校验下表哈希）",
            "- 回归用例与标注树：" + "；".join(
                "`%s`（%d 个文件，%d 字节）" % (d, n, b) for s, d, n, b in tree_stats), "",
            "## 文件清单", "",
            "| 目的路径 | 字节 | sha256 | 来源 mtime | 来源 |",
            "|---|---|---|---|---|"]
    for src, dst in records:
        d = DST_ROOT / dst
        s = SRC_ROOT / src
        mt = datetime.datetime.fromtimestamp(s.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        rows.append("| `%s` | %d | %s | %s | `%s` |" % (dst, d.stat().st_size, sha256(d), mt, src))
    for s, d, n, b in tree_stats:
        rows.append("| `%s/`（目录树） | %d | （见各文件，%d 个） | — | `%s` |" % (d, b, n, s))
    (DST_ROOT / "docs" / "provenance.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("FORK_OK files=%d trees=%s -> docs/provenance.md" % (
        len(records), [(d, n) for s, d, n, b in tree_stats]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
