#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E9-v1.5 S2：给部署层表的 concat 段补逐段 requant 参数（ma/ls）——纯元数据增强。

路线 A（部署表数值不动）下让引擎 mode=2 上板的最小改动：每 concat 段按
  m = p.scale / op.so → plq.quantize_multiplier → (ma, ls)
补 ma/ls 两个字段；同 scale+同 zp 段标 0/0（驱动走 memcpy 快路径）。
零量化数值变化：diff 校验断言"除新增 ma/ls 外逐字段一致"。

用法:
  python scripts/patch_desc_ma.py --table export/pose_int8_layer_table.json \
      --out  export/pose_int8_layer_table_ma.json   # 写补丁表（不动部署原件）
  python scripts/patch_desc_ma.py --check \
      --table export/pose_int8_layer_table_ma.json --ref export/pose_int8_layer_table.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plq import quantize_multiplier  # noqa: E402


def patch(table_path, out_path):
    t = json.loads(Path(table_path).read_text(encoding="utf-8"))
    n_parts = 0
    for op in t["ops"]:
        if op.get("op") != "concat":
            continue
        so, zo = float(op["so"]), int(op["zo"])
        for p in op["parts"]:
            same = (float(p["scale"]) == so) and (int(p["zp"]) == zo)
            if same:
                p["ma"], p["ls"] = 0, 0
            else:
                p["ma"], p["ls"] = quantize_multiplier(float(p["scale"]) / so)
            n_parts += 1
    Path(out_path).write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    print(f"PATCHED {out_path} concat_parts={n_parts} (ma/ls 已补；同域段=0/0 memcpy 标记)")
    return 0


def check(patched_path, ref_path):
    t = json.loads(Path(patched_path).read_text(encoding="utf-8"))
    r = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    assert t["ops"] and len(t["ops"]) == len(r["ops"]), "op 数不一致"
    bad = 0
    for i, (op_n, op_r) in enumerate(zip(t["ops"], r["ops"])):
        base = {k: v for k, v in op_n.items() if k not in ("parts",)}
        base_r = {k: v for k, v in op_r.items() if k not in ("parts",)}
        if base != base_r:
            print(f"op{i} 基础字段不一致: {op_n.get('name')}")
            bad += 1
        if op_n.get("op") == "concat":
            for p_n, p_r in zip(op_n["parts"], op_r["parts"]):
                pn = {k: v for k, v in p_n.items() if k not in ("ma", "ls")}
                if pn != p_r:
                    print(f"op{i} part 基础字段不一致: {p_n.get('src')}")
                    bad += 1
                if "ma" not in p_n or "ls" not in p_n:
                    print(f"op{i} part 缺 ma/ls: {p_n.get('src')}")
                    bad += 1
    print(f"PATCH_CHECK bad={bad}（0=通过：仅新增 ma/ls，其余逐字段一致）")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="export/pose_int8_layer_table.json")
    ap.add_argument("--out", default="export/pose_int8_layer_table_ma.json")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ref", default="export/pose_int8_layer_table.json",
                    help="--check 时的参照原件")
    a = ap.parse_args()
    if a.check:
        return check(a.table, a.ref)
    return patch(a.table, a.out)


if __name__ == "__main__":
    sys.exit(main())
