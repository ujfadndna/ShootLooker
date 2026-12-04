#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E9-v1.5 L3：描述符镜像生成器（docs/design/pl_desc_spec.md §3 的实现）。

从 export/pose_int8_layer_table.json 生成 pl_desc.bin：
  头（16B）= magic "PLD1" + n_ops(u32) + image_words=64(u32) + arena_base(u32)
  每_op（256B）= 64×u32 寄存器镜像，image[i] → 引擎寄存器 0x10+4i。
覆盖 conv（mode 0，用词 0..44）与 add（mode 1，用词 0..60）；concat/maxpool/resize 的
硬件 mode 落地（S2）后在此扩展。glue 三类在硬件 mode 存在前仍由 ARM pl_full 处理。

数值口径与 deploy/zynq/pl_full.cpp conv() 逐位一致：
  in_a  = arena_base + act_base + tens[src].addr + src_ch_off·tens[src].pstride
  out_a = arena_base + act_base + tens[dst].addr
  acc_a = arena_base + act_base + acc_off            （acc_mode≠0 时）
  wp    = arena_base                                  （blob 基址，全帧常量）
  p_off = param_blob_off + convs.param_off
  L3 常量（rpb/pblk/lw/sRn/plane_words/cinnw/resident/P/ST/STin）公式见 engine_v15_spec.md，
  与 pl_full.cpp 写入口同式；IN_MAX/PB_MAX 必须与 conv_engine.cpp #define 一致。

用法: python scripts/gen_desc.py [--table export/pose_int8_layer_table.json] [--out build/pl_desc.bin]
      python scripts/gen_desc.py --check    # 与层表交叉校验（断言地址/域一致），不写文件
"""
import argparse
import json
import struct
import sys
from pathlib import Path

ARENA_BASE_DEFAULT = 0x3F000000
IN_MAX = 57344          # 必须与 accel/conv_engine.cpp #define IN_MAX 一致
PB_MAX = 192            # 必须与 accel/conv_engine.cpp #define PB_MAX 一致
IMAGE_WORDS = 84        # 84×u32 = 336B/op；标量 8 字节距 → 偶数字；最大已用 0x150 → 字 80
REG_BASE = 0x10
MAX_USED_WORD = 60      # zo@0x100 → (0x100-0x10)/4 = 60
OP_CONV, OP_ADD = 0, 1


def word_for(reg_offset):
    """寄存器偏移 → 镜像字下标。"""
    w = (reg_offset - REG_BASE) // 4
    assert 0 <= w < IMAGE_WORDS and (reg_offset - REG_BASE) % 4 == 0, f"reg 0x{reg_offset:x} 越界"
    return w


def build_image(table, op, convs, tensors):
    """一条 op → 64 字镜像（未用字=0）。返回 (image_words, meta)。"""
    img = [0] * IMAGE_WORDS
    kind = op["op"]

    def put(reg, val):
        img[word_for(reg)] = val & 0xFFFFFFFF

    def put64(reg_hi, val):
        # 64 位指针：低字放 reg，高字（reg+4B 处的奇数字）恒 0——arena 在 32 位物理空间
        assert 0 <= val < (1 << 32), f"指针超 32 位: {hex(val)}"
        img[word_for(reg_hi)] = val & 0xFFFFFFFF
        img[word_for(reg_hi) + 1] = 0

    act = table["act_base"]
    arena = table.get("arena_base", ARENA_BASE_DEFAULT)
    if kind == "conv":
        c = convs[op["param"]]
        src = c["src"]
        dst = c["dst"]
        out_t = c.get("out", dst)
        ts = tensors[src]
        td = tensors[out_t]
        in_a = arena + act + ts["addr"] + c.get("src_ch_off", 0) * ts["pstride"]
        out_a = arena + act + td["addr"]
        acc_off = c.get("acc_off", 0)
        acc_a = arena + act + acc_off if c.get("acc_mode", 0) else 0
        # 交叉校验：普通 conv 的层表 in_addr 应与公式一致；kpt 拆分记录（src_ch_off>0）的
        # 层表 in_addr 是导出器信息字段（不含 src_ch_off 项），与运行时口径天然不同 → 仅警告
        if "in_addr" in c and c.get("src_ch_off", 0) == 0:
            expect = ts["addr"]
            assert c["in_addr"] == expect, f"{c['name']}: in_addr {c['in_addr']} != {expect}"
        # 标量寄存器（8 字节一对，偶数字）
        put(0x40, c.get("acc_mode", 0))
        put(0x48, c["cin"]);  put(0x50, c["cout"])
        put(0x58, c["hin"]);  put(0x60, c["win"])
        put(0x68, c["hout"]); put(0x70, c["wout"])
        put(0x78, c["k"]);    put(0x80, c["stride"])
        put(0x88, c["pad"]);  put(0x90, c["oc_tiles"])
        put(0x98, 1 if c["has_silu"] else 0)
        put(0xa0, c["z_in"] & 0xFF);  put(0xa8, c["z_mid"] & 0xFF);  put(0xb0, c["z_out"] & 0xFF)
        put(0xb8, c["w_off"] >> 5)   # 引擎按 256 位字索引 wp：w_off>>5（同 pl_full L303 语义前的整除）
        # 注意：pl_full.cpp L303 直接写 p.w_off（字节偏移），引擎内部 wp[w_off/32+…]。镜像存字节偏移。
        img[word_for(0xb8)] = c["w_off"] & 0xFFFFFFFF
        put(0xc0, table["param_blob_off"] + c["param_off"])
        put(0xc8, OP_CONV)
        # L3 形状常量（与 pl_full.cpp conv() 同公式）
        rsi = (c["win"] + 31) & ~31
        rso = (c["wout"] + 31) & ~31
        P = c["hout"] * c["wout"]
        ST = c["hout"] * rso
        stin = c["hin"] * rsi
        rpb = PB_MAX // c["wout"]
        alt = IN_MAX // (c["cin"] * rsi)
        rpb = max(1, min(rpb, alt))
        if c["k"] == 3:
            rpb = 1
        put(0x108, P);              put(0x110, ST)
        put(0x118, stin);           put(0x120, rpb)
        put(0x128, rpb * c["wout"])
        put(0x130, (rpb * rsi) >> 5)
        put(0x138, c["stride"] * (rsi >> 5))
        put(0x140, c["hin"] * (rsi >> 5))
        put(0x148, c["cin"] * (rsi >> 5))
        put(0x150, 1 if c["cin"] * stin <= IN_MAX else 0)
        put64(0x10, in_a)
        put64(0x1c, arena)          # wp = blob 基址
        put64(0x28, out_a)
        if c.get("acc_mode", 0):
            put64(0x34, acc_a)
        meta = dict(op="conv", name=c["name"], mode=0)
    elif kind == "add":
        # add 记录自带 a_addr/b_addr/out_addr（arena 相对）与 ma/mb/ls/za/zb/zo
        nwords = int(op["n"] / 32)
        put(0xc8, OP_ADD)
        put(0xd0, nwords)
        put(0xd8, op["za"] & 0xFF); put(0xe0, op["zb"] & 0xFF)
        put(0xe8, op["ma"]); put(0xf0, op["mb"]); put(0xf8, op["ls"])
        put(0x100, op["zo"] & 0xFF)
        put64(0x10, arena + act + op["a_addr"])
        put64(0x1c, arena + act + op["b_addr"])
        put64(0x28, arena + act + op["out_addr"])
        meta = dict(op="add", name=op.get("name", ""), mode=1)
    else:
        # concat/maxpool/resize：硬件 mode 落地（S2）前由 ARM 处理，desc 不生成
        return None, None
    return img, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="export/pose_int8_layer_table.json")
    ap.add_argument("--out", default="build/pl_desc.bin")
    ap.add_argument("--check", action="store_true", help="只交叉校验，不写 bin")
    a = ap.parse_args()

    table = json.loads(Path(a.table).read_text(encoding="utf-8"))
    convs = table["convs"]
    tensors = table["tensors"]
    ops = table["ops"]

    images, metas = [], []
    skipped = 0
    for op in ops:
        img, meta = build_image(table, op, convs, tensors)
        if img is None:
            skipped += 1
            continue
        images.append(img)
        metas.append(meta)

    used_words = max((max(i for i, w in enumerate(img) if w) for img in images), default=0) + 1
    assert used_words <= IMAGE_WORDS, f"镜像越界 {used_words}"
    print(f"DESC_OPS={len(images)} skipped_arm_glue={skipped} "
          f"max_used_word={used_words} (image_words={IMAGE_WORDS})")

    if a.check:
        print("CHECK_ONLY_OK")
        return 0

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"PLD1")
        f.write(struct.pack("<III", len(images), IMAGE_WORDS,
                            table.get("arena_base", ARENA_BASE_DEFAULT)))
        for img in images:
            for w in img:
                f.write(struct.pack("<I", w & 0xFFFFFFFF))
    print(f"DESC_WRITTEN {out} ops={len(images)} bytes={16 + 256 * len(images)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
