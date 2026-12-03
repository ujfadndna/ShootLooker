#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E5 实机校准一键采集：板端相机裸流直送 PC → 拆帧转 PNG → 生成校准 yaml。

用法:
  python tools/calib_capture.py [--frames 600] [--out data/calib_live]

流程:
  1. 安全前置：杀板端 pose_live（释放相机）→ 验活；验活失败 = 板子被挂死 → 中止并提示 JTAG 恢复
     （今日实测：kill -9 相机流中的 pose_live 有挂板风险，必须验活后再继续）
  2. 检查 5000 端口无残留 ESTABLISHED（防 viewer 孤儿占用）
  3. 板上 v4l2-ctl YUYV 640×480 裸流经 ssh 直写 PC（out/calib_live.raw，不占板端 tmpfs）
     YUYV 640×480 = docs 验证过的安全模式（带宽 18.4 MB/s < 20 上限）
  4. PC 拆帧（614400 B/帧）→ cv2 YUYV2BGR → data/calib_live/images/%04d.png
  5. 生成 data/pose_calib_live.yaml（与 pose_calib_vis.yaml 同构）+ 抽首/中/尾 3 帧 PNG 供目检

采集期间用户动作脚本（多样性决定校准质量）:
  正面站立 10s → 左右侧身各 8s → 前后走动 8s → 抬手/坐下起立 8s（共 ~35s）
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bssh  # noqa: E402

FRAME_BYTES = 640 * 480 * 2   # YUYV


def board_kill_pose_live():
    """杀板端 pose_live 并验活。返回 True=板子存活可继续；False=板子挂死需 JTAG 恢复。"""
    bssh.run("kill -9 $(pidof pose_live) 2>/dev/null", timeout=30)
    time.sleep(2)
    proc = bssh.run("true", timeout=20)
    return proc.returncode == 0


def pc_kill_viewers():
    """杀 PC 侧所有 pose_view 实例（防重连抢占 pose_live 单客户端位）。"""
    import subprocess
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
                    "Where-Object {$_.CommandLine -like '*pose_view*'} | "
                    "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"], capture_output=True)


def board_check_port_clean():
    proc = bssh.run("netstat -tn 2>/dev/null | grep ':5000' | grep ESTAB | head -2", timeout=20,
                    stdout=None)
    out = proc.stdout.decode("utf-8", "replace") if proc.stdout else ""
    return out.strip() == ""


def board_capture(frames, raw_path, timeout):
    cmd = ("cd /root/shootlooker && v4l2-ctl -d /dev/video0 "
           "--set-fmt-video=width=640,height=480,pixelformat=YUYV "
           f"--stream-mmap --stream-skip=10 --stream-count={frames} --stream-to=-")
    fh = open(raw_path, "wb")
    try:
        proc = bssh.run(cmd, stdout=fh, timeout=timeout)
        return proc.returncode == 0
    finally:
        fh.close()


def split_and_convert(raw_path, out_dir, expect_frames):
    raw = Path(raw_path).read_bytes()
    n = len(raw) // FRAME_BYTES
    imgs_dir = Path(out_dir) / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i in range(n):
        f = np.frombuffer(raw[i * FRAME_BYTES:(i + 1) * FRAME_BYTES], np.uint8).reshape(480, 640, 2)
        bgr = cv2.cvtColor(f, cv2.COLOR_YUV2BGR_YUYV)
        cv2.imwrite(str(imgs_dir / f"{i:04d}.png"), bgr)
        saved += 1
    return n, saved


def write_yaml(out_dir):
    yaml_path = Path("data/pose_calib_live.yaml")
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    rel = Path(out_dir).as_posix()
    yaml_path.write_text(
        f"path: {rel}\ntrain: images\nval: images\ntest: images\nnc: 1\nnames: [person]\n",
        encoding="utf-8")
    return yaml_path


def main():
    ap = argparse.ArgumentParser(description="E5 实机校准一键采集（板端裸流直送 PC）")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--out", default="data/calib_live")
    ap.add_argument("--host", default=None, help="板端 IP（默认取 bssh 配置 192.168.1.100）")
    a = ap.parse_args()
    if a.host:
        bssh.HOST = a.host

    print("== 1/4 安全前置：停板端 pose_live + PC viewer ==")
    pc_kill_viewers()
    if not board_kill_pose_live():
        print("BOARD_HUNG: 板子验活失败（杀 pose_live 后挂死）")
        print("恢复: ①后台 python tools/boot_linux.py --wait 240 ②cmd //c "
              "\"D:\\\\Xilinx\\\\Vitis\\\\2020.2\\\\bin\\\\xsct.bat -quiet tools/jtag/reset_system.tcl\"")
        return 2
    print("板端存活 ✓")
    if not board_check_port_clean():
        print("PORT_BUSY: 5000 端口仍有 ESTABLISHED（viewer 孤儿占用），请关闭所有 pose_view 窗口后重试")
        return 2
    print("端口干净 ✓")

    print(f"== 2/4 采集 {a.frames} 帧（裸流直送 PC）==")
    print("【用户动作】正面站立 10s → 左右侧身各 8s → 前后走动 8s → 抬手/坐下起立 8s")
    raw_path = "out/calib_live.raw"
    Path("out").mkdir(parents=True, exist_ok=True)
    ok = board_capture(a.frames, raw_path, timeout=180)
    size = Path(raw_path).stat().st_size if Path(raw_path).exists() else 0
    expect = a.frames * FRAME_BYTES
    if not ok or size == 0:
        print(f"CAPTURE_FAIL rc={ok} size={size}")
        return 2
    if size != expect:
        print(f"SIZE_WARN: {size} != {expect}（相机丢帧 {expect - size} B）——丢帧帧不含有效数据，以整帧数为准")
    print(f"采集完成: {size} B（期望 {expect}）")

    print("== 3/4 拆帧转码 → PNG ==")
    n, saved = split_and_convert(raw_path, a.out, a.frames)
    leftover = Path(raw_path).stat().st_size % FRAME_BYTES
    msg = f"拆帧 {saved} 张 → {a.out}/images/（尾部残帧 {leftover} B 丢弃）" if leftover else f"拆帧 {saved} 张 → {a.out}/images/"
    print(msg)
    for tag, idx in (("first", 0), ("mid", saved // 2), ("last", saved - 1)):
        p = Path(a.out) / "images" / f"{idx:04d}.png"
        img = cv2.imread(str(p))
        if img is not None:
            cv2.imwrite(f"out/calib_live_{tag}.png", img)
    print("抽帧目检: out/calib_live_first.png / _mid.png / _last.png")

    print("== 4/4 校准 yaml ==")
    y = write_yaml(a.out)
    print(f"YAML {y}")

    print(f"CALIB_CAPTURE_DONE frames={saved} yaml={y}")
    print("下一步（E5 正式环节）: python scripts/pl_quant_export.py --onnx assets/weights/yolov8n-pose.onnx "
          f"--data {y} --imgsz 320 --n 300")
    return 0


if __name__ == "__main__":
    sys.exit(main())
