#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端摄像头画面连通测试（一键）：SSH 探活 → 板端抓拍 + 测帧率 → tar 流回传 → PC 解码成 PNG + 画质统计。

前置: 板子已引导进 Linux 并配网（python tools/boot_linux.py），USB 摄像头插在板子 USB-A 口。

用法:
  python tools/camera_link_test.py [--host 192.168.1.100] [--no-serial]
        [--snaps "MJPG:640x480 MJPG:1280x720 ..."] [--rates "MJPG:1280x720:150 ..."] [--limit 30]
产物: out/camera_link_test_<时间戳>/
        snap_<fmt>_<w>x<h>.mjpg|.yuyv  原始帧（板端落盘原样回传）
        snap_<fmt>_<w>x<h>.png         解码图（全分辨率）  + _preview.png（长边 ≤1280，供目检）
        snap_*.log / rate_*.log        板端 v4l2-ctl 原始输出
        serial_console.log             测试期间串口控制台的被动监听（只读不发，--no-serial 关闭）
        report.json                    逐项结果 + 判定
单项 PASS 判据: v4l2-ctl rc=0 且字节数>0 且 sha256 与板端一致 且解码尺寸相符 且画面非全黑/非全白/有细节。
未压缩且按 30fps 估算超 20 MB/s 的模式（如 YUYV 1280x720）板端脚本直接 SKIP: 该模式实测让整机挂死，
其余被拦模式未实测、按同样危险处理（见 tools/board/cam_snap.sh）。
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bssh  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, os.pardir))
BOARD_DIR = os.path.join(HERE, "board")
REMOTE_OUT = "/tmp/shootlooker/cam"
# 默认只跑已实测能出图的模式；YUYV 1280x720 实测挂死整机，cam_snap.sh 的带宽闸会拦掉这类未压缩模式
DEFAULT_SNAPS = "MJPG:640x480 MJPG:1280x720 MJPG:1920x1080 MJPG:3840x2160 YUYV:640x480"
DEFAULT_RATES = "YUYV:640x480:150 MJPG:1280x720:150 MJPG:1920x1080:150"

SNAP_RE = re.compile(r"^SNAP fmt=(\w+) res=(\d+)x(\d+) rc=(\d+) bytes=(\d+) secs=([\d.]+) file=(\S+)", re.M)
RATE_RE = re.compile(r"^RATE fmt=(\w+) res=(\d+)x(\d+) frames=(\d+) rc=(\d+) secs=([\d.]+) fps=([\d.]+)", re.M)
SKIP_RE = re.compile(r"^SKIP (\w+) fmt=(\w+) res=(\d+)x(\d+) (.*)", re.M)
SHA_RE = re.compile(r"^([0-9a-f]{64})\s+(\S+)", re.M)

PROBE = r"""
export PATH="$PATH:/usr/sbin:/sbin"
ip -o -4 addr show eth0 2>&1
for d in /sys/bus/usb/devices/*; do
    [ -f "$d/idVendor" ] && echo "USB $d $(cat $d/idVendor):$(cat $d/idProduct) speed=$(cat $d/speed)Mbps prod='$(cat $d/product 2>/dev/null)'"
done
echo "VIDEO $(ls /dev/video* 2>&1 | tr '\n' ' ')"
v4l2-ctl -d /dev/video0 --get-fmt-video 2>&1 | grep -E "Width/Height|Pixel Format"
"""

RECOVER = """恢复步骤（2026-12-02 实测可行）:
  1) 后台先起串口引导，让它每 1.5s 敲回车去截 U-Boot:  python tools\\boot_linux.py --wait 240
  2) JTAG 系统复位（需 hw_server :3121 在跑，Vivado 里 open_hw_manager; connect_hw_server 即可）:
       cmd /c D:\\Xilinx\\Vitis\\2020.2\\bin\\xsct.bat -quiet tools\\jtag\\reset_system.tcl
  没接 JTAG 时只能手动按板上复位键或断电。"""


class SerialMonitor:
    """被动监听板子串口控制台（只读不发）：板子若在测试中挂死，这里留下内核最后的话。"""

    def __init__(self, path):
        self.path = path
        self.fh = open(path, "wb")
        self.s = None
        self.error = ""
        self._alive = True
        try:
            import serial

            from board_serial import BAUD, PORT
            self.s = serial.Serial(PORT, BAUD, timeout=0.2)
        except Exception as exc:  # noqa: BLE001 —— 监听只是取证手段，开不了串口不耽误测试
            self.error = str(exc)
            return
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._alive:
            data = self.s.read(4096)
            if data:
                self.fh.write(data)
                self.fh.flush()

    def close(self):
        self._alive = False
        time.sleep(0.3)
        if self.s:
            self.s.close()
        self.fh.close()

    def tail(self, n=15):
        with open(self.path, "rb") as fh:
            lines = [l for l in fh.read().decode("utf-8", "replace").splitlines() if l.strip()]
        return lines[-n:]


def board_probe():
    proc = bssh.run(PROBE, stdout=subprocess.PIPE, timeout=30)
    text = proc.stdout.decode("utf-8", "replace")
    print("== 板端现状 ==")
    print(text.strip())
    return text


def board_capture(snaps, rates, limit, timeout):
    """跑板端抓拍脚本。返回 (退出码, 输出文本)；退出码 -1 = ssh 到超时都没跑完（板子疑似挂死）。"""
    with open(os.path.join(BOARD_DIR, "cam_snap.sh"), encoding="utf-8") as fh:
        script = fh.read().replace("\r\n", "\n")
    head = "export SNAP_OUT=%s SNAPS=%s RATE=%s LIMIT=%s\n" % (
        shlex.quote(REMOTE_OUT), shlex.quote(snaps), shlex.quote(rates), shlex.quote(str(limit)))
    try:
        proc = bssh.run(head + script, stdout=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return -1, (exc.stdout or b"").decode("utf-8", "replace")
    return proc.returncode, proc.stdout.decode("utf-8", "replace")


def board_alive(timeout=20):
    try:
        return bssh.run("true", timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def decode(path, fmt, w, h):
    raw = open(path, "rb").read()
    if fmt == "MJPG":
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    else:  # YUYV：定长帧，万一文件里有多帧就取最后一帧
        frame = w * h * 2
        if len(raw) < frame:
            return None
        img = cv2.cvtColor(np.frombuffer(raw[len(raw) - frame:], np.uint8).reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUYV)
    return img


def stats(img):
    """画面质量指标：亮度均值/标准差、黑白的裁剪占比、清晰度（拉普拉斯方差，越大越清晰）。"""
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    scale = min(1.0, 960.0 / max(img.shape[:2]))
    small = cv2.resize(y, (max(1, int(round(y.shape[1] * scale))), max(1, int(round(y.shape[0] * scale)))),
                       interpolation=cv2.INTER_AREA)
    return {
        "luma_mean": round(float(y.mean()), 2),
        "luma_std": round(float(y.std()), 2),
        "black_pct": round(float((y < 8).mean() * 100), 2),
        "white_pct": round(float((y > 247).mean() * 100), 2),
        "sharpness": round(float(cv2.Laplacian(small, cv2.CV_32F).var()), 2),
        "bgr_mean": [round(float(c), 1) for c in img.reshape(-1, 3).mean(axis=0)],
    }


def judge(st):
    """返回 (是否通过, 不通过原因列表)。"""
    why = []
    if st["luma_std"] < 6:
        why.append("画面近乎均匀（luma_std=%.1f），疑似全黑/镜头盖/极近失焦" % st["luma_std"])
    if st["black_pct"] >= 95:
        why.append("全黑 %.1f%%" % st["black_pct"])
    if st["white_pct"] >= 95:
        why.append("全白 %.1f%%" % st["white_pct"])
    return not why, why


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sys.stdout.reconfigure(line_buffering=True)  # 管道下也逐行输出，中途失败不丢日志
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=bssh.HOST)
    ap.add_argument("--snaps", default=DEFAULT_SNAPS, help='抓拍项，"格式:宽x高"，空格分隔')
    ap.add_argument("--rates", default=DEFAULT_RATES, help='测帧率项，"格式:宽x高:帧数"，空格分隔')
    ap.add_argument("--limit", type=int, default=30, help="板端单条 v4l2-ctl 的时限（秒）")
    ap.add_argument("--no-serial", action="store_true", help="不监听串口控制台（串口被别的程序占用时用）")
    args = ap.parse_args()
    bssh.HOST = args.host

    out_dir = os.path.join(ROOT, "out", "camera_link_test_%s" % time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    if not board_alive():
        print("SSH_FAIL: 板子不可达。先 python tools/boot_linux.py（停在 U-Boot 时引导 + 配网）", file=sys.stderr)
        return 2
    probe_text = board_probe()

    mon = None
    if not args.no_serial:
        mon = SerialMonitor(os.path.join(out_dir, "serial_console.log"))
        print("串口监听: %s" % ("开不了（%s），继续" % mon.error if mon.error else "serial_console.log"))

    # 总超时 = 每项（时限 + 余量）；板端看门狗对内核级挂死无能为力，这里兜底
    n_items = len(args.snaps.split()) + len(args.rates.split())
    timeout = n_items * (args.limit + 15) + 30
    print("== 板端抓拍 + 测帧率（总超时 %ds）==" % timeout)
    rc, text = board_capture(args.snaps, args.rates, args.limit, timeout)
    with open(os.path.join(out_dir, "board_capture.log"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text.strip() or "(板端无任何输出)")

    if rc == -1 or not board_alive():
        print("BOARD_NO_RESPONSE: 板子没有跑完测试且 ssh 已不通（疑似挂死）", file=sys.stderr)
        if mon:
            tail = mon.tail()
            if tail:
                print("串口控制台最后 %d 行：" % len(tail), file=sys.stderr)
                for line in tail:
                    print("  | " + line[:200], file=sys.stderr)
        print(RECOVER, file=sys.stderr)
        return 3
    if "CAM_SNAP_DONE" not in text:
        print("BOARD_CAPTURE_INCOMPLETE ssh rc=%d（看 board_capture.log）" % rc, file=sys.stderr)
    board_sha = {m.group(2): m.group(1) for m in SHA_RE.finditer(text)}

    print("== 回传 %s ==" % REMOTE_OUT)
    pull_rc, names = bssh.pull_dir(REMOTE_OUT, out_dir)
    print("PULL rc=%d files=%d" % (pull_rc, len(names)))

    report = {"host": args.host, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "board_probe": probe_text.strip(),
              "snaps": [], "rates": [], "skipped": []}
    print("== 解码 + 画质统计 ==")
    for m in SKIP_RE.finditer(text):
        report["skipped"].append(" ".join(m.groups()))
        print("SKIP %s %s %sx%s: %s" % m.groups())

    for m in SNAP_RE.finditer(text):
        fmt, w, h, rc_, nbytes, secs, fname = m.groups()
        w, h, rc_, nbytes = int(w), int(h), int(rc_), int(nbytes)
        item = {"fmt": fmt, "width": w, "height": h, "rc": rc_, "bytes": nbytes, "secs": float(secs), "file": fname}
        path = os.path.join(out_dir, fname)
        if rc_ == 0 and os.path.exists(path):
            item["sha256_match"] = (board_sha.get(fname) == sha256_file(path))
            img = decode(path, fmt, w, h)
            if img is None:
                item["error"] = "解码失败"
            elif (img.shape[1], img.shape[0]) != (w, h):
                item["error"] = "解码尺寸 %dx%d ≠ 请求 %dx%d" % (img.shape[1], img.shape[0], w, h)
            else:
                item.update(stats(img))
                ok, why = judge(item)
                item["why"] = why
                stem = os.path.splitext(fname)[0]
                cv2.imwrite(os.path.join(out_dir, stem + ".png"), img)
                scale = min(1.0, 1280.0 / max(w, h))
                prev = img if scale >= 1.0 else cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                                                           interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(out_dir, stem + "_preview.png"), prev)
                item["ok"] = ok and item["sha256_match"]
        else:
            item["error"] = "v4l2-ctl rc=%d 或文件未回传" % rc_
        item.setdefault("ok", False)
        report["snaps"].append(item)
        tag = "PASS" if item["ok"] else "FAIL"
        if "luma_mean" in item:
            extra = "luma %.1f±%.1f 黑%.1f%% 白%.1f%% 清晰度%.1f sha256=%s" % (
                item["luma_mean"], item["luma_std"], item["black_pct"], item["white_pct"], item["sharpness"],
                "一致" if item["sha256_match"] else "不一致")
        else:
            extra = item.get("error", "")
        print("%s %-4s %4dx%-4d %8d B  %s" % (tag, fmt, w, h, nbytes, extra))

    for m in RATE_RE.finditer(text):
        fmt, w, h, n, rc_, secs, fps = m.groups()
        item = {"fmt": fmt, "width": int(w), "height": int(h), "frames": int(n), "rc": int(rc_),
                "secs": float(secs), "fps": float(fps)}
        # fps = 总耗时口径（含切格式/起流）；v4l2-ctl 自己按每 24 帧报累计帧率，末行更接近稳态
        with open(os.path.join(out_dir, "rate_%s_%sx%s.log" % (fmt, w, h)), "rb") as fh:
            vfps = re.findall(r"([\d.]+) fps", fh.read().decode("ascii", "replace"))
        if vfps:
            item["fps_v4l2ctl"] = float(vfps[-1])
        report["rates"].append(item)
        print("RATE %-4s %4dx%-4d %4d 帧 / %5.2f s = %5.2f fps  v4l2-ctl 稳态 %s fps  rc=%d" % (
            fmt, int(w), int(h), int(n), float(secs), float(fps),
            ("%.2f" % item["fps_v4l2ctl"]) if vfps else "?", int(rc_)))

    if mon:
        mon.close()
        tail = mon.tail()
        if tail:
            print("== 串口控制台（测试期间收到 %d 行，末尾）==" % len(mon.tail(10 ** 6)))
            for line in tail[-8:]:
                print("  | " + line[:200])
    report["pass"] = bool(report["snaps"]) and all(s["ok"] for s in report["snaps"])
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("CAMERA_LINK_TEST %s  产物: %s" % ("PASS" if report["pass"] else "FAIL", out_dir))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
