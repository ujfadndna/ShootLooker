#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端串口控制台（正点原子 Zynq-7020 V2 · USB-UART CH340 · 115200 8N1 · root/root）。

用法:
  python tools/board_serial.py read [秒=3]              只听不发，打印当前控制台输出
  python tools/board_serial.py exec "命令" [等待秒=25]   唤醒 → 按需登录 → 执行 → 回显
  python tools/board_serial.py login                    唤醒并登录

串口默认 COM12（可用环境变量 SERIAL_PORT 覆盖；COM31 是参考项目的旧值，本板不适用）。
串口是独占资源：运行期间不要同时开串口助手 / Vivado 串口终端 / reset_boot 类脚本。
"""
import os
import sys
import time

import serial

PORT = os.environ.get("SERIAL_PORT", "COM12")
BAUD = 115200
USER = os.environ.get("BOARD_USER", "root")
PASS = os.environ.get("BOARD_PASS", "root")


def open_port(port=None):
    s = serial.Serial(port or PORT, BAUD, timeout=0.2)
    s.dtr = True
    s.rts = True
    time.sleep(0.3)
    return s


def drain(s, secs=1.0):
    """读 secs 秒，返回这段时间收到的全部文本。"""
    t0 = time.time()
    buf = b""
    while time.time() - t0 < secs:
        buf += s.read(65536)
        time.sleep(0.05)
    return buf.decode("utf-8", "replace")


def wake(s, wait=1.0):
    s.reset_input_buffer()
    s.write(b"\n")
    time.sleep(0.3)
    return drain(s, wait)


def send_line(s, line, settle=0.15):
    """逐字符慢速发送（串口控制台丢字符保险），结尾补回车。"""
    for ch in line:
        s.write(ch.encode())
        time.sleep(0.02)
    s.write(b"\n")
    time.sleep(settle)


def at_shell(text):
    tail = [l for l in text.rstrip().splitlines() if l.strip()]
    return bool(tail) and (tail[-1].endswith("#") or tail[-1].endswith("$"))


def login(s):
    """保证拿到 shell。已是 shell / U-Boot 提示符则直接返回。"""
    out = wake(s, 1.0)
    if at_shell(out):
        print("[ALREADY_SHELL]")
        return True
    if "Zynq>" in out[-64:]:
        print("[UBOOT_PROMPT] 板子停在 U-Boot，需要先引导 Linux")
        return False
    if "login:" not in out[-300:]:
        # 再敲一次回车，有些 getty 要两次才出提示
        out += wake(s, 1.5)
        if at_shell(out):
            print("[ALREADY_SHELL]")
            return True
        if "login:" not in out[-300:]:
            print("[NO_PROMPT]", repr(out[-200:]))
            return False
    send_line(s, USER, 0.8)
    drain(s, 0.8)
    send_line(s, PASS, 1.2)
    out = drain(s, 1.5)
    if at_shell(out):
        print("[LOGIN_OK]")
        return True
    print("[LOGIN_FAIL]", repr(out[-200:]))
    return False


def exec_cmd(s, cmd, settle=0.8, timeout=25):
    """在 shell 里执行命令，等到提示符回来或超时，返回输出文本。"""
    s.reset_input_buffer()
    s.write(b"\n")
    time.sleep(0.3)
    s.read(65536)
    send_line(s, cmd, settle)
    buf = b""
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.3)
        buf += s.read(65536)
        text = buf.decode("utf-8", "replace")
        lines = [l for l in text.rstrip().splitlines() if l.strip()]
        # 至少收到一行（命令回显）后，最后一行是提示符才算结束
        if len(lines) >= 2 and (lines[-1].endswith("#") or lines[-1].endswith("Zynq>")):
            break
    return buf.decode("utf-8", "replace")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "read"
    s = open_port()
    try:
        if mode == "read":
            secs = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
            s.reset_input_buffer()
            print(drain(s, secs))
        elif mode == "login":
            return 0 if login(s) else 1
        elif mode == "exec":
            if not login(s):
                return 1
            timeout = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0
            print(exec_cmd(s, sys.argv[2], timeout=timeout))
        else:
            print(__doc__)
            return 2
        return 0
    finally:
        s.close()


if __name__ == "__main__":
    raise SystemExit(main())
