#!/usr/bin/env python3
"""被动串口监听：原始字节落盘，只在出现告警特征行时打印（事件驱动，不刷屏）。
用法: python tools/serial_tail.py <日志路径>
"""
import re
import sys

import serial

PORT = "COM12"
BAUD = 115200
ALARM = re.compile(r"Oops|BUG|panic|ERROR|FAIL|error|Bad mode|Unhandled", re.I)

s = serial.Serial(PORT, BAUD, timeout=0.2)
f = open(sys.argv[1], "ab")
while True:
    d = s.read(4096)
    if d:
        f.write(d)
        f.flush()
        for line in d.decode("utf-8", "replace").splitlines():
            if ALARM.search(line):
                print(line[:200], flush=True)
