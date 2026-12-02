#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把停在 U-Boot 的板子引导到 Linux 并配网（正点原子 Zynq-7020 V2 · PetaLinux 2020.2 rootfs）。

流程（沿用参考项目 Yolo_Red 的 reset_boot.py，去掉 QSPI 取证）：
  等 Zynq> → 本进程起 TFTP(:69，root 默认 D:/tftp_root) → setenv ipaddr/netmask/serverip（只改内存，不 saveenv）
  → tftpboot zImage + dtb → setenv bootargs → bootz → 等控制台 shell → eth0 配 <ip> → ping PC。
板子已经在 Linux 里时不重启，只补配网。
全程原始串口字节落 out/boot_<时间戳>.log。

用法:
  python tools/boot_linux.py [--ip 192.168.1.100] [--dtb ir-yolo-edge.dtb] [--tftp-root D:/tftp_root] [--wait 60]
串口同 board_serial.py：默认 COM12，环境变量 SERIAL_PORT 覆盖；运行期间不要让其他程序占用串口。
"""
import argparse
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board_serial import PASS, USER, at_shell, open_port, send_line  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, os.pardir))
ZIMAGE_ADDR = 0x10000000
DTB_ADDR = 0x12000000
# 与参考项目逐字一致：root=PARTUUID 防 mmc 编号歧义；不要加 mem=（本板实测会在内核首行日志前卡死）
BOOTARGS = ("console=ttyPS0,115200 root=PARTUUID=6f1b1d8b-02 rootwait rw rootfstype=ext4 "
            "uio_pdrv_genirq.of_id=generic-uio")


def local_ip_towards(peer):
    """本机发往 peer 时选用的源地址（PC 在板子所在网段上的实际地址，不写死）。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((peer, 9))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def ensure_tftp(root):
    """:69 没人监听就在本进程起 tftpy 服务；已被占用则复用。返回 False 表示起不来。"""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind(("", 69))
        probe.close()
    except OSError:
        print("TFTP: :69 已有服务（复用）")
        return True
    try:
        import tftpy
    except ImportError as exc:
        print("TFTP_START_FAIL:", exc, "→ pip install tftpy")
        return False
    threading.Thread(target=tftpy.TftpServer(root).listen, args=("0.0.0.0", 69), daemon=True).start()
    print("TFTP_OK: 本进程起服务 :69 root=%s" % root)
    return True


class Session:
    """串口会话：收到的原始字节同时落日志文件。"""

    def __init__(self, port, log_path):
        self.s = open_port(port)
        self.log = open(log_path, "wb")

    def read(self, secs):
        t0 = time.time()
        data = b""
        while time.time() - t0 < secs:
            chunk = self.s.read(65536)
            if chunk:
                data += chunk
                self.log.write(chunk)
        self.log.flush()
        return data.decode("utf-8", "replace")

    def cmd(self, line):
        send_line(self.s, line)  # 逐字符慢发：串口控制台没有流控，整段写入会丢字符

    def expect(self, token, timeout, paced_cmd=None):
        """（可选）先发一条命令，再等 token 出现。返回 (命中, 期间输出)。"""
        if paced_cmd is not None:
            self.s.reset_input_buffer()  # 清掉残留的旧提示符，避免误命中
            self.cmd(paced_cmd)
        t0 = time.time()
        buf = ""
        while time.time() - t0 < timeout:
            buf += self.read(0.5)
            if token in buf:
                return True, buf
        return False, buf

    def close(self):
        self.log.close()
        self.s.close()


def tail(buf, n=3, width=160):
    lines = [l for l in buf.splitlines() if l.strip()]
    return " | ".join(l[:width] for l in lines[-n:])


def wait_prompt(se, timeout, every=1.5):
    """等控制台给出可用状态：期间定时回车，既唤醒空闲板子，也打断 autoboot。"""
    t0 = time.time()
    next_enter = t0
    buf = ""
    while time.time() - t0 < timeout:
        if time.time() >= next_enter:
            se.s.write(b"\n")
            next_enter = time.time() + every
        buf += se.read(0.5)
        if "Zynq>" in buf[-64:]:
            return "uboot", buf
        if "login:" in buf[-300:]:
            return "login", buf
        lines = [l for l in buf.rstrip().splitlines() if l.strip()]
        if lines and lines[-1].endswith("#") and "root@" in lines[-1]:
            return "linux", buf
    return "timeout", buf


def sh(se, cmd, timeout=25):
    """Linux shell 里执行一条命令，等提示符回来，返回输出。"""
    se.s.write(b"\n")
    time.sleep(0.3)
    se.read(0.3)
    se.cmd(cmd)
    buf = ""
    t0 = time.time()
    while time.time() - t0 < timeout:
        buf += se.read(0.5)
        lines = [l for l in buf.rstrip().splitlines() if l.strip()]
        if len(lines) >= 2 and lines[-1].endswith("#") and "root@" in lines[-1]:
            break
    return buf


def boot_from_uboot(se, args, pc):
    for key, val in (("ipaddr", args.ip), ("netmask", "255.255.255.0"), ("serverip", pc)):
        ok, out = se.expect("Zynq>", 30, paced_cmd="setenv %s %s" % (key, val))
        if not ok:
            print("SETENV_FAIL", key, tail(out))
            return False

    print("== TFTP zImage ==")
    ok, out = se.expect("Bytes transferred", 90, paced_cmd="tftpboot 0x%x zImage" % ZIMAGE_ADDR)
    print("ZIMAGE_OK" if ok else "ZIMAGE_FAIL", tail(out, 2))
    if not ok:
        return False

    print("== TFTP %s ==" % args.dtb)
    ok, out = se.expect("Bytes transferred", 45, paced_cmd="tftpboot 0x%x %s" % (DTB_ADDR, args.dtb))
    print("DTB_OK" if ok else "DTB_FAIL", tail(out, 2))
    if not ok:
        return False

    ok, out = se.expect("Zynq>", 30, paced_cmd="setenv bootargs " + BOOTARGS)
    print("BOOTARGS_SET" if ok else "BOOTARGS_FAIL")

    print("== bootz ==")
    se.s.reset_input_buffer()
    se.cmd("bootz 0x%x - 0x%x" % (ZIMAGE_ADDR, DTB_ADDR))
    t0 = time.time()
    buf = ""
    state = ""
    while time.time() - t0 < 150:
        buf += se.read(0.5)
        lines = [l for l in buf.rstrip().splitlines() if l.strip()]
        if lines and lines[-1].endswith("#") and "root@" in lines[-1]:
            state = "LINUX"  # 本 rootfs 控制台自动登录，没有 login: 提示
            break
        if "login:" in buf[-300:]:
            state = "LOGIN"
            break
        if "Kernel panic" in buf:
            state = "PANIC"
            break
        if "U-Boot 20" in buf[-400:]:
            state = "BOARD_RESET"
            break
        if "Waiting for root device" in buf and time.time() - t0 > 40:
            state = "NO_ROOT"
            break
    print("BOOT_STATE", state or "TIMEOUT", "%.1fs" % (time.time() - t0))
    if state not in ("LINUX", "LOGIN"):
        print(tail(buf, 12, 200))
        return False
    if state == "LOGIN":
        se.cmd(USER)
        time.sleep(0.8)
        se.read(0.8)
        se.cmd(PASS)
        time.sleep(1.2)
        out = se.read(1.5)
        if not at_shell(out):
            print("LOGIN_FAIL", tail(out))
            return False
    return True


def configure_network(se, args, pc):
    print("== 配网 eth0 = %s ==" % args.ip)
    out = sh(se, "ip link set eth0 up 2>/dev/null; ip addr add %s/24 dev eth0 2>/dev/null; ip addr show eth0" % args.ip)
    print("NET:", tail(out, 3, 200))
    out = sh(se, "ping -c 2 -W 2 %s" % pc, timeout=20)
    print("PING:", tail(out, 3, 200))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="串口号（默认取 board_serial.PORT，即 COM12）")
    ap.add_argument("--ip", default="192.168.1.100", help="板子 IP")
    ap.add_argument("--dtb", default="ir-yolo-edge.dtb", help="TFTP 下载的 dtb 文件名")
    ap.add_argument("--tftp-root", default="D:/tftp_root", help="TFTP 根目录（需有 zImage 与 dtb）")
    ap.add_argument("--reboot", action="store_true", help="板子已在 Linux 时先重启，再截 U-Boot 走 TFTP 引导（换 dtb 用）")
    ap.add_argument("--wait", type=int, default=60, help="等控制台可用状态的秒数")
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    log_path = os.path.join(ROOT, "out", "boot_%s.log" % time.strftime("%Y%m%d-%H%M%S"))
    pc = local_ip_towards(args.ip)
    if not pc:
        print("PC_NO_ROUTE: 本机没有通往 %s 的网卡（网线/网段检查）" % args.ip)
        return 2
    print("PC_IP", pc, "| 原始串口日志", log_path)

    se = Session(args.port, log_path)
    try:
        print("== 1/3 等控制台（最多 %ds，每 1.5s 回车）==" % args.wait)
        state, buf = wait_prompt(se, args.wait)
        print("CONSOLE_STATE", state, "|", tail(buf, 1))
        if state == "timeout":
            return 2

        if state == "linux" and args.reboot:
            print("== 2/3 板子已在 Linux：--reboot 重启，截 U-Boot 重新引导 ==")
            out = sh(se, "reboot", timeout=12)
            print("REBOOT_SENT |", tail(out, 1))
            state, buf = wait_prompt(se, 150)
            print("CONSOLE_STATE", state, "|", tail(buf, 1))
            if state != "uboot":
                print("REBOOT_NO_UBOOT（自动引导没截住？）", file=sys.stderr)
                return 2
            if not ensure_tftp(args.tftp_root):
                return 3
            if not boot_from_uboot(se, args, pc):
                return 1
            time.sleep(2.0)  # 等 dropbear 等开机服务起来
        elif state in ("uboot", "login"):
            print("== 2/3 引导 Linux ==" if state == "uboot" else "== 2/3 登录 ==")
            if state == "login":
                se.s.reset_input_buffer()
                se.cmd(USER)
                time.sleep(0.8)
                se.read(0.8)
                se.cmd(PASS)
                time.sleep(1.2)
                out = se.read(1.5)
                if not at_shell(out):
                    print("LOGIN_FAIL", tail(out))
                    return 1
            elif not ensure_tftp(args.tftp_root):
                return 3
            elif not boot_from_uboot(se, args, pc):
                return 1
            time.sleep(2.0)  # 等 dropbear 等开机服务起来
        else:
            print("== 2/3 板子已在 Linux，跳过引导 ==")

        print("== 3/3 配网 ==")
        configure_network(se, args, pc)
        out = sh(se, "uname -r; cat /proc/uptime")
        print("KERNEL/UPTIME:", tail(out, 2, 200))
        print("BOOT_DONE 下一步: python tools/bssh.py --alive")
        return 0
    finally:
        se.close()


if __name__ == "__main__":
    raise SystemExit(main())
