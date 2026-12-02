#!/bin/sh
# 板端 USB / 摄像头现状探针（纯只读，不改任何状态）。
# 用法（PC 上）: python tools/bssh.py --script tools/board/usb_probe.sh
# 板端 PATH 不含 /sbin，busybox 精简：只用 sh / sysfs / procfs。
echo "== uname =="; uname -a
echo "== uptime =="; cat /proc/uptime
echo "== ip =="; ip -o -4 addr show
echo "== /dev/video =="; ls -l /dev/video* 2>&1
echo "== usb devices (sysfs) =="
for d in /sys/bus/usb/devices/*; do
    [ -f "$d/idVendor" ] || continue
    echo "$d $(cat $d/idVendor):$(cat $d/idProduct) speed=$(cat $d/speed)Mbps class=$(cat $d/bDeviceClass) prod='$(cat $d/product 2>/dev/null)'"
done
echo "== usb interface -> driver =="
for i in /sys/bus/usb/devices/*:*/driver; do
    [ -e "$i" ] && echo "$i -> $(readlink $i | sed 's#.*/##')"
done
echo "== dmesg usb/uvc (tail 60) =="
dmesg | grep -i -E "usb|uvc|ehci|ulpi|ci_hdrc|hub|videodev" | tail -n 60
echo "== tools =="
for t in v4l2-ctl lsusb ffmpeg gst-launch-1.0 devmem python python3 gcc; do
    printf '%s: ' "$t"; command -v "$t" || echo "(缺)"
done
echo "== tmp =="; df -h /tmp /root 2>&1
echo USB_PROBE_DONE
