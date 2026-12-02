#!/bin/sh
# 板端 UVC 摄像头能力枚举（只读）：哪个 /dev/videoN 是采集口、支持的格式/分辨率/帧率、可调控制项。
# 用法（PC 上）: python tools/bssh.py --script tools/board/cam_caps.sh
# 板上自带 v4l2-ctl（PetaLinux rootfs）。
export PATH="$PATH:/usr/sbin:/sbin"
echo "== lsusb -t =="; lsusb -t 2>&1
echo "== /sys/class/video4linux =="; ls -l /sys/class/video4linux/ 2>&1
for d in /dev/video0 /dev/video1; do
    echo "######## $d ########"
    echo "== info =="; v4l2-ctl -d "$d" --info 2>&1 | sed -n '1,30p'
    echo "== list-formats-ext =="; v4l2-ctl -d "$d" --list-formats-ext 2>&1
done
echo "== /dev/video0 当前格式 =="; v4l2-ctl -d /dev/video0 --get-fmt-video 2>&1; v4l2-ctl -d /dev/video0 --get-parm 2>&1
echo "== /dev/video0 控制项 =="; v4l2-ctl -d /dev/video0 --list-ctrls 2>&1
echo CAM_CAPS_DONE
