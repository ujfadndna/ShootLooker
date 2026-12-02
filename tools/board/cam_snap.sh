#!/bin/sh
# 板端摄像头抓拍 + 帧率测量（UVC 摄像头，经 v4l2-ctl）。产物写 $SNAP_OUT（默认 /tmp/shootlooker/cam，tmpfs，掉电即失）。
# 由 PC 侧 tools/camera_link_test.py 调用并整体回传；也可手动: python tools/bssh.py --script tools/board/cam_snap.sh
# 用环境变量覆盖默认值（在脚本开头拼一行赋值即可）:
#   DEV=/dev/video0   SNAP_OUT=/tmp/shootlooker/cam   SKIP=15（抓拍前跳过的帧数，等自动曝光/自动对焦稳定）
#   SNAPS="MJPG:1280x720 YUYV:640x480"          每项抓一帧，存 snap_<fmt>_<w>x<h>.<mjpg|yuyv>
#   RATE="MJPG:1280x720:150"                    每项连续采 N 帧不落盘，测实际帧率
#   LIMIT=30                                      单条 v4l2-ctl 的时限（秒）
#   FORCE=1                                       放行被带宽闸拦下的未压缩模式（慎用，见下）
# 板端约束：非交互 ssh 的 PATH 只有 /usr/bin:/bin；busybox 无 timeout → run_to 自带看门狗。
# 挂死实证（2026-12-02）：YUYV 1280x720 一开流，串口/网络全无响应，30s 看门狗到期后脚本也没能继续，
# 只能 JTAG 复位（tools/jtag/reset_system.tcl）。根因未定（当时没在录串口）；旁证是 USB 2.0 高速
# 等时传输上限 ≈ 24.6 MB/s，而 720p30 未压缩要 55 MB/s，摄像头却在描述符里照样列出来。
# too_wide 按 30fps 估算、留余量以 20 MB/s 为界拦掉这类模式；其余被拦模式未实测，按同样危险处理。
export PATH="$PATH:/usr/sbin:/sbin"
DEV=${DEV:-/dev/video0}
OUT=${SNAP_OUT:-/tmp/shootlooker/cam}
SNAPS=${SNAPS:-"MJPG:640x480 MJPG:1280x720 MJPG:1920x1080 MJPG:3840x2160 YUYV:640x480"}
RATE=${RATE:-"YUYV:640x480:150 MJPG:1280x720:150 MJPG:1920x1080:150"}
SKIP=${SKIP:-15}
LIMIT=${LIMIT:-30}
FORCE=${FORCE:-0}
mkdir -p "$OUT" && rm -f "$OUT"/*

now() { awk '{print $1}' /proc/uptime; }                       # 秒，10ms 分辨率（busybox date 不支持 %N）
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN{d=b-a; if (d<0.01) d=0.01; printf "%.2f", d}'; }

too_wide() {                                                   # too_wide 格式 宽 高：未压缩且超带宽 → 0
    [ "$1" = MJPG ] && return 1                                # 压缩格式不受此限
    [ "$FORCE" = 1 ] && return 1
    [ $(( $2 * $3 * 2 * 30 )) -gt 20000000 ]
}

skip_wide() {                                                  # skip_wide 标签 格式 宽 高：超带宽则打印 SKIP 并返回 0
    too_wide "$2" "$3" "$4" || return 1
    echo "SKIP $1 fmt=$2 res=${3}x$4 未压缩 $(( $3 * $4 * 2 )) B/帧，按 30fps 超 20 MB/s（YUYV 1280x720 实测挂死整机），FORCE=1 可强行放行"
    return 0
}

run_to() {                                                     # run_to <秒> <日志> <命令...>：超时杀掉返回 124
    limit=$1; log=$2; shift 2
    "$@" >"$log" 2>&1 &
    pid=$!; t0=$(now)
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$(elapsed "$t0" "$(now)" | awk -v l="$limit" '{print ($1+0 > l)}')" = 1 ]; then
            kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; return 124
        fi
        sleep 0.2
    done
    wait "$pid"
}

snap_one() {                                                   # snap_one 格式 宽 高
    skip_wide SNAP "$1" "$2" "$3" && return 0
    ext=$(echo "$1" | tr 'A-Z' 'a-z')
    f="$OUT/snap_$1_${2}x$3.$ext"; log="$OUT/snap_$1_${2}x$3.log"
    t0=$(now)
    run_to "$LIMIT" "$log" v4l2-ctl -d "$DEV" --set-fmt-video=width=$2,height=$3,pixelformat=$1 \
        --stream-mmap --stream-skip="$SKIP" --stream-count=1 --stream-to="$f" --stream-poll
    rc=$?
    echo "SNAP fmt=$1 res=${2}x$3 rc=$rc bytes=$(wc -c < "$f" 2>/dev/null || echo 0) secs=$(elapsed "$t0" "$(now)") file=$(basename "$f")"
    [ "$rc" = 0 ] || sed 's/^/    | /' "$log" | tail -n 6
}

rate_one() {                                                   # rate_one 格式 宽 高 帧数
    skip_wide RATE "$1" "$2" "$3" && return 0
    log="$OUT/rate_$1_${2}x$3.log"
    t0=$(now)
    run_to "$LIMIT" "$log" v4l2-ctl -d "$DEV" --set-fmt-video=width=$2,height=$3,pixelformat=$1 \
        --stream-mmap --stream-count=$4 --stream-poll
    rc=$?; secs=$(elapsed "$t0" "$(now)")
    echo "RATE fmt=$1 res=${2}x$3 frames=$4 rc=$rc secs=$secs fps=$(awk -v n="$4" -v s="$secs" 'BEGIN{printf "%.2f", n/s}')"
    [ "$rc" = 0 ] || sed 's/^/    | /' "$log" | tail -n 6
}

echo "CAM_SNAP dev=$DEV out=$OUT skip=$SKIP limit=${LIMIT}s"
for item in $SNAPS; do
    fmt=${item%%:*}; res=${item#*:}
    snap_one "$fmt" "${res%x*}" "${res#*x}"
done
for item in $RATE; do
    fmt=${item%%:*}; rest=${item#*:}; res=${rest%%:*}; n=${rest#*:}
    [ "$n" = "$rest" ] && n=150
    rate_one "$fmt" "${res%x*}" "${res#*x}" "$n"
done
echo "== files =="
ls -l "$OUT"
echo "== sha256 =="
cd "$OUT" && sha256sum snap_*.mjpg snap_*.yuyv 2>/dev/null
echo CAM_SNAP_DONE
