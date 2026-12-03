#!/bin/sh
# E7b 门5/6 + E6：板端姿态整网对拍 + 分段计时 + ARM 吞吐/letterbox 实测（一次板子会话全做完）。
# 用法（PC 上）: python tools/bssh.py --script deploy/pl/e7b_gate5.sh
# 前置：/root/shootlooker 已推 pose 版物料（见 push 清单）；/lib/firmware/pose_engine.bin 已就位。
export PATH="$PATH:/usr/sbin:/sbin"
cd /root/shootlooker || { echo NO_SHOOTLOOKER_DIR; exit 1; }

echo "== 安全检查：不得有别的引擎用户 =="
ps w | grep -E "pose_live|engine_driver|test_pl_full|ir_infer" | grep -v grep && { echo ENGINE_BUSY; exit 1; }
echo IDLE_OK

echo "== bringup（FCLK_DIV=8 → 125 MHz，载 pose_engine.bin）=="
FCLK_DIV=8 sh pose_bringup.sh || { echo BRINGUP_FAIL; exit 1; }

echo "== 门5a：engine_driver 姿态 78 层逐层对拍 =="
./engine_driver engine_vectors.bin
rc=$?
echo DRIVER_RC=$rc

echo "== 门5b/门6：test_pl_full 整网 10 例 + 分段计时 =="
mkdir -p out
./test_pl_full pose_blob.bin pose_ops.bin pose_case out
rc2=$?
echo TEST_RC=$rc2

echo "== E6：ARM NEON int8 卷积吞吐 =="
./bench_conv

echo "== E6：letterbox 640x480->320x320 =="
./bench_letterbox letterbox_in.yuyv 100

echo E7B_SCRIPT_DONE
