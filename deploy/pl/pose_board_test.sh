#!/bin/sh
# 板端骨架 S0 回归：载位流 → 引擎逐层对拍（engine_driver）→ 整网 10 例对拍（test_pl_full）。
# 用法（PC 上）: python tools/bssh.py --script deploy/pl/pose_board_test.sh
cd /root/shootlooker || { echo NO_SHOOTLOOKER_DIR; exit 1; }
echo "== bringup（FCLK_DIV=8 → 125 MHz）=="
FCLK_DIV=8 sh pose_bringup.sh || exit 1
echo "== engine_driver 逐层对拍 =="
./engine_driver engine_vectors.bin
rc=$?
if [ $rc -ne 0 ]; then echo DRIVER_RC=$rc; exit $rc; fi
echo "== test_pl_full 整网 10 例 =="
mkdir -p out
./test_pl_full pl_blob.bin pl_ops.bin plfull_case out
echo POSE_BOARD_TEST_DONE
