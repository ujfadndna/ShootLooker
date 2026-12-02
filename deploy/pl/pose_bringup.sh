#!/bin/sh
# 引擎位流 PCAP 载入 + PS-PL 桥使能（ShootLooker 骨架版：固件名 pose_engine.bin，FCLK_DIV 默认 8 = 125 MHz）。
# 寄存器序列同参考项目 conv_bringup（SLCR unlock / FCLK0 / LVL 0xF / 复位清 0）。0xF8000900 严禁 0xFA。
# 前置：pose_engine.bin（字节交换后的 R@125 位流）已在 /lib/firmware；/root/shootlooker 里有引擎 blob 与测试向量。
DM=/sbin/devmem
FCLK_DIV=${FCLK_DIV:-8}
echo "== SLCR unlock =="; $DM 0xF8000008 32 0xDF0D
echo "== FCLK0 ${FCLK_DIV} 分频 =="
G=$($DM 0xF8000178 32); $DM 0xF8000178 32 $(printf '0x%08X' $((G | 0x1)))
# 12-01 实锤（参考项目）：DIVISOR1[25:20] 二级级联分频残留 2 会让 FCLK0 减半，必须同时清掉并置 1。
C=$($DM 0xF8000170 32); $DM 0xF8000170 32 $(printf '0x%08X' $(( (C & 0xFC0FC03F) | 0x00100000 | (${FCLK_DIV} << 8) )))
G2=$($DM 0xF8000178 32); $DM 0xF8000178 32 $(printf '0x%08X' $((G2 & 0xFFFFFFFE)))
echo "FCLK0 rb: $($DM 0xF8000170 32)"
echo "== LVL 0xF =="; $DM 0xF8000900 32 0xF; echo "LVL rb: $($DM 0xF8000900 32)"
echo "== PL reset clear =="; $DM 0xF8000240 32 0x0
echo "== PCAP load pose_engine.bin =="; echo pose_engine.bin > /sys/class/fpga_manager/fpga0/firmware
echo "DevCfg(0xF8007014): $($DM 0xF8007014 32)"
echo POSE_BRINGUP_DONE
