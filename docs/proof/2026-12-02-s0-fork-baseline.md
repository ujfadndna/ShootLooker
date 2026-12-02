# S0 复用基线证据（2026-12-02）

目的：证明从 Yolo_Red 复制过来的导出链 / 板端驱动 / 位流 / 回归产物是忠实的，部署路径可用。
来源：`docs/provenance.md`（Yolo_Red HEAD `a84a0b40`，43 个文件 + 2 个目录树，sha256 全部校验 PASS）。

## 做了什么（零代码改动）

1. 交叉编译：`accel/engine_driver.c` → `build/engine_driver`；`deploy/zynq/test_pl_full.cpp + pl_full.cpp` → `build/test_pl_full`（Vitis 2020.2 gcc 9.2，`-O2 -march=armv7-a -mfpu=neon -mfloat-abi=hard`）。
2. 位流字节交换：`assets/bitstream/engine_R125.bit` → `build/pose_engine.bin`（header=162，payload=4045516，first_word=665599aa —— 与参考项目 12-02 部署日志同值）。
3. 引导：`python tools/boot_linux.py --reboot --dtb ir-yolo-edge-pl.dtb`（Linux 里发 reboot → 截 U-Boot → TFTP 引导，23.3 s）。
4. 部署：`bssh.py --push-dir` 32 个文件 → `/root/shootlooker`；位流 → `/lib/firmware/pose_engine.bin`。注意：Windows 的 tar 不带执行位，部署后要 `chmod +x`（已记入 pose_board_test.sh）。
5. 板测 `deploy/pl/pose_board_test.sh`：`FCLK_DIV=8 sh pose_bringup.sh`（FCLK0 读回 `0x00100800` = 125 MHz，PCAP 载入 DevCfg `0x70000F30`）→ 逐层 → 整网。
6. 独立裁判：`scripts/check_pl_full.py --case assets/regression/plfull_case --board build/out`。

## 结果（与参考项目 2026-12-02 13:29 部署日志对照）

| 指标 | 本次 | 参考项目日志 |
|---|---|---|
| 引擎逐层 | `ENGINE_BOARD_ERR=0 / 3554100 layers=65` | 同 |
| 引擎耗时 | `ENGINE_BOARD_TOTAL_MS=149.004 GMACPS=6.780` | 148.987 / 6.781 |
| 整网 10 例 | quant=14.02 conv=149.22 glue=29.50 tail=12.58 total=205.33 FPS=4.87 | 204.62 / 4.89 |
| out0 最大绝对差 | **0.00032806** | **0.00032806** |
| mAP50 板 / 模拟 | 0.3312 / 0.3312 | 0.3312 / 0.3312 |
| 判定 | `ENGINE_BOARD_PASS`、`PLFULL_BOARD_RUN_OK`、`gate=PASS` | 同 |

结论：复制是忠实的，`bssh push_dir/--put/--script` + `pose_bringup.sh(pose_engine.bin, FCLK_DIV=8)` + 板测的部署路径成立。S0 门通过，进入 S1。

## 顺手记录

- Windows tar 不保留执行位：部署后要 `chmod +x /root/shootlooker/*`（pose_board_test.sh 已加）。
- `ps` 里没有别的引擎用户时才能载位流（引擎控制寄存器是全局的）。
