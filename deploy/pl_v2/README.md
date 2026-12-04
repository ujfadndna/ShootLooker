# deploy/pl_v2 —— ShootLooker 自有位流工程

`build_bitstream.tcl`：fork 自 `D:/Yolo_Red/deploy/pl/build_engine.tcl`（保留其全部踩坑注释），
路径改本仓库，新增挂载点。**首跑必须先复现 R125**，fork 验证通过才允许动引擎 RTL。

## 第 0 步：生成引擎 RTL（未动引擎时=复现基线）

```
vitishls: cmd //c D:\\Xilinx\\Vitis_HLS\\2020.2\\bin\\vitis_hls.bat -f accel/run_engine.tcl
（资源迭代用 HLS_SKIP_CSIM=1 跳过 8 分钟 csim）
产物：build/hls_engine/hls_engine_prj/sol1/syn/verilog/conv_engine.v
```

## 第 1 步：复现 R125（fork 健全性门）

```
cmd //c "set ENGINE_BATCH=1&& set FCLK_MHZ=125&& D:\\Xilinx\\Vivado\\2020.2\\bin\\vivado.bat -mode batch -source deploy/pl_v2/build_bitstream.tcl -nolog -nojournal"
```

判定（对照 `D:/Yolo_Red/build/backup_R125/engine_top_wrapper_utilization_placed.rpt`）：

| 项 | R125 基线 | 容差 |
|---|---|---|
| LUT | 37721 | ±1%（HLS/工具版本同，应几乎逐位） |
| BRAM tile | 83 | ±2 |
| DSP | 169 | ±2 |
| WNS @125MHz | +0.118 | ±0.05 |

失败先查：Vivado/HLS 版本（必须 2020.2）、RTL 是否被改动、PS7 配置差异。
`build/net_build_status.txt` 的 `VERDICT code=0 WNS=…` 即成功。

## 第 2 步（S1）：引擎 v1.5 构建

改 `accel/conv_engine.cpp`（重排/RQ8/描述符常量/控制路径插拍）→ 第 0 步重跑 →
`FCLK_MHZ=150` 构建（时序不达则回 125，见计划风险表）。
资源门已内置脚本（默认 LUT≤40000 / BRAM≤80，可 UTIL_LUT/UTIL_BRAM 覆盖；
v1.5 引擎目标 LUT ≤32K）。impl 判时序以 physopt.dcp 为准（四道门纪律）。

## 第 3 步（S2）：加 glue/tail/sequencer

`NET_RTL_DIR=build/net_rtl NET_IRQ=1 ENGINE_MODULE=net_engine` 重跑。
DT：`ir-yolo-edge-pl.dts` 加 uio 中断节点（模板见 docs/design/pl_desc_spec.md §4）；
dtb 走 TFTP，不写 QSPI。

## 部署测试（不碰板子持久状态）

位流 `.bit → .bin` 字节交换用 `python scripts/bit_byteswap.py <in.bit> <out.bin>`（PCAP 口径，
产物首字 665599aa）→ `bssh.py --put` 推 `/lib/firmware/pose_engine.bin`（tmpfs）→
`FCLK_DIV` 按频率改（125MHz→8；150MHz→1000/150 取整=6，须同步改 pose_bringup.sh 的
FCLK_DIV 与 LVL 序列）→ 板测走 `deploy/pl/pose_board_test.sh` 模式。
