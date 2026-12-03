# 门 3：板端 C++ 尾部与模拟器对拍（2026-12-03 修复）

## 根因（一句话）

关键点 x/y 被误加了 sigmoid：导出 ONNX 的 kpt 分支是 `Mul(2)→Add(格点)→Mul(stride)`，**只有 v 通道挂 Sigmoid**（经 `build/pose_tail.onnx` 逐节点核对），旧 `tail_pose` 给 x/y 也做了 `sig()`，造成系统性偏移 `2·(raw−sig(raw))·stride`（x/y 原始 logit 越大偏得越多，最大 ~110 px 量级，与 out0 最大差 177 吻合）。旧注释里"anchor−0.5 与 make_anchors(+0.5) 相消"的说法对**框路径**成立（格点+0.5，Constant_13），对 kpt 路径不成立（裸整数格点，Constant_23），2·(raw−0.5)+(q+0.5) 在导出器里已合并为 2·raw+q，无 ±0.5 残项——注释已按真实图结构改写。

## 修法

`deploy/zynq/pl_full.cpp::tail_pose`（16 行）：删去 kx/ky 的两行 sigmoid，`out0` 直接写 `(2·kx+q)·stride / (2·ky+r)·stride`；v 通道保留 sigmoid。NEON 与标量路径同步修正。

## 定位过程

1. `out/dbg_bisect_out.txt`：逐算子 CRC 对比，中间张量全部 ≤3 码 → 差异只在尾部。
2. `out/dbg_native_vs_sim.py`：拼合测试（native 框/类 + sim 关键点、反向）锁定差异分布在关键点行。
3. 对照导出图（Netron/onnx）确认 kpt 分支无 Sigmoid 节点。

## 证据

| 项 | 修复前 | 修复后 |
|---|---|---|
| 10 例 out0 最大差 | 177.73 | **0.000122**（门 <1e-3） |
| 门判定 | FAIL | **PASS**（`build/instrument/s3_check.json`） |
| 板/native mAP50 vs sim | 0 / 0（标签源错误） | **0.2222 / 0.2222**（改读 `data/visbench52/bench_coco.json`） |

检测路径回归（防改坏原功能）：`build/instrument/s0_check_regress.json` — 10 例 out0 差 1.53e-4，mAP50 两侧同为 0.3312，与 12-02 S0 部署日志一致，PASS。

## 裁判脚本修正

`scripts/check_pl_full.py`（42 行）：姿态用例（out0 56 行）的 mAP 评审改用 visbench52 的人工复核标注（原从 `data/m3fd_person.yaml` 取检测标签，姿态用例下 GT 为空导致两侧恒 0，门失去第二条腿）。

## 下游

门 3 通过解锁 E7b（板端 `test_pl_full` 对拍 + 门 6 计时）；解码公式已在真实图结构层面与 ultralytics `head.py` 对齐，E8 `pose_live` 直接沿用。
