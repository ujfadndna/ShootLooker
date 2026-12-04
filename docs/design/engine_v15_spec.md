# 引擎 v1.5 改造规格（S1 · 机制级）

> 状态：草案 v1（2026-12-03）。门：S0.1 装得下判定 + S0.3 成本模型标尺（conv ∈ 109–133ms）。
> 本文是机制规格不是补丁；行号锚 `accel/conv_engine.cpp`（当前 HEAD）。

## L1 权重驻留重排（替代"简单 oc 内移"，修正确认）

**为什么不是 t 循环外移的朴素重排**：t 内移后权重（每 tile kwwords×256B，K=2048 时 ~131KB/层）
会按像素块重复流读，权重流量放大 P/pblk 倍，DDR 预算直接爆。正确形态：

- 层开始时把**全部 oc_tile 的权重字**（wp → `w[]` 现在只存当前 tile，改为 t×KG×(LANES/8) 全量缓存）
  + 每 tile 的 bias/q31/shift（现在每 tile 从 wp[p_off/32+…] 装入 L221-269，改为预取缓存）
  + 每 tile 的 ccorr（L226-232 现为 tile 开头重算 16384K−Σ128s；改为离线/装载期一次算好存 2KB BRAM，
    drain 时按 t 索引读取）全部驻留 BRAM。
- 输入改为**单遍流过**（不论 resident 与否）：像素块行装填一次，MAC 环按 (pixel, t) 二层展开，
  drain 按 t 选参数组并写对应 out 地址。
- 收益（S0.3 拟合口径）：−6.4ms（重读项 inw 只省非驻留层的 (t−1)/t——**修正计划里"−30ms"的旧估计**）。
- 代价：BRAM 最坏 +~35 tile（权重 131KB≈32 + 参数/ccorr ~3），83→118/140=84%，**逼近收敛风险线**
  （四道门纪律：BRAM>80% 影响时序收敛）。裁决权在 S0.1 VERDICT：若装不下，本项降级为
  "仅 t≤4 的层做权重驻留"（省一半 BRAM，收益约 −4ms）。

## L2 排水 RQ 4→8

- 锚点：L423 `for jb < LANES/RQ`（`partition u 编译期固定` 已就位），RQ 4→8 即排水拍数减半。
- 代价 +16 DSP（实测口径：RQ=4 现占 16 DSP，4/份）；169+16=185 ≤220 ✓。
- 收益（S0.3 两种口径）：px 项整项缩 3/4 = −11.1ms（上界）/ 纯排水 −6.1ms（下界）。预测取区间报。

## L3 描述符常量替换运行时形状乘除

- 锚点：L173-195 的 mul32u×9（P/STin/ST/bytes/v_den/rpb/pblk/sRSi/plane_words 等）与 sdiv×2；
  另 L410 drain 索引 `(oyRSo−oy0RSo)>>3 + (ox>>3)` 的乘法链。
- 改法：序列器描述符（docs/design/pl_desc_spec.md）增加"形状常量块"，每 op 由导出器预算好；
  引擎从描述符直读，删除 mul32u/sdiv 实例。估 −1.2K LUT、−9 DSP（评审口径）。
- 兼容：ARM 直写调试模式（seq_en=0）下这些常量也经新 s_axilite 寄存器写入（pl_full.cpp 同步改）。

## L4 控制路径插拍（150MHz stretch）

- 现关键路径：FSM 状态寄存器 → ccorr/ corr CE 控制线（R125 报告 WNS +0.118@8ns）。
- 改法：FSM 输出寄存器化（HLS `#pragma HLS INTERFACE` 不动，内层状态解码加一拍）+
  L221-269 的 tile 装载环与 MAC 环解耦（装载挪到 L1 缓存后只在层头做一次，天然消失）。
- 判据：csynth est ≤6.6ns 才冲 150；impl 后 physopt.dcp 判，不达回 125（整帧 ~145ms 仍达标计划）。

## 验证与门（S1 出口）

1. csim：tb_engine 78 层逐层 ERR=0（现 tb 已有；重排改动必须逐位同现行为——L1 只动数据摆放
   不动算术；RQ8 不动算术；L3 不动算术；L4 不动数值）。
2. csynth 资源门：LUT ≤32K、DSP ≤185、BRAM ≤120（L1 全量时）/ ≤100（L1 降级时）。
3. Vivado 四道门（复现构建先行：不动引擎先跑 deploy/pl_v2 复现 R125，fork 验证通过才进 L1-L4）。
4. 板测：门 5 逐层/整网 → 门 6 conv ∈ 109–133ms 且与 `scripts/pose_engine_cost.py` 预测 ±10%。

## 与 S0 的耦合

- S0.1 VERDICT：Slice 余量决定 L1 全量/降级/不做。
- S0.2 spec：L3 描述符常量块的字段清单以 `pl_desc_spec.md` §2 寄存器表为准，
  排水/封装行为以 `out/rtl_sim/spec.md` 舍入三定律为准（SRDHM/RDivPOT 逐位同 pl_requant.h）。
