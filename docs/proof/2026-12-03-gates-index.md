# 门 1–8 状态一览（2026-12-03 收录）

> 单门详情见同目录三份 PROOF 与 `build/instrument/*.json`；尺子与海选见 `docs/skeleton_bench.md`。
> 部署基线：`export/pose_int8_layer_table.json` + `pose_int8_params.npz` + `assets/regression/pl_blob.bin`（**勿用** `*_cs.json`——见门 6 遗留）。

| 门 | 判定 | 关键数字 | 证据 |
|---|---|---|---|
| 门1 量化 | **PASS**（2/3 判据） | AP 掉点 −0.38 pt（CI 重叠）；匹配位移 P50 0.59/0.70/1.87 px；≥96px OKS 0.694 < 0.70 → **FAIL 项** | `build/instrument/pose_sim_eval_s2.json`、`docs/skeleton_bench.md` §2 |
| 门2 ORT 权重 | **PASS** ×2 | 78 层 × 3 组，mismatches=0（新旧导出各一次） | `build/ort_conv.log` |
| 门3 native | **PASS** ×2 | out0 1.22e-4（修复前 177.7；根因=关键点 x/y 误加 sigmoid） | `e9_native_check.json`、`2026-12-03-s3-native-tail.md` |
| 门4 HLS csim | **PASS** ×2 | 78 层 ERR=0，615 s | `gate4_csim.json`、`2026-12-03-gate4-csim.md` |
| 门5 板端整网 | **PASS**（骨架首次上板） | out0 5.8e-4，mAP 两侧一致 0.2222；conv 165.4 ms 与成本模型 +3% | `e9_board_check_v2.json`、`2026-12-03-gate5-gate6.md` |
| 门5a driver 逐层 | FAIL（仪器口径） | 仅 4 层全量失配（layer 6/9/10/11），整网正确 → driver 调用/比对与 tb、pl_full 不一致，待定位 | `build/e7b_gate5_run.log` CSV |
| 门6 速度 | **FAIL** | 整帧 371.9 ms（门 ≤240）：conv 165.4（合规）+ glue 141.8（concat 112 ms float requant）+ tail 50.7 | `e7b_gate5_gate6.json`、GLUE_BY_KIND 日志 |
| 门7/8 域内+实时 | 未判 | 需室内自采域评测与 pose_live 实机（工具已就绪） | `docs/skeleton_bench.md` §4–5 |
| 门9 投篮指标 | **9-S PASS（sim-replay，带边界）**；**9-0 PASS**（8关节 1.00/落框 1.00，阴性对照 FAIL）；**9b 仪器口径 PASS**（pairwise 膝2.1/髋1.9/肘2.3/肩2.3/倾1.3/降0.014 ≤ σ_target）+保持口径 FAIL(scale)（人体慢漂移主导）；**9c PASS**（侧身深浅蹲：膝 Δ26.9≥6.2、髋 Δ16.7≥5.6、肘 Δ19.4≥6.9、肩 Δ35.2≥6.9；髋降/躯干倾未判有因）；**9-P PASS（带边界，SPL 公开动捕 582 球）**：参考带建立（肘角举球点 78.8° 与文献吻合）、每人一致性基准（最佳膝 SD 2.2°）、2.7fps 干跑检出 84%（拨投式结构性检不出）；**9d 未判**（无篮筐；9-P 公开素材路线：参考带/一致性/干跑已建立，NBA 广播素材经 9-P6 实测**不能替代 9d**——场景契约不匹配，详见 docs/shot_metrics.md §7c–7d） | `out/gate90_fresh2.jsonl`、`out/hold_*_side*.jsonl`、`out/spl/`、`data/spl-open-data/`（gitignored）、`build/instrument/gate9_precond.json`、`gate9b_hold.json`、`gate9c_squat.json`、`gate9P_eval.json`、`docs/shot_metrics.md` §6–7c |

## 已定位待执行的修复（E9 尾单）

1. **导出器 concat 真共域**（glue 142→~40 的正路）：`--concat-share` 现状只做地址别名——域合并循环只遍历引擎摆放算子（`pl`），Concat 是 ARM 胶水不在其中，拼接段各带自己的校准域（实测 model.2 三段 0.1861/0.1861/0.1184 vs 目的 0.1872）。修法：把 concat 目的域反向传播给源张量。
2. **tail 转置回退**（+4.5 ms 净亏，位恒等无害）：`pl_full.cpp` 中 `tsc` 置 false 一行。
3. **driver 4 层失配定位**（仪器问题，优先级低）：对照 `gen_engine_vectors.py` 记录布局与 driver 头解析（h[16]）。
4. 上述任一改动后重跑链：门1（15 min）→ 门2（2 min）→ 门3（4 min）→ 门4 csim（10 min）→ 门5/6 上板（3 min）。

## 遗留与触发条件

- **E5 QAT 条款已触发**（≥96px OKS int8 0.694<0.70 且相对 fp32 掉 4 pt）：室内域判定（E10）前维持 visbench52 校准；若室内也 <0.70 → `quantize=8` QAT。
- **v2 RTL 触发条件**：E9 软件侧压榨后整帧仍 >240 ms，则携剖面数字提 v2（深度可分离进引擎 / 胶水上 PL / 提频）。
- 精度主矛盾 = 320 输入 + COCO 权重零样本（FP32 在 COCO300 真值 ≥96px OKS 也仅 0.691），对策按序：室内域实测 → 输入升档 → 域内微调。

## 2026-12-05 增补：门 5（S2d-1 多行 mode 2，slim7 位流）

| 项 | 判定 | 关键数字 | 证据 |
|---|---|---|---|
| 门 5 数值（mode 2 多行） | **PASS** | 10 例 out0 vs 整数黄金 max 4.88e-04（≤1e-3），== v4d 逐位；10×102 算子数据区指纹 0 不一致 | `docs/proof/2026-12-05-s2d1-gate5-stale-exe.md`、`build/board_r6_opcrc.log` |
| 门 6 速度（当前态） | 298 ms（3.34 fps），仍未达 ≤240 | quant 14.1 / conv 159.2 / glue 79.6（concat 50 引擎、add 10.2、maxpool 13.5 ARM、resize 5.8 ARM）/ tail 46.3 | `build/board_r3_console.log` |
| 12-04 晚"数据错乱" | 已破案：旧 exe 撞新位流，非 bug | 复刻二进制输出 md5 与失败输出 10/10 相同 | 同 proof 文档证据链 6–7 |
