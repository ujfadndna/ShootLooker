# 可见光骨架识别 · 尺子与海选（skeleton_bench）

> 汇总所有客观评测：量化门 1（指标定义与复测）、模型海选、COCO300 基线、室内自采域内评测。
> 数据与产物：`data/visbench52`（M3FD 可见光 52 图 142 人）、`data/visbench300`（COCO val person-300）、`build/instrument/*.json`。

## 1. 门 1 指标定义（v2，2026-12-03 起生效）

废弃 raw-anchor 位移（背景锚点噪声主导，读数 20–50 px 无意义）。新门三条：

1. **AP 掉点** ≤ 2 pt，附按图 bootstrap（≥1000 次）95% CI，报告 CI 是否重叠。
2. **匹配后解码关键点位移**：int8 与 fp32 各自完整解码（conf 0.05 + NMS 0.45）后按框 IoU≥0.5 配对，逐关键点比 (x,y)，报 P50/P95，按来源尺度（P3/P4/P5）与人物身高桶（320 输入下 <32 / 32–96 / ≥96 px）分层；门：P3 ≤1 / P4 ≤1.25 / P5 ≤2.5 px。
3. **≥96 px 人的 OKS** ≥ 0.70，且 int8 相对 fp32 掉 ≤2 pt（绝对）与 ≤2%（相对）。

实现：`scripts/pose_sim_eval.py`；逐次结果 `build/instrument/pose_sim_eval_s2.json`。

## 2. visbench52 复测（2026-12-03，52 图 142 人，oracle-box 协议）

| 指标 | int8 | fp32 | 判定 |
|---|---|---|---|
| AP^kp | 0.0707 [CI 0.037, 0.117] | 0.0669 [CI 0.033, 0.113] | 掉点 −0.38 pt，CI 重叠 → **PASS** |
| 匹配位移 P50（320 px） | 全体 0.75；P3 0.59 / P4 0.70 / P5 1.87 | — | **PASS**（门 1 / 1.25 / 2.5） |
| 匹配位移 P95（320 px） | 全体 4.18；≥96px 人 5.09 | — | 记录（不设门） |
| OKS ≥96 px（n=10） | 0.694 [CI 0.60, 0.78] | 0.734 [CI 0.64, 0.82] | **FAIL**：低于 0.70 门，掉 4.03 pt / 5.49% |

- **门 1 总判定：2 过 1 FAIL。** FAIL 触发 E5 的 QAT 回退条款（计划 §4-E5）。
- 注意样本量：≥96 px 只有 10 人，CI 宽；结论方向可信（与 12-02 旧 json 的 −4 pt 一致），幅度待室内/COCO300 扩样复核。
- 副产物：57 对匹配、20 对无 GT、6 对尺度不匹配被剔除——协议与剔除数都落盘在 json。

## 3. 模型海选（E4，进行中）

预算表（`out/research/model_budget_wave1.md`，R@125 成本模型已校准 −1.8%）：

| 候选 @320 | dense MAC | 预测卷积 ms | 引擎外算子 |
|---|---|---|---|
| yolov8n-pose（在位） | 1147 M | **164.8** | 无（0 dw，0 MatMul） |
| yolo11n-pose | 923 M | 157.0 | 7 dw 层 + 2 MatMul（C2PSA 注意力） |
| yolo26n-pose | 1262 M | **227.0** | 14 dw 层 + 4 MatMul；e2e 头另有 TopK/GatherElements |

初步判断：yolo26n-pose 预测 227 ms 超 180 ms 门且算子覆盖差，**延迟一票否决**；yolo11n-pose 待 AP@320 跑分后按判据裁决。换模型判据：AP@320 高 ≥3 pt 且覆盖 ≥95% 且 ≤180 ms，三者同时满足才换。

**跑分结果（2026-12-03，person-300 同协议，ultralytics val @320，GPU）：**

| 候选 @320 | pose mAP50-95 | pose mAP50 | 预测卷积 ms | 判定 |
|---|---|---|---|---|
| yolov8n-pose（在位） | 0.1968 | 0.3622 | 164.8 | **STAY** |
| yolo11n-pose | 0.2032（+0.64 pt） | 0.3649 | 157.0 | AP 增益 <3 pt，不达标 |
| yolo26n-pose | 0.2361（+3.9 pt） | 0.3957 | 227.0 | AP 达标但延迟/覆盖不达标，一票否决 |

**结论：STAY yolov8n-pose@320。** 附注：①三者绝对值远低于官方 640 表（0.504/0.500/0.572）是子集与分辨率口径差异，横向可比即可；②yolo26n-pose 若将来换更快引擎（RTL v2）可重新入围；③yolo26n 的 e2e 头（TopK/GatherElements）已导出验证可行，但同样落 ARM。产物：`build/bakeoff_val_results.json`、`build/bakeoff_onnx/onnx_stats.json`、`out/research/model_budget_wave1.md`。

## 4. COCO300 基线（E3 PC 半边，2026-12-03）

FP32 yolov8n-pose @320 在 `data/visbench300`（COCO val person-300，**官方真值**，1194 个有效人标注）上，oracle-box 协议：

| 指标 | FP32 | 备注 |
|---|---|---|
| AP^kp | **0.128** [CI 0.093, 0.138] | AP50 0.282 |
| OKS ≥96 px（n=295） | **0.691** [CI 0.137, 0.943] | **FP32 也未过 0.70 域内门** |
| OKS 32–96 px（n=274） | 0.446 | CI 极宽 |
| 对 GT 位移 P50 / P95（320 px） | 3.61 / 19.3（全部）；≥96px 4.07 / 24.7 | n=6498 可见点 |

**清醒剂结论**：精度主矛盾不在 int8 量化（visbench52 上 int8 掉点小），而在"320 输入 + COCO 权重零样本"本身——连 FP32 都在 0.70 门下。门 7 的真实判决场是室内自采域（人物更大、场景可控、且可微调）；COCO300 是公共参照。若室内域也 <0.70，对策按序：输入提到 416 / 域内微调 / 关键人物 ROI 裁剪。产物：`build/instrument/fp32_bench300.json`、`scripts/fp32_bench300.py`。

## 5. 室内自采域内评测（E3 采集 + E10 评测，待用户时间窗）

≥300 帧 640×480 YUYV；用于 E5 校准重导出与 E10 两教师共识评测。时序工具就绪：`scripts/pose_temporal.py`（Accel px/帧² + 静态抖动 p95，门 8 用）。
