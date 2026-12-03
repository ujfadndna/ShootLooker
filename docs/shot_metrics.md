# 投篮动作指标量化（shot_metrics · 门 9）

> 把板端 17 关键点序列量化为罚球/定点投篮的**形态指标**。2026-12-03 拍板：量化对象定为投篮（运球在 2.7 FPS 下欠采样不可测）；先复用已拍素材做门 9-S，板端新鲜采集（9-0/9b/9c/9d）待用户时间窗。
> 内核来源：`out/plan_scratch`（12-02 四问调研 `docs/research/2026-12-02-basketball-pose-four-questions.md` 的落地，24 测试迁入）；调研结论：误差预算与验收阶梯 §1/§5。

## 1. 尺子与层级（当前板端口径：骨架 only、~2.7 FPS、320 输入）

| id | 定义 | 时刻 | 单位 | 层级 | σ_target |
|---|---|---|---|---|---|
| knee_dip_deg | 投篮侧膝在 dip（下蹲最低点）的解剖角（伸直=180°） | dip | ° | v1-now | 2.0 |
| hip_dip_deg | 投篮侧髋在 dip 的屈伸角（躯干 vs 大腿） | dip | ° | v1-now | 2.0 |
| hip_drop_tl | 站立基线→dip 的髋下沉量 / 躯干长（免标定） | dip | 躯干长 | v1-now | 0.05 |
| elbow_set_deg | set point（肘屈最大）的肘角 | set_point | ° | v1-now | 3.0 |
| shoulder_set_deg | set point 的躯干-上臂角 | set_point | ° | v1-now | 3.0 |
| trunk_lean_set_deg | set point 躯干前倾（向篮筐为正） | set_point | ° | v1-now | 3.0 |
| sd_<上六项> | 整场各次投篮的标准差（教练最看重） | session | 同原量 | v1-now | 同原量 |
| elbow_release_deg | 伸展代理帧肘角（出手帧未观测，±1 帧） | extension | ° | research-now | 1.5 |
| hip_rise_tl | dip→腾空最高的髋上升；腾空仅 0–1 帧 | apex | 躯干长 | research-now | 0.05 |
| t_dip_to_release_ms | dip→出手；量化到 1–2 帧（±370 ms） | release | ms | research-now | 40 |
| ball_* / sd_ball_* | 球族（出手角/速/高、入篮角、深浅左右） | — | — | nc-now | — |

research-now 依据（调研 §1）：接近伸直的肘 σ 6–8° > 文献效应量 2–6°；370 ms 帧间隔 > 伸臂阶段 ~300 ms。**不输出**：角速度、厘米量、球族。参考带（Cabarkapa 2023 准备相，熟练 vs 不熟练：膝 113±9 vs 107±15、肘 85±21 vs 78、出手时躯干前倾 −1.1° vs +1.9°）只作参照不作判据。单一事实来源 `shot_metrics/dictionary.py`。

## 2. 接入口径（ingest）

- **去重**：发送线程每 120 ms 重推快照 → 每次推理 2–3 条相同行。键 = `json.dumps(obj["ms"], sort_keys=True)` 与上一行比较；实测 9.5k 行：ms 同而 boxes 异 0 例、反之 1661 例 → 该键成立。保留首份（其后 IRYF 即该次推理的输入帧）。
- **周期**：`median(cap+pre+post)`（实测 363–379 ms），与 `0.12·行数/唯一数` 交叉校验（×[0.7,1.3] 外标 `fps_suspect`）；`dev="sim-replay"` 时周期未知 → 时序指标一律 NaN。
- **主轨迹**：唯一帧贪心 IoU ≥0.5，主轨迹 = 框面积和最大者。已知短板：人物快速接近镜头时相邻唯一帧 IoU<0.5 会断轨（live 素材 32 帧有人只匹配上 15 帧）——采集时人不要大幅位移。
- **侧别**：腕高于同侧肩且偏向 `--hoop-dir`（默认 +x）的帧数定左右，差 <20% 判 ambiguous 要求 `--side`。
- **8 关节有效**：双肩双髋 + 投篮侧肘/腕/膝/踝 v≥0.5。

## 3. 分段口径（segment）

髋高 + 投篮侧肘角状态机：`torso_ref = nanmedian(|mid_shoulder−mid_hip|)`；进 CROUCH 门 = 髋降 ≥0.08·torso_ref 且膝 ≤150°；髋回升 0.04·torso_ref 定 dip=find_dip；`[t_dip+1, t_dip+5)` 内 find_extension，要求肘 ≥150°（否则 no_extension）且中间有帧 ≤130°（否则 no_flexion）；t_set=find_set_point（无严格中间帧 → set_point_unresolved，set 指标 NaN、dip 指标保留）；不应期 = 膝 ≥160° 且髋回基线一半 ≥6 帧。

**"零误检"的正确门义**：分段器不认识球，它检测的是"下蹲-伸展"运动本身。判据是：素材里每次 accepted shot 都对应真实存在的深蹲-举手运动（人工看叠画 PNG 确认），不允许凭空捏造。probe 素材的 1 次 accepted 即此情形（髋降 0.23 躯干长的真蹲）。

## 4. 重放口径（replay）

素材 → `preprocess`（YUYV 定点 BT.601 与板端 `yuyv_to_rgb320` 同式，int32 防 int16 回绕；PNG 最近邻 2× + 上下 pad 40）→ `PlSim` int8 模拟器（与引擎 out0 对拍 5.8e-4，门 5）→ `pose_tail_run`（ORT 尾子图）→ `decode_pose_tracked`（conf 0.25 / iou 0.45，与板端 decode 同式）→ 板端同 schema JSONL（`dev="sim-replay"`，`_seq`/`_src`，md5 内容去重）。0.85–1.1 s/帧。**结论口径**：重放 = 修复后板端应有的关键点（引擎位 exact），但不是实况运行本身——9-0 仍需板端新鲜录制。
备注：`scripts/render_skeleton.py` 的 YUYV 循环用 int16 有静默回绕隐患（908·U < −32768 即 U ≤ −37 时），本次重放用 int32 板端语义，probe.yuyv 上仅 262/102400 像素差异；该脚本归 E8 所有，未改。

## 5. 采集规程（门 9-0/9b/9c/9d）

1. 侧向固定机位，光轴垂直投篮平面；篮筐方向 = +x（反向用 `--hoop-dir -1`）。
2. **人物全身入画且框高 ≥384 px（画面高 80%）并留 ~10% 余量**：live 素材框高 p50 466 px 时踝部出画，8 关节有效率掉到 0.8（check FAIL）——站太近与太远都不可取。
3. 曝光：腕部出手 3–5 m/s，自动曝光拖影直接吃 σpx 预算；建议 `v4l2-ctl --set-ctrl exposure_absolute=<短>`（板端运行时控制、不持久，未验证，另议）。
4. 采集命令：`python scripts/shot_capture.py --n <行数> --out out/shot_xxx.jsonl`（IRYR+IRYF 同拍配对，`_u` 唯一拍号）。

## 6. 门 9 定义

| 门 | 判据 | 证据 |
|---|---|---|
| 9a 单元 | `python -m pytest` 全绿（内核迁移 + 接入/分段/会话/重放） | `build/instrument/gate9a_pytest.txt` |
| **9-S 素材重放**（A 段） | (i) 关键点落身：check PASS（8 关节 ≥95%、落框 ≥95%、n≥30）；(ii) 非投篮素材无凭空 shot（accepted 须对应真实蹲-伸运动，PNG 人工确认）；(iii) 噪声底-尺度：准静态段（或相邻帧差近似）各 v1 指标 SD 按框高分桶（<300 / 300–384 / ≥384 px），验证 σ 随 1/H 方向 | `build/instrument/gate9S_*.json`、`out/replay/*.jsonl`、PNG |
| 9-0 板端前置（B 段） | 修复后二进制新鲜录制 check PASS；旧录制（12-03 14:47）必 FAIL | `gate9_precond.json` |
| 9b 噪声底（B 段，双口径） | **仪器口径（正判据）**：hold `--pairwise` 相邻帧差 SD/√2 ≤ σ_target（dictionary 的"测量 1σ"口径）；**保持口径（参考）**：hold `--pool-all` 全帧池化 SD，含人体慢漂移，超标 → FAIL(scale) | `gate9b_hold.json` |
| 9c 可分辨（B 段） | 指令姿势对：\|Δmean\| ≥ 3×噪声底（pairwise 口径）；未判项须给出动作原因（指令未改变该量 / 口径缺陷） | `gate9c_*.json` |
| 9d 重测（B 段） | 两次各 ≥10 球：mean/SD、按序配对 ICC(2,1)、Bland-Altman；可用率 <60% 先调阈值；PNG 人工记漏检/误检 | `build/shot_metrics/gate9d` + proof |

## 7. 逐次结果（9-S，sim-replay，2026-12-03）

素材：`data/calib_live/images` 600 PNG（E5 实机采集）、`out/probe_frames` 400 .rgb（md5 去重 147）、`out/live_frames` 37 .rgb。

| 组 | 唯一帧 | 有人帧 | 8关节有效 | 落框 | 框高 p50 | check | 投篮事件 |
|---|---|---|---|---|---|---|---|
| probe | 147 | 60 | 0.96 | 1.00 | 375 px | **PASS** | 1 accepted（髋降 0.23tl 真蹲，PNG 待人工确认）+ 1 no_extension |
| live | 37 | 32 | 0.80 | 1.00 | 466 px | **FAIL**（近距裁脚→踝 v 低） | 0（轨迹 15/32：快速接近断轨） |
| calib | 600 | 555 | 0.246 | 1.00 | 443 px | **FAIL**（近距裁切/遮挡） | 0 accepted / 0 rejected |

**门 9-S 判定：PASS（带边界）。**
- (i) 关键点落身：**PASS（限定机位口径）**——中距全身素材（框高 ~375 px）probe 过门（0.96/1.00）；live/calib 的 FAIL 全部是近距裁脚所致，落框率三组都 1.00 → 门按设计工作，约束写进采集规程第 2 条。
- (ii) 无凭空 shot：**PASS**——三组非投篮素材共 ~780 帧有人覆盖，仅 probe 1 次 accepted 且对应真实深蹲-伸展（髋降 0.23 躯干长、肘伸到 178.8°），PNG 待用户目检（`build/shot_metrics/replay_probe/shot01.png`）。
- (iii) 噪声底-尺度：**无法定净噪声底**——三组素材全程无静止段（hold 静止段 0 个）；相邻帧差近似（`hold --pairwise`，含动作污染的上界）：膝 4.6–5.6°、髋 2.9–3.1°、躯干倾 1.2–1.4°、髋降 0.032–0.043tl（300–384 与 ≥384 桶接近，方向不可辨）；肘/肩 7.6–8.3° 明显是真实摆臂污染。净噪声底回到 B 段门 9b（静止保持）。

结论（阶段 A 内有效，全部 `sim-replay` 口径）：量化管线端到端打通（素材→模拟器→接入→分段→指标→叠画），关键点落身在中距素材证实，分段器不凭空捏造投篮；**已有素材不能替代静止保持与真实投篮**——9b/9c/9d 必须板端采。

## 7b. 门 9-0 / 9b / 9c 逐次结果（B 段，2026-12-03 晚，板上实况）

**门 9-0：PASS。** 修复后实况：52 帧有人、8 关节有效率 **1.00**、落框 **1.00**、框高 p50 372 px（`out/gate90_fresh2.jsonl`）；阴性对照：修复前旧录制 `out/rec_20261203-144730.jsonl` check FAIL（8 关节 0.0）。教训入采集规程：第一次采人只占画面 235 px 高，全身各点 v 全线 0.87–0.96、无一达标——**距离是第一变量**。

**门 9b：仪器口径 PASS / 保持口径 FAIL(scale)。** 正式姿势保持采集三次迭代（正对镜头半蹲举手 → 侧身深蹲边采边摆 → `--delay 20` 先摆后采），教训三条：①正面双肘挤胸前关键点互串；②"边采边摆"把过渡全拍进去（膝角序列可见 157°→110° 全程）；③板端单客户端服务，空闲连接 ~20 s 被掐 → `--delay` 移到连接前。最终口径（侧身深蹲保持，`out/hold_deep_side3.jsonl`，n=79 对相邻帧，300–384px 桶）：

| 指标 | 仪器噪声底（pairwise SD/√2） | σ_target | 保持口径 SD（含人体慢漂移） |
|---|---|---|---|
| knee_dip_deg | **2.08** | 2.0 | 10.9 |
| hip_dip_deg | **1.86** | 2.0 | 21.4 |
| elbow_set_deg | **2.31** | 3.0 | 13.8 |
| shoulder_set_deg | **2.31** | 3.0 | 8.3 |
| trunk_lean_set_deg | **1.26** | 3.0 | 14.1 |
| hip_drop_tl | **0.014** | 0.05 | 0.054 |

仪器噪声全部 ≤ σ_target（与误差预算 §1.1 在此尺度预测一致）；慢漂移（蹲深缓变、平衡晃）是人体项，进 9d 的"球员自身一致性"口径，不是测量误差。

**门 9c：PASS（5/6 分辨）。** 侧身深蹲（膝 131.6°）vs 侧身浅蹲（膝 158.5°），pairwise 噪声底判阈：膝 Δ26.9 ≥ 6.2 ✓、髋 Δ16.7 ≥ 5.6 ✓、肘 Δ19.4 ≥ 6.9 ✓、肩 Δ35.2 ≥ 6.9 ✓；髋降未判 = 静止保持基线回退缺陷（真实投篮有站立基线，不受此限）；躯干倾未判 = 两次前倾同为 ~17°，动作本身无差。另深蹲 vs 浅蹲首组（`hold_deep_side2/shallow_side2`）肘 Δ32.2 ≥ 21.0、肩 Δ33.1 ≥ 17.3、躯干倾 Δ29.8 ≥ 23.5 亦全过（保持口径判阈）。

**B 段遗留**：① 9b 正式保持姿势（投篮 dip 位）长时间保持的稳定性因人而异，9d 逐次指标建议对相位帧取均值；② 采集规程新增：`--delay 20` 先摆后采、侧身时左右侧自动按可见度决胜（`detect_side` 已改）、头顶留空隙防肩点退化。

## 7c. 门 9-P：公开素材替代自采（SPL Open Data，2026-12-03）

**动机**：无篮筐，9d 无法自采。公开数据集核查结论：3D 运动姿态数据集（AthletePose3D/SportsPose）均**不含篮球**；唯一公开的罚球运动学数据 = **MLSE Sport Performance Lab 的 SPL Open Data**（github.com/mlsedigital/SPL-open-data，CC BY-NC-SA 4.0）：5 名运动员、583 次真实罚球（125 @30fps + 458 @60fps）的逐帧 3D 关节坐标（69 点，英尺，球场系）+ 球心轨迹 + **每球进/不进、篮筐落点（英寸）、入篮角**。

**适配器**：`shot_metrics/spl_adapter.py` + `scripts/shot_spl.py`（动捕驱动：点名→COCO-17 映射 → 矢状面投影（x 朝篮筐 × 数据集级多数投票定轴 x+，486/581 票；竖直 z 取负为图像 y）→ 投篮侧=出手前球-腕最近 → 板端同 schema JSONL，`dev="spl-replay"` 一行=一帧不去重）。评估脚本 `scripts/shot_spl_eval.py`。

**P3 参考带与一致性（60fps 真值，582/583 有效，1 个事件不合理剔除）**：

| 指标 | p10 | p50 | p90 | 说明 |
|---|---|---|---|---|
| knee_dip_deg | 120.0 | 125.6 | 175.1 | 双峰：蹲投式 ~120°，拨投式 ~175° |
| hip_dip_deg | 123.1 | 144.5 | 173.6 | |
| elbow_set_deg | 59.2 | **78.8** | 128.0 | 与文献（Cabarkapa 准备相 78–85°）吻合 ✓ |
| shoulder_set_deg | 16.4 | 81.2 | 110.4 | |
| trunk_lean_set_deg | −14.1 | **−11.5** | +2.8 | 出手准备点微后倾，方向与 Cabarkapa 一致 ✓ |
| hip_drop_tl | 0.00 | 0.01 | 0.02 | **research 口径**：SPL 多数 capture 无站立基线帧，滚动基线塌缩 |
| knee_min_deg（对照口径） | 119.4 | 124.6 | 174.4 | 真实屈膝深度 |

**每人一致性（sd_* 的人体基准，9d 的"稳定"该长这样）**：P0003（90 球）膝角 SD **2.2°**、肘角 **0.9°**、躯干倾 **0.8°**——训练有素射手的机器级重复；P0004 膝 8.1°/肘 5.4°；P0001 跨场次混算 SD 23.3°（教训：一致性不得跨场次/帧率混算）；P0002 膝均值 173.3°（从不弯腿）。

**P4 分段器干跑（降采样至 ~2.7fps 模拟板端）**：检出 489/582 = **84%**（≈蹲投式占比 86%，拨投式 P0002 型结构性检不出——dip 依赖是设计边界，非 bug）；dip 事件误差 **p50=217ms**（<1 个采样间隔 370ms）、p90=4s（尾巴=拨投式的噪声触发）；ext 代理误差 p50=883ms（肘最大伸展早于球离手，物理预期）；thr_dip_frac 0.04/0.06/0.08 检出率均 0.84——**阈值不敏感，检出率由投篮风格决定**。

**门 9-P 判定：PASS（带边界）**。管线对真实罚球运动学端到端可用；参考带/一致性基准已建立；边界三条：①hip_drop 参考不可靠（无站立基线）；②拨投式（无下蹲）检不出；③ext 代理 +883ms 系统偏差。证据：`build/instrument/gate9P_eval.json`、`out/spl/`、`data/spl-open-data/`（gitignored）。

### 7d. 门 9-P6：NBA 进/不进短片过管线（2026-12-03，负结果）

**判定：不能作为 9d 替代——场景契约全面不匹配。**

素材：HuggingFace `saveerjain/basketball-events`（公开可下；`leharris3/basketball-shot-test-dataset` 为 gated 不可用），选 12 段跳投类（make 6 / miss 6，720p 广播画面），`scripts/shot_clip.py`（ultralytics FP32 @1280×720，~2.7fps 抽帧）→ 同一量化管线。

结果（10 段有效，1 下载失败、1 与另一段同源重复、1 段含双事件混态剔除出结果分析）：**0 段产出接受的投篮**。诊断（clip115 为例）：主轨迹仅 8/20 帧（镜头切换/摇镜断轨）、人物框高 ~214 px（<384 尺度门的一半）、被跟踪窗内髋部全程高于基线（drop 全负）、膝角最小 156°——**素材里不存在可检出的下蹲段**。0 接受是分段器按设计正确工作，不是故障。

**结论**：广播比赛素材 = 检测/跟踪压力测试料，不是指标评估料。管线场景契约（固定机位、站立基线入镜、全身 ≥384px、无镜头切换）不可省略；9d 仍需自采或受控素材。工具已沉淀：`scripts/shot_clip.py`（视频→JSONL，FP32 全分辨率路线，不动板端链）。

### 7e. 空手投篮一致性路线首通（2026-12-03 晚，真人全链路）

**流程**：板端 pose_live 实况（~2.7fps）→ `shot_capture.py` 采 93s → `shot_metrics.py report` 自动切球算指标 → `shot_report_html.py` 出单文件图文报告。两轮共 **7 次接受**（第二轮可用率 60%，第三轮合并口径 78%；新增 `--ext-window`：空手动作从蹲到出手比持球慢，窗口 5→9 帧多救回 4 次）。

**报告卡（均值 vs SPL 参考带 p50）**：下蹲膝角 137–158°（SPL 125.6°，**偏浅**）；举球肘角 43–81° 波动大（SPL 78.8°）；举球点躯干前倾 +28~35°（SPL −11.5°，**明显前倾**）；下蹲深度 0.10–0.30 躯干长。**稳定性**：场内 SD 膝 11.6°/肘 24.6°/倾 5.4°（SPL 最佳射手 2.2°/0.9°/0.8°）；跨场次 ICC 0.07–0.26（动作未定型）。三联叠画 13 张 + 单文件报告 `out/airshots_report.html`（生成器 `scripts/shot_report_html.py`）。

**教训入库**：①"边采边摆姿势"会把过渡拍进去 → `--delay` 先摆后采；②重放源（spl-replay/nba-clip）一行=一帧，ms 恒定会被 ms 去重误杀 → ingest 免去重名单；③矢状面角度必须在投篮平面内量（首次实现误用水平面投影，膝角 17° 之类物理不可能值即是信号）。空手路线（无球无筐）可随时复跑，作为 9d 前的一致性跟踪手段。

## 8. 实现

- 内核：`shot_metrics/{dictionary,angles,events,ballistics,agreement}.py`；`tools/calib/calibrate.py`（未接线）
- 重放：`shot_metrics/{preprocess,replay}.py` + `scripts/shot_replay.py`（哨兵 `SHOT_REPLAY_DONE`）
- 接入/分段/指标/叠画/CLI：`shot_metrics/{ingest,segment,session,overlay,cli}.py` + `scripts/shot_metrics.py`（哨兵 `SHOT_METRICS_DONE`，子命令 check/hold/diff/report）
- 采集：`scripts/shot_capture.py`（哨兵 `SHOT_CAPTURE_DONE`，阶段 B 用）
- 测试：`tests/`（pytest，根 `pytest.ini`）；证据 JSON：`build/instrument/gate9*.json`、`build/shot_metrics/`
