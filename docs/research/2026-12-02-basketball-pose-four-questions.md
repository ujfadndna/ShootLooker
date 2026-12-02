# 投篮姿态指标：四个问题的调研结论

日期：2026-12-02　范围：Zynq-7020 V2 + USB 摄像头，为篮球运动员提供投篮姿态/动作指标　项目性质：非商用
配套：工程计划 `docs/superpowers/plans/2026-12-02-basketball-pose-metrics.md`　检索工具：`tools/research/lookup.py`

## 0. 一页结论

**能做、不能做、应该先做什么，由三组一手数字决定：**

| 事实 | 数字 | 来源 |
|---|---|---|
| 引擎算力 | 64 lane × 125 MHz = 8 GMAC/s 峰值；板上实测 6.8 GMAC/s | `D:/Yolo_Red/docs/full_pl_report.md`、`build/instrument/engine_model_pose.md` |
| 整帧姿态推理 | YOLOv8n-pose @320：卷积 165 ms + ARM 胶水 → **≈ 216–220 ms（4.5 FPS）** | 同上 + `tools/research/model_budget.py` 校准（150.5 vs 板测 149.0 ms） |
| 相机帧率 | 1080p MJPG 51.7 fps；720p / VGA 24.6 fps | `docs/camera_link_test.md` |
| 投篮时的角速度 | 肘峰值 637–1212 °/s，腕约 1500–1731 °/s | França 2021 综述 [R7] |
| 量化研究用的采样率 | 240 fps × 3 机位（罚球 2D 生物力学） | Wang 2026 [R15] |
| 要分辨的效应量 | 命中 vs 不命中：肘角差 2–6°，个体 SD 3–4°；Holm 校正后 12 个变量全不显著 | Wang 2026 [R15] |
| 多相机专业无标记系统的误差 | 篮球出手动作：膝 7.2°、肘 16.7–22.2°、腕 18–27° RMSD（"可接受"门槛 ≤5°） | Thomas 2025 [R17] |
| 单目 3D 在运动动作上 | 常规数据训练的 SOTA 模型 MPJPE 214 mm，领域微调后 65 mm；速度估计不行 | AthletePose3D [R53] |

由此得到的四条判断：

1. **出手瞬间的前臂/手腕指标在现有硬件上测不准**，连 10 相机 120 Hz 的专业系统都有 17–27° 误差 [R17]。
   误差预算（`model_budget.py angles`）：人物 256 px 高 + 关键点 2 px 噪声 → 肘角在接近伸直时 1σ = 5.5°，比要分辨的效应量还大。
2. **球的飞行指标不依赖人体关键点精度**，而且是业界验证过的路线（Noah 的 45/11/0：入篮角 45°、过篮心 11 英寸、左右 ±3 英寸 [R21]）。
3. **采集率必须与推理率解耦**：相机能出 52 fps，引擎只有 4.5–15 fps。做法是环形缓冲 + 事件触发的"片段分析"，而不是逐帧实时。
4. **先立尺子再选模型**：COCO 的 OKS 是按框面积归一化的粗尺（`pycocotools/cocoeval.py:192-233`），分辨不出 1 px 与 10 px 的差别；指标验收必须用"角度误差 / 计时误差 / 厘米"对金标准。

## 1. 本机一手事实（比任何文献都硬）

| 项 | 实测 / 建模值 | 出处 |
|---|---|---|
| PL 引擎 | dense 卷积专用：groups=1、k∈{1,3}、cin·k² ≤ 2048、无空洞；输出通道按 64 lane 分 tile | `D:/Yolo_Red/accel/conv_engine.cpp`、`scripts/pose_engine_cost.py` |
| 引擎偏好 | YOLOv8n-pose @320：1147 MMAC → 165 ms（7.0 GMAC/s）；RTMPose-t @192×256：355 MMAC → 99 ms（3.4 GMAC/s）。MAC 少 3 倍、耗时反而更多：MobileNet / ShuffleNet / LiteHRNet / CSPNeXt 的深度可分离卷积在 64-lane 引擎上是错配 | `out/research/model_budget.md`（`python tools\research\model_budget.py models` 重算） |
| 关键点头量化 | 关键点回归做 int8 必须拆 xy / v 两个量化域，否则 P4 步长 1.46 px 超门 | `D:/Yolo_Red/build/instrument/pose_kpt_range.md` |
| ARM | A9 INT8 NEON 卷积约 0.28 GMAC/s，是引擎的 1/25；fp32 ncnn 整帧 1340 ms | `docs/board_bringup.md`、`full_pl_report.md` |
| 相机 | USU Camera 4K（a000:b111），USB 2.0 高速；YUYV ≥ 720p 会整机挂死 | `docs/board_env.md` §4–§5 |
| 已有的姿态基准方法论 | 空模型下界 AP 0.059 → 零样本 0.125 → 双教师共识 0.93–0.99；pycocotools 独立裁判；按身高分层 OKS；6 条确定性 QC 规则 | `D:/Yolo_Red/build/instrument/pose_stage_a.md` |

### 1.1 误差预算：人物像素高度 → 关节角 1σ（度）

公式 σθ = σpx·√(1/a² + 1/b² − 2cosθ/(ab))，段长取 Winter/Dempster 人体比例 [R32]；θ 是解剖学关节角（伸直 = 180°）。

| 人物身高 H(px) | 肘 90° σ=1px | 肘 90° σ=2px | **肘 170° σ=2px** | 膝 170° σ=2px |
|---|---|---|---|---|
| 192 | 2.6 | 5.2 | **7.3** | 4.8 |
| 256 | 1.9 | 3.9 | **5.5** | 3.6 |
| 384 | 1.3 | 2.6 | **3.6** | 2.4 |
| 512 | 1.0 | 1.9 | **2.7** | 1.8 |
| 640 | 0.8 | 1.6 | **2.2** | 1.5 |

读法：要分辨 2–6° 的效应量，测量 1σ 应 ≤ 1–1.5° → 需要"≥ 512 px 高 + 1 px 精度"。而 320 整帧输入里运动员只有约 216 px 高，精度 2–3 px → 出手瞬间肘角噪声 6–8°。

### 1.2 OKS 为什么不能当验收尺子

OKS = Σ exp(−d²/(2·(2σ_k)²·area)) / N_visible [R52]。肘部 σ_k = 0.072，人物 256 px 高、框按 0.45H×H 估时：偏差 2 px → 单点得分 0.997；10 px → 0.92；15 px → 0.83。
一个"OKS 0.9"的模型，肘部仍可能偏 10 px，换成角度就是几十度。**模型选型可以用 COCO AP 做横向比较，指标验收必须另立尺子。**

### 1.3 帧率 vs 转速：每帧转过的角度

| 帧率 (fps) | 帧间隔 ms | 肘 900 °/s | 肘 1212 °/s | 腕 1500 °/s |
|---|---|---|---|---|
| 4.5（板端整帧） | 222 | 200° | 269° | 333° |
| 25（VGA 采集） | 40 | 36° | 49° | 60° |
| 52（1080p 采集） | 19 | 17° | 23° | 29° |
| 240（文献高速机） | 4 | 3.8° | 5.0° | 6.2° |

板端 4.5 FPS 的两帧之间，肘关节已经把整个伸肘动作做完了——它只能当"关键帧抓拍"，不能做轨迹。

## 2. 问题 (1)：顶尖的人会做、而你没提到的动作

按"会改变做法"排序。每条给出证据和落点。

| # | 动作 | 为什么（证据） | 落到计划 |
|---|---|---|---|
| 1 | **先写误差预算，再选模型** | §1.1–1.2：模型精度要到"像素/人物身高"这一级才与指标挂钩；OKS 饱和 | P0 |
| 2 | **用机位换维度**：矢状面正交视角 + 标定 | 罚球研究标准做法：侧向机位离罚球线 6 m、高 1.5 m、光轴垂直于运动平面 [R15]；Kinovea 效度研究建议 90° 正交视角 [R26]；单目 3D 精度对视角和人物尺度敏感 [R54] | P1 |
| 3 | **采集率与推理率解耦**：环形缓冲 + 出手事件触发，事后分析片段 | 相机 52 fps vs 引擎 4.5–15 fps；片段还能保留原始数据供以后用更好的模型重算 | P4 |
| 4 | **把球当一等公民**：弹道拟合得出手角/速/高、入篮角/深度/左右 | 篮球生物力学研究的核心变量是球的出手参数 [R1][R2][R7]；商用系统 Noah 只做这一族 [R21]；SHOTLAB 自己的定位里也写了"运动物体追踪" | P0 内核 → P1 标注 → P2 |
| 5 | **按可测性取舍指标**：下肢、慢相位、球可行；出手瞬间上肢关节角降级为研究输出 | 多相机无标记系统在篮球出手动作上肘/腕 RMSD 17–27°，作者结论"测不出有意义的差异"[R17]；§1.1 | 指标字典 `confidence` 字段 |
| 6 | **只用相对变化，不比绝对值** | 同上 [R17]："避免直接比较绝对运动学值，关注相对变化"；命中/不命中的差别在 Holm 校正后全部不显著 [R15] | P5 验收设计 |
| 7 | **领域数据 + 教师伪标签，不信零样本** | 常规数据训练的 3D 模型到运动动作 MPJPE 214 mm [R53]；"模仿动作"训练不迁移到真实动作 [R54]；你们自己的红外基准零样本 0.125 vs 教师 0.93 | P1–P3 |
| 8 | **自定义关键点集**：球心、投篮手、头顶、足尖 | COCO-17 没有手、足尖、头顶：腕角、踝跖屈、真实身高都算不了 | P3 |
| 9 | **事件分割 + 滤波 + 写明 ±1 帧计时不确定度** | 速度不是差分出来的：AthletePose3D 明确"关节角波形相关性强，速度估计有限" [R53]；AthleticsPose 的提膝速度有偏差 [R54] | P0 内核 |
| 10 | **统计设计先行**：G*Power 样本量、Holm 校正、被试内设计 | Vencúrik 按 G*Power 需 n=175、实得 48 [R8]；Wang 的 12 变量 Holm 后全不显著 [R15] | P1、P5 |
| 11 | **在引擎约束下设计网络**：少而肥的 dense 卷积 | §1：RTMPose-t 的 MAC 只有 1/3 却更慢；成本模型已对板测校准 | P3 |
| 12 | **曝光/快门控制** | 腕部 3–5 m/s [R15]，1/60 s 曝光模糊 5–8 cm（60 px/m 下 3–5 px），直接吃掉 §1.1 的 σpx | P1、P4 |
| 13 | **量化按"像素步长"审** | 你们已证：合并域 P4 步长 1.46 px 超门 [pose_kpt_range.md] | P3 |
| 14 | **金标准分级 + 外部仪器**：双手机三维重建、Kinovea 人工数字化、手机 App 测跳高、智能球 | OpenCap 关节角 MAE 4.5° [R23]；Pose2Sim 多视角流程 [R24]；My Jump 被引 862 [R28]；94fifty 类智能球精度研究 [R20] | P1、P5 |
| 15 | **知情同意与数据治理** | 拍的是运动员（学校场景含未成年人）；与是否商用无关 | P1 |
| 16 | **对硬件边界诚实，并写清升级路径** | 多人实时、240 fps、上肢出手瞬间，7020 + USB 2.0 相机做不到 | 决策 D6 |

## 3. 问题 (2)：最原始的底层材料

### 3.1 先用本机的一手材料

`D:/Yolo_Red` 里的板测日志、引擎成本模型、姿态 Stage A 结论（见 §1）。它们回答的是"这块板子到底能算多快"，任何论文都给不了。

### 3.2 检索方式说明

通用搜索工具本次被限流，仅有的几条摘要还**没有链接、且与官方来源不符**：它给的 RTMPose-tiny 是"≈4.5M 参数、AP≈61"，官方 README 是 3.34M / AP 68.5 [R43]；它给的 SportsPose arXiv 编号 2506.02243 实际是一篇无关的 GNN 论文（SportsPose 真实编号 2304.01865 [R55]）。
所以全部条目改为直连官方索引（Crossref、OpenAlex、GitHub API、arXiv 摘要页）与原始页面核验，工具是 `tools/research/lookup.py`，原始输出在 `out/research/`。

### 3.3 材料清单（全部带 DOI 或官方地址）

**A. 篮球投篮生物力学原始论文**（多数开放获取）

| 文献 | 用途 |
|---|---|
| Miller & Bartlett 1996 [R1]；Okubo & Hubbard 2006 [R2]；Hudson 1985 [R3]；Gablonsky & Lang 2005 [R4] | 投篮运动学与出手动力学的奠基文献 |
| Okazaki & Rodacki 2012 [R5]；Okazaki, Rodacki & Satern 2015 综述 [R6] | 距离对出手参数的影响；综述用于追原始研究 |
| França 等 2021 系统综述 [R7] | 变量清单、角速度数值、研究空白 |
| Vencúrik 等 2021 [R8]；Caseiro 2023 [R10]；França 2022 [R11]；Čabarkapa 2023 [R12]；Botsi 2024 [R13]；Li 2024 [R14] | 2 分 / 3 分、性别、水平、疲劳、防守压力下的运动学；方法学与统计范式 |
| Wang 等 2026 [R15] | 240 fps 三机位罚球 2D 分析；效应量与多重比较教训 |
| Mahto 等 2026 [R16]；Li 等 2025 [R64]；Deng 2025 [R65] | 计算机视觉 / 深度姿态做投篮分析的近期工作 |
| Thomas 等 2025 [R17] | 无标记 vs 标记式动捕做篮球出手：上肢误差的硬证据 |
| Abdelrasoul 2015 [R20]；Ueyama 2024 [R18]；Erčulj 2015 [R19] | 智能球精度；最优出手轨迹训练；投篮类型与命中 |

**B. 标准、教科书、统计方法**

ISB 运动学报告规范 [R29]，关节坐标系定义 Part I / II [R30][R31]；Winter 教材 [R32]（分段比例表）；Butterworth 截止频率估计 [R33]；1 € 滤波 [R34]；Bland & Altman [R35]；ICC 报告规范 [R36]；G*Power [R37]。

**C. 验证工具链与无标记动捕**

OpenCap [R23]（单目版 2026 [R66]）；Pose2Sim [R24]；Sports2D [R25] 及其信度研究 [R39]；Kinovea 效度 [R26][R27]；My Jump [R28]；
无标记 vs 标记式动捕对比：Song 2023 [R38]、Hamilton 2024 [R40]、Motte dit Falisse 2025 [R42]；3D 姿态用于无标记动捕的综述 [R41]。

**D. 姿态模型：原论文 + 官方代码 / 配置 / README**

RTMPose [R43]（README 表：RTMPose-t 256×192：3.34M 参数、0.36 G、AP 68.5；ncnn-FP16 在骁龙 865 上 9.02 ms）；
Ultralytics 官方表 [R44]（YOLOv8n-pose mAP50-95 50.4、"FLOPs"9.2B；YOLO11n-pose 50.0 / 7.5B。注意它的 FLOPs 是 2×MAC）；
YOLO-Pose [R45]；BlazePose [R46]；RTMO [R47]；ViTPose [R48][R49]；HRNet [R50]；Sapiens [R51]；OKS 官方实现 [R52]；
综述 [R63]。本机 mmpose 1.3.2 自带全部官方配置（`.mim/configs/body_2d_keypoint/`），已用于 §1 的预算筛查。

**E. 运动场景的 3D 姿态与数据集**

AthletePose3D [R53]；AthleticsPose [R54]；SportsPose [R55]；SportsMOT [R56]；WorldPose [R57]；
通用 3D：Human3.6M [R58]、3DPW [R59]、VideoPose3D 基线 [R60]、MotionBERT [R61]、WHAM [R62]。

**F. 开源社区现状**（GitHub API，2026-12-02）

| 仓库 | Star | 许可 | 备注 |
|---|---|---|---|
| ultralytics/ultralytics | 63,924 | AGPL-3.0 | 非商用无障碍；将来商用需授权 |
| open-mmlab/mmpose | 8,105 | Apache-2.0 | 官方配置 + 训练框架 |
| Tau-J/rtmlib | 708 | Apache-2.0 | RTMPose / RTMO / RTMW 的无 mmcv 推理 |
| perfanalytics/pose2sim | 908 | BSD-3-Clause | 多视角无标记运动学 → OpenSim |
| davidpagnon/Sports2D | 362 | BSD-3-Clause | 视频 → 2D 姿态 → 关节角，可作角度定义的外部参照 |
| opencap-org/opencap-core | 394 | Apache-2.0 | 双手机三维运动学 + 动力学 |
| utahmobl/opencap-monocular | 255 | 未声明 | 单手机版 |
| google-ai-edge/mediapipe | 37,990 | Apache-2.0 | BlazePose 33 点（含世界坐标 3D） |
| Kinovea/Kinovea | 535 | GPL-2.0 | 人工数字化，教练/生物力学常用 |
| calvinyeungck/AthletePose3D | 88 | 未声明 | 数据 + 代码 |
| ChristianIngwersen/SportsPose | 64 | 未声明 | 12 机位动捕 |
| MCG-NJU/SportsMOT | 237 | 未声明 | 多目标跟踪 |

"pose estimation + Zynq/FPGA" 在 GitHub 上搜不到成型项目（1 星、0 结果两类）。OpenAlex 上也没搜到直接对口的论文——**这只说明我搜的这些关键词没有命中，不等于不存在**；同芯片加速器的文献以你们参考项目 `next_round_optimizations.md` 的一手清单为准（未在本次复核）。

**G. 商用系统的公开方法论**

Noah [R21]：45/11/0。HomeCourt [R22]：首页只说"出手角度一致性"，没有任何精度或帧率声明。RSPCT 页面抓取失败。

## 4. 问题 (3)：分析方法与专业工具（按阶段）

| 阶段 | 方法 | 工具 / 来源 |
|---|---|---|
| 指标定义 | 解剖学关节角（伸直 = 180°）、事件时刻（dip / set point / release）、单位、验收精度 → 指标字典 | ISB [R29-31]；França 变量清单 [R7]；本项目 `metrics/dictionary.py` |
| 误差预算 | 关键点噪声 → 关节角噪声；帧率 → 每帧转角；OKS 饱和 | `tools/research/model_budget.py angles`；§1 |
| 机位与标定 | 矢状面正交、距离 6 m、高 1.5 m；ChArUco 内参；地面 / 篮筐平面单应 | Wang [R15]；Puig-Diví [R26]；`tools/calib/calibrate.py` |
| 金标准 | 双手机 60 fps 三维重建；关键帧 Kinovea 人工数字化（两名评分者）；手机 240 fps 慢动作做球的出手状态 | OpenCap [R23]；Pose2Sim [R24]；Kinovea [R26] |
| 伪标签与 QC | 大模型教师（RTMPose-l / yolov8x-pose / ViTPose）→ 双教师 OKS 共识 → 确定性 QC → 人工抽检 | 你们 `pose_bench.py` 的方法；标注工具 CVAT |
| 模型 | 学生模型在引擎预算内选型（YOLOv8n-pose 裁剪输入 192–256；或自设计 dense top-down）；领域微调；自定义关键点 | Ultralytics [R44]；mmpose [R43]；`model_budget.py models` |
| 量化 | 自做 PTQ，关键点头拆 xy / v 域；INT8 后按像素步长与角度误差复核 | `D:/Yolo_Red/scripts/pl_quant_export.py`；量化综述 [R68] |
| 事件与滤波 | 事件分割；低通（Butterworth 残差分析或 Yu 1999）；交互场景可用 1 € 滤波；写明 ±1 帧 | [R33][R34] |
| 一致性统计 | Bland–Altman 偏差与一致限；ICC(2,1)；被试内设计；G*Power；Holm 校正 | [R35][R36][R37]；`eval/agreement.py` |
| 球轨迹 | 已知 g 的最小二乘抛物线拟合 → 出手状态、入篮角；篮筐标定后出深度 / 左右 | Noah [R21]；`metrics/ballistics.py` |
| 板端 | HLS 引擎 + 成本模型 + 模拟器/ORT 独立裁判 + 板测门（沿用参考项目的对拍链） | `D:/Yolo_Red/AGENTS.md`、`docs/full_pl_report.md` |

## 5. 问题 (4)：能"铁证如山"的外部工具与客观指标

按证据强度从低到高排。每一级都有独立于"我们觉得好"的裁判。

**L0 模型级（选型用，不做验收）**：COCO val 的 AP / AP50 / AP75（pycocotools [R52]），与公开数字可比；
在自采数据上用空模型下界 + 教师上界夹住（你们的方法）。另报"关键点误差 / 人物身高"（归一化像素），因为 OKS 饱和。

**L1 指标级（真正的验收尺）**：每个指标对金标准的 MAE、SD、95% 一致限（Bland–Altman [R35]）、ICC(2,1) [R36]。
金标准：双手机三维重建（OpenCap 类，关节角 MAE 4.5° 的量级 [R23]）+ 人工数字化抽检（Kinovea ICC 0.99–1 [R26]）。
判据：MAE ≤ 字典里的 `sigma_target`，ICC ≥ 0.90，一致限宽度 ≤ 2 × 文献效应量下界。

**L2 外部仪器（与视觉方法完全独立的测量）**：
- 球：智能球（94fifty 类）的入篮角与持球时间 [R8][R20]；手机 240 fps 慢动作人工读球的出手速度。
- 跳高：My Jump App [R28] 或 跳垫 / Vertec。
- 出手高度、篮筐位置：卷尺 + 标定。

**L3 工程级（板端没算错）**：板端输出 = PC 端 INT8 输出（逐位或 ≤1e-6）；INT8 相对 FP32 的角度误差增量 ≤ 1°；
每片段延迟、吞吐实测；1 小时连续运行无挂死。沿用参考项目的"模拟器 → ORT 独立裁判 → 板测"三层证据。

**L4 产品级（对教练有用）**：
- 重测信度：同一球员两次拍摄，指标 ICC ≥ 0.90。
- 已知组效度：教练评定的专家 / 新手差异方向与文献一致（如远距离出手速度更高、出手角更低 [R5][R7]）。
- 评分者一致性：教练对"问题标签"的 Cohen's κ。
- 多重比较：Holm–Bonferroni 校正后报告（吸取 [R15] 的教训）。
- 预注册：采样前用 G*Power 定样本量并写进数据卡。

## 6. 对本项目的直接推论

1. **指标分三层**（详见计划的指标字典）：
   - v1（现有硬件有望达标）：球出手角 / 速 / 高、入篮角、dip 时刻膝 / 髋角、set point 肘 / 肩角与躯干前倾、髋部下沉、跳高、dip→出手时长、训练内稳定性。
   - research（误差预算表明难达标）：出手瞬间肘伸直角、落点深度 / 左右。
   - 做不了（单相机矢状面）：左右对齐、肘外翻、腕角、踝跖屈——需要额外观或自定义关键点。
2. **可行域**（仅卷积，引擎预测）：YOLOv8n-pose @192² 66.5 ms（15 FPS 上限）、@256² 108 ms（9 FPS）；整帧 @320 加胶水约 220 ms。
   ResNet50 / HRNet / RTMO / YOLOX-Pose 在原生输入下 0.55–3.3 s/帧，不在可行域。
3. **架构**：固定机位的单人训练位 + 片段分析。相机 52 fps 进环形缓冲，出手事件触发，板端在数秒内出报告。

## 7. 没查到 / 没验证的

- HomeCourt 的指标定义与精度：首页不公开。RSPCT 页面抓取失败。
- FineBasketball 数据集：OpenAlex 未检出，未核实。
- 候选模型在篮球画面上的实际关键点噪声 σpx：没测，是 P2 的第一件事。
- SportsPose / AthleticsPose / AthletePose3D 的数据许可条款：没读原文。
- Human3.6M / MPII / 3DPW 的许可原文：没重读；按惯例仅限非商用研究，用前到官网核对。
- YUYV ≥ 720p 让板子挂死的根因：未知（`docs/board_env.md` §5）。
- USB 2.0 接口能否换更高帧率的相机（如 240p@120fps）：没验证。
- Kalali 2019、Zhai 2023 等同芯片加速器文献：引自参考项目清单，未复核。

## 8. 复现检索

```
python tools\research\lookup.py openalex "basketball jump shot kinematics" --rows 5
python tools\research\lookup.py batch out\research\q_basketball_oa.txt
python tools\research\lookup.py fetch "https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmpose/README.md" out\research\rtmpose_readme.md
python tools\research\model_budget.py angles
python tools\research\model_budget.py models
```

## 参考文献

- [R1] Miller S, Bartlett R. J Sports Sci 1996. doi:10.1080/02640419608727708
- [R2] Okubo H, Hubbard M. J Sports Sci 2006. doi:10.1080/02640410500520401
- [R3] Hudson JL. Res Q Exerc Sport 1985. doi:10.1080/02701367.1985.10608445
- [R4] Gablonsky JM, Lang AS. SIAM Review 2005. doi:10.1137/S0036144598339555
- [R5] Okazaki VHA, Rodacki ALF. J Sports Sci 2012. PMC3737873
- [R6] Okazaki VHA, Rodacki ALF, Satern MN. Sports Biomech 2015. doi:10.1080/14763141.2015.1052541
- [R7] França C, Gomes BB, Gouveia ÉR, Ihle A. IJERPH 2021;18(6):3283. doi:10.3390/ijerph18063283
- [R8] Vencúrik T, Knjaz D, Rupčić T, Sporiš G. IJERPH 2021;18(3):934. doi:10.3390/ijerph18030934
- [R9] Nakano N, Fukashiro S, Yoshioka S. Sports Biomech 2018. doi:10.1080/14763141.2018.1480728
- [R10] Caseiro A, França C, Faro A, Gomes BB. Acta Bioeng Biomech 2023. doi:10.37190/abb-02205-2023-04
- [R11] França C, Gouveia ÉR, Coelho-e-Silva MJ, Gomes BB. Acta Bioeng Biomech 2022. doi:10.37190/abb-01995-2021-06
- [R12] Čabarkapa D, et al. JFMK 2023;8(3):129. doi:10.3390/jfmk8030129
- [R13] Botsi V, Bourdas DI, Travlos AK, Bakirtzoglou P. JFMK 2024;9(4):278. doi:10.3390/jfmk9040278
- [R14] Li F, Dukarić V, Očić M, Li Z. Applied Sciences 2024;14(20):9582. doi:10.3390/app14209582
- [R15] Wang P, Xu Y, Li Y, Chen C. Front Sports Act Living 2026. doi:10.3389/fspor.2026.1834844
- [R16] Mahto S, Kaur G, Gupta S, Majhi V. IEEE ICSCSS 2026. doi:10.1109/icscss69635.2026.11646044
- [R17] Thomas C, Nolte K, Schmidt M, Jaitner T. Biomechanics 2025;5(4):100. doi:10.3390/biomechanics5040100
- [R18] Ueyama Y, Harada M. Sci Rep 2024. doi:10.1038/s41598-024-51190-9
- [R19] Erčulj F, Štrumbelj E. PLoS ONE 2015. doi:10.1371/journal.pone.0128885
- [R20] Abdelrasoul E, Mahmoud I, Stergiou P, Katz L. Procedia Engineering 2015. doi:10.1016/j.proeng.2015.07.200
- [R21] Noah Basketball, Methodology. https://noahbasketball.com/methodology
- [R22] HomeCourt. https://www.homecourt.ai/
- [R23] Uhlrich SD, et al. PLoS Comput Biol 2023. doi:10.1371/journal.pcbi.1011462
- [R24] Pagnon D, Domalain M, Revéret L. Sensors 2021;21(19):6530. doi:10.3390/s21196530
- [R25] Pagnon D, Kim H. JOSS 2024. doi:10.21105/joss.06849
- [R26] Puig-Diví A, et al. PLoS ONE 2019. doi:10.1371/journal.pone.0216448
- [R27] Pueo B, Penichet-Tomás A, Jiménez-Olmedo JM. Physiol Behav 2020. doi:10.1016/j.physbeh.2020.113144
- [R28] Balsalobre-Fernández C, Glaister M, Lockey RA. J Sports Sci 2015. doi:10.1080/02640414.2014.996184
- [R29] Wu G, Cavanagh PR. J Biomech 1995. doi:10.1016/0021-9290(95)00017-C
- [R30] Wu G, et al. J Biomech 2002 (Part I). doi:10.1016/S0021-9290(01)00222-6
- [R31] Wu G, et al. J Biomech 2004 (Part II). doi:10.1016/j.jbiomech.2004.05.042
- [R32] Winter DA. Biomechanics and Motor Control of Human Movement, 4th ed. Wiley, 2009.
- [R33] Yu B, Gabriel D, Noble L, An KN. J Appl Biomech 1999. doi:10.1123/jab.15.3.318
- [R34] Casiez G, Roussel N, Vogel D. CHI 2012. doi:10.1145/2207676.2208639
- [R35] Bland JM, Altman DG. Lancet 1986. doi:10.1016/S0140-6736(86)90837-8
- [R36] Koo TK, Li MY. J Chiropr Med 2016. doi:10.1016/j.jcm.2016.02.012
- [R37] Faul F, Erdfelder E, Lang AG, Buchner A. Behav Res Methods 2007. doi:10.3758/BF03193146
- [R38] Song K, Hullfish TJ, Scattone Silva R, Silbernagel K. J Biomech 2023. doi:10.1016/j.jbiomech.2023.111751
- [R39] Kim L, Kim H, Ko S, Lee JH. Korean J Sports Med 2025. doi:10.5763/kjsm.2025.43.4.254
- [R40] Hamilton RI, et al. J Bodyw Mov Ther 2024. doi:10.1016/j.jbmt.2024.04.033
- [R41] Desmarais Y, Mottet D, Slangen P, Montesinos P. CVIU 2021. doi:10.1016/j.cviu.2021.103275
- [R42] Motte dit Falisse A, Uhlrich SD, Chaudhari AS, Hicks JL. IEEE TBME 2025. doi:10.1109/TBME.2025.3530848
- [R43] Jiang T, Lu P, Zhang L, et al. RTMPose. arXiv:2303.07399；README https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose
- [R44] Ultralytics 官方文档 https://docs.ultralytics.com/models/yolov8/ 与 /models/yolo11/（Pose (COCO) 表）
- [R45] Maji D, Nagori S, Mathew M, Poddar D. CVPRW 2022. doi:10.1109/cvprw56347.2022.00297
- [R46] Bazarevsky V, et al. BlazePose. arXiv:2006.10204
- [R47] Lu P, Jiang T, Li Y, Li X, et al. RTMO. CVPR 2024. doi:10.1109/cvpr52733.2024.00148
- [R48] Xu Y, Zhang J, Zhang Q, Tao D. ViTPose. NeurIPS 2022.
- [R49] Xu Y, et al. ViTPose++. TPAMI 2023. doi:10.1109/tpami.2023.3330016
- [R50] Sun K, Xiao B, Liu D, Wang J. HRNet. CVPR 2019. arXiv:1902.09212
- [R51] Khirodkar R, et al. Sapiens. ECCV 2024. doi:10.1007/978-3-031-73235-5_12
- [R52] Lin TY, et al. Microsoft COCO. ECCV 2014. doi:10.1007/978-3-319-10602-1_48；OKS 定义见 `pycocotools/cocoeval.py` `computeOks`
- [R53] Yeung CK, Suzuki T, Tanaka R, Yin Z, Fujii K. AthletePose3D. CVPRW 2025. doi:10.1109/cvprw67362.2025.00592；arXiv:2503.07499
- [R54] Suzuki T, Tanaka R, Yeung C, Fujii K. AthleticsPose. ACM MMSports 2025. doi:10.1145/3728423.3759402；arXiv:2507.12905
- [R55] Ingwersen CK, et al. SportsPose. CVPRW 2023. doi:10.1109/cvprw59228.2023.00550；arXiv:2304.01865
- [R56] Cui Y, et al. SportsMOT. ICCV 2023. doi:10.1109/iccv51070.2023.00910
- [R57] Jiang T, et al. WorldPose. ECCV 2024. doi:10.1007/978-3-031-72655-2_20
- [R58] Ionescu C, et al. Human3.6M. TPAMI 2014. doi:10.1109/tpami.2013.248
- [R59] von Marcard T, et al. 3DPW. ECCV 2018. doi:10.1007/978-3-030-01249-6_37
- [R60] Martínez J, Hossain R, Romero J, Little JJ. ICCV 2017. doi:10.1109/iccv.2017.288
- [R61] Zhu W, Ma X, Liu Z, Liu L, et al. MotionBERT. ICCV 2023. doi:10.1109/iccv51070.2023.01385
- [R62] Shin S, Kim J, Halilaj E, Black MJ. WHAM. CVPR 2024. arXiv:2312.07531
- [R63] Kappan MM, et al. Artif Intell Rev 2025. doi:10.1007/s10462-025-11430-4
- [R64] Li S, Chung SP, Ge X, Dhaka A, et al. ETT 2025. doi:10.1002/ett.70320
- [R65] Deng H. Systems and Soft Computing 2025. doi:10.1016/j.sasc.2025.200334
- [R66] Gilon S, Miller EY, Uhlrich SD, et al. OpenCap Monocular. arXiv:2603.24733
- [R67] Blott M, et al. FINN-R. ACM TRETS 2018. doi:10.1145/3242897
- [R68] Gholami A, Kim S, Dong Z, Yao Z, et al. arXiv:2103.13630
