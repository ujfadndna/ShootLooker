# 可见光人体骨架识别（Zynq-7020 V2，现有硬件）实施计划

> 2026-12-02 经用户批准。前置调研：`docs/research/2026-12-02-basketball-pose-four-questions.md`。
> 红外版骨架计划（Yolo_Red，`~/.qoder-cn/plans/soft-heath-tern.md`）的 Stage A 结论与 Stage C–E 设计直接沿用，域换成可见光。

## 目标
板子用**现有引擎位流（R@125，RTL 不动）**，对板载可见光相机的 320×320 整帧输出 COCO-17 骨架，PC 端叠加显示；每一环都有独立裁判。

## 已确认的决定
- 素材：COCO val 公开集做客观基线 + 板载相机室内自采做域内检查；球场素材后补再微调。
- 代码：从 Yolo_Red 复制所需脚本/驱动/位流到 ShootLooker 再改，Yolo_Red 不动。
- 口径：整帧 320、多人、≥4.2 FPS；人 ≥96 px 骨架可用，<32 px 只画框。

## 验收门（沿用骨架计划 §6，补可见光条款）
| # | 环节 | 裁判 | 门 |
|---|---|---|---|
| 1 | fp32 → int8 模拟器 | pycocotools：COCO val 有人图 300 张的 AP^kp，按人高 <32 / 32–96 / ≥96 px 分层 | 掉 ≤ 2 pt；关键点位移 ≤1 px (P3/P4)、≤2.5 px (P5) |
| 2 | int8 权重 | ORT MatMulInteger（新增层 × 3 组随机输入） | 0 差 |
| 3 | ARM 尾部 | 原生 mock 逐算子 CRC 对模拟器；out0 | 逐位同；< 1e-3 |
| 4 | 引擎 | HLS csim 全部卷积层 | ERR=0 |
| 5 | 板端 | engine_driver + test_pl_full 向量对拍 | ERR=0；out0 < 1e-3 |
| 6 | 速度 | PLFULL_OPTIME=1 | 整帧 ≤ 240 ms，与成本模型预测 ±10% |
| 7 | 域内精度 | 室内自采 ≥100 帧，两教师共识（yolov8x-pose + RTMPose-l）为尺 | OKS 均值 ≥ 0.70（≥96 px）；翻转一致性 ≤ 1.5 px |
| 8 | 实时 | pose_view + GIF；静态人抖动日志 | 抖动 p95 ≤ 2 px；连续 30 min 不挂 |

已知临界点：Stage A 实测拆域后 P4 位移步长 1.08 px，略超门 1 的 1 px。按回退条款处理：实测确认后，要么把门放宽到 1.25 px，要么 P4 关键点只对 ≥96 px 的人显示，结论写进 PROOF。

## 事实依据
- 引擎原生能跑关键点分支：9 个 dense 卷积 `model.22.cv4.*`，K=2304 的那层走现有拆分路径；成本模型预测 +14.3 ms → 卷积 160.6 ms，整帧 ≈ 216–240 ms（Yolo_Red `build/instrument/engine_model_pose.md`）。
- 可见光零样本就在域内（COCO 权重）。红外版必须微调，可见光先零样本跑通，是否微调由门 7 决定。
- 采集只能用 YUYV 640×480@24.6 fps：YUYV ≥800×600 会整机挂死，MJPG 板上无解码器。现有 PL 预处理位流是红外 256×192 专用，预处理放 ARM。
- int8 关键点头必须拆 xy / v 两个量化域（`pose_kpt_range.md`：合并域 P4 步长 1.46 px 超门）。
- arena 16 MiB，现用 10.96 MB，预计升到约 12 MB。
- 写死点（已核对）：`pl_quant_export.py:134`（6 头）、`gen_board_blob.py:75`（`<7i`）、`pl_full.cpp:227-229`（heads 6）、`pl_full.cpp:583-678`（tail 只解 5 通道）、`ir_infer.cpp:287/292/328/337`（5×2100）、`decode.h`（Det 无关键点）、`pl_int8_sim.py:196`、`check_pl_full.py:50-51`；`ir_infer.cpp:17` 无条件依赖 ncnn。

## 方案
- **A 模型**：yolov8n-pose @320（nc=1），COCO 权重零样本为 v1。
- **B 采集与预处理（ARM）**：YUYV 640×480 → NEON 降采样 letterbox → 320×320（内容 320×240，上下各 40 行填 114）→ `PlFull::run`；解码按 640×480 反算。
- **C 新板端应用 `pose_live`**（不依赖 ncnn）：采集线程 + 推理线程 + TCP，沿用 IRYR / IRYF 协议，JSON 加 `kpts`。
- **D PC 端**：`host/pose_view.py` 画点画边。

## 步骤
- **S0 复用基线（0.5 天）**：`tools/bssh.py` 加 `push_dir`；fork 脚本复制源码/位流/权重并写 `docs/provenance.md`；不改代码交叉编译 test_pl_full；`boot_linux.py --dtb ir-yolo-edge-pl.dtb` 部署后复现 `ENGINE_BOARD_ERR=0` 与 `out0_max_abs_diff < 1e-3`。
- **S1 可见光尺子（1 天）**：COCO val2017 → `data/visbench300`；FP32 零样本 AP^kp@320 基线；板载相机室内自采 ≥100 帧（需用户入镜约 10 分钟）；产出 `docs/skeleton_bench.md`。
- **S2 导出链（2 天）**：`pl_quant_export.py` 头数 9 + 角色标签 + 末端 kpt 卷积拆 xy(34)/v(17) + arena 断言；`gen_board_blob.py` 头数按计数 + 角色 + blob 版本；`pl_int8_sim.py` 关键点评测路径。过门 1、2。
- **S3 驱动与解码（2 天）**：`pl_full.cpp` 按角色取头（断言 64/1/34/17）、`tail()` 解全部 2100 锚点 → out0 56×2100、旧 6 头 blob 回退；解码公式以本机 ultralytics 源码对拍；`decode.*` 加 kpt；过门 3、4。
- **S4 板端应用（2 天）**：`pose_live.cpp` + CMake 新目标（不链 ncnn）→ 交叉编译 → 板测。过门 5、6。
- **S5 上位机与演示（1 天）**：`host/pose_view.py`（v>0.5 画点、两端可见画边、身高门）；GIF；抖动日志。过门 8。
- **S6 域内评测（1 天）+ 微调（按需 2–3 天）**：两教师共识 + 6 条确定性 QC 规则 → 门 7；不达标则伪标签微调（imgsz 320、flip_idx、<32 px 关键点 v=0）→ 重过门 1–7。
- **S7 收尾（0.5 天）**：PROOF 骨架章节、README / AGENTS 回填、清理 `out/plan_scratch`。

工期约 8–10 个工作日（不含微调）。

## 风险与对策
- **板子共享**（参考项目 12-05 冻结、12-07 截止）：PC 侧先行；板上产物放 `/root/shootlooker`，位流文件名 `pose_engine.bin`；跑前 `ps` 确认没有别的引擎用户。用同一份 R@125 位流，不影响参考项目部署。
- **FPS 超 240 ms**：备选把关键点通道 51→34（仅 xy）。
- **COCO 下载慢或失败**：退回 images.cocodataset.org 的 val2017.zip，或先用自采集。
- **相机**：只用 YUYV 640×480；板测期间开着串口监听。
- 位流不动，不需要 Vivado MCP。

## 不做
RTL / 位流；跟踪与时序平滑；3D；球与投篮指标（骨架做实后另出计划）；MJPG 采集。

## 现场遗留
- ShootLooker 目前不是 git 仓库；要版本管理先 `git init`（执行时与用户确认）。
- 调研报告：`docs/research/2026-12-02-basketball-pose-four-questions.md`。
- `out/plan_scratch/` 是投篮指标内核的已验证代码（24 个测试通过），骨架阶段结束后复用或删除。
