# ShootLooker — Zynq-7020 上的端侧投篮动作辅助

> 本项目基于 Zynq-7020 与 USB 摄像头，以端侧检测、推理、量化与实时标注为目的，为使用者提供投篮动作优化辅助。

On-device human pose estimation on a Zynq-7020 (PetaLinux + Vitis HLS) with a plain USB camera — no GPU, no cloud, everything runs on the board.

## 这是什么

硬件就两样：一块正点原子 Zynq-7020 V2 开发板，一个普通 USB 摄像头。板子自己完成采集、人体检测、17 关键点骨架推理和实时标注。

动机很朴素：练投篮需要反馈，肉眼看视频又慢又主观。ShootLooker 想做到的是——你对着摄像头投篮，板子实时画出骨架，并给出这一球的硬指标：屈膝最低点的膝角/髋角、举球点的肘角、躯干前倾、髋部下沉……用数字代替"感觉不对"。指标定义与判据见 [docs/shot_metrics.md](docs/shot_metrics.md)。

整个仓库同时也是一次"端侧 AI 全链路"的完整实践：PTQ 量化 → 导出 → C++/HLS 推理引擎 → FPGA 卷积加速 → 板端 C++ 应用 → 上位机可视化，每一步都有验收门和可复核的证据。

## 效果图

| 单帧 | 一次投篮全程（filmstrip） |
|---|---|
| ![板端单帧骨架](docs/img/shot_frame_s2.png) | ![投篮序列](docs/img/shot_strip_s2.png) |

画面来自板端摄像头实拍（320px 级输入）。彩色骨架是板端 int8 模型逐帧推理后渲染的；条带图上沿的彩色小条是逐球相位事件（屈膝最低点 DIP、出手伸展 EXT 等），带 REJ 的是被质量门否决的候选相位。

## 技术选型

把主要决策和当时的理由摆在一起，省得读代码才能猜出原因：

| 决策点 | 选了什么 | 为什么 |
|---|---|---|
| 硬件平台 | Zynq-7020（PS：双核 ARM Cortex-A9 跑 PetaLinux；PL：FPGA 结构） | 先在 ARM 上跑通全链路拿基线，再把热点逐块下沉到 PL——软硬协同有一条渐进路线，不用一步到位 |
| 模型 | yolov8n-pose @ 320 输入 | 三候选海选实测裁决：yolo11n AP 增益 +0.6 pt（< 3 pt 门）；yolo26n 预测延迟 227 ms 超门且 dw/MatMul/TopK 算子覆盖差，一票否决；yolov8n 零深度可分离、零 MatMul，78 层全部可落自家引擎 |
| 量化 | PTQ int8，visbench52（M3FD 可见光 52 图 142 人）校准 | 掉点 −0.38 pt AP（CI 重叠），受控；QAT 条款备而未发 |
| 推理引擎 | C/C++ + Vitis HLS 写卷积引擎（BRAM 行缓冲 + 流水线） | HLS 迭代远快于 RTL；正确性交给 csim / 原生 tb / 板端逐层指纹三道门 |
| 评测基准 | COCO person-300 公共参照 + M3FD visbench52 + SPL 公开动捕 582 球 | 公共口径可对表，域内与动捕口径可判真，不靠单一数据源自嗨 |

已知代价也写清楚：320 输入是延迟预算内的选择，精度主矛盾在输入尺寸而非 int8（FP32 在小目标上 OKS 也只有 0.69）——对策按序：室内域实测 → 输入升档 416 → 域内微调。见 [docs/skeleton_bench.md](docs/skeleton_bench.md)。

## 项目成果

每个数字都对应一道验收门和一份可复核的证据（[docs/proof/](docs/proof/)，一览见 `2026-12-03-gates-index.md`），截至 2026-12-05：

| 维度 | 硬数字 |
|---|---|
| 端侧整网（门 1–5） | int8 量化掉点 −0.38 pt AP；78 层权重与 ONNX Runtime 零差；HLS 仿真 78 层 0 错；板端整网 out0 误差 5.8e-4，mAP 与 PC 模拟器一致（0.2222） |
| 推理性能（门 6） | 整帧 372 → **298 ms**（≈3.3 FPS）；瓶颈定位到姿态导出 concat（~50 ms），v7 平铺引擎已过三道仿真门、预期压到 ~11 ms（位流待建） |
| 投篮指标（门 9） | 膝/髋/肘/肩角、髋下沉、躯干前倾：复测误差 1.3–2.3°（σ 目标 2–3°）；SPL 公开动捕 582 球建立参考带，肘角 78.8° 与文献吻合；单人一致性最佳 SD 2.2° |
| 摄像头链路 | 4 格式 × 6 分辨率实测矩阵；YUYV 720p 整机挂死已定位并用带宽闸防护 |
| 工程沉淀 | 9 道验收门全部留证据链；一键引导 / 一键连通测试 / 上位机三联回放工具链 |

## 正在进行

- 🚧 **门 6 速度收口**：v7 引擎建位流 → 板测 concat ≤12 ms；第 2 个引擎实例待面积腾挪后补上。
- ⏳ **门 7/8**：室内自采域评测 + 实时性实测（采集与时序工具已就绪）。
- ⏳ **门 9d**：有篮筐场景的出手判定（NBA 公开素材已实测不可替代，需自采）。
- 🧯 **备而未发**：E5 QAT 条款已触发（≥96px OKS int8 0.694 < 0.70），室内域判定前维持现状。

一句话：**功能已经跑通，现在是在把速度做上去。**

## 三条命令跑起来

```
python tools\boot_linux.py          # 板子在 U-Boot / 刚复位 → 引导 Linux + 配网（已在 Linux 则只补配网）
python tools\camera_link_test.py    # 摄像头连通测试：抓拍 + 帧率 + 回传 + 解码 + 统计，末行 PASS / FAIL
python tools\bssh.py --alive        # 只探活
```

PC 依赖：Python 3.10 + `pyserial tftpy opencv-python numpy`，Windows OpenSSH。引导用的 `zImage`/dtb 来自一份现成 PetaLinux 2020.2 镜像（本机 `D:\tftp_root`，复现需自备）。

实时画面与逐球反馈走上位机：

```
python tools\host\pose_studio.py    # 主画面 + 事件条 + 逐球三联回放（连板即自动落盘 jsonl + 帧）
```

## 摄像头实测（2026-12-02）

采集口 `/dev/video0`（`/dev/video1` 是元数据口，不是图像）。

| 格式 | 分辨率 | 帧大小 | 实测帧率 | 结果 |
|---|---|---|---|---|
| MJPG | 640x480 | 51 KB | — | PASS |
| MJPG | 1280x720 | 133 KB | 24.62 fps | PASS |
| MJPG | 1920x1080 | 236 KB | 51.74 fps | PASS |
| MJPG | 3840x2160 | 526 KB | — | PASS |
| YUYV | 640x480 | 614 KB | 24.62 fps | PASS |
| YUYV | 1280x720 | — | — | **禁用：整机挂死** |

一条值得记住的实测教训：**YUYV 1280x720 一开流，串口和网络会同时无响应**（推测 USB 带宽/驱动边界）。所以板端脚本里加了带宽闸，未压缩格式只允许 ≤640x480——别用 FORCE=1 绕过它。方法与事故记录见 [docs/camera_link_test.md](docs/camera_link_test.md)。

## 目录导览

| 路径 | 内容 |
|---|---|
| `AGENTS.md` | 写给 AI 编码代理的路由与铁律（人也值得读，先读这个） |
| `accel/` | FPGA 加速引擎：HLS 源码 `conv_engine.cpp` + 测试平台 `tb_engine.cpp` |
| `deploy/zynq/` | 板端 C++ 应用：v4l2 采集、DMA、PL 引擎驱动、解码、`pose_live.cpp` 主程序 |
| `deploy/pl/` | PL 位流与部署脚本 |
| `tools/` | PC 侧工具：串口 / 引导 / 板端 ssh / 摄像头连通测试 |
| `tools/host/pose_studio.py` | 上位机：实时骨架画面 + 事件条 + 逐球三联回放 |
| `scripts/` | 量化导出、向量生成、板端仿真评测等 Python 流水线 |
| `shot_metrics/` | 投篮指标 Python 包：角度定义、事件分割、逐球判定 |
| `docs/` | 板级环境、摄像头实测、模型选型结论 |
| `docs/proof/` | 每道验收门的证据链 |
| `tests/` | Python 侧测试 |

## 给编码代理

本仓库大量工作由 AI 编码代理完成，人类负责出题与验收。根目录的 `AGENTS.md` 是代理的入口：症状路由表 + 铁律（串口独占、带宽闸、说通过前先拿证据……）。想用 Claude Code / Codex 之类的代理接着做，让它先读 `AGENTS.md` 就能上手。

## 许可与模型

- 代码：[MIT](LICENSE)。
- 预训练权重 `yolov8n-pose.pt` 来自 Ultralytics（AGPL-3.0），**不入库**；复现方式见 [docs/provenance.md](docs/provenance.md) 与 `tools/fork_baseline.py`。
- 效果图为作者本人出镜的板端实拍渲染，随仓库以 MIT 发布。
