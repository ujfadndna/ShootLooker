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

## 现在到哪一步了

为了不骗自己，我把进度拆成一道道"验收门"，每过一道都留下可复核的证据（[docs/proof/](docs/proof/)，一览见 `2026-12-03-gates-index.md`）。截至 2026-12-05：

- ✅ **骨架已在板上跑通**（门 1–5）：int8 量化掉点 −0.38 pt AP；78 层权重与 ONNX Runtime 零差；板端整网 10 例误差 5.8e-4，mAP 与模拟器一致。
- ✅ **投篮指标可用**（门 9 大半）：膝/髋/肘/肩角度、髋下沉、躯干前倾等指标已在自采素材与 SPL 公开动捕（582 球）上验证，每人一致性基准最佳 SD 2.2°。
- 🚧 **速度未达标**（门 6，目标整帧 ≤240 ms）：当前 298 ms（≈3.3 FPS）。瓶颈已定位在姿态导出的 concat（~50 ms）；FPGA 卷积引擎 v7 已过原生/HLS 仿真、预期把它压到 ~11 ms，位流待建、板测待做。
- ⏳ 待做：室内实机评测（门 7/8）、有篮筐场景的出手判定（门 9d）。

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
