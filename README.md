# ShootLooker — Zynq-7020 V2 + USB 摄像头 · 端侧人体骨架识别

On-device human pose skeleton on a Zynq-7020 (PetaLinux) with a plain USB camera — no cloud involved.

> 目标：USB 摄像头接在 Zynq-7020 V2 板子上，板端完成人体关节骨架识别，不依赖云端。
>
> 当前进度（2026-12-05）：**骨架模型已在板端跑通**——门 1–5 全过（量化掉点受控、ORT 权重 0 差、HLS csim 78 层 0 错、
> 板端整网 10 例 out0 差 5.8e-4 且 mAP 与模拟器一致）。门 6（整帧 ≤240 ms）当前 367 ms 未过，根因已定位
> （姿态导出的 concat 逐行排空，~50 ms）；整平面平铺 v7 已过原生/HLS csim 门（无取余单元、LUT 收敛进门槛，
> 预期 concat ~11 ms），位流待建、板测待做；门 7/8 待室内实机评测。
> 尺子与海选结论见 [docs/skeleton_bench.md](docs/skeleton_bench.md)。

## 效果图

板端摄像头实拍（320px 级输入），int8 模拟器逐帧重放渲染：骨架叠加 + 逐球事件条
（红=DIP 蹬伸、黄=EXT 举球、紫=SET/Settle，判据见 [docs/shot_metrics.md](docs/shot_metrics.md)）。

| 单帧 | 一次投篮全程（filmstrip） |
|---|---|
| ![板端单帧骨架](docs/img/shot_frame_s2.png) | ![投篮序列](docs/img/shot_strip_s2.png) |

## 三条命令

```
python tools\boot_linux.py          # 板子在 U-Boot / 刚复位 → 引导 Linux + 配网（已在 Linux 则只补配网）
python tools\camera_link_test.py    # 摄像头连通测试：抓拍 + 帧率 + 回传 + 解码 + 统计，末行 PASS / FAIL
python tools\bssh.py --alive        # 只探活
```

PC 依赖：Python 3.10 + `pyserial tftpy opencv-python numpy`，Windows OpenSSH。引导用的 `zImage` / dtb 目前来自 `D:\tftp_root`。

## 实测（2026-12-02）

摄像头 `USU Camera 4K`（a000:b111，UVC，USB 2.0 高速），采集口 `/dev/video0`。

| 格式 | 分辨率 | 帧大小 | 实测帧率 | 结果 |
|---|---|---|---|---|
| MJPG | 640x480 | 51 KB | — | PASS |
| MJPG | 1280x720 | 133 KB | 24.62 fps | PASS |
| MJPG | 1920x1080 | 236 KB | 51.74 fps | PASS |
| MJPG | 3840x2160 | 526 KB | — | PASS |
| YUYV | 640x480 | 614 KB | 24.62 fps | PASS |
| YUYV | 1280x720 | — | — | **禁用：整机挂死** |

详见 [docs/camera_link_test.md](docs/camera_link_test.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `AGENTS.md` | 给编码代理的路由与铁律（先读这个） |
| `tools/board_serial.py` | 串口控制台：`read` / `login` / `exec`（COM12） |
| `tools/boot_linux.py` | U-Boot → TFTP zImage + dtb → `bootz` → 配网；已在 Linux 则跳过引导 |
| `tools/bssh.py` | 板端 ssh：`<命令>` / `--script` / `--get` / `--put` / `--get-dir` / `--alive` |
| `tools/camera_link_test.py` | 摄像头连通测试一键脚本（PC 侧编排） |
| `tools/board/` | 板端脚本：`usb_probe.sh`、`cam_caps.sh`、`cam_snap.sh` |
| `tools/jtag/reset_system.tcl` | JTAG 系统复位（板子挂死时的远程恢复） |
| `docs/board_env.md` | 板级环境事实，逐条带复核方式 |
| `docs/camera_link_test.md` | 测试方法、判据、实测数据、事故记录 |
| `docs/skeleton_bench.md` | 尺子与海选：量化门 1 指标、COCO300 基线、模型选型结论 |
| `docs/img/` | README 效果图素材（板端实拍 + 骨架叠加） |
| `docs/proof/` | 每道门的证据链；门 1–8 一览见 `2026-12-03-gates-index.md` |
| `out/` | 引导日志与测试产物，不入库 |

## 环境

与参考项目 `D:/Yolo_Red` 同板、同工具链（Vivado / Vitis 2020.2）。那边只读借鉴，不要在里面写文件。

## 许可与模型

- 代码：[MIT](LICENSE)。
- 预训练权重 `yolov8n-pose.pt` 来自 Ultralytics（AGPL-3.0），**不入库**；复现方式见
  [docs/provenance.md](docs/provenance.md) 与 `tools/fork_baseline.py`。
- 效果图为本仓库作者本人出镜的板端实拍渲染，随仓库以 MIT 发布。
