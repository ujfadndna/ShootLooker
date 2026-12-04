# AGENTS.md — D:/ShootLooker（Zynq-7020 V2 + USB 摄像头 · 端侧人体骨架识别）

本文件只做路由与铁律。板级环境细节与证据在 `docs/board_env.md`，按需读，不要预先全读。
参考项目 `D:/Yolo_Red`（同板同工具链）只读借鉴：可以读它的脚本与文档，**不要在里面写文件、改文件、起进程**。

## 硬事实

- 板子：正点原子 Zynq-7020 V2（xc7z020），PS 跑 PetaLinux 2020.2（内核 5.4.0-xilinx-v2020.2）。
- 工具链全是 **2020.2**：`D:\Xilinx\Vivado\2020.2\bin\vivado.bat`、`D:\Xilinx\Vitis\2020.2\bin\xsct.bat`（经 `cmd /c xsct.bat -quiet x.tcl` 调用，没有 `-nodisp` 选项）。
- 串口控制台 **COM12** @115200（环境变量 `SERIAL_PORT` 覆盖）；rootfs 控制台自动登录 root，没有 `login:`。
- 板子 IP：rootfs 开机自带 `192.168.1.2`；`tools/boot_linux.py` 另加 `192.168.1.100`（ssh 工具默认连它）。PC 是 `192.168.1.4`。
- 摄像头：`USU Camera 4K`（a000:b111，UVC 1.00，USB 2.0 高速）；采集口 `/dev/video0`（`/dev/video1` 是元数据口，不是图像）。
- PC 依赖：Python 3.10 + pyserial + tftpy + opencv-python + numpy，Windows OpenSSH。
- PC 工具链坑（12-03 实测）：Git Bash 下 `cmd /c` 的 `/c` 会被路径改写，要写 `cmd //c`；`bssh.py` 的远端绝对路径会被改写成本地盘路径，须加 `MSYS_NO_PATHCONV=1` 前缀；WSL 编译 native mock（test_pl_full_native）需 `-DPLFULL_NATIVE_MOCK -I accel -I /mnt/d/Xilinx/Vitis_HLS/2020.2/include`（pl_requant.h 依赖 ap_int.h）；长命令的编译退出码勿被 `| head` 之类管道掩盖。本机 HLS 装在 `D:\Xilinx\Vitis_HLS\2020.2`（与 Vivado/Vitis 并列）。

## 铁律

1. **未压缩格式只许 ≤ 640x480。** `YUYV 1280x720` 一开流整机挂死（串口/网络全无），`cam_snap.sh` 的带宽闸会 SKIP；**不要设 `FORCE=1` 去绕**。
2. **串口独占。** 同一时刻只允许一个进程开 COM12（`board_serial` / `boot_linux` / `camera_link_test` 三者互斥；要并行就在测试上加 `--no-serial`）。跑板上测试时保持串口监听开着——挂死时那是唯一的内核现场。
3. **板端命令走脚本。** `python tools\bssh.py --script <本地.sh>`；不要把带 `> | &` 的命令塞进 cmd.exe 参数行。板端非交互 ssh 的 `PATH` 只有 `/usr/bin:/bin`（脚本开头补 `/usr/sbin:/sbin`），busybox 无 `timeout`。
4. **文件回传用 tar-over-ssh**（`bssh.py --get / --put / --get-dir`）：dropbear 只认密码、无 sftp-server，scp/sftp 走不通。
5. **不改板子持久状态。** U-Boot 不 `saveenv`、不写 QSPI/eMMC、不改 rootfs；引导用的 zImage/dtb 目前借用 `D:\tftp_root`。
6. **挂死恢复有固定顺序**：先后台起 `python tools\boot_linux.py --wait 240`，再 `cmd /c D:\Xilinx\Vitis\2020.2\bin\xsct.bat -quiet tools\jtag\reset_system.tcl`（需要 hw_server :3121 在跑）。细节 `docs/board_env.md` §5。
7. **说通过前先拿证据。** 帧：sha256 与板端一致 + 解码尺寸相符 + 目检画面；帧率以 `rate_*.log` 里 v4l2-ctl 的稳态值为准，不用总耗时口径。
8. **Vivado MCP**：先 `vivado_list_sessions`。既有会话是 proxy-only，`vivado_connect` 用不了，直接 `vivado_status` / `vivado_execute` 带 `session_id`。同会话串行；长命令 sleep 后 `vivado_status` 查一次，禁止轮询。这些会话属于别的工程：只借用硬件管理器，不要动工程，不要 `vivado_stop`；用完 `close_hw_target` 把 JTAG 让出来。

## 路由：症状 / 任务 → 去处

| 症状 / 任务 | 去处 |
|---|---|
| 板子停在 U-Boot / 刚复位，要进 Linux | `python tools\boot_linux.py`；机制 `docs/board_env.md` §2 |
| 板子 ping 不通、串口不应 | `docs/board_env.md` §5 |
| 测摄像头是否出图 | `python tools\camera_link_test.py`；判据与结果 `docs/camera_link_test.md` |
| 摄像头支持哪些格式 / 分辨率 / 控制项 | `python tools\bssh.py --script tools\board\cam_caps.sh` |
| 板端 USB / IP / 工具现状 | `python tools\bssh.py --script tools\board\usb_probe.sh` |
| 选采集模式、算带宽、定预处理 | 先看 `docs/camera_link_test.md` §实测数据的实测表 |
| 要动 PL / 位流 / JTAG 下载 | 先读 `D:/Yolo_Red/AGENTS.md` 与其 `deploy/pl/`（同板同工具链；PS↔PL 桥使能顺序不可颠倒） |
| 骨架门状态 / 尺子 / 海选结论 | `docs/skeleton_bench.md` + `docs/proof/`（门 1–8 一览与遗留见 `docs/proof/2026-12-03-gates-index.md`） |
| 板端 bench / 串口取证 | `deploy/zynq/bench_conv.cpp` `bench_letterbox.cpp`；串口被动监听 `python tools/serial_tail.py out/xxx.log`（告警行打印、全量落盘） |
| 时序质量（抖动/Accel） | `scripts/pose_temporal.py`（输入 `pose_view --save-jsonl` 的逐帧记录） |
| 投篮动作指标（门 9） | `scripts/shot_metrics.py`（check/hold/diff/report）+ `scripts/shot_replay.py`（已拍素材过 int8 模拟器重放）；采集 `scripts/shot_capture.py`；判据与门 `docs/shot_metrics.md` |
| 实时骨架画面 / 逐球实时反馈（上位机） | `python tools/host/pose_studio.py`（主画面+事件条+逐球三联回放+SPL 对色，连板即自动落盘 jsonl+帧；与 pose_view 互斥，板端单客户端）。简版查看器 `tools/host/pose_view.py`；双击启动 `open_viewer.bat`；协议 `tools/host/protocol.py` |

## 冲突优先级

本文件的铁律 > `docs/` 里的通用建议 > `D:/Yolo_Red` 的文档 > 模型记忆。
与板上实测冲突时以实测为准，并把新事实回填 `docs/board_env.md`。
