# 板级环境事实（Zynq-7020 V2 · 正点原子）

> 2026-12-02 逐条实测。每条都给复核方式：拿不准就重跑复核命令，不要凭记忆，也不要照搬别的板子的经验。
> 这里只放"会改变做法"的事实；测试过程与结果见 `camera_link_test.md`。原始串口日志在本机 `out/`（不入库）。

## 1. 连接

| 通道 | 事实 | 复核 |
|---|---|---|
| 串口 | USB-UART CH340，**COM12**，115200 8N1；控制台自动登录 root（无 `login:`） | `python tools\board_serial.py login` |
| 以太网 | 板子 `192.168.1.2/24`（rootfs 开机自带）；`boot_linux.py` 另加 `192.168.1.100/24`。PC `192.168.1.4` | `python tools\bssh.py --script tools\board\usb_probe.sh` |
| SSH | dropbear 2019.78：只认密码（root/root）、主机密钥只有 ssh-rsa、无 sftp-server | `python tools\bssh.py --alive` |
| JTAG | Digilent **JTAG-HS3**（FTDI `VID_0403&PID_6014`，序列号 210299758165），扫描链 `arm_dap_0` + `xc7z020_1` | Vivado：`open_hw_manager; connect_hw_server -quiet; get_hw_targets` |

- ssh 密码通道靠 `SSH_ASKPASS_REQUIRE=force`（本机 Windows OpenSSH 9.5 支持）；主机密钥不校验（`UserKnownHostsFile=NUL`，rootfs 重烧后会变）。
- 拨码开关本次未动；JTAG 复位后板子自动进出厂 U-Boot。（参考项目：`1ON 2OFF` = QSPI 正常启动。）

## 2. 引导链（U-Boot → TFTP → bootz）

`python tools\boot_linux.py` 做的事（已在 U-Boot 冷启动、JTAG 复位后两种情形各验证一次）：

1. 等控制台：每 1.5 s 敲回车（截 autoboot / 唤醒），识别 `Zynq>`、`login:`、root shell 三种状态；已在 Linux 里就跳过引导只补配网。
2. U-Boot 环境只改内存、不 `saveenv`：`ipaddr 192.168.1.100`、`netmask 255.255.255.0`、`serverip <PC>`。
3. TFTP（脚本进程内起 tftpy :69，根 `D:/tftp_root`）：`zImage`（4829504 B）→ `0x10000000`，`ir-yolo-edge.dtb`（14764 B）→ `0x12000000`。
4. `bootargs console=ttyPS0,115200 root=PARTUUID=6f1b1d8b-02 rootwait rw rootfstype=ext4 uio_pdrv_genirq.of_id=generic-uio`
   （与参考项目逐字一致。**不要加 `mem=`**——参考项目实测本板会在内核首行日志前卡死。）
5. `bootz 0x10000000 - 0x12000000` → 约 24 s 到 shell。
6. 补配网、ping PC；末行 `BOOT_DONE`。串口原始字节落 `out/boot_<时间戳>.log`。

- zImage 与 dtb 是**借用参考项目的产物**，本项目还没有自己的设备树。参考项目结论：带 PL 节点的 dtb 只能在位流载入后使用。
- 开机时 `mmc0: error -110 whilst initialising SD card`（SD 卡槽初始化超时）不影响启动——根文件系统不在 SD 卡上。
- 引导全程不碰 QSPI / eMMC，复位即回到出厂状态。

## 3. 板端系统约束

- 内核 `5.4.0-xilinx-v2020.2`，rootfs PetaLinux 2020.2（主机名 `ATK-ZYNQ`），内存 768 MB，`/` 余约 576 MB；`/tmp` 是指向 `/var/tmp` 的符号链接，最终落在 tmpfs `/var/volatile`（375 MB），**掉电即失**。
- 非交互 ssh：`PATH=/usr/bin:/bin`。`ip` 在 `/sbin/ip`，脚本开头统一 `export PATH="$PATH:/usr/sbin:/sbin"`。
- BusyBox 1.31.0：**无 `timeout`、无 `base64`**；有 `tar stat sha256sum md5sum nc wget dd`；`date +%N` 不支持（计时用 `/proc/uptime`，10 ms 分辨率）。
- 有：`v4l2-ctl`、`lsusb`、`gst-launch-1.0`、`python3`（3.7.6）、`python`（2.7.17）。无：`gcc`、`ffmpeg`。
  板端代码在 PC 上交叉编译（参考项目 `deploy/zynq/armv7.toolchain.cmake`：Vitis 2020.2 GCC 9.2）。
- v4l2-ctl 支持 `--stream-mmap / --stream-count / --stream-skip / --stream-to / --stream-poll`；`--version` 不认。

## 4. USB 主机与摄像头

- USB 主机：`ci_hdrc` EHCI @ `e0002000.usb`，SMSC USB3320 ULPI，USB 2.0 高速 480 Mbps；根集线器 1 口 → 4 口 Hub `05e3:0608` → 摄像头在 Hub 第 2 口。
- 摄像头：`USU Camera 4K`，`a000:b111`，UVC 1.00；两个接口都绑 `uvcvideo 1.1.1`。`/dev/video0` = 图像采集，`/dev/video1` = Metadata Capture。
- 开机日志里 `uvcvideo: Failed to query (GET_INFO|GET_DEF) UVC control 12 on unit 1: -32`、`Entity type for entity ... was not initialized!` 是良性的，不影响出图。
- 能力（`python tools\bssh.py --script tools\board\cam_caps.sh`）：
  - **MJPG**：3840x2160@30、2560x1440@30、1920x1080@60|30、1600x896@30、1280x720@30、1024x576@30、800x600@30、800x480@30、640x480@30、640x360@30、424x240@30、352x288@30。
  - **YUYV**（标称）：1280x720 及以下 @30、1600x896@10、1920x1080@5、2560x1440@1、3840x2160@1。多数超出 USB 2.0 等时带宽，见下。
  - 默认 1920x1080 MJPG 30 fps。控制项：亮度 / 对比度 / 饱和度 / 色调 / gamma / 增益 / 锐度 / 背光补偿 / 白平衡（自动 + 色温 2800..6500）/ 电源频率（默认 50 Hz）/ 曝光（自动，或 absolute 3..2047）/ 对焦（自动，或 absolute 0..1023）/ 变焦 0..60。
- **已实测出图**：MJPG 640x480 / 1280x720 / 1920x1080 / 3840x2160，YUYV 640x480。其余模式没测。
- **禁用**：`YUYV 1280x720` 一开流整机挂死（§5）。USB 2.0 高速等时上限 ≈ 24.6 MB/s，720p30 未压缩要 55 MB/s。
  `tools/board/cam_snap.sh` 对未压缩格式按 30 fps 估算，超 20 MB/s 直接 SKIP（800x480 及以上都拦；352x288 / 424x240 / 640x360 不拦但没测）。

## 5. 挂死与恢复

- **现象**（2026-12-02 19:47）：`v4l2-ctl -d /dev/video0 --set-fmt-video=width=1280,height=720,pixelformat=YUYV --stream-mmap ...` 一开流，ssh 不再返回；随后串口敲回车无任何输出，`ping` 报"无法访问目标主机"。板端 30 s 看门狗到期后脚本也没有继续。
- **根因未定**：当时没在录串口，内核现场丢了。现在 `camera_link_test.py` 默认被动监听串口到 `serial_console.log`，再挂就有现场；拿到现场前不要把"USB 带宽"当成定论。
- **恢复**（已实测，约 2 分钟）：
  1. 先在后台起 `python tools\boot_linux.py --wait 240`（每 1.5 s 敲回车，截 U-Boot）。
  2. `cmd /c D:\Xilinx\Vitis\2020.2\bin\xsct.bat -quiet tools\jtag\reset_system.tcl` → 输出 `SYSTEM_RESET_DONE`。
     前提：hw_server :3121 在跑（Vivado 里 `open_hw_manager; connect_hw_server -quiet` 即可拉起）。稳妥起见 Vivado 先 `close_hw_target` 把 JTAG 让给 xsct。
  3. 后台脚本截到 `Zynq>` 后自动 TFTP 引导，等它打印 `BOOT_DONE`。
- 复位后摄像头重新枚举正常，不需要重新插拔。没接 JTAG 时只能手动按复位键 / 断电。
- xsct 脚本坑：本版没有 `-nodisp`；`targets -filter {name =~ "*APU*"}` 不要嵌在 `puts "[...]"` 里（反斜杠引号会原样进过滤串，报 `filter syntax error`）。

## 6. Vivado MCP 在本机的用法

- `vivado_list_sessions` 里的既有会话都是 proxy-only（`webserver_url` 为空），`vivado_connect` 强制要求 webserver URL，用不了。直接 `vivado_status` / `vivado_execute` 带 `session_id`（走 proxy）。
- 这些会话属于 `D:/Yolo_Red`，里面开着它的工程：只借用硬件管理器，不要动工程，不要 `vivado_stop`。
- 2020.2 没有 `current_hw_targets` 命令，用 `get_hw_targets`。

## 7. ARM 侧实测数字（2026-12-03，E6）

| 项 | 数字 | 口径 / 出处 |
|---|---|---|
| YUYV 640×480 → RGB320 letterbox | best 4.225 / avg 4.280 ms | `deploy/zynq/bench_letterbox.cpp`（标量），板上 100 次 |
| NEON int8 卷积（逐像素朴素） | 0.05–0.06 GMAC/s | `deploy/zynq/bench_conv.cpp` 三形状 best，板上 |
| NEON int8 卷积（同形状优化单层，缓存友好） | ≈2.7 GMAC/s（21 ms / P=6400） | `D:/Yolo_Red/build/conv_board_result.log` |
| fp32 ncnn 检测整帧 | 1.34 s | `D:/Yolo_Red/docs/full_pl_report.md`（100 MHz 时代） |

注意：曾流传"ARM int8 ≈0.28 GMAC/s"，本仓库查无出处；**引用 ARM 吞吐必须带实现口径**（朴素逐像素 / 优化单层 / 整网）。
另：引擎整帧耗时与 arena 映射方式无关（uio/wc/cache 三态胶水耗时不变，`pl_full.cpp` C6 注释）——胶水是算力瓶颈不是访存瓶颈。
