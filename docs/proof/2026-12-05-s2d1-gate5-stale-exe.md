# S2d-1 门 5 闭环 + "多行 mode 2 板上数据错乱"破案（2026-12-05）

## 结论

1. **slim7 位流（md5 24a07d6a…）+ 已提交驱动（fc36b11 起的 R3-slim 驱动）= 门 5 PASS**：ma 全网 10 例 out0 对整数黄金 `out/rtl_sim/int_out0/*.inte.npy` 最大差 **4.88e-04**（门 ≤1e-3），且与 v4d 单行版板端输出**逐位相同**。
2. **昨晚（12-04 22:44 / 23:11）两组 FAIL（218–322）不是引擎/驱动 bug，是板测用了陈旧二进制**：18:22 编译的 `test_pl_full_v15` 取自 17:52 的驱动源码（kind 3/4 仍"引擎直调"），撞上没有 mode 3/4 分支的 slim 位流——引擎分发 `mode==1 / mode==2 / else 卷积`，把 mode=3/4 当卷积跑，往 maxpool/resize 输出区写垃圾。**位级实锤**：用该 17:52 源码快照重编的二进制在 slim7 上跑出的 10 例 out0，与昨晚两组失败输出 **md5 逐个相同**。
3. **S2d-1 性能门未达**：计划门"板测 concat ≤12ms"，实测 concat 引擎 **50ms**；整帧 **298ms（3.34 fps）**而非计划的 248ms。

## 现象复核（独立于上一会话结论）

| 组 | 位流 | 驱动 | vs 整数黄金 max | 98% 元素不同？ |
|---|---|---|---|---|
| v4d（12-04 15:4x） | m2v4d 单行 | 逐行 mode 2 | 3.5–4.9e-04 PASS | 否 |
| slim7（12-04 23:11） | slim7 多行 | **旧 exe**（引擎直调 3/4） | **218.6–322.8 FAIL** | 是（~115k/117.6k） |
| 带仪器两次（23:45/23:49，板上留存） | slim7 | 新 exe | 3.5–4.9e-04 PASS，== v4d 逐位 | 否 |
| r1 wc / r2 cache / r3 wc+OPTIME（12-05） | slim7（重新 PCAP） | 新 exe | 3.5–4.9e-04 PASS，== v4d 逐位 | 否 |

## 证据链（按时间）

1. seglog 230 文件 = 9 完整 case×23 段 + 第 10 case 5 段（段号跨 case 累加）；`scripts/sim_seglog.py` 对 5 个 case（02645/01190/03632/00820/01178）逐段对拍：**23/23 数据区逐字节正确**（仅行填充字节不同）。
2. 板端 opcrc 仪器对 concat 读错偏移（+8=通道数当 tid）→ 修正后 102 算子 tid 全对齐；整块指纹 21 处不一致全是行填充（add 引擎按 c·h·rs 整块算 + arena 地址复用传导）。
3. 加 **数据区指纹 dcrc**（逐行前 w 字节）+ 拆分卷积前半段（acc_mode=1，op77/94/98 输出半成品）跳过后：**10 例 ×102 算子 dcrc 0 个不一致**（`build/board_r6_opcrc.log` vs `build/_sim_opcrc_all.json`）。
4. "仪器读取掩盖时序 bug"假设被 r1 否定（无仪器重跑 PASS）。
5. 时间特征定位：昨晚 maxpool 1.72ms / resize 2.76ms ≠ ARM 真实值（今天 13.5 / 5.8，= 已知 ARM 基线 13.4 / 5.8）→ 昨晚跑的不是 ARM 路径。
6. Qoder 文件历史：`pl_full.cpp@v4`（17:52）含 `ctrl[0xc8/4]=3/4` 引擎直调块；`@v5`（20:15）才删；板上 `pose_live_v15` md5 == 本地 18:22 构建产物 → 该批推送用的是 17:52 源码的二进制；`test_pl_full_v15` 直到 23:49 才重编。
7. 复刻：17:52 快照 + 当前头文件交叉编译 → slim7 板测 → add=10.17/concat=49.9/maxpool=1.72/resize=2.76、glue=64.5ms（与昨晚 console 逐项相同），**10 例 out0 md5 == 昨晚 slim/slim7 两组**。

## 修复与防复发

- 驱动侧功能修复早已在 fc36b11（kind 3/4 回 ARM）。
- `test_pl_full.cpp`：启动打印 `EXE size=… mtime_epoch=…`（console 自带工件指纹）。
- `pl_full.cpp` 仪器：opcrc kind 2 偏移 + 越界保护 + dcrc + acc1 跳过；seglog 段号每帧重置（目录=最近一帧，23 段）。
- `scripts/pl_rtl_sim.py`：`run_pipeline(crc_log=…)` 全算子（含 conv）同口径指纹（tid=名字母序、整块 + 数据区、acc1 跳过），`--dump-int-out0` 的 `opcrc.txt` 与板端 stderr 同格式可 diff。
- `scripts/sim_seglog.py`：重写为板端 dump 对拍器（驱动同规则筛段：float32 同域优先、ma‖ls 非零才上引擎；`--skip N` 兼容旧的多 case 累加 dump）。
- **待办（下个位流）**：引擎对未知 mode 直接空返回（现为落进卷积 FSM），把"版本错配"从静默垃圾变成无害。

## 被纠正的旧结论

| 旧说法（12-04 记录） | 实测 |
|---|---|
| maxpool 回 ARM NEON 1.72ms、resize 2.76ms | 13.5ms / 5.8ms（1.72/2.76 是旧 exe 撞新位流的假卷积耗时） |
| 整帧 284ms | 298ms（quant 14.1 / conv 159.2 / glue 79.6 / tail 46.3） |
| 多行 mode 2 板上数据错乱、嫌疑收敛到引擎/驱动 | 引擎与驱动均正确；错在测试工件 |
| cache 模式更快 | 更慢：conv 202ms（缓存维护 +44ms），整帧 352ms |
| concat 多行 50ms vs ARM 浮点 112ms | 成立（−62ms），但离计划门 ≤12ms 差 4× |

## 性能（r3，wc + PLFULL_OPTIME，10 例均值）

`quant 14.09 · conv 159.16 · glue 79.6（concat 50.0 引擎 / add 10.17 引擎 / maxpool 13.5 ARM / resize 5.8 ARM）· tail 46.3 → 299 ms（3.34 fps）`；生产基线 367ms → **−68ms（1.23×）**。

concat 50ms 的分解：23 段 1.15MB 数据 @1B/拍 应为 9.2ms；实测折合 ~5.4 拍/字节，38,400 行 → **~130 拍/行开销**（逐行两段式：每行一次突发读 + 流水按行排空）。收口方向 = 计划的统一 RTL 形态：Stage A 整块读入缓冲，Stage B 跨行平铺单层循环（流水只在段首/段尾各排空一次）。

## 复现命令

```sh
# 板端（slim7 已在 /lib/firmware/pose_engine.bin）
python tools/bssh.py --script build/_board_r1.sh        # 无仪器 10 例
python scripts/sim_seglog.py --stem 01178 --board-dir build/seglog_v   # 逐段对拍
# 逐算子：PLFULL_OPCRC=1 的 stderr 与 build/_sim_opcrc_all.json 比（见本页证据链 3）
```

## S2d-1 性能收口 v7（进行中，12-05 凌晨）

结构：mode 2 改"整平面两段式"——Stage A 按行序把一个通道平面突发读进 BRAM 行缓冲（128 行×3 字=384×256b，仍是 8 RAMB18），
Stage B 一个跨行不断流的平铺循环排水；行/字/缓冲索引/目的偏移全用循环携带的增量计数器（比较+加法），不写嵌套循环。

工具证据（csynth，`build/csynth_v7a*.log` / `build/csynth_v7b.log`）：

| 版本 | Stage B 流水 | 取余单元 | HLS LUT 估算 | Vivado 综合后 LUT | 判定 |
|---|---|---|---|---|---|
| slim7（逐行 rbuf，现状位流） | II=8 深度 25，**每行排空** | 0 | — | 41711 | 板测 concat 50ms |
| v6（逐行直读，9d413ba 源码） | II=8 深度 74（自动拉平） | **+2（63÷32）** | 139206 | 52227 | 超门弃用 |
| v7a（整平面平铺，共享 1 实例） | **II=8 深度 30，不排空** | 0 | 126604 | 构建中 | 预期 concat ~11ms |
| v7b（同上，共享 2 实例） | II=4 深度 24 | 0 | 128096 | **42710（+999）** | 超 42000 门 → 回退 v7a |

教训：HLS 自动拉平"通道→行→字"嵌套时，为从扁平索引反推 (行,字) 会生成 63÷32 取余单元（v6 面积大头）；
共享实例数（ALLOCATION）直接顶高 II，在"按行排空"结构下被放大成 50ms。

验证：原生 tb 全绿（单元 4×0 + 多行 2×0 + 真形状 8×0 + 78 层 3,881,800 元素 ERR=0，`build/tb_native_v7_run.log`）；
HLS csim 全绿（`build/csim_v7.log`，双实例源码；单实例源码复跑 `build/csim_v7a.log`）。
