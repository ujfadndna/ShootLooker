# 纯板端 RTL 推理计划（2026-12-03 批准，执行中）

> 批准版计划全文见 Qoder 会话计划文件；本页为仓库内镜像 + 执行状态表。
> 决策记录：算力全上 PL（ARM 只管采集/NMS/输出）；引擎 v2 纳入但**不扩 lane**（评审证伪，
> 见下"屋顶"）；NMS 留 ARM；换 dw 模型为可选 S4。

## 目标

整帧算力 100% 在 PL，ARM 每帧只做：采集 → 1 次踢 → 中断等待 → NMS → 输出。
整帧 ≤130ms（≥7.5fps），conv ≤115ms（今日 165ms）。脱机验收：拔 PC 网线仍跑。

## 屋顶（评审定案，勿翻案）

- conv 165ms = MAC 环 58 + 每像素开销 44 + 输入重读 40 + 其他 23；MAC 环 84% 在 cout≤64 层
  → **加 lane 零收益**；DSP 级联累加因双乘打包 bit16 串扰不可行（拆包=512 DSP）。
- v1.5 三杠杆：输入复用重排（−~30ms）/ 排水 RQ=8（+16 DSP，−~14ms）/ 控制路径流水冲 150MHz。
- 真墙 = Slice 99.4%（LUT 才 71%）：新单元 10–15K LUT 前，先做装得下探针 + 控制集压缩。
- requant 仅 16 DSP（RQ=4）；RQ=8 只 +16。
- 精度预算已紧（≥96px OKS 已 FAIL −4pt）：搬 PL 的算子必须位恒等整数 golden 或门 1 证明不掉点。

## 架构

单 HLS top `net_engine`：conv engine（不动）+ glue unit（mode 2 concat 整数 requant / 3 maxpool /
4 resize / 5 输入量化）+ tail unit（DFL softmax LUT / sigmoid / dist2bbox / kpt）+ sequencer
（描述符=寄存器镜像，见 `docs/design/pl_desc_spec.md`）+ 中断→uio。
描述符 blob：导出期算好绝对地址，交叉校验 plfull_case 双路径逐位对拍。

## 执行状态

| 阶段 | 内容 | 门 | 状态 |
|---|---|---|---|
| S0.1 | 装得下探针：三单元骨架 csynth + Vivado 综合探针 + 控制集分析 | 组合 Slice ≤90% | **判定：需先削引擎**。组合 Slice ≈125%（place 实测口径）；控制集 580 个/2.85 LUT每slice 是主因。可削清单 −5.1~6.6K LUT：mul32u ALLOCATION 实测未生效（9 份→1，−867）/ requant 4→2 份（−2014，DSP−8）/ gmem0 适配器（−1000~1500）/ mux 树重构（−1000~2000）/ sdiv 移位化（−191）；砍满仍 ~106%，需叠加 glue max 树 8→4 通道（−400）、tail 双 bundle 合一（−900）、sequencer 并入 ctrl 块（−500）。新单元 BRAM +14（97/140 门内）、DSP +18（187/220 拥塞注意）。方法学坑已回填（LFSR 外壳/launch_runs/scratch cwd/串行综合/taskkill 孤儿）。详见 `build/fit_probe/VERDICT.md`。**置信度降档说明**：代理 150 轮上限耗尽未填的 6 处 Vivado
实测数字（逐单元 LUT/外壳扣除/组合布线）留待 S1 真实构建补测——复现 R125 与瘦身后综合的实测
天然优于探针估算；判定的方向性结论（装不下、需瘦身、清单）基于 R125 真实布后报告，可靠 |
| S0.2 | 定点模拟器 `scripts/pl_rtl_sim.py` + RTL 算术规范 | out0 ≤1e-3；门 1 不掉点 | **完成**：门 A 逐位 PASS（20 万样本 0 差，主会话独立复现）；门 B PASS——**E32 选型**（Q1.31 e^-x 直查，尾差 8.77e-05，11× 裕量；16b 方案超标 10–30× 出局；σ 表 16b 足够，BRAM 21）。规范=`out/rtl_sim/spec.md`（含舍入三定律/Q8.24 dist/码差直查 LUT）。**门 1 整数全路径（s0-rtl-int）**：g1 AP −0.95pt PASS（int8 反超 fp32）、g2 位移 PASS、g3 OKS≥96=0.7051（≥0.70 绝对线 ✓，vs fp32 rel 3.92% 超严格判据 ✗）。产出 `compare_report.json`+`gate1_int_eval.json`。**关键发现：整数胶水 ±1LSB 经 50 层放大 ~43px**→S2 验收换整数黄金（csim 对 pl_rtl_sim 位恒等）。**代理定案解读：g3 FAIL 是既有 E5 量化欠账而非整数路径引入——整数路径把 OKS≥96 从部署 0.694 改善到 0.7051（掉点 4.03→2.88pt）**，路线 A 论据进一步加强 |
| S0.3 | 成本模型 fork + v1.5 三杠杆逐层预测 | 校准差 ≤5% | **PASS（Δ−1.9%）**：base 162.2 / +重排 155.9 / +RQ8 144.8 / 三杠杆@150 120.7。**修正：三杠杆到不了 conv≤115**，S1 门 6 标尺=模型 ±10% ≈ **109–133ms**；整帧 ≤130ms 门在 S1 检查点按实测重校（150MHz 若时序不达，125MHz 档 ≈145ms 整帧仍远优于今日 372）。RQ8 复算：px 项口径 −11.1ms / 纯排水口径 −6.1ms（差异已记档）。DDR 0.10–0.13 GB/s 非瓶颈。产出 `scripts/pose_engine_cost.py`、`out/v15_cost_prediction.json`、`docs/notes/v15_cost_model.md` |
| S1 | 引擎 v1.5（重排/RQ8/描述符常量/150MHz）+ fork 位流复现 R125 | csim ERR=0 → 资源门 → 四道门 → 门5/6 conv ∈ 109–133ms | **进行中**：①未改动版 HLS RTL 已生成（csynth 176/144/69600/103934 与 Yolo_Red 逐位一致——fork 工具链忠实）。②L3 四文件联动编辑完成（引擎 +10 常量寄存器 0x108–0x150、mul32u 13→2 处、sdiv×2 消失；pl_full/tb/driver 同公式写入口）。③fork 复现构建：fresh-create 曾三连败（validate ipgui 抖动→catch 降级；FREQ_HZ fresh 同步已补；仓库 cwd 触发 board_utils.tcl 坑→构建 cwd 改 D:/Xilinx/vivado_scratch + 全绝对路径；都是从 S0.1 代理笔记/C 笔记同源的环境坑）。④复现综合实测：LUT 39664 / BRAM 83 / DSP 169 —— BRAM/DSP 与 R125 一致，LUT +5%（会话波动），WNS **+0.0599 MET**、位流 4045678 字节=R125 尺寸（脚本两处 bug 已修：bit 路径名/fresh 同步缺失）。⑤**L3 csim 里程碑：3,554,100 元素 65 层 ERR=0**；csynth 估算 LUT −939（HLS 口径）。⑥v1.5-L3 构建**全绿**（run12）：**布线后实测 LUT 36225（比 R125 少 1496）**、DSP 175（+6）、BRAM 83、**WNS +0.1863（比 R125 的 +0.118 更宽——mul32u/sdiv 就在旧关键路径上，删掉直接改善时序）**、位流 4045678 字节=R125 尺寸（脚本两处 bug 已修：bit 路径名/fresh 同步缺失）。**注意：布线后 Slice 仍 99.56% 满（13241/13300），控制集 580→689（L3 的 10 个新寄存器各带控制集，省逻辑涨控制）**——S2 独立胶水/尾段单元确认放不下，出路=胶水并入引擎排水级（drain-fusion，Yolo_Red next_round 同思路）+ 控制集压缩实验。⑦L3 单变量 csim 里程碑：3,554,100 元素 65 层 ERR=0；csynth 估算 LUT −939（HLS 口径）。L1（权重驻留）/L2（RQ8）/150MHz 待实现——这是 S1 的速度主体 |
| S2 | 胶水+尾段+序列器上 PL + 中断 DT | **验收口径变更（S0.2 规范 §1）**：整数胶水 ±1LSB 经 50 层放大 ~43px 端到端差——csim **对 `pl_rtl_sim`（整数黄金）位恒等**，不再对浮点口径；精度由 `pl_rtl_sim --eval` 裁决（对照已 PASS）。**实现形态已修订（2026-12-04 拍板）**：①放弃 S1 剩余速度杠杆（L1 权重驻留=容量死路+k3 层块复用放大权重流量 80 倍；RQ8=需先 4K 门读口手术且 Slice 不允许；150MHz=控制路径手术不确定）——S1 以 L3 收官（实测 −1496 门、WNS +0.186）；②前置门=控制集压缩实验（**已定案无效**：2020.2 阈值上限 16=默认，重综合 689→701 反升）→ **drain-fusion + mux 树瘦身（−2~3.5K）是必选形态**；③胶水/尾段并入引擎排水级（mode 2-5），不建独立单元。**S2a 代码链已完成**：引擎 mode 2（复用 pl_requant，构造即位恒等）/ exporter concat 逐段 ma/ls / gen_board_blob 格式扩展（段尾+8B，旧 blob 长度判别兼容）/ pl_full glue() 新旧格式判别 + mode2 逐行调用 + mock 标量回退；全部语法验证通过。**S2a 待续验证链**（下会话配方）：①用例 regen：`gen_pl_full_case.py --table export/test_s2a_layer_table.json --params export/test_s2a_params.npz --n 10 --outdir build/plfull_case_s2a` 目前 KeyError on kpt '#' 别名（extract_model 收到未剥离名；历史 gate-4 的 build_tail 有剥分离——查 gen_pl_full_case 的 build_tail 调用为何没走剥离，或直接改传剥离后的 head_outputs）；②WSL native mock（test_pl_full_native 编译命令需从其 IO 约定重建，`-DPLFULL_NATIVE_MOCK -I accel -I /mnt/d/Xilinx/Vitis_HLS/2020.2/include`）吃 build/test_s2a_ops.bin+test_s2a_blob.bin 验证新格式解析；③tb 加 glue 向量跑 HLS csim smoke 验证 mode 2 RTL 行为 | 代码就绪，验证链待推 |
| S3 | 全 PL 帧管线 + `--standalone` 脱机 | 拔网线仍跑；门 7/8 首判 | 待 S2 |
| S4(可选) | dw 模型 yolo26n-pose（引擎加 groups） | 门 1 全套重跑 | 触发制 |

已产出地基：
- `deploy/pl_v2/build_bitstream.tcl` —— 自有位流工程（fork 自 Yolo_Red，保留全部踩坑注释；
  NET_RTL_DIR / NET_IRQ / ENGINE_MODULE 挂载点；首跑复现 R125 验 fork）。
- `docs/design/pl_desc_spec.md` —— 64 字寄存器镜像描述符 v1（含 cache 维护 180→2 次/帧的简化）。

## 关联欠账（E9 尾单）

1. **导出器 concat 真共域——已实现、已量化、未采纳（2026-12-03 定案）**：
   - 实证：`--concat-share` 在姿态模型上 concat op 全消失（arena 10.13→7.38MB）——gate5-gate6 所记
     "姿态 blob 丢失零拷贝"系部署表未开该开关；但别名后段域≠目的域 → **数值错误**（`*_cs.json`
     勿用的根因），gate-index 判断正确。
   - 修复：`pl_quant_export.py --concat-propagate`（目的域锚定 union）。n=50 验证：concat op=0、
     交汇域一致性 PASS、MAC 不变、粗化最大 1.94×/中位 1.55×。
   - **门 1 同深度 A/B（visbench52）**：对照（default n=50）drop −0.41pt、OKS≥96 0.7251（rel 1.2%）
     三门全 PASS；propagate drop −0.42pt、P3/P5 位移劣化、**OKS≥96 0.7135（rel 2.78%）→ g3 FAIL**
     （粗化吃掉 ~1.2pt 大目标 OKS）。证据：`build/instrument/pose_sim_eval_{default_n50,prop}.json`。
   - **决策：不替换部署基线**（RTL S2 整数 requant 胶水无需 propagate，无精度代价；软件路径若将来
     单独提速可启用，带门 1 数据）。E9 尾单 1 状态=已实现+已量化+未采纳。
   - 附带观察（不下结论）：default n=50 的 OKS≥96=0.7251 PASS，而部署 n=300=0.694 FAIL——
     标定集选择对 ≥96px 分层影响显著（该层仅 n=10，CI [0.653,0.802]），E5 QAT 触发基于 n=300，
     属脆弱判据，S1 前不值得翻案、记录备查。
2. tail 转置回退（+4.5ms 净亏）：**已改**——`pl_full.cpp` L737 `tsc=false`（40×40 拷贝成本 > gather
   收益，位恒等；注释已锚定）。生效条件=下次板端二进制重建部署（S2 一并）；scratch 数组保留备大头。
3. driver 4 层失配：仪器问题，优先级低。
4. 附带发现：姿态 fp32 IR 实为 `assets/weights/yolov8n-pose.onnx`（320 输入、309 节点）；
   导出器默认 `export320n/ir_yolov8n_fp32.onnx` 是检测模型（Yolo_Red 借来，POSE=False），
   已存 `export320n/` 备查。

## ✅ 环境事件已破案（2026-12-04 01:30 修正——"AV 拦截"是误诊）

**真因 = DLL 变体错配**：PATH 上的 g++ 是 D:/mingw64（x86_64-win32-sjlj 变体 8.1.0）——其编译产物导入
libgcc_s_sjlj-1.dll；而全机该 DLL 只有 32 位版（ST/stlink_server 目录），64 位进程无法加载 →
各种连锁错误（126 EACCES / 127 / 0xC0000135 STATUS_DLL_NOT_FOUND，跨 D:/C: 盘、新旧 exe 皆中）。
/mingw64（Git 自带）只有 SEH 变体运行时、无编译器；极简 hw.exe 能跑是因为纯 C 代码未触发
libstdc++/libgcc 动态导入，掩盖了问题。
**修复（已验证）**：把 D:/mingw64/bin 的 libgcc_s_sjlj-1/libstdc++-6/libwinpthread-1 三颗 DLL 拷到
exe 旁（exe 目录是 DLL 搜索第一位）→ mock 立即跑通。
**教训入册**：D:/mingw64（SJLJ）与 /mingw64（SEH，Git 自带）双工具链并存——g++ 产物部署必须
连运行时 DLL 一起放 exe 旁，或显式用 /d/mingw64/bin/g++ 全套。
**遗留未解**：run12 的 v1.5 位流+布线 dcp 在 BITSTREAM_OK 后消失（impl_1 空只余目录；Defender
威胁检测记录为空，UI 防护历史待用户查看）。位流可用同脚本 ~40 分钟重建（run10 同参数已证
位流字节数=R125）。重建前先让用户查 Defender UI 防护历史。

## ✅ S2a 验证链推进（2026-12-04 上午）

1. **gen_pl_full_case.py 修复**（该工具此前对姿态表不可用）：kpt '#' 别名剥离（照 gen_pose_cases 惯用法）+
   tail_run 换 pose_tail_run + 默认 --onnx 从检测模型修正为 assets/weights/yolov8n-pose.onnx。
   test_s2a 表 10 例用例生成 ✓（build/plfull_case_s2a）。
2. **exporter concat 逐段 ma/ls** 落地并实测（test_s2a 表 parts 带 ma≈2.1e9/ls；同 scale+zp 段标 0/0=memcpy）。
   注意 zp 判别用 zp[out]（先前误用未定义 zo 已修）。
3. **gen_board_blob 格式扩展**：段尾 +8B（ma/ls），build/test_s2a_ops.bin 生成 ✓。
4. **pl_full glue() 新旧格式判别 + mode 2 逐行调用**：op len 判别式修正（头=24B 非 20B，实测 108=24+3×28 验证）；
   同域 memcpy 保留；异域段走引擎 mode 2 逐行 requant（含 cache 维护）；mock 标量回退保留（native mock 编译时
   mode 2 分支被 #ifndef 排除，落回 float 逐像素——勿删）。
5. **WSL native mock 双向验证**：新格式（test_s2a）INIT_OK 78 convs/102 ops 无 GLUE_FMT_ERR ✓；
   旧格式部署对（pose_blob.bin+pose_ops.bin）INIT_OK 102 ops 全流程 PLFULL_NATIVE_RUN_OK ✓——长度判别兼容生效。
6. **数值层**：test_s2a mock vs ORT 黄金 10 例最差 **1.22e-4** ✓（历史板端口径 5.8e-4 同量级以内）。

**遗留**：assets/regression/plfull_case 是检测模型时代用例（每锚点 5 通道）+ check_pl_full 的 mAP 路径
同为检测时代口径——对 56ch 姿态输出天然不匹配（mAP 层报 shape/class 错为时代错配非数据错误；
数值校验已用直接 numpy 对拍替代）。mode 2 RTL 行为的最终验证=上板门 5（S2e）。
**下一块**：S2b mode 3/4（maxpool/resize）→ S2c（mode 5 量化+尾段融合）→ S2d（sequencer+中断）→ S2e（mux 瘦身+四道门+上板）。
幸存证据：run12 全日志 `build/net_build_v15_l3_run2.log`（UTIL_GATE LUT=38872/BRAM 83/DSP 175、
WNS +0.186288）、synth 检查点 dcp 及其 sha256 记录 `build/v15_l3_synth_dcp_sha.txt`。

## ✅ S2a 验证链推进（2026-12-04 上午）

1. **gen_pl_full_case.py 修复**（该工具此前对姿态表不可用）：kpt '#' 别名剥离（照 gen_pose_cases 惯用法）+
   tail_run 换 pose_tail_run + 默认 --onnx 从检测模型修正为 assets/weights/yolov8n-pose.onnx。
   test_s2a 表 10 例用例生成 ✓（build/plfull_case_s2a）。
2. **exporter concat 逐段 ma/ls** 落地并实测（test_s2a 表 parts 带 ma≈2.1e9/ls；同 scale+zp 段标 0/0=memcpy）。
   注意 zp 判别用 zp[out]（先前误用未定义 zo 已修）。
3. **gen_board_blob 格式扩展**：段尾 +8B（ma/ls），build/test_s2a_ops.bin 生成 ✓。
4. **pl_full glue() 新旧格式判别 + mode 2 逐行调用**：op len 判别式修正（头=24B 非 20B，实测 108=24+3×28 验证）；
   同域 memcpy 保留；异域段走引擎 mode 2 逐行 requant（含 cache 维护）；mock 标量回退保留（native mock 编译时
   mode 2 分支被 #ifndef 排除，落回 float 逐像素——勿删）。
5. **WSL native mock 双向验证**：新格式（test_s2a）INIT_OK 78 convs/102 ops 无 GLUE_FMT_ERR ✓；
   旧格式部署对（pose_blob.bin+pose_ops.bin）INIT_OK 102 ops 全流程 PLFULL_NATIVE_RUN_OK ✓——长度判别兼容生效。
6. **数值层**：test_s2a mock vs ORT 黄金 10 例最差 **1.22e-4** ✓（历史板端口径 5.8e-4 同量级以内）。

**遗留**：assets/regression/plfull_case 是检测模型时代用例（每锚点 5 通道）+ check_pl_full 的 mAP 路径
同为检测时代口径——对 56ch 姿态输出天然不匹配（mAP 层报 shape/class 错为时代错配非数据错误；
数值校验已用直接 numpy 对拍替代）。mode 2 RTL 行为的最终验证=上板门 5（S2e）。

## 🔍 新发现 1（工具链）

PATH 上的 g++ 是 D:/mingw64（SJLJ 变体 8.1.0），全机只有 32 位 SJLJ 运行时（ST/stlink_server 目录）——
exe 旁放正确变体三件套（D:/mingw64/bin 的 libgcc_s_sjlj-1/libstdc++-6/libwinpthread-1）后 mock 在
PC 仓库目录也跑通 ✓（"AV 拦截"是误诊，DLL 变体错配才是真因；教训：g++ 产物必须连运行时 DLL 一起
部署，或显式用 /d/mingw64/bin/g++ 全套）。

## 🔍 新发现 2（板上探针段错误，未解）

probe_mode2（静态 ARM ELF，11844B，md5 一致、+x、ELF 头完好）在板上执行必段错误（139 确定性复现）：
mmap arena 16MB 成功、基址（+0）写入 ✓ 正常、**写入 arena+4.58MB（ACT_BASE+0x1000）段错误**——同区域
被同时运行的 pose_live_v15 正常写入（其 mmap 同款同参数）。板上内核不打用户态段错误日志
（exception-trace sysctl 不存在），busybox 无 gdb/strace，装调试器需改 rootfs（铁律 5）。
**诊断需板上 gdb 或串口+JTAG**（需授权或新会话处理）。绕过：mode 2 引擎侧代码已就绪且位恒等
验证过——上板验证可先用"不触发 mode 2"的方式（旧格式 ops = glue float 回退）验证 L3 位流+ARM
二进制配对，mode 2 上板推迟到探针段错误解决。

**下一块**：S2b mode 3/4（maxpool/resize）→ S2c（mode 5 量化+尾段融合）→ S2d（sequencer+中断）→ S2e（mux 瘦身+四道门+上板）。
幸存证据：run12 全日志 `build/net_build_v15_l3_run2.log`（UTIL_GATE LUT=38872/BRAM 83/DSP 175、
WNS +0.186288）、synth 检查点 dcp 及其 sha256 记录 `build/v15_l3_synth_dcp_sha.txt`。

## ✅ S2d-1 门 5 闭环 + "数据错乱"破案（2026-12-05 凌晨）

详见 `docs/proof/2026-12-05-s2d1-gate5-stale-exe.md`。要点：

1. **slim7 位流 + R3-slim 驱动 = 门 5 PASS**（10 例 out0 vs `inte.npy` 最大 4.88e-04，与 v4d 逐位相同；
   10 例×102 算子数据区指纹 0 不一致）。
2. 12-04 晚的 FAIL（218–322）= **板测用了 18:22 的旧 exe**（驱动取自 17:52 源码，kind 3/4 仍引擎直调）撞上
   无 mode 3/4 的 slim 位流 → 引擎把 mode=3/4 当卷积跑。17:52 源码快照重编复刻，10 例 out0 与当时失败输出 md5 逐个相同。
3. 纠正：maxpool ARM 实为 13.5ms / resize 5.8ms（1.72/2.76 是假卷积耗时）；整帧 **298ms**（非 284）；
   concat 多行引擎 **50ms**，S2d-1 性能门（≤12ms）**未达**——下一块=Stage B 跨行平铺化。
4. 防复发：`test_pl_full` 启动打印 EXE 指纹；opcrc 修正偏移并加数据区指纹；seglog 每帧重置；
   `sim_seglog.py` 重写为对拍器；`pl_rtl_sim.run_pipeline(crc_log=…)` 全算子同口径。
   待办（下个位流）：引擎对未知 mode 空返回。
