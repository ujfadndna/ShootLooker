# pl_desc_spec：描述符镜像格式 v1（序列器硬件合同）

状态：草案（S0 阶段产物，S2 实现依据）。S0.1 骨架按本表资源等价形状实现即可。
依据：`deploy/zynq/pl_full.cpp` conv() L278-321 / pl_add_engine() L325-350 的寄存器序列（唯一真源）。

## 1. 动机

今天 ARM 每层写 ~26 个寄存器 + 轮询 done，84 次/帧。序列器把这个序列搬进 PL：
**描述符 = 寄存器块 0x10..0x10C 的原像（64 字，覆盖全部已知寄存器，最大已用偏移 0x100=字 60）**。
序列器读 64 字 → 写寄存器 → 踢 ctrl[0] → 等 done → 下一条。
硬件零打包/零解码（比"压缩 64B/op"少一层逻辑），代价是 blob 大（256B/op × ~110 op ≈ 28KB DDR，忽略不计）。

## 2. 寄存器块现状（引擎 s_axilite，8 字节一对标量）

| 偏移 | conv (mode 0) | add (mode 1) | 未来 glue/tail (mode 2+) |
|---|---|---|---|
| 0x00 | kick bit0 / done bit1 | 同 | 同 |
| 0x10/18 | in 指针(64b) | in = a 指针 | in 指针 |
| 0x1c/24 | wp 指针 = ARENA_PA（全帧常量） | wp = b 指针 | 常量/b |
| 0x28/30 | out 指针 | out 指针 | out 指针 |
| 0x34/3c | acc_buf 指针（acc_mode≠0 才用） | 未用 | 未用 |
| 0x40..0xc0 | acc_mode,cin,cout,hin,win,hout,wout,k,stride,pad,oc_tiles,has_silu,z_in,z_mid,z_out,w_off,param_abs（17 个标量） | — | glue 标量（S0.1 定） |
| 0xc8 | mode（0=conv，1=add；add 完成后须回写 0） | 同 | 同 |
| 0xd0..0x100 | — | nwords,za,zb,Ma,Mb,ls,zo | glue/tail 标量 |

注意三点：①指针虽是 64 位但高字恒 0（arena 映射 0x3F000000），描述符里只存低字；②wp 对 conv 是全帧常量，序列器可本地注入；③add 模式用完要把 0xc8 清回 0——序列器在镜像里直接写最终值即可（每条描述符自带 mode，写镜像时一并覆盖）。

nwords 语义（12-04 mode 2 挂死复盘定死，扩展 mode 2+ 时必守）：**nwords 一律 = 256 位字数**（add = ceil(n/32) 已如此；mode 2 concat = ceil(w/32)，引擎 32B 粒度读写）。首版 mode 2 曾按 64 位字写 nwords 且引擎截 64 位处理——csim range 越界崩溃实锤，勿再回退。

## 3. 描述符 blob 格式

```
偏移 0x00  magic "PLD1"        0x04  n_ops (u32)
0x08  image_words=84 (u32)     0x0c  arena_pa (u32)   ← 头 16B
之后 n_ops × 336B：words[0..83] = 寄存器 0x10+4i 的原像（u32 × 84）
   标量寄存器 8 字节距 → 只占偶数字；conv 用 words[0..44] + L3 常量偶数字 62..80（0x108..0x150）；
   add 用 words[0..60]；未用字=0（序列器照写，无跳过逻辑）
```

- 所有地址在导出期预算为**绝对物理地址**（ARENA_PA + act_base + …），ARM 与导出器各算一遍交叉校验。
- `pl_quant_export.py --desc` 生成；`gen_board_blob.py` 保持不变（pl_ops.bin 仍是 ARM 调试路径的输入）。

## 4. 序列器行为（每帧）

1. ARM 写帧描述：desc 基址 + n_ops → seq_en=1 → kick（或首 op 镜像内含 kick 位）。
2. 序列器对每 op：m_axi 突发读 64 字 → 逐字写寄存器块（1 字/拍）→ 写 ctrl[0]=1 → 等done（内部握手）→ 下一条。
3. 帧末：done 中断 → xlconcat → IRQ_F2P → ARM uio read() 解除阻塞。
4. 开销：64 字镜像写 = 64 拍/op ≈ 0.5µs，102 op ≈ 52µs/帧，可忽略。

### 4.1 中断接线与 DT 节点（S2 用；SPI 29 被 DMA 占用，必须走 pl_ps_irq1）

BD：`xlconcat` NUM_PORTS=2，In0 接地（Constant 0），In1 ← eng0/interrupt，
`dout[1:1] → ps7/IRQ_F2P[1:1]`；PS7 设 `PCW_USE_FABRIC_INTERRUPT=1`。
（fork `deploy/pl_v2/build_bitstream.tcl` 的 NET_IRQ 分支已按此实现。）

DT（叠加到 ir-yolo-edge-pl.dts 风格，bootargs 已带 `uio_pdrv_genirq.of_id=generic-uio`）：

```dts
ir-uio-eng@43c00000 {
    compatible = "generic-uio";
    reg = <0x43c00000 0x10000>;
    interrupt-parent = <&intc>;
    interrupts = <0 30 4>;   /* pl_ps_irq1 = GIC 62；cell29 已被 ir-uio-dma 占用，电平触发 */
};
```

ARM 侧：`open("/dev/uioN")` → `read()` 阻塞等帧中断（每帧 1 次 uio_irq 计数）。

## 5. cache 维护的简化（顺带的收益）

今天 ARM 每层做 PLF_CM（clean/invalidate）是因为 ARM 在层间写激活。胶水/尾段进 PL 后，
**ARM 每帧只写两块 DDR：相机输入帧 + 读最终输出** → 每帧 1 次 clean + 1 次 invalidate，
替代今日 ~180 次维护调用。序列器全在 PL 侧，自读自写 DDR 无一致性问题。

## 6. 调试模式

seq_en=0：寄存器块由 s_axilite 独占，`pl_full.cpp conv()/add()/glue()` 原路径不动，逐层对拍照旧。
序列器与引擎同 HLS top（HLS 2020.2 无 axilite master），`seq_en` 由顶层寄存器 0x104 控制。

## 7. 与 S0.1/S2 的接口

- S0.1 骨架：sequencer 资源形状 = m_axi 读 64 字缓冲 + 64 字寄存器写端口 + 控制状态机；不含格式细节。
- S2 实现：镜像 word 表按本文件 §2 落到 HLS；desc 生成器进 `pl_quant_export.py --desc`，导出期用
  `pl_full.cpp` 同公式算地址，交叉校验用 plfull_case 10 例跑"ARM 直写 vs 序列器"双路径逐位对拍。
