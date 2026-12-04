// S0.1 资源形状骨架（ShootLooker accel/rtl_probe）——序列器 sequencer
// 目的：探剩余 Slice 的控制逻辑形状；精确描述符字段布局 S0.2/S1 定。
// 结构：m_axi 读定长 64B 描述符环形表（16 项×8 字，BRAM 环）→ 生成寄存器写序列
//   （addr+data+wen，最终直连引擎寄存器块、不走 AXI——骨架先出普通端口观测形状）→ 帧末 done 脉冲。
// 面积策略：纯控制 FSM + 窄数据通路（每拍 1 字 64b），无乘法无查表。
#include <ap_int.h>

#define SEQN 16     // 环形表项数
#define DW 8        // 64B = 8×64b 字/项

void sequencer(ap_uint<64>* desc, ap_uint<32>& seq_addr, ap_uint<32>& seq_data,
               bool& seq_wen, bool& seq_done, int n_entries) {
#pragma HLS INTERFACE m_axi port=desc offset=slave bundle=gmem_s depth=256 num_read_outstanding=8 max_read_burst_length=64
#pragma HLS INTERFACE s_axilite port=n_entries bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return bundle=ctrl

    // 64B×16 项环形缓冲（8Kb → BRAM 量级），装载与发射解耦
    static ap_uint<64> ring[SEQN][DW];
#pragma HLS BIND_STORAGE variable=ring type=ram_2p impl=bram

    int head = 0;
    bool done = false;
    // 主循环：装载一表 → 发射 8 个寄存器写 → 循环；写满一圈置 done 脉冲
    for (int e = 0; e < n_entries; e++) {
        const int slot = e & (SEQN - 1);
        for (int w = 0; w < DW; w++) {
#pragma HLS PIPELINE II=1
            ring[slot][w] = desc[e * DW + w];
        }
        for (int w = 0; w < DW; w++) {
#pragma HLS PIPELINE II=1
            const ap_uint<64> d = ring[slot][w];
            // 字格式：bit47..32=寄存器偏移 addr、bit31..0=写数据（精确字段 S0.2 定）
            seq_addr = (ap_uint<32>)d.range(47, 32);
            seq_data = (ap_uint<32>)d.range(31, 0);
            seq_wen = true;
            head++;
            if (head >= n_entries * DW) { done = true; }
        }
    }
    seq_done = done;
}
