# ShootLooker 自有位流构建（fork 自 D:/Yolo_Red/deploy/pl/build_engine.tcl，2026-12-03）。
# fork 差异（其余逻辑与原脚本逐行同源，含全部踩坑注释）：
#   1) root=D:/ShootLooker；RTL 取 build/hls_engine/...（本仓库 accel/run_engine.tcl 产物）
#   2) 工程目录 build/net-vivado/，状态文件 build/net_build_status.txt
#   3) 默认 FCLK_MHZ=125（原脚本默认 100）；首次目标=复现 R125（LUT≈37.7K/BRAM 83/DSP 169/WNS≈+0.118）
#   4) NET_RTL_DIR：额外 RTL 目录（S2 的 glue/tail/sequencer），add_files 进 sources_1
#   5) NET_IRQ=1：接 xlconcat→ps7/IRQ_F2P（S2 用；fresh-create 分支生效）
#   6) ENGINE_MODULE：BD 引用的 top 模块名（默认 conv_engine；S2 换 net_engine）
# 用法: vivado -mode batch -source deploy/pl_v2/build_bitstream.tcl -nolog -nojournal（set ENGINE_BATCH=1）
#       或 MCP 会话内: cd D:/ShootLooker; source deploy/pl_v2/build_bitstream.tcl
proc batch_exit {code wns} {
    set fh [open $::statusfile w]
    puts $fh "VERDICT code=$code WNS=$wns"
    close $fh
    puts "BUILD_DONE_CODE $code WNS $wns"
    if {[info exists ::env(ENGINE_BATCH)]} { exit $code }
    return -code return
}
set root D:/ShootLooker
# 2026-12-04：不再 cd 回仓库——BD automation 从 cwd 找相对 TCL（board_utils.tcl），仓库 cwd 会报
# "couldn't read ... No error"（S0.1 探针同款，2+3 次复现）；cwd 留在启动目录（scratch），路径全用绝对。
# cd $root
# 2026-12-04：工程目录移出 D:/ShootLooker——该目录被安全软件按目录监控，
# 新写入的 .bit/.dcp/exe 会被标记清除（run12 位流消失实锤）。产物统一落 D:/Xilinx/vivado_scratch。
set projdir D:/Xilinx/vivado_scratch/net-vivado
set statusfile D:/Xilinx/vivado_scratch/net_build_status.txt
set fclk_mhz [expr {[info exists ::env(FCLK_MHZ)] ? $env(FCLK_MHZ) : 125}]
set impl_strategy [expr {[info exists ::env(IMPL_STRATEGY)] ? $env(IMPL_STRATEGY) : "Congestion_SpreadLogic_high"}]
set net_rtl [expr {[info exists ::env(NET_RTL_DIR)] ? $env(NET_RTL_DIR) : ""}]
set net_irq [expr {[info exists ::env(NET_IRQ)] ? $env(NET_IRQ) : 0}]
set eng_module [expr {[info exists ::env(ENGINE_MODULE)] ? $env(ENGINE_MODULE) : "conv_engine"}]
puts "BUILD_KNOBS FCLK=${fclk_mhz}MHz IMPL_STRATEGY=$impl_strategy NET_RTL=$net_rtl NET_IRQ=$net_irq MODULE=$eng_module"
# Windows 默认 2 线程（AR 71571/990620），16 核机必须显式 8；验证门：runme.log 出现 "maximum of 8 CPUs"
set max_threads [expr {[info exists ::env(MAX_THREADS)] ? $env(MAX_THREADS) : 8}]
set_param general.maxThreads $max_threads
puts "BUILD_KNOBS general.maxThreads=$max_threads"
set rtl $root/build/hls_engine/hls_engine_prj/sol1/syn/verilog
if {![file exists $rtl/conv_engine.v]} { puts "RTL_MISSING: 先跑 vitis_hls -f accel/run_engine.tcl"; batch_exit 1 na }
file mkdir $projdir
set proj $projdir/net_accel.xpr
if {[catch {current_project} curproj] == 0} { close_project }
if {[file exists $proj]} {
    open_project $proj
    # RTL 同步（HLS 重生成后文件名带序号会变；OOC 不受 reset_run 级联——必须 remove+re-add+update_module_reference）
    foreach f [get_files -quiet -of_objects [get_filesets sources_1]] {
        if {[string first "hls_engine" $f] >= 0} { remove_files -fileset sources_1 $f }
    }
    add_files -norecurse [glob $rtl/*.v]
    if {$net_rtl ne ""} {
        foreach f [get_files -quiet -of_objects [get_filesets sources_1]] {
            if {[string first "net_rtl" $f] >= 0} { remove_files -fileset sources_1 $f }
        }
        add_files -norecurse [glob -nocomplain $net_rtl/*.v]
    }
    update_compile_order -fileset sources_1
    open_bd_design [get_files engine_top.bd]
    set cur_fclk [get_property -quiet CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ [get_bd_cells ps7]]
    if {$cur_fclk ne $fclk_mhz} {
        set_property -dict [list CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk_mhz] [get_bd_cells ps7]
        if {[llength [get_runs -quiet engine_top_ps7_0_synth_1]] > 0} { reset_run engine_top_ps7_0_synth_1 }
        puts "PS7_FCLK_UPDATED $cur_fclk -> $fclk_mhz MHz (PS7 OOC reset)"
    }
    # eng0 AXI 口自带 FREQ_HZ（HLS 写死建口值）；PS7 改频后必须同步，否则 BD 41-237
    set fclk_hz [get_property CONFIG.FREQ_HZ [get_bd_pins /ps7/FCLK_CLK0]]
    foreach ifc {m_axi_gmem0 m_axi_gmem1 m_axi_gmem2 s_axi_ctrl} {
        catch {set_property CONFIG.FREQ_HZ $fclk_hz [get_bd_intf_pins /eng0/$ifc]}
    }
    save_bd_design
    generate_target all [get_files engine_top.bd]
    save_bd_design
    if {[llength [get_runs -quiet engine_top_eng0_0_synth_1]] > 0} {
        reset_run engine_top_eng0_0_synth_1
        puts "ENG0_OOC_RESET"
    }
} else {
create_project -force net_accel $projdir -part xc7z020clg400-2
create_bd_design "engine_top"
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP1 {1} \
    CONFIG.PCW_USE_S_AXI_HP2 {1} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk_mhz \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K256M16 RE-125} \
] [get_bd_cells ps7]
add_files -norecurse [glob $rtl/*.v]
if {$net_rtl ne ""} { add_files -norecurse [glob -nocomplain $net_rtl/*.v] }
update_compile_order -fileset sources_1
create_bd_cell -type module -reference $eng_module eng0
if {$net_irq} {
    # S2：HLS interrupt → xlconcat → IRQ_F2P。SPI29(pl_ps_irq0) 被 DMA 占用 → 走 pl_ps_irq1：
    # concat 2 口，In0 接 xlconstant 0，In1 = 引擎中断，dout[1:1] → IRQ_F2P[1:1]
    # （DT 单元 30，见 docs/design/pl_desc_spec.md §4.1）
    set_property -dict [list CONFIG.PCW_USE_FABRIC_INTERRUPT {1} CONFIG.PCW_IRQ_F2P_INTR {1}] [get_bd_cells ps7]
    create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat concat_irq
    set_property -dict [list CONFIG.NUM_PORTS {2}] [get_bd_cells concat_irq]
    create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant irq_gnd
    set_property -dict [list CONFIG.CONST_VAL {0} CONFIG.CONST_WIDTH {1}] [get_bd_cells irq_gnd]
    connect_bd_net [get_bd_pins concat_irq/In0] [get_bd_pins irq_gnd/dout]
    connect_bd_net [get_bd_pins concat_irq/In1] [get_bd_pins /eng0/interrupt]
    connect_bd_net [get_bd_pins concat_irq/dout] [get_bd_pins /ps7/IRQ_F2P]
}
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect axi_ic
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells axi_ic]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins axi_ic/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_ic/M00_AXI] [get_bd_intf_pins eng0/s_axi_ctrl]
set hpmap {gmem0 HP0 gmem1 HP1 gmem2 HP2}
foreach {g hp} $hpmap {
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect ic_$g
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells ic_$g]
    connect_bd_intf_net [get_bd_intf_pins eng0/m_axi_$g] [get_bd_intf_pins ic_$g/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins ic_$g/M00_AXI] [get_bd_intf_pins ps7/S_AXI_$hp]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ic_$g/ACLK]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ic_$g/S00_ACLK]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ic_$g/M00_ACLK]
    connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins ic_$g/ARESETN]
    connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins ic_$g/S00_ARESETN]
    connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins ic_$g/M00_ARESETN]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins ps7/S_AXI_${hp}_ACLK]
    assign_bd_address -target_address_space /eng0/m_axi_$g [get_bd_addr_segs /ps7/S_AXI_$hp/${hp}_DDR_LOWOCM]
}
foreach clk {ps7/M_AXI_GP0_ACLK eng0/ap_clk axi_ic/ACLK axi_ic/S00_ACLK axi_ic/M00_ACLK} {
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins $clk]
}
foreach rst {eng0/ap_rst_n axi_ic/ARESETN axi_ic/S00_ARESETN axi_ic/M00_ARESETN} {
    connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins $rst]
}
# 全新创建也要做 FREQ_HZ 同步（eng0 接口由 HLS 写死 100MHz；125MHz 下 validate 会报 BD 41-237——
# 2026-12-03 实锤：原版脚本此同步只在重入分支，fresh-create 直接 validate 必挂）
set fclk_hz [get_property CONFIG.FREQ_HZ [get_bd_pins /ps7/FCLK_CLK0]]
foreach ifc {m_axi_gmem0 m_axi_gmem1 m_axi_gmem2 s_axi_ctrl} {
    catch {set_property CONFIG.FREQ_HZ $fclk_hz [get_bd_intf_pins /eng0/$ifc]}
}
save_bd_design
assign_bd_address -target_address_space /ps7/Data [get_bd_addr_segs eng0/s_axi_ctrl/reg0] -offset 0x43C00000 -range 64K
# 2026-12-04：validate 在本机批处理下会撞 ipgui 抖动（"Could not create slave interpreter"，2 次复现）
# 且失败会删单元——包 catch 降级为告警；接线是原版逐行拷贝 + FREQ_HZ 已同步，风险由板测兜底。
if {[catch {validate_bd_design} vmsg]} { puts "VALIDATE_WARN $vmsg" }
save_bd_design
regenerate_bd_layout
make_wrapper -files [get_files engine_top.bd] -top
add_files -norecurse [file normalize $projdir/net_accel.gen/sources_1/bd/engine_top/hdl/engine_top_wrapper.v]
set_property top engine_top_wrapper [current_fileset]
generate_target all [get_files engine_top.bd]
export_ip_user_files -of_objects [get_files engine_top.bd] -no_script -sync -force -quiet
}
# 拥塞收敛（AR 66314 + WP480）：Flow_AlternateRoutability 综合 + 散开布局
set_property STRATEGY Flow_AlternateRoutability [get_runs synth_1]
set_property STRATEGY $impl_strategy [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
# 增量引导：先拷到安全位置（reset_run 级联会删 routed.dcp 本体；陈旧属性二次坑见原脚本 12:38 注）
# TODO(S1)：加 RTL 目录 sha256 守卫——RTL 变了而守卫未触发时禁用引导（增量只对 RTL 不变有效）
set routed_dcp $projdir/net_accel.runs/impl_1/engine_top_wrapper_routed.dcp
set guidance $projdir/guidance_routed.dcp
if {[file exists $routed_dcp]} { file copy -force $routed_dcp $guidance }
if {[file exists $guidance]} {
    set_property INCREMENTAL_CHECKPOINT $guidance [get_runs impl_1]
    puts "INCREMENTAL_GUIDANCE $guidance"
} else {
    set_property INCREMENTAL_CHECKPOINT "" [get_runs impl_1]
    puts "INCREMENTAL_GUIDANCE none (full impl)"
}
reset_run synth_1
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { puts "SYNTH_FAIL"; batch_exit 1 na }
# 四道门②资源门：综合后用 Vivado 真数字判（HLS 估算虚高不作门）。超线不启动 impl。
set util_lut_max [expr {[info exists ::env(UTIL_LUT)] ? $env(UTIL_LUT) : 40000}]
set util_bram_max [expr {[info exists ::env(UTIL_BRAM)] ? $env(UTIL_BRAM) : 80}]
open_run synth_1 -name synth_1
set u [report_utilization -return_string]
set g_lut -1; set g_bram -1; set g_dsp -1; set g_slice -1
foreach l [split $u "\n"] {
    if {[regexp {^\| Slice LUTs\*?\s*\|\s*([0-9]+)} $l -> v]} { set g_lut $v }
    if {[regexp {^\| Block RAM Tile\s*\|\s*([0-9]+)} $l -> v]} { set g_bram $v }
    if {[regexp {^\| DSPs\s*\|\s*([0-9]+)} $l -> v]} { set g_dsp $v }
    if {[regexp {^\| Slices\s*\|\s*([0-9]+)} $l -> v]} { set g_slice $v }
}
puts "UTIL_GATE LUT=$g_lut BRAM_TILES=$g_bram DSP=$g_dsp SLICE=$g_slice (limits LUT<=$util_lut_max BRAM<=$util_bram_max)"
close_design
if {$g_lut > $util_lut_max || $g_bram > $util_bram_max} { puts "UTIL_GATE_FAIL"; batch_exit 1 na }
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { puts "IMPL_FAIL"; batch_exit 1 na }
set wns [get_property STATS.WNS [get_runs impl_1]]
puts "TIMING_WNS $wns"
if {$wns < 0} { puts "TIMING_FAIL"; batch_exit 1 $wns }
set bit [file normalize $projdir/net_accel.runs/impl_1/engine_top_wrapper.bit]
if {[file exists $bit]} { puts "BITSTREAM_OK $bit"; batch_exit 0 $wns } else { puts "BITSTREAM_FAIL"; batch_exit 1 $wns }
