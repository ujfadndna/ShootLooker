# S0.1 资源形状探针：glue_unit / tail_unit / sequencer 三骨架各自独立 csynth。
# 从仓库根跑: vitis_hls -f accel/rtl_probe/run_probe.tcl
# 只跑 csynth（骨架无 testbench、无精确算法——形状由 Vivado 综合探针用，行为由 S0.2 定点模拟器定）。
# 产出: build/fit_probe/hls_probe/prj_<unit>/sol1/syn/verilog（供 probe_synth.tcl 读）
set root [file normalize [file dirname [info script]]/../..]
set work $root/build/fit_probe/hls_probe
file mkdir $work
cd $work
foreach f {glue_unit.cpp tail_unit.cpp sequencer.cpp} {
    file copy -force $root/accel/rtl_probe/$f $work/$f
}
set units {glue_unit tail_unit sequencer}
if {[info exists ::env(PROBE_UNITS)] && $::env(PROBE_UNITS) ne ""} {
    set units $::env(PROBE_UNITS)   ;# 例: PROBE_UNITS="tail_unit sequencer" 只补跑两个
}
foreach unit $units {
    open_project -reset prj_$unit
    set_top $unit
    add_files ${unit}.cpp
    open_solution -reset sol1
    set_part {xc7z020clg400-2}
    create_clock -period 10 -name default
    csynth_design
    close_project
}
exit
