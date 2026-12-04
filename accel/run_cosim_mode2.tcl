# mode 2 板上挂死定位：全新工程流程 csynth + cosim，只喂 mode 2 单元向量。
# 从仓库根跑: cmd /c D:\Xilinx\Vitis_HLS\2020.2\bin\vitis_hls.bat -f accel/run_cosim_mode2.tcl
# 波形落 build/hls_engine/hls_engine_prj/sol1/cosim（挂死点看 FSM 状态与 AXI 握手）
set root [file normalize [file dirname [info script]]/..]
set work $root/build/hls_engine
file mkdir $work
cd $work
# 必须同步最新源
file copy -force $root/accel/conv_engine.cpp $work/conv_engine.cpp
file copy -force $root/accel/pl_requant.h $work/pl_requant.h
file copy -force $root/accel/tb_engine.cpp $work/tb_engine.cpp
set ::env(ENGINE_TB_MODE2_ONLY) 1
open_project -reset hls_engine_prj
set_top conv_engine
add_files conv_engine.cpp
add_files -tb tb_engine.cpp
open_solution -reset sol1
set_part {xc7z020clg400-2}
create_clock -period 10 -name default
# csim 已在 run_csim.tcl 全量验证过（65/78 层 + mode2 单元），这里只 csynth 保证元数据一致
csynth_design
cosim_design -rtl verilog -trace_level all
close_project
exit
