# 门4 专用：只跑 C 仿真（位流 R@125 已固定，不改 RTL，不跑 csynth）。从仓库根跑:
#   cmd /c D:\Xilinx\Vitis_HLS\2020.2\bin\vitis_hls.bat -f accel/run_csim.tcl
# 工程落 build/csim/hls_engine，不碰 run_engine.tcl 的 build/hls_engine。
set root [file normalize [file dirname [info script]]/..]
set work $root/build/csim/hls_engine
file mkdir $work
cd $work
file copy -force $root/accel/conv_engine.cpp $work/conv_engine.cpp
file copy -force $root/accel/pl_requant.h $work/pl_requant.h
file copy -force $root/accel/tb_engine.cpp $work/tb_engine.cpp
# csim 的工作目录是 <proj>/<sol>/csim/build，tb 里的相对路径落不到仓库根，这里给绝对路径
set ::env(ENGINE_VECTORS) $root/build/pose_engine_vectors.bin
open_project -reset hls_engine_prj
set_top conv_engine
add_files conv_engine.cpp
add_files -tb tb_engine.cpp
open_solution -reset sol1
set_part {xc7z020clg400-2}
create_clock -period 10 -name default
csim_design
close_project
exit
