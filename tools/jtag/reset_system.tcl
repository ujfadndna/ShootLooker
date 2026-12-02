# JTAG 系统复位：板子整机挂死（串口/网络全无响应）时的远程恢复手段，等效按板上复位键。
# 复位后按拨码重新启动（QSPI），要重新引导 Linux 需配合串口侧 tools/boot_linux.py 抢占 U-Boot。
# 用法（hw_server :3121 已启动时，例如 Vivado 里已 connect_hw_server；本版 xsct 无 -nodisp 选项）:
#   cmd /c D:\Xilinx\Vitis\2020.2\bin\xsct.bat -quiet tools\jtag\reset_system.tcl
# 2026-12-02 实测：板子在 YUYV 1280x720 采集中挂死后，Vivado hw_manager 仍能看到 arm_dap_0 + xc7z020_1。
if {[catch {connect -url tcp:127.0.0.1:3121} err]} { puts "CONNECT_FAILED: $err"; exit 1 }
set apus [targets -target-properties -nocase -filter {name =~ "*APU*"}]
puts "CONNECTED: $apus"
if {[catch {targets -set -nocase -filter {name =~ "*APU*"}} e]} { puts "APU_SELECT_FAILED: $e"; exit 2 }
if {[catch {rst -system} e]} {
    puts "RST_SYSTEM_FAILED: $e → 改写 PSS_RST_CTRL 触发 PS 复位"
    if {[catch {mwr -force 0xF8000008 0xDF0D; mwr -force 0xF8000200 0x1} e2]} { puts "RESET_FAILED: $e2"; exit 3 }
}
puts "SYSTEM_RESET_DONE"
disconnect
exit
