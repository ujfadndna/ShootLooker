@echo off
rem 双击打开 ShootLooker 实时骨架窗口（独立进程，不依赖任何会话）
rem 按 q / ESC 关窗口；按 R 开/关录制（out\rec_时间戳.avi + .jsonl）
rem 自动逐帧记录板端输出到 out\audit_live.jsonl（供事后分析：框/置信度/关键点）
cd /d "%~dp0"
python tools\host\pose_view.py --host 192.168.1.100 --port 5000 --save-jsonl out\audit_live.jsonl --save-frames out\live_frames
if errorlevel 1 pause
