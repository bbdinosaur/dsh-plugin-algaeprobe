@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [AlgaeProbe Studio] 正在检查轻量化 CPU Python 环境...
if not exist "python_engine\.venv\Scripts\python.exe" (
    node scripts\setup_python.mjs
)
echo [AlgaeProbe Studio] 正在启动本地可视化工作台 (无独显轻薄本适用)...
node scripts\run_standalone.mjs
pause
