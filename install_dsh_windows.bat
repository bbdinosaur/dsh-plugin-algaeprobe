@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 正在配置 CPU 轻量化 Python 推理环境...
node scripts\setup_python.mjs
echo [2/2] 正在将 AlgaeProbe Studio 插件挂载到 DeepSeek Harness (dsh)...
node scripts\install_to_dsh.mjs install web
echo 安装完成！运行 "dsh web" 即可在页面中使用「微藻工作台」及 DeepSeek 批量分析功能。
pause
