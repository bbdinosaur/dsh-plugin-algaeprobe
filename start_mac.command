#!/bin/bash
cd "$(dirname "$0")"
echo "[AlgaeProbe Studio] 正在检查轻量化 CPU Python 环境..."
if [ ! -f "python_engine/.venv/bin/python" ]; then
  node scripts/setup_python.mjs
fi
echo "[AlgaeProbe Studio] 正在启动本地可视化工作台..."
node scripts/run_standalone.mjs
