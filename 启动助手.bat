@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 首次运行：创建虚拟环境并安装依赖 ...
  py -3 -m venv .venv || python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install -r catalog\requirements_live.txt
)
echo 正在打开拍卖大亨助手窗口（只读屏，不操作键鼠）。这个黑窗口别关，关掉助手也会退出。
".venv\Scripts\python.exe" catalog\gui.py
if errorlevel 1 pause
