@echo off
chcp 65001 >nul
cd /d "%~dp0"
net session >nul 2>&1
if errorlevel 1 (
  echo 游戏是以管理员身份运行的，自动点击需要助手也用管理员身份，正在请求权限……
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
if not exist ".venv\Scripts\python.exe" (
  echo 首次运行：创建虚拟环境并安装依赖 ...
  py -3 -m venv .venv || python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install -r catalog\requirements_live.txt
)
echo 拍卖大亨助手（可自动操作）。默认不点击：在「自动操作」小窗口里打开总开关才会点。紧急停止：F8。这个黑窗口别关。
".venv\Scripts\python.exe" catalog\gui_auto.py
if errorlevel 1 pause
