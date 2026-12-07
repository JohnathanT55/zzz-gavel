@echo off
chcp 65001 >nul
cd /d "%~dp0"
net session >nul 2>&1
if errorlevel 1 (
  echo 需要管理员身份（切换游戏前台用），正在请求权限……
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
if not exist ".venv\Scripts\python.exe" (
  echo 没找到 .venv，请先运行一次 启动助手.bat 安装依赖。
  pause
  exit /b
)
".venv\Scripts\python.exe" -c "import vgamepad" >nul 2>&1
if errorlevel 1 (
  echo 第一次运行：安装虚拟手柄库 vgamepad，接着会弹出 ViGEmBus 驱动安装程序。
  echo 在安装程序里依次点：同意协议、Install、允许修改、Finish。装完回到这个窗口。
  ".venv\Scripts\python.exe" -m pip install vgamepad
)
echo 虚拟手柄测试：请先把游戏开到拍卖大亨的「选场」界面，选中大众或新贵，游戏不要最小化。
".venv\Scripts\python.exe" catalog\probe_gamepad.py
