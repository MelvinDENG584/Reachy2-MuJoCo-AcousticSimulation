@echo off
setlocal
pushd "%~dp0" || exit /b 1
"runtime\python.exe" -B "view_reachy_mujoco.py"
set "viewer_exit_code=%errorlevel%"
popd
if not "%viewer_exit_code%"=="0" pause
exit /b %viewer_exit_code%
