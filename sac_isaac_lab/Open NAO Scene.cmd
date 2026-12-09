@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1" -Mode visualize -SceneOnly
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
