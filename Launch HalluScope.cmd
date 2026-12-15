@echo off
setlocal
cd /d "%~dp0"
title HalluScope
where py >nul 2>&1
if errorlevel 1 (
    python launch.py --bootstrap %*
) else (
    py -3 launch.py --bootstrap %*
)
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo HalluScope could not start. The error above identifies the step to retry.
pause
exit /b 1
