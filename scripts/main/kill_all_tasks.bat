@echo off
setlocal enabledelayedexpansion
echo =======================================================
echo [kill_all_tasks] Emergency Castor Task Killer (v2)
echo =======================================================

echo 1. Notifying the Castor status coordinator (:18021)...
echo    POST /tasks/cancel_all cancels every queued/executing task
echo    (worker process trees killed, records cancelled, slots reaped).
curl.exe -fsS -m 5 -X POST http://127.0.0.1:18021/tasks/cancel_all
if %ERRORLEVEL% EQU 0 (
    echo.
    echo    -^> Status coordinator confirmed cancellation.
) else (
    echo.
    echo    -^> FAILED: status coordinator on port 18021 did not respond
    echo        (not running, or no active tasks daemon). Worker processes,
    echo        if any, were NOT cancelled. Start it with `castor mcp` or
    echo        check `castor server status`.
    exit /b 1
)

echo.
echo 2. Terminating any surviving castor worker processes...
for /f "tokens=2 delims=," %%a in ('tasklist /FI "IMAGENAME eq castor.exe" /FO CSV /NH 2^>nul') do (
    taskkill /F /PID %%~a >nul 2>&1
)

echo =======================================================
echo [kill_all_tasks] Completed.
echo =======================================================
