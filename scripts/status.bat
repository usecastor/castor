@echo off
REM v2 engine status: the live backend is the native Strata stack
REM (python.exe running serve.server -> strata.exe on :18020). Legacy vLLM
REM launchers (scripts\main\, scripts\uncensored\) are retired; their checks
REM are kept below only as a fallback so a stray legacy process is still
REM visible. `castor server status` is the source of truth for the canary.
echo --- GPU ---
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
echo.
echo --- castor server status (canary) ---
castor server status
echo.
echo --- strata engine processes (python serve.server / strata.exe) ---
tasklist /FI "IMAGENAME eq python.exe" 2>nul | findstr /I python.exe >nul
if %ERRORLEVEL%==0 (echo python.exe running) else (echo python.exe not running)
tasklist /FI "IMAGENAME eq strata.exe" 2>nul | findstr /I strata.exe >nul
if %ERRORLEVEL%==0 (echo strata.exe running) else (echo strata.exe not running)
echo.
echo --- legacy vLLM (retired; shown only if still running) ---
wsl -d Ubuntu -- bash -c "pgrep -af 'vllm serve' || echo not running" 2>nul
tasklist /FI "IMAGENAME eq llama-server.exe" 2>nul | findstr /I llama-server.exe >nul
if %ERRORLEVEL%==0 (echo llama-server.exe running) else (echo llama-server.exe not running)
echo.
echo --- port 18020 ---
curl -s -m 3 http://localhost:18020/v1/models
echo.
