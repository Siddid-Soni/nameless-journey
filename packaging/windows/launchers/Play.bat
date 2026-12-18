@echo off
rem SALTMERE: CURFEW BELL - live neural NPCs (llama.cpp System 2 on your GPU).
rem Falls back to the scripted mock brain automatically if the model or GPU runtime cannot load.
rem Every run is logged to logs\ - attach the newest log to bug reports.
cd /d "%~dp0"
if not exist logs mkdir logs
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ts = Get-Date -Format 'yyyyMMdd-HHmmss'; cmd /c 'nameless-journey.exe --backend live %* 2>&1' | Tee-Object -FilePath (Join-Path 'logs' ('saltmere-live-' + $ts + '.log')); exit $LASTEXITCODE"
if errorlevel 1 pause
