@echo off
rem SALTMERE: CURFEW BELL - fast mock NPC brain (no GPU / no model needed). Use this if Play.bat is slow.
cd /d "%~dp0"
if not exist logs mkdir logs
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ts = Get-Date -Format 'yyyyMMdd-HHmmss'; cmd /c 'nameless-journey.exe --backend fast-mock %* 2>&1' | Tee-Object -FilePath (Join-Path 'logs' ('saltmere-mock-' + $ts + '.log')); exit $LASTEXITCODE"
if errorlevel 1 pause
