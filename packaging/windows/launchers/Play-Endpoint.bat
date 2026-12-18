@echo off
rem SALTMERE: CURFEW BELL - System 2 via an OpenAI-compatible server you already run
rem (llama-server, LM Studio, vLLM ...). Edit the URL / model name below if needed.
cd /d "%~dp0"
if not exist logs mkdir logs
set ENDPOINT=http://127.0.0.1:8080/v1
set MODEL=saltmere-s2
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ts = Get-Date -Format 'yyyyMMdd-HHmmss'; cmd /c 'nameless-journey.exe --backend openai --s2-endpoint %ENDPOINT% --s2-model %MODEL% %* 2>&1' | Tee-Object -FilePath (Join-Path 'logs' ('saltmere-endpoint-' + $ts + '.log')); exit $LASTEXITCODE"
if errorlevel 1 pause
