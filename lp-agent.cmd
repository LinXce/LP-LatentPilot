@echo off
setlocal
set "PY=%~dp0LP-Trainer\.venv\Scripts\python.exe"
if exist "%~dp0local\runtime\lp-runtime.json" set "PY=%~dp0local\runtime\python.exe"
if not exist "%PY%" (
  echo LP-Trainer Python environment missing. See README.md. 1>&2
  exit /b 2
)
if /I "%~1"=="mcp" if exist "%~dp0LP-Trainer\local\mcp-env\Scripts\python.exe" goto mcp
"%PY%" -I -B -X utf8 -m lp_trainer agent %*
exit /b %errorlevel%
:mcp
"%~dp0LP-Trainer\local\mcp-env\Scripts\python.exe" -I -B -X utf8 "%~dp0LP-Trainer\tools\serve_mcp.py" %*
exit /b %errorlevel%
