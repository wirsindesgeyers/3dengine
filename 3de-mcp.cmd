@echo off
rem 3de-mcp: MCP server for the local 3dengine studio (stdio by default)
setlocal
set "PYTHONUTF8=1"
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PYTHONPATH=%ROOT%\backend;%PYTHONPATH%"
if exist "%ROOT%\backend\.venv\Scripts\python.exe" (
  "%ROOT%\backend\.venv\Scripts\python.exe" -m app.mcp_server %*
) else (
  uv run --quiet --no-sync --project "%ROOT%\backend" python -m app.mcp_server %*
)
