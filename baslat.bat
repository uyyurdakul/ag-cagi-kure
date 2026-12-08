@echo off
cd /d "%~dp0"
set PY_EXE=C:\Users\yurda\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
if not exist "%PY_EXE%" set PY_EXE=python
start "" "http://127.0.0.1:8765/"
"%PY_EXE%" "%~dp0scripts\serve.py" 8765
