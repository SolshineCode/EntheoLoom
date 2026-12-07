@echo off
rem Stage: the live loop player. Extra arguments are passed through, for example: stage.cmd --monitor 1
cd /d "%~dp0"
".venv\Scripts\python.exe" -m stage %*
