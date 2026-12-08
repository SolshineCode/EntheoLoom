@echo off
rem EntheoLoom: one command for playing, making loops, importing and checking. Works from any folder:
rem   entheoloom            start playing
rem   entheoloom help       every command
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" -m entheoloom %*
) else (
  python -m entheoloom %*
)
exit /b %errorlevel%
