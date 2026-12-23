@echo off
rem The entheoloom command of the installed program, for people who like a terminal: "entheoloom.cmd help"
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
"%~dp0python\python.exe" -m entheoloom %*
exit /b %errorlevel%
