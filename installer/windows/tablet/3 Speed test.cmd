@echo off
title EntheoLoom speed test
if not exist "%~dp0program\entheoloom.cmd" (
  echo The files are still packed. Close this window, right-click the zip file, choose "Extract All", and start again from the new folder.
  pause
  exit /b 1
)
call "%~dp0program\entheoloom.cmd" speed-test %*
pause
