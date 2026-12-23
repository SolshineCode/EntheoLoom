@echo off
title EntheoLoom
if not exist "%~dp0program\entheoloom.cmd" (
  echo The files are still packed. Close this window, right-click the zip file, choose "Extract All", and start again from the new folder.
  pause
  exit /b 1
)
echo EntheoLoom starts. Leave this window open; closing it ends the show.
call "%~dp0program\entheoloom.cmd" tablet %*
if errorlevel 1 pause
