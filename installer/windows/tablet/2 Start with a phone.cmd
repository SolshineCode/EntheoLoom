@echo off
title EntheoLoom with a phone
if not exist "%~dp0program\entheoloom.cmd" (
  echo The files are still packed. Close this window, right-click the zip file, choose "Extract All", and start again from the new folder.
  pause
  exit /b 1
)
echo EntheoLoom starts, and a phone in the same network can control it. Windows may ask whether to allow this: choose private networks.
echo Leave this window open; closing it ends the show. The code to scan with the phone appears below.
call "%~dp0program\entheoloom.cmd" tablet --phone %*
if errorlevel 1 pause
