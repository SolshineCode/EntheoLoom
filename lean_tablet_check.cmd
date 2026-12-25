@echo off
setlocal EnableExtensions
rem Everything a small tablet needs to test Lean Mode from the source: set up or update, the Lean tests, the speed test.
rem Safe to run again. See docs/LEAN_TABLET.md.   Options: --update  --no-speed  --no-tests
title EntheoLoom: check this tablet
cd /d "%~dp0"
set "UPDATE=" & set "SPEED=1" & set "TESTS=1"
:args
if "%~1"=="" goto go
if /i "%~1"=="--update" (set "UPDATE=1") else if /i "%~1"=="--no-speed" (set "SPEED=") else if /i "%~1"=="--no-tests" (set "TESTS=") else (echo Unknown option: %1& exit /b 2)
shift
goto args
:go
set "PY=.venv\Scripts\python.exe"

if not defined UPDATE goto python
echo [1/4] Fetching the newest version...
git pull --ff-only
if errorlevel 1 (
  echo The update did not work. Your own changes are untouched. Without git, download the zip again.
  goto failed
)

:python
if exist "%PY%" goto packages
echo [2/4] Making a Python environment, once...
py -3.11 -m venv .venv 2>nul || python -m venv .venv
if not exist "%PY%" (
  echo Python was not found. Install Python 3.11, 64 bit, from python.org, tick "Add python.exe to PATH", then start this file again.
  goto failed
)
:packages
rem a first start that was cut off leaves an environment without pip: put it back
"%PY%" -m pip --version >nul 2>&1 || "%PY%" -m ensurepip --upgrade >nul
echo [2/4] Looking at the packages. The first time this downloads some hundred megabytes...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
  echo Some packages could not be installed. Is there internet, and is the disk full?
  goto failed
)
call "%~dp0entheoloom.cmd" version

set "BAD="
if not defined TESTS goto speed
if not exist lean_results mkdir lean_results
echo [3/4] The Lean Mode tests. On a small tablet this can take a while; small windows may come and go...
"%PY%" -m pytest -q -p no:cacheprovider tests/stage -k "lean or touchmap" > lean_results\tests.txt 2>&1
if errorlevel 1 set "BAD=1"
"%PY%" -c "print(''.join(open('lean_results/tests.txt', encoding='utf-8', errors='replace').readlines()[-12:]))"
if defined BAD echo Some tests failed. That is worth knowing: the whole text is in lean_results\tests.txt

:speed
if not defined SPEED goto done
echo [4/4] The speed test, about ten minutes. Plug in the charger and the projector, then leave the tablet alone.
call "%~dp0entheoloom.cmd" speed-test
if errorlevel 1 set "BAD=1"

:done
echo.
echo Done. Tests: lean_results\tests.txt    Speed: "EntheoLoom speed test" on the desktop.
if defined BAD (pause & exit /b 1)
pause
exit /b 0
:failed
pause
exit /b 1
