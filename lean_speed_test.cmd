@echo off
rem Can this small computer play a mapped show in Lean Mode? About ten minutes, one text file at the end. See docs/LEAN_MAPPING.md
title EntheoLoom speed test
call "%~dp0entheoloom.cmd" speed-test %*
pause
