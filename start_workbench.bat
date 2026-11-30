@echo off
title CardioPatch-S3 Test Bench Server
cd /d "%~dp0"
echo Starting CardioPatch-S3 Hardware-Free Test Bench Server...
start "" "C:\Program Files\Zen Browser\zen.exe" "http://localhost:8080/workbench"
node testbench/server.mjs
pause
