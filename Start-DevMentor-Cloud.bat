@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cloud\Start-Cloud.ps1"
if errorlevel 1 pause
