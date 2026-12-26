@echo off
powershell -NoProfile -ExecutionPolicy Bypass -Command "& { . '%~dp0scripts\Environment.ps1'; Set-Location -LiteralPath $Root; if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) { throw 'Run setup first.' }; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; & .\.venv\Scripts\python.exe -m backend.evaluate; exit $LASTEXITCODE }"
pause
