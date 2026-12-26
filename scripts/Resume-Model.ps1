$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Environment.ps1')
Set-Location -LiteralPath $Root
$python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Setup-DevMentor.bat first.' }
if (-not (Test-Path -LiteralPath (Join-Path $Root 'vector_db\manifest.json'))) { throw 'Knowledge index is missing. Run Setup-DevMentor.bat first.' }
$env:HF_HUB_OFFLINE = '0'
$env:TRANSFORMERS_OFFLINE = '0'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
$env:HF_HUB_ETAG_TIMEOUT = '60'
Write-Host 'Resuming the model download from the existing cache on E:...' -ForegroundColor Cyan
& $python -m backend.download_model
if ($LASTEXITCODE -ne 0) { throw 'Download interrupted. Check the connection and run Resume-Model.bat again; do not delete the cache.' }
& $python -m pytest -q -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
Write-Host 'Setup complete. Run Start-DevMentor.bat.' -ForegroundColor Green
