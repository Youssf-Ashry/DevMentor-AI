$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Environment.ps1')
Set-Location -LiteralPath $Root
$python = Join-Path $Root '.venv\Scripts\python.exe'
$archive = Join-Path $Root 'devmentor_lora.zip'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Setup-DevMentor.bat first.' }
if (-not (Test-Path -LiteralPath $archive)) { throw 'Download devmentor_lora.zip from the completed Colab notebook into E:\tips hindawi.' }
& $python training/install_adapter.py $archive
if ($LASTEXITCODE -ne 0) { throw 'Adapter installation failed.' }
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:DEVMENTOR_MODEL_MODE='finetuned'
& $python -m pytest -q -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
& $python -m backend.adapter_smoke
if ($LASTEXITCODE -ne 0) { throw 'Fine-tuned model smoke test failed. See the output; the base model and vector index remain unchanged.' }
Write-Host 'Fine-tuned mode loaded. Run Start-DevMentor.bat.' -ForegroundColor Green
