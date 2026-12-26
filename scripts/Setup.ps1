$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Environment.ps1')
Set-Location -LiteralPath $Root
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv is required. Install its standalone executable on E: or add an existing uv to PATH.' }
uv python install 3.11 --no-bin
if ($LASTEXITCODE -ne 0) { throw 'Python download failed. Check internet access, then rerun Setup.ps1.' }
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    uv venv --python 3.11 --managed-python .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
uv pip install --python .venv\Scripts\python.exe --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple 'torch>=2.5,<3'
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& .\.venv\Scripts\python.exe -m backend.build_index
if ($LASTEXITCODE -ne 0) { throw 'Vector index creation failed.' }
& .\.venv\Scripts\python.exe -m backend.download_model
if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
& .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
Write-Host 'Setup complete. Run Start-DevMentor.bat.' -ForegroundColor Green
