param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Environment.ps1')
Set-Location -LiteralPath $Root
$python = Join-Path $Root '.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Setup-DevMentor.bat first.' }
if (-not (Test-Path -LiteralPath (Join-Path $Root 'vector_db\manifest.json'))) { throw 'Vector index missing. Run Setup-DevMentor.bat first.' }
$logs = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
foreach ($port in @(8000,8501)) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { throw "Port $port is already in use. Stop the existing service first." }
}
$backend = Start-Process -FilePath $python -ArgumentList '-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'backend.out.log') -RedirectStandardError (Join-Path $logs 'backend.err.log') -PassThru
try {
    $ready = $false
    for ($n=0; $n -lt 60; $n++) {
        if ($backend.HasExited) { throw 'Backend stopped. See logs/backend.err.log.' }
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2
            if ($health.status -eq 'ok') { $ready = $true; break }
        } catch {
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -ge 500) {
                Get-Content -LiteralPath (Join-Path $logs 'backend.err.log') -Tail 15
                throw 'Backend health check returned a server error. See logs/backend.err.log.'
            }
        }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) {
        Get-Content -LiteralPath (Join-Path $logs 'backend.err.log') -Tail 15
        throw 'Backend did not become ready. See logs/backend.err.log.'
    }
    Write-Host "Model mode: $($health.model_mode)" -ForegroundColor Green
    if ($CheckOnly) { return }
    Write-Host 'Backend: http://127.0.0.1:8000/docs | Chat: http://127.0.0.1:8501' -ForegroundColor Cyan
    & $python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id }
}
