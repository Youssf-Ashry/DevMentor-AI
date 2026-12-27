$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\scripts\Environment.ps1')
Set-Location -LiteralPath $Root
$python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Setup-DevMentor.bat first.' }
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:DEVMENTOR_CLOUD_URL = (Read-Host 'Cloud HTTPS URL (from serving notebook)').Trim()
if (-not $env:DEVMENTOR_CLOUD_URL.StartsWith('https://')) { throw 'Use the HTTPS tunnel URL.' }
$secret = Read-Host 'Cloud access key (hidden)' -AsSecureString
$env:DEVMENTOR_CLOUD_KEY = [System.Net.NetworkCredential]::new('', $secret).Password.Trim()
$env:DEVMENTOR_API = 'http://127.0.0.1:8002'
$env:DEVMENTOR_CLOUD_MODEL = 'Mistral-7B-Instruct-v0.2'
foreach ($port in @(8002,8502)) { if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { throw "Port $port is occupied." } }
$backend = Start-Process -FilePath $python -ArgumentList '-m','uvicorn','cloud.backend:app','--host','127.0.0.1','--port','8002' -WorkingDirectory $Root -WindowStyle Hidden -PassThru
try {
    $ready = $false
    for ($i=0; $i -lt 40; $i++) {
        if ($backend.HasExited) { throw 'Cloud proxy stopped.' }
        try { $health = Invoke-RestMethod 'http://127.0.0.1:8002/health' -TimeoutSec 20; if ($health.status -eq 'ok' -and $health.index_ready) { $ready=$true; break }; if ($health.status -eq 'cloud_unavailable') { throw ('Cloud server unavailable: ' + $health.reason + '. Check the Kaggle runtime and access key.') } } catch { if ($_.Exception.Message -like 'Cloud server unavailable*') { throw }; Start-Sleep 1 }
    }
    if (-not $ready) { throw 'Cloud proxy not ready. Check the runtime URL, access key and index.' }
    Write-Host 'Cloud chat: http://127.0.0.1:8502'
    & $python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id }
    Remove-Item Env:DEVMENTOR_CLOUD_KEY -ErrorAction SilentlyContinue
    Remove-Item Env:DEVMENTOR_CLOUD_URL -ErrorAction SilentlyContinue
}
