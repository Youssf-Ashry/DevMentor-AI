$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $Root '.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root '.runtime\python'
$env:UV_PYTHON_BIN_DIR = Join-Path $Root '.runtime\bin'
$env:PIP_CACHE_DIR = Join-Path $Root '.cache\pip'
$env:HF_HOME = Join-Path $Root '.cache\huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_XET_CACHE = Join-Path $env:HF_HOME 'xet'
$env:SENTENCE_TRANSFORMERS_HOME = Join-Path $Root '.cache\sentence-transformers'
$env:TORCH_HOME = Join-Path $Root '.cache\torch'
$env:XDG_CACHE_HOME = Join-Path $Root '.cache\xdg'
$env:JUPYTER_CONFIG_DIR = Join-Path $Root '.runtime\jupyter-config'
$env:JUPYTER_DATA_DIR = Join-Path $Root '.runtime\jupyter-data'
$env:JUPYTER_RUNTIME_DIR = Join-Path $Root '.runtime\jupyter-runtime'
$env:IPYTHONDIR = Join-Path $Root '.runtime\ipython'
$env:TEMP = Join-Path $Root '.tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
$env:USERPROFILE = $Root
$env:HOME = $Root
$env:APPDATA = Join-Path $Root '.runtime\appdata'
$env:LOCALAPPDATA = Join-Path $Root '.runtime\localappdata'
foreach ($path in @($env:UV_CACHE_DIR,$env:UV_PYTHON_INSTALL_DIR,$env:UV_PYTHON_BIN_DIR,$env:PIP_CACHE_DIR,$env:HF_HOME,$env:HF_HUB_CACHE,$env:HF_XET_CACHE,$env:SENTENCE_TRANSFORMERS_HOME,$env:TORCH_HOME,$env:XDG_CACHE_HOME,$env:TEMP,$env:APPDATA,$env:LOCALAPPDATA,$env:JUPYTER_CONFIG_DIR,$env:JUPYTER_DATA_DIR,$env:JUPYTER_RUNTIME_DIR,$env:IPYTHONDIR)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}
