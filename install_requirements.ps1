# Installs every Python dependency (Windows PowerShell).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt', quiet=True)"
Write-Host "OK. Activate with: .\.venv\Scripts\Activate.ps1"
