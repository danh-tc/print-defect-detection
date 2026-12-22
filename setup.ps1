# Set up the virtual environment and download the dataset (Windows).
# Usage: powershell -ExecutionPolicy Bypass -File setup.ps1 [-SkipDownload]
param(
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$VenvDir = ".venv"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}

# Find Python: prefer the 'py' launcher, then 'python'.
$Python = $null
$PythonArgs = @()
if ($env:PYTHON) {
    $Python = $env:PYTHON
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $Python = "py"
    $PythonArgs = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $Python = "python"
}
if (-not $Python) {
    throw "Python 3 not found. Install it from https://www.python.org/downloads/ and tick 'Add to PATH'."
}
Invoke-Checked $Python ($PythonArgs + @("--version"))

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating virtual environment in $VenvDir ..."
    Invoke-Checked $Python ($PythonArgs + @("-m", "venv", $VenvDir))
} else {
    Write-Host "Virtual environment already exists: $VenvDir"
}

Invoke-Checked $VenvPy @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked $VenvPy @("-m", "pip", "install", "-r", "requirements.txt")

if (-not $SkipDownload) {
    Write-Host "Downloading dataset ..."
    Invoke-Checked $VenvPy @("main.py")
} else {
    Write-Host "Skipping dataset download."
}

Write-Host ""
Write-Host "Done. Activate the environment with:"
Write-Host "  .\$VenvDir\Scripts\Activate.ps1"
