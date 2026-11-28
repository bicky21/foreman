# =====================================================================
#  Foreman - Phase 1 setup
#  Creates .venv with Python 3.12, installs requirements, runs pytest.
#  Touches nothing outside this project folder.
#
#  From the project root (D:\foreman):
#    powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
# =====================================================================

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

function Step([string]$msg) { ""; "==> $msg" }

function Check([string]$what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

Step "Project root: $root"

Step "Checking Python 3.12 (your default 'python' is 3.15 - we do NOT use it)"
py -3.12 --version
Check "Finding Python 3.12"

$venvPy = Join-Path $root ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    Step ".venv already exists - reusing it"
} else {
    Step "Creating .venv with Python 3.12"
    py -3.12 -m venv .venv
    Check "Creating venv"
}

Step "Upgrading pip inside .venv"
& $venvPy -m pip install --upgrade pip --disable-pip-version-check
Check "Upgrading pip"

Step "Installing requirements.txt"
& $venvPy -m pip install -r requirements.txt --disable-pip-version-check
Check "Installing requirements"

Step "Recording exact versions in requirements-lock.txt"
& $venvPy -m pip freeze | Out-File -Encoding ascii requirements-lock.txt
Check "pip freeze"

if (-not (Test-Path ".env")) {
    Step "Creating .env from .env.example (it is git-ignored)"
    Copy-Item .env.example .env
}

Step "Running pytest"
& $venvPy -m pytest -v
Check "pytest"

if (-not (Test-Path ".git")) {
    Step "Initialising git repository"
    git init -b main
    Check "git init"
}

""
"Phase 1 setup complete."
"Activate the venv in a new terminal with:  .\.venv\Scripts\Activate.ps1"
