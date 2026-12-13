# Run from any directory. All packages stay inside a per-user virtual environment.
[CmdletBinding()]
param(
    [string]$Chunks = $env:AI_SCHOLAR_CHUNKS_SOURCE,
    [string]$PythonPath,
    [switch]$SetupOnly
)
$ErrorActionPreference = 'Stop'
$envDir = Join-Path $HOME '.venvs\ai-scholar-accounts'
$python = Join-Path $envDir 'Scripts\python.exe'
if ($Chunks -and $Chunks -notmatch '://' -and (Test-Path -LiteralPath $Chunks -PathType Leaf -ErrorAction SilentlyContinue)) {
    $Chunks = (Resolve-Path -LiteralPath $Chunks).Path
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (Test-Path -LiteralPath $envDir) {
            throw "Incomplete environment at $envDir. Rename that folder and retry."
        }
        $launcher = $PythonPath
        if ($launcher) { $launcher = (Resolve-Path -LiteralPath $launcher).Path }
        $options = @()
        if (-not $launcher) {
            if (Get-Command py.exe -ErrorAction SilentlyContinue) {
                $launcher = 'py.exe'
                $options = @('-3.12')
            } else {
                $launcher = 'python.exe'
                if (-not (Get-Command python.exe -ErrorAction SilentlyContinue)) {
                    throw 'Install Python 3.12 for Windows and reopen PowerShell.'
                }
            }
        }
        & $launcher @options -I -c "import sys,sqlite3; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)"
        if ($LASTEXITCODE) { throw 'Install Python 3.12 or pass -PythonPath with its python.exe path.' }
        Write-Host 'Creating the account environment...'
        & $launcher @options -I -m venv $envDir
        if ($LASTEXITCODE) { throw "Could not create $envDir." }
    }
    & $python -I -c "import sys,sqlite3; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,12) and sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE t USING fts5(x)') else 1)"
    if ($LASTEXITCODE) { throw "The environment at $envDir needs Python 3.12 with SQLite FTS5." }

    Write-Host 'Checking account packages...'
    & $python -I -m pip install --disable-pip-version-check --quiet -r requirements-accounts.txt
    if ($LASTEXITCODE) { throw 'Could not install account packages. Check internet access and retry.' }
    & $python -I -m pip check
    if ($LASTEXITCODE) { throw 'The account environment has incompatible packages.' }

    $arguments = @()
    if ($Chunks) { $arguments += @('--chunks', $Chunks) }
    & $python -I scripts\setup_accounts.py @arguments
    if ($LASTEXITCODE) { throw 'Setup stopped. Resolve the message above and run setup again.' }
    if (-not $SetupOnly) {
        Write-Host 'Open http://127.0.0.1:8000/ui/ after startup. Press Ctrl+C to stop.'
        & $python -I -m uvicorn backend.main:app --app-dir $PSScriptRoot --host 127.0.0.1 --port 8000
        if ($LASTEXITCODE) { throw 'Could not run AI Scholar. Check whether port 8000 is already in use.' }
    }
} finally {
    Pop-Location
}
