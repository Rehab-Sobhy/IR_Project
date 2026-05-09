$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "[ERROR] Virtual environment not found at $VenvPython"
    return
}

Write-Host "[INFO] Starting OmniSearch GUI..." -ForegroundColor Green
& $VenvPython "gui_launcher.py"
