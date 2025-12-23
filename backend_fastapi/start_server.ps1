# FastAPI Backend Startup Script
# Sets the correct working directory and environment variables

Set-Location $PSScriptRoot
$env:PYTHONPATH = $PSScriptRoot

Write-Host "Starting FastAPI backend server..." -ForegroundColor Green
Write-Host "Working directory: $(Get-Location)" -ForegroundColor Cyan
Write-Host "Python path: $env:PYTHONPATH" -ForegroundColor Cyan
Write-Host ""

& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
