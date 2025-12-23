param(
  [string]$Tag = "latest",
  [string]$DockerHubUser = "xiaoshenghao",
  [string]$ApiBaseUrl = "http://localhost:8000"
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
Set-Location $Root

$BackendImage = "$DockerHubUser/ad-backend:$Tag"
$FrontendImage = "$DockerHubUser/ad-frontend:$Tag"

Write-Host "== AD-SYSTEM Docker Hub Push ==" -ForegroundColor Cyan
Write-Host "Workspace: $Root" -ForegroundColor DarkCyan
Write-Host "Backend image : $BackendImage" -ForegroundColor DarkCyan
Write-Host "Frontend image: $FrontendImage" -ForegroundColor DarkCyan
Write-Host "VITE_API_BASE_URL: $ApiBaseUrl" -ForegroundColor DarkCyan
Write-Host "" 

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
  throw "Docker CLI not found. Please install Docker Desktop and ensure 'docker' is in PATH."
}

Write-Host "[1/4] Docker login (interactive)" -ForegroundColor Green
docker login

Write-Host "[2/4] Build backend" -ForegroundColor Green
docker build -t $BackendImage .\backend_fastapi

Write-Host "[3/4] Build frontend" -ForegroundColor Green
docker build --build-arg VITE_API_BASE_URL=$ApiBaseUrl -t $FrontendImage .\anomaly-detection-frontend

Write-Host "[4/4] Push images" -ForegroundColor Green
docker push $BackendImage
docker push $FrontendImage

Write-Host "Done." -ForegroundColor Cyan
