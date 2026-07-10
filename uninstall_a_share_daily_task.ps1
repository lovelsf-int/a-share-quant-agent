param(
    [string]$TaskName = "A-Share Quant Daily Refresh"
)

& schtasks.exe /Delete /TN $TaskName /F
if ($LASTEXITCODE -eq 0) {
    Write-Host "Scheduled task removed: $TaskName"
} else {
    Write-Host "Scheduled task was not removed. It may not exist: $TaskName"
}
