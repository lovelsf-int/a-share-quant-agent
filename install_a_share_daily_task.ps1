param(
    [string]$TaskName = "A-Share Quant Daily Refresh",
    [string]$Time = "17:30",
    [switch]$FullValidation,
    [switch]$RunNow
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $scriptDir "a_share_quant_model")) {
    $projectRoot = $scriptDir
} elseif ((Split-Path -Leaf $scriptDir) -eq "artifacts" -and (Test-Path (Join-Path (Split-Path -Parent $scriptDir) "a_share_quant_model"))) {
    $projectRoot = Split-Path -Parent $scriptDir
} else {
    $projectRoot = $scriptDir
}

$runner = Join-Path $projectRoot "run_a_share_refresh.ps1"
if (-not (Test-Path $runner)) {
    throw "Refresh runner not found: $runner"
}

$runnerArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$runner`""
if ($FullValidation) {
    $runnerArgs += " -FullValidation"
}

$taskRun = "powershell.exe $runnerArgs"
& schtasks.exe /Create /SC DAILY /TN $TaskName /TR $taskRun /ST $Time /F
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create scheduled task. Try running PowerShell as Administrator."
}

Write-Host "Scheduled task installed: $TaskName at $Time"
Write-Host "Runner: $runner"

if ($RunNow) {
    & schtasks.exe /Run /TN $TaskName
}
