param(
    [int]$Port = 8787,
    [string]$OutputDir = "artifacts",
    [switch]$RefreshOnStart,
    [switch]$RunValidationOnStart,
    [switch]$Background,
    [switch]$NoBrowser
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $scriptDir "a_share_quant_model")) {
    $projectRoot = $scriptDir
} elseif ((Split-Path -Leaf $scriptDir) -eq "artifacts" -and (Test-Path (Join-Path (Split-Path -Parent $scriptDir) "a_share_quant_model"))) {
    $projectRoot = Split-Path -Parent $scriptDir
} else {
    $projectRoot = $scriptDir
}

$projectVenvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
$preferredPython = "C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

$python = $null
if (Test-Path $projectVenvPython) {
    $python = $projectVenvPython
} elseif (Test-Path $preferredPython) {
    $python = $preferredPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        $python = $pythonCommand.Source
    }
}

if (-not $python) {
    throw "Python interpreter not found. Install Python or use the bundled Codex runtime."
}

$arguments = @(
    "-m", "a_share_quant_model",
    "serve-system",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--output-dir", "$OutputDir"
)

if (-not $NoBrowser) {
    $arguments += "--open-browser"
}

if ($RefreshOnStart) {
    $arguments += "--refresh-on-start"
}

if ($RunValidationOnStart) {
    $arguments += "--run-validation-on-start"
}

Push-Location $projectRoot
try {
    if ($Background) {
        $outputPath = Join-Path $projectRoot $OutputDir
        New-Item -ItemType Directory -Force -Path $outputPath | Out-Null
        $stdoutLog = Join-Path $outputPath "serve-system.stdout.log"
        $stderrLog = Join-Path $outputPath "serve-system.stderr.log"
        $processPath = [System.Environment]::GetEnvironmentVariable("Path", "Process")
        if ($processPath -and [System.Environment]::GetEnvironmentVariable("PATH", "Process")) {
            [System.Environment]::SetEnvironmentVariable("PATH", $null, "Process")
            [System.Environment]::SetEnvironmentVariable("Path", $processPath, "Process")
        }
        $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
        Start-Sleep -Seconds 3
        $process.Refresh()
        if ($process.HasExited) {
            throw "A-share system failed to start. Check $stderrLog"
        }
        Write-Host "A-share system started in background."
        Write-Host "PID: $($process.Id)"
        Write-Host "URL: http://127.0.0.1:$Port/"
        Write-Host "API: http://127.0.0.1:$Port/api/status"
        Write-Host "Logs: $stdoutLog / $stderrLog"
    } else {
        & $python @arguments
    }
} finally {
    Pop-Location
}
