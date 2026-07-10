param(
    [switch]$FullValidation,
    [string]$OutputDir = "artifacts"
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

$outputPath = Join-Path $projectRoot $OutputDir
New-Item -ItemType Directory -Force -Path $outputPath | Out-Null

$logPath = Join-Path $outputPath "scheduled_refresh.log"
$statusPath = Join-Path $outputPath "scheduled_refresh_status.json"
$startedAt = Get-Date
$previousSuccess = $null

if (Test-Path $statusPath) {
    try {
        $previousStatus = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
        if ($previousStatus.success -eq $true) {
            $previousSuccess = [ordered]@{
                started_at = $previousStatus.started_at
                finished_at = $previousStatus.finished_at
                duration_seconds = $previousStatus.duration_seconds
                full_validation = $previousStatus.full_validation
                exit_code = $previousStatus.exit_code
            }
        }
    } catch {
        $previousSuccess = $null
    }
}

function Write-RefreshLog {
    param([string]$Message)
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8
}

$arguments = @(
    "-m", "a_share_quant_model",
    "refresh-system",
    "--output-dir", $OutputDir
)

if (-not $FullValidation) {
    $arguments += "--skip-validation"
}

function Write-RefreshStatus {
    param(
        [string]$State,
        [object]$FinishedAt = $null,
        [object]$ExitCode = $null,
        [object]$Success = $null,
        [string]$ErrorText = ""
    )

    $now = Get-Date
    $finishedText = $null
    $durationSource = $now
    if ($FinishedAt) {
        $finishedText = $FinishedAt.ToString("yyyy-MM-dd HH:mm:ss")
        $durationSource = $FinishedAt
    }

    $status = [ordered]@{
        status_version = 2
        state = $State
        started_at = $startedAt.ToString("yyyy-MM-dd HH:mm:ss")
        last_event_at = $now.ToString("yyyy-MM-dd HH:mm:ss")
        finished_at = $finishedText
        duration_seconds = [math]::Round(($durationSource - $startedAt).TotalSeconds, 2)
        full_validation = [bool]$FullValidation
        exit_code = $ExitCode
        success = $Success
        output_dir = $outputPath
        log_path = $logPath
        error = $ErrorText
        process_id = $PID
        python = $python
        arguments = $arguments
        previous_success = $previousSuccess
    }

    $status | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statusPath -Encoding UTF8
}

Write-RefreshLog "Starting A-share refresh. FullValidation=$FullValidation"
Write-RefreshStatus -State "running"

$exitCode = 0
$errorText = ""
$script:lastStatusWrite = Get-Date

Push-Location $projectRoot
try {
    & $python @arguments 2>&1 | ForEach-Object {
        Write-RefreshLog $_
        $now = Get-Date
        if (($now - $script:lastStatusWrite).TotalSeconds -ge 60) {
            Write-RefreshStatus -State "running" -ErrorText $errorText
            $script:lastStatusWrite = $now
        }
    }
    $exitCode = $LASTEXITCODE
} catch {
    $exitCode = 1
    $errorText = $_.Exception.Message
    Write-RefreshLog "Exception: $errorText"
} finally {
    Pop-Location
}

$finishedAt = Get-Date
$finishedState = "failed"
if ($exitCode -eq 0) {
    $finishedState = "success"
}

Write-RefreshStatus -State $finishedState -FinishedAt $finishedAt -ExitCode $exitCode -Success ($exitCode -eq 0) -ErrorText $errorText

if ($exitCode -eq 0) {
    Write-RefreshLog "A-share refresh completed successfully."
} else {
    Write-RefreshLog "A-share refresh failed with exit code $exitCode."
}

exit $exitCode