param(
    [int]$Port = 8787,
    [string]$OutputDir = "artifacts",
    [switch]$Json
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $scriptDir "a_share_quant_model")) {
    $projectRoot = $scriptDir
} elseif ((Split-Path -Leaf $scriptDir) -eq "artifacts" -and (Test-Path (Join-Path (Split-Path -Parent $scriptDir) "a_share_quant_model"))) {
    $projectRoot = Split-Path -Parent $scriptDir
} else {
    $projectRoot = $scriptDir
}

$outputPath = Join-Path $projectRoot $OutputDir
$dashboardUrl = "http://127.0.0.1:$Port/"
$apiUrl = "http://127.0.0.1:$Port/api/status"
$staticDashboard = Join-Path $outputPath "dashboard.html"

$preferredPython = "C:\Users\kevin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$python = $null
if (Test-Path $preferredPython) {
    $python = $preferredPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        $python = $pythonCommand.Source
    }
}

if ($python) {
    $arguments = @(
        "-m", "a_share_quant_model",
        "health-check",
        "--output-dir", $OutputDir,
        "--port", "$Port"
    )
    if ($Json) {
        $arguments += "--json"
    }

    Push-Location $projectRoot
    try {
        & $python @arguments
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

$checks = New-Object System.Collections.Generic.List[object]

function Add-Check {
    param(
        [string]$Name,
        [string]$Status,
        [string]$Detail,
        [bool]$Critical = $true
    )

    $checks.Add([ordered]@{
        name = $Name
        status = $Status
        critical = $Critical
        detail = $Detail
    }) | Out-Null
}

function Get-FileSummary {
    param([string]$Path)

    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }
    $item = Get-Item -LiteralPath $Path
    return [ordered]@{
        path = $Path
        size = $item.Length
        modified_at = $item.LastWriteTime.ToString("yyyy-MM-dd HH:mm:ss")
    }
}

$apiStatus = $null
try {
    $apiStatus = Invoke-RestMethod -Uri $apiUrl -TimeoutSec 8
    Add-Check -Name "local API" -Status "PASS" -Detail $apiUrl
} catch {
    Add-Check -Name "local API" -Status "FAIL" -Detail $_.Exception.Message
}

$requiredArtifacts = @(
    "dashboard.html",
    "a_share_trend_report.txt",
    "a_share_prediction_package.zip",
    "a_share_email_summary.md",
    "a_share_email_subject.txt",
    "a_share_email_attachments.zip",
    "daily_decision_snapshot.csv",
    "agent_daily_self_review.csv",
    "session_signal_gate.csv",
    "data_health.csv",
    "final_signal_decisions.csv",
    "prediction_confidence_intervals.csv",
    "model_feature_importance.csv",
    "latest_signal_explanations.csv",
    "watchlist_stock_focus.csv",
    "watchlist_profit_rank.csv",
    "watchlist_sector_confirmation.csv",
    "watchlist_reversal_setup.csv",
    "watchlist_morning_plan.csv",
    "watchlist_tomorrow_feedback_gate.csv",
    "watchlist_composite_confirmation_gate.csv",
    "watchlist_opening_execution.csv",
    "watchlist_position_sizing.csv",
    "watchlist_live_confirmation_gate.csv",
    "watchlist_live_gate_ledger.csv",
    "watchlist_live_gate_scorecard.csv",
    "watchlist_execution_intraday_review.csv",
    "watchlist_execution_ledger.csv",
    "watchlist_execution_scorecard.csv",
    "watchlist_move_attribution.csv",
    "watchlist_event_evidence.csv",
    "watchlist_event_impact.csv",
    "system_manifest.json",
    "PROJECT_GUIDE.md",
    "SYSTEM_DOCUMENTATION.md",
    "check_a_share_system.ps1"
)

$artifactSummaries = @{}
foreach ($artifact in $requiredArtifacts) {
    $path = Join-Path $outputPath $artifact
    $summary = Get-FileSummary -Path $path
    if ($summary) {
        $artifactSummaries[$artifact] = $summary
        Add-Check -Name "artifact: $artifact" -Status "PASS" -Detail ("{0} bytes" -f $summary.size)
    } else {
        Add-Check -Name "artifact: $artifact" -Status "FAIL" -Detail $path
    }
}

$manifestPath = Join-Path $outputPath "system_manifest.json"
if (Test-Path -LiteralPath $manifestPath) {
    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Encoding UTF8 -Raw | ConvertFrom-Json
        $projectDocPath = $manifest.project_documents.project_specification
        if ([string]::IsNullOrWhiteSpace($projectDocPath)) {
            Add-Check -Name "project specification document" -Status "FAIL" -Detail "manifest path missing"
        } else {
            $resolvedProjectDoc = if ([System.IO.Path]::IsPathRooted($projectDocPath)) {
                $projectDocPath
            } else {
                Join-Path $projectRoot $projectDocPath
            }
            if (Test-Path -LiteralPath $resolvedProjectDoc) {
                Add-Check -Name "project specification document" -Status "PASS" -Detail $resolvedProjectDoc
            } else {
                Add-Check -Name "project specification document" -Status "FAIL" -Detail $resolvedProjectDoc
            }
        }
    } catch {
        Add-Check -Name "project specification document" -Status "FAIL" -Detail $_.Exception.Message
    }
}

$dataHealthPath = Join-Path $outputPath "data_health.csv"
if (Test-Path -LiteralPath $dataHealthPath) {
    try {
        $healthRows = Import-Csv -LiteralPath $dataHealthPath
        $blockers = @($healthRows | Where-Object {
            $value = "$($_.blocks_prediction)".Trim().ToLower()
            $value -in @("true", "1", "yes", "y")
        })
        if ($blockers.Count -eq 0) {
            Add-Check -Name "data health gate" -Status "PASS" -Detail ("{0} rows, 0 blockers" -f @($healthRows).Count)
        } else {
            Add-Check -Name "data health gate" -Status "FAIL" -Detail ("{0} blockers" -f $blockers.Count)
        }
    } catch {
        Add-Check -Name "data health gate" -Status "FAIL" -Detail $_.Exception.Message
    }
}

$snapshotPath = Join-Path $outputPath "daily_decision_snapshot.csv"
if (Test-Path -LiteralPath $snapshotPath) {
    try {
        $snapshotRows = @(Import-Csv -LiteralPath $snapshotPath)
        if ($snapshotRows.Count -gt 0) {
            Add-Check -Name "daily decision snapshot" -Status "PASS" -Detail ("{0} rows" -f $snapshotRows.Count)
        } else {
            Add-Check -Name "daily decision snapshot" -Status "FAIL" -Detail "daily_decision_snapshot.csv is empty"
        }
    } catch {
        Add-Check -Name "daily decision snapshot" -Status "FAIL" -Detail $_.Exception.Message
    }
}

$watchlistPath = Join-Path $outputPath "watchlist_stock_focus.csv"
if (Test-Path -LiteralPath $watchlistPath) {
    try {
        $watchlistRows = @(Import-Csv -LiteralPath $watchlistPath)
        $symbols = @($watchlistRows | ForEach-Object { "$($_.symbol)".PadLeft(6, "0") })
        $missing = @("002415", "000988", "300604", "300223") | Where-Object { $_ -notin $symbols }
        if ($missing.Count -eq 0) {
            Add-Check -Name "watchlist coverage" -Status "PASS" -Detail "002415, 000988, 300604, 300223"
        } else {
            Add-Check -Name "watchlist coverage" -Status "FAIL" -Detail ("missing: {0}" -f ($missing -join ", "))
        }
    } catch {
        Add-Check -Name "watchlist coverage" -Status "FAIL" -Detail $_.Exception.Message
    }
}

$failedCritical = @($checks | Where-Object { $_.critical -and $_.status -ne "PASS" })
$summaryStatus = if ($failedCritical.Count -eq 0) { "PASS" } else { "FAIL" }

$result = [ordered]@{
    status = $summaryStatus
    checked_at = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    dashboard_url = $dashboardUrl
    api_url = $apiUrl
    static_dashboard = $staticDashboard
    output_dir = $outputPath
    api_available = ($null -ne $apiStatus)
    checks = $checks
    artifacts = $artifactSummaries
}

if ($Json) {
    $result | ConvertTo-Json -Depth 8
} else {
    Write-Host "A-share quant system health check: $summaryStatus"
    Write-Host "Local control room: $dashboardUrl"
    Write-Host "Status API: $apiUrl"
    Write-Host "Static dashboard: $staticDashboard"
    Write-Host ""
    foreach ($check in $checks) {
        $prefix = if ($check.status -eq "PASS") { "[PASS]" } else { "[FAIL]" }
        Write-Host ("{0} {1} - {2}" -f $prefix, $check.name, $check.detail)
    }
}

if ($summaryStatus -eq "PASS") {
    exit 0
}
exit 1
