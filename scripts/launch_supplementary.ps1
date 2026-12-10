<#
.SYNOPSIS
    Supplementary re-run campaign of 2026-12-10: waits for the main campaign, then runs the ten-seed
    Paper 1 steps, the two Paper 1 stage 2 controls, the restored Paper 1 items and Paper 2 Phase 1.

.DESCRIPTION
    Requirements: docs/stage2-decisions_2026-12-09.md, addenda of 2026-12-10. Documentation:
    docs/rerun-manifest_2026-12-09.md, section "Supplementary campaign (2026-12-10)".

    1. Prints the orchestrator's dry-run plan (validates the step list and the seed preset at once).
    2. Waits while the main campaign is alive: a python process whose command line runs
       run_all_reruns.py on runs/rerun_campaign/state.json, or a lock file of that state file with a
       heartbeat younger than 15 minutes. Polls every 5 minutes.
    3. Runs scripts/run_all_reruns.py on its own state file and tees everything to
       runs/supplementary_campaign/console.log.

    Dependencies that only the main campaign produced (p1_hero_run, p1_ablations_legacy,
    p1_branching_2000) are accepted from runs/rerun_campaign/state.json through --deps-from-state;
    the orchestrator refuses the run if any of them is not completed there.

    Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\launch_supplementary.ps1
#>
param(
    [string]$Python = "C:\anaconda\python.exe",
    [int]$PollSeconds = 300,
    [string]$MainState = "runs/rerun_campaign/state.json",
    [string]$StateFile = "runs/supplementary_campaign/state.json",
    [switch]$NoWait
)

$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:PYTHONUNBUFFERED = "1"

$LogDir = Split-Path -Parent $StateFile
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$ConsoleLog = Join-Path $LogDir "console.log"

$Steps = @(
    "p1_ablations", "p1_phase10_ablation", "p1_cascading", "p1_semantic_emergence", "p1_phase5",
    "p1_ufr_forgetting", "p1_kumar", "p1_rff_vs_exact_gp",
    "p1c_selector_ablated_ufr", "p1c_exaptation_budget_matched", "p1_sanity_checks", "p2_phase1"
)
$Common = @(
    "scripts/run_all_reruns.py", "--state-file", $StateFile, "--seed-preset", "dev5_plus_fresh5",
    "--with-controls", "--keep-going", "--threads", "8", "--jobs", "2", "--thread-budget", "16",
    "--deps-from-state", $MainState, "--only"
) + $Steps

function Write-Line {
    param([string]$Text)
    # Console and UTF-8 log; Write-Host keeps the text out of the function output streams.
    Write-Host $Text
    Add-Content -Path $ConsoleLog -Value $Text -Encoding utf8
}

function Write-Log {
    param([string]$Text)
    Write-Line ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Text)
}

function Invoke-Orchestrator {
    param([string[]]$Arguments)
    # Stderr lines are turned into plain text so Windows PowerShell 5.1 does not wrap them as errors.
    & $Python @Arguments 2>&1 | ForEach-Object { Write-Line "$_" }
    return $LASTEXITCODE
}

function Test-MainCampaignAlive {
    $statePattern = [regex]::Escape(($MainState -replace "/", "\")) + "|" + [regex]::Escape($MainState)
    $procs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match "run_all_reruns\.py" -and $_.CommandLine -match $statePattern })
    if ($procs.Count -gt 0) {
        return "process " + (($procs | ForEach-Object { $_.ProcessId }) -join ", ")
    }
    $lock = "$MainState.lock"
    if (Test-Path $lock) {
        try {
            $info = Get-Content $lock -Raw | ConvertFrom-Json
            $age = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [double]$info.heartbeat
            if ($age -lt 900) { return "lock heartbeat $([int]$age) s old (pid $($info.pid))" }
        } catch { }
    }
    return $null
}

Write-Log "Supplementary campaign launcher in $RepoRoot; state $StateFile; dependencies from $MainState."
$dirty = git status --porcelain --untracked-files=no
if ($dirty) {
    Write-Log "WARNING: tracked files differ from HEAD; a new campaign is refused unless they are committed first:"
    $dirty | ForEach-Object { Write-Log "  $_" }
}
Write-Log "Dry run:"
$code = Invoke-Orchestrator (@($Common) + @("--dry-run"))
if ($code -ne 0) {
    Write-Log "Dry run refused (exit $code); nothing started."
    exit $code
}

if (-not $NoWait) {
    while ($true) {
        $alive = Test-MainCampaignAlive
        if (-not $alive) { break }
        Write-Log "Main campaign still running ($alive); next check in $PollSeconds s."
        Start-Sleep -Seconds $PollSeconds
    }
}

Write-Log "Main campaign finished; starting the supplementary campaign."
$code = Invoke-Orchestrator $Common
Write-Log "run_all_reruns.py exited with $code."
exit $code
