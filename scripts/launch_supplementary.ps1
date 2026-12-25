<#
.SYNOPSIS
    Campaigns after the main re-run of 2026-12-10: first Paper 4 at the registered five seeds, then the
    supplementary campaign (ten-seed Paper 1 steps, the two Paper 1 stage 2 controls and Paper 2 Phase 1).

.DESCRIPTION
    Requirements: docs/stage2-decisions_2026-12-09.md, addenda of 2026-12-10. Documentation:
    docs/rerun-manifest_2026-12-09.md, section "Supplementary campaign (2026-12-10)".

    1. Prints the orchestrator's dry-run plan of both campaigns (validates the step lists and presets).
    2. Waits while the main campaign is alive: a python process whose command line runs
       run_all_reruns.py on runs/rerun_campaign/state.json, or a lock file of that state file with a
       heartbeat younger than 15 minutes. Polls every 5 minutes.
    3. Paper 4 campaign (registered seeds, no stage 2 controls) on runs/p4_campaign/state.json, teed to
       runs/p4_campaign/console.log. It runs its own s0_p4_preflight (the main campaign's preflight
       failed under the old gate) and reads s0_p3_phase0, p3_suite_b_gemma3 and p3_suite_b_gemma2 from the
       main state through --deps-from-state. A dependency completed in the p4 state or selected in --only
       is never taken from the main state, so the main state's failed preflight does not matter.
       The preflight folder still holds the two report files of the main campaign's failed preflight,
       which the step overwrites; the stale-output check would refuse them, so --allow-stale-outputs is
       passed (and recorded in the p4 state) only when those two files are the only old files in the
       three Paper 4 output folders.
    4. Supplementary campaign on runs/supplementary_campaign/state.json, teed to
       runs/supplementary_campaign/console.log, whatever the Paper 4 exit code.

    Dependencies that only the main campaign produced (p1_hero_run, p1_ablations_legacy,
    p1_branching_2000, the Paper 3 Suite B runs) are accepted from runs/rerun_campaign/state.json through
    --deps-from-state; the orchestrator refuses a campaign if any of them is not completed there, and, unless
    --allow-external-mismatch is added to $Common and $P4Common, if the main campaign ran at another commit.

    Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\launch_supplementary.ps1
#>
param(
    [string]$Python = "C:\anaconda\python.exe",
    [int]$PollSeconds = 300,
    [string]$MainState = "runs/rerun_campaign/state.json",
    [string]$StateFile = "runs/supplementary_campaign/state.json",
    [string]$P4StateFile = "runs/p4_campaign/state.json",
    [switch]$NoWait,
    [switch]$SkipP4
)

$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:PYTHONUNBUFFERED = "1"

$LogDir = Split-Path -Parent $StateFile
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$ConsoleLog = Join-Path $LogDir "console.log"
$P4LogDir = Split-Path -Parent $P4StateFile
New-Item -ItemType Directory -Force -Path $P4LogDir | Out-Null
$P4ConsoleLog = Join-Path $P4LogDir "console.log"

# p1_sanity_checks (fixed seed 0, no ten-seed variant) is left out: the main campaign completed it, and a
# rerun would be identical and is refused by the stale-output check. p1x_factorial_ufr is left out: its
# fit pilot returned "not comparable" (pre-registration, Pilot outcome 2026-12-11), so the runner refuses.
# p1_rff_vs_exact_gp is left out: it analyzes one archive, so it has no ten-seed run and the orchestrator refuses it.
$Steps = @(
    "p1_ablations", "p1_phase10_ablation", "p1_cascading", "p1_semantic_emergence", "p1_phase5",
    "p1_ufr_forgetting", "p1_kumar", "p1_weight_space",
    "p1c_selector_ablated_ufr", "p1c_exaptation_budget_matched", "p2_phase1"
)
$Common = @(
    "scripts/run_all_reruns.py", "--state-file", $StateFile, "--seed-preset", "dev5_plus_fresh5",
    "--with-controls", "--keep-going", "--threads", "8", "--jobs", "2", "--thread-budget", "16",
    "--deps-from-state", $MainState, "--only"
) + $Steps

$P4Steps = @("s0_p4_preflight", "p4_gemma3", "p4_gemma2")
$P4Common = @(
    "scripts/run_all_reruns.py", "--state-file", $P4StateFile, "--seed-preset", "registered",
    "--keep-going", "--threads", "8", "--jobs", "2", "--thread-budget", "16",
    "--deps-from-state", $MainState, "--only"
) + $P4Steps
# Output folders of the three Paper 4 steps and the only old files the p4 campaign may overwrite.
$P4Outputs = @(
    "llm_efe_picbreeder/outputs/paper4/p4_phase0_preflight",
    "llm_efe_picbreeder/outputs/paper4/p4_gemma3_1b",
    "llm_efe_picbreeder/outputs/paper4/p4_gemma2_2b"
)
$P4AllowedOldFiles = @(
    "llm_efe_picbreeder/outputs/paper4/p4_phase0_preflight/summary.json",
    "llm_efe_picbreeder/outputs/paper4/p4_phase0_preflight/PHASE0_PREFLIGHT_REPORT.md"
)

function Write-Line {
    param([string]$Text, [string]$Log = $ConsoleLog)
    # Console and UTF-8 log; Write-Host keeps the text out of the function output streams.
    Write-Host $Text
    Add-Content -Path $Log -Value $Text -Encoding utf8
}

function Write-Log {
    param([string]$Text, [string]$Log = $ConsoleLog)
    Write-Line ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Text) $Log
}

function Invoke-Orchestrator {
    param([string[]]$Arguments, [string]$Log = $ConsoleLog)
    # Stderr lines are turned into plain text so Windows PowerShell 5.1 does not wrap them as errors.
    & $Python @Arguments 2>&1 | ForEach-Object { Write-Line "$_" $Log }
    return $LASTEXITCODE
}

function Get-P4OldFiles {
    # Repo-relative POSIX paths of every file now in the Paper 4 output folders.
    $files = @()
    foreach ($dir in $P4Outputs) {
        if (Test-Path $dir) {
            $files += Get-ChildItem -Path $dir -Recurse -File | ForEach-Object {
                $_.FullName.Substring($RepoRoot.Length + 1) -replace "\\", "/"
            }
        }
    }
    return $files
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

Write-Log "Launcher in $RepoRoot; Paper 4 state $P4StateFile, then supplementary state $StateFile; dependencies from $MainState."
$dirty = git status --porcelain --untracked-files=no
if ($dirty) {
    Write-Log "WARNING: tracked files differ from HEAD; a campaign with steps to run is refused unless they are committed first:"
    $dirty | ForEach-Object { Write-Log "  $_" }
}
if (-not $SkipP4) {
    Write-Log "Paper 4 dry run:" $P4ConsoleLog
    $code = Invoke-Orchestrator (@($P4Common) + @("--dry-run")) $P4ConsoleLog
    if ($code -ne 0) {
        Write-Log "Paper 4 dry run refused (exit $code); nothing started." $P4ConsoleLog
        exit $code
    }
}
Write-Log "Supplementary dry run:"
$code = Invoke-Orchestrator (@($Common) + @("--dry-run"))
if ($code -ne 0) {
    Write-Log "Supplementary dry run refused (exit $code); nothing started."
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

if (-not $SkipP4) {
    Write-Log "Main campaign finished; starting the Paper 4 campaign (registered seeds, no controls)." $P4ConsoleLog
    $p4Args = @($P4Common)
    if (-not (Test-Path $P4StateFile)) {
        $old = @(Get-P4OldFiles)
        $unexpected = @($old | Where-Object { $P4AllowedOldFiles -notcontains $_ })
        if ($old.Count -gt 0 -and $unexpected.Count -eq 0) {
            Write-Log "Old files in the Paper 4 folders are the failed main-campaign preflight report only ($($old -join ', ')); passing --allow-stale-outputs." $P4ConsoleLog
            $p4Args = @("scripts/run_all_reruns.py", "--allow-stale-outputs") + $P4Common[1..($P4Common.Count - 1)]
        } elseif ($unexpected.Count -gt 0) {
            Write-Log "Unexpected old files in the Paper 4 folders ($($unexpected -join ', ')); not overriding the stale-output check." $P4ConsoleLog
        }
    }
    $p4code = Invoke-Orchestrator $p4Args $P4ConsoleLog
    Write-Log "Paper 4 run_all_reruns.py exited with $p4code." $P4ConsoleLog
    Write-Log "Paper 4 campaign exited with $p4code; see $P4ConsoleLog."
}

Write-Log "Starting the supplementary campaign."
$code = Invoke-Orchestrator $Common
Write-Log "run_all_reruns.py exited with $code."
exit $code
