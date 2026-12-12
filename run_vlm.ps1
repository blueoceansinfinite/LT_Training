# Qwen2.5-VL activity-type features -> fusion -> evaluation.
#   .\run_vlm.ps1            smoke test only (60 clips), then stops
#   .\run_vlm.ps1 -Go        full run on all 48 lessons + features + fusion + evaluation
#   .\run_vlm.ps1 -Go -Quant4bit   same, with 4-bit weights (~half the GPU memory, for a shared GPU)
param([switch]$Go, [switch]$Quant4bit)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
. .\.venv\Scripts\Activate.ps1
$q = @(); if ($Quant4bit) { $q = @("--quant", "4bit") }

function Step($title, [string[]]$cmd) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "$title failed (exit $LASTEXITCODE)" }
}

if (-not $Go) {
    Step "Smoke test: 60 clips from lessons 1 and 30" (@("scripts/18_vlm_activity.py", "--episodes", "1", "30", "--limit", "60") + $q)
    Write-Host "`nCheck the projection, peak GPU memory and labels above. Then run:  .\run_vlm.ps1 -Go" -ForegroundColor Yellow
    exit 0
}
Step "Activity labels for all lessons (resumes if interrupted)" (@("scripts/18_vlm_activity.py") + $q)
Step "Per-line features" @("scripts/19_vlm_features.py")
Step "Fusion with activity features (fusion_vlm*)" @("scripts/20_fusion.py", "--vlm")
Step "Evaluation (work/results.csv, work/reports/results.md)" @("scripts/21_evaluate.py")
Write-Host "`nDone. Compare fusion_hmm with fusion_vlm_hmm in work/reports/results.md" -ForegroundColor Green
