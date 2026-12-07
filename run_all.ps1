# Text pipeline on Windows (PowerShell). Same gates as run_all.sh.
#   .\run_all.ps1                  # up to and including fold 0 for all LTs, then stop
#   .\run_all.ps1 -Full            # all folds (only after the user approved the full run)
#   .\run_all.ps1 -Extra "--allow-draft"   # smoke runs with draft rule files only
# Every step is resumable: rerunning skips finished folds and resumes LoRA from its last checkpoint.
param([switch]$Full, [string]$Extra = "")
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
function Step($cmd) {
    Write-Host "`n>>> python $cmd" -ForegroundColor Cyan
    $a = ($cmd + " " + $Extra).Trim() -split " +"
    & python @a
    if ($LASTEXITCODE -ne 0) { throw "step failed (exit $LASTEXITCODE): $cmd" }
}
function StepNoExtra($cmd) {
    Write-Host "`n>>> python $cmd" -ForegroundColor Cyan
    & python @($cmd -split " +")
    if ($LASTEXITCODE -ne 0) { throw "step failed (exit $LASTEXITCODE): $cmd" }
}

StepNoExtra "scripts/00_ingest.py"
StepNoExtra "scripts/01_build_dataset.py"
StepNoExtra "scripts/02_mine_text.py"
StepNoExtra "scripts/03c_build_index.py"
StepNoExtra "scripts/04_run_baselines.py"
Step "scripts/07_smoke_test.py"                 # must be GREEN before anything below

Step "scripts/05_run_prompting.py --folds 0"
foreach ($L in "behaviourism", "cognitivism", "constructivism") {
    Step "scripts/06_lora_finetune.py --label $L --fold 0 --max_train 6000"
}
StepNoExtra "scripts/21_evaluate.py"

if (-not $Full) {
    Write-Host "Fold 0 done. Review work/reports/results.md, then rerun with -Full for all folds." -ForegroundColor Yellow
    exit 0
}
Step "scripts/05_run_prompting.py"
Step "scripts/05_run_prompting.py --mined"
foreach ($F in 1, 2, 3, 4, 5) {
    foreach ($L in "behaviourism", "cognitivism", "constructivism") {
        Step "scripts/06_lora_finetune.py --label $L --fold $F --max_train 6000"
    }
}
StepNoExtra "scripts/21_evaluate.py"
