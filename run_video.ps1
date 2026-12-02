# Video + fusion + dashboard pipeline on Windows (PowerShell). Run AFTER the text pipeline's 00/01/02/04.
#   .\run_video.ps1                 # alignment, pose smoke test, then STOP (look at the projection)
#   .\run_video.ps1 -Go             # everything: pose (all videos) -> gestures -> QA -> features -> mining -> models
#                                   #   -> fusion -> final models -> evaluation
#   .\run_video.ps1 -Go -SkipAlign  # offsets already confirmed
# Every step is resumable (pose checkpoints every 5 min of footage; finished videos are skipped).
# Do NOT run this while a LoRA job is training: pose needs ~3 GB of GPU memory on top.
param([switch]$Go, [switch]$SkipAlign, [string]$TextConfig = "auto")
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
function Step($cmd) {
    Write-Host "`n>>> python $cmd" -ForegroundColor Cyan
    & python @($cmd -split " +")
    if ($LASTEXITCODE -ne 0) { throw "step failed (exit $LASTEXITCODE): $cmd" }
}
if (-not $SkipAlign) { Step "scripts/01b_align_check.py" }
Step "scripts/10_pose_extract.py --smoke 60"
if (-not $Go) {
    Write-Host "Check work/reports/align.md (flagged offsets) and the pose projection above, then rerun with -Go." -ForegroundColor Yellow
    exit 0
}
Step "scripts/10_pose_extract.py"
Step "scripts/11_gesture_events.py"
Step "scripts/12_qa_overlays.py"
Step "scripts/15_video_features.py"
Step "scripts/13_mine_video.py"
Step "scripts/14_visual_evidence.py"
Step "scripts/16_train_video.py"
Step "scripts/20_fusion.py --text_config $TextConfig"
Step "scripts/17_train_final.py"
Step "scripts/21_evaluate.py"
Write-Host "Done. Dashboard: streamlit run dashboard/app.py" -ForegroundColor Green
