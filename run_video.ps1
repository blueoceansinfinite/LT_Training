# Video + fusion + dashboard pipeline on Windows (PowerShell). Run AFTER the text pipeline's 00/01/02/04.
#   .\run_video.ps1                 # alignment, pose smoke test, then STOP (look at the projection)
#   .\run_video.ps1 -Go             # everything: pose (all videos) -> gestures -> QA -> features -> mining -> models
#                                   #   -> fusion -> final models -> evaluation
#   .\run_video.ps1 -Go -SkipAlign  # offsets already confirmed / alignment already ran on this machine
#   .\run_video.ps1 -Go -SkipAlign -AllowDraft   # rule JSONs still status=draft (video_rules + final models)
#   -ExtraText fewshot_rag_rules    # also fuse fewshot+RAG next to the main text model (needs it on all 6 folds)
# Every step is resumable (pose checkpoints every 5 min of footage; finished videos are skipped).
# Do NOT run this while a LoRA job is training: pose needs ~3 GB of GPU memory on top.
param([switch]$Go, [switch]$SkipAlign, [switch]$AllowDraft, [string]$TextConfig = "auto", [string]$ExtraText = "")
$Draft = if ($AllowDraft) { " --allow-draft" } else { "" }
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
function Step($cmd) {
    Write-Host "`n>>> python $cmd" -ForegroundColor Cyan
    & python @($cmd -split " +")
    if ($LASTEXITCODE -ne 0) { throw "step failed (exit $LASTEXITCODE): $cmd" }
}
if (-not $SkipAlign) { Step "scripts/01b_align_check.py" }
if (-not $Go) {
    Step "scripts/10_pose_extract.py --smoke 60"
    Write-Host "Check work/reports/align.md (flagged offsets) and the pose projection above, then rerun with -Go." -ForegroundColor Yellow
    exit 0
}
Step "scripts/10_pose_extract.py"
Step "scripts/11_gesture_events.py"
Step "scripts/12_qa_overlays.py"
Step "scripts/15_video_features.py"
Step "scripts/13_mine_video.py"
Step "scripts/14_visual_evidence.py"
Step "scripts/16_train_video.py$Draft"
Step "scripts/20_fusion.py --text_config $TextConfig"
if ($ExtraText) { Step "scripts/20_fusion.py --text_config $TextConfig --extra_text $ExtraText" }
Step "scripts/17_train_final.py$Draft"
Step "scripts/21_evaluate.py"
Write-Host "Done. Dashboard: python dashboard/server.py  (http://127.0.0.1:8501)" -ForegroundColor Green
