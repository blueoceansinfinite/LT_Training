#!/usr/bin/env bash
# Same as run_video.ps1:  ./run_video.sh [--go] [--skip-align]
set -euo pipefail
GO=0; ALIGN=1; DRAFT=""; EXTRA=""
for a in "$@"; do case $a in --go) GO=1;; --skip-align) ALIGN=0;; --allow-draft) DRAFT="--allow-draft";;
  --extra-text=*) EXTRA="${a#*=}";; esac; done
step() { echo; echo ">>> python $*"; python "$@"; }
[ $ALIGN = 1 ] && step scripts/01b_align_check.py
if [ $GO = 0 ]; then step scripts/10_pose_extract.py --smoke 60
  echo "Check work/reports/align.md and the pose projection, then rerun with --go."; exit 0; fi
for s in 10_pose_extract 11_gesture_events 12_qa_overlays 15_video_features 13_mine_video 14_visual_evidence; do
  step scripts/$s.py; done
step scripts/16_train_video.py $DRAFT
step scripts/20_fusion.py
[ -n "$EXTRA" ] && step scripts/20_fusion.py --extra_text $EXTRA
step scripts/17_train_final.py $DRAFT
step scripts/21_evaluate.py
echo "Done. Dashboard: streamlit run dashboard/app.py"
