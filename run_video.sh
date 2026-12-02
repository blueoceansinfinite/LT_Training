#!/usr/bin/env bash
# Same as run_video.ps1:  ./run_video.sh [--go] [--skip-align]
set -euo pipefail
GO=0; ALIGN=1
for a in "$@"; do case $a in --go) GO=1;; --skip-align) ALIGN=0;; esac; done
step() { echo; echo ">>> python $*"; python "$@"; }
[ $ALIGN = 1 ] && step scripts/01b_align_check.py
step scripts/10_pose_extract.py --smoke 60
if [ $GO = 0 ]; then echo "Check work/reports/align.md and the pose projection, then rerun with --go."; exit 0; fi
for s in 10_pose_extract 11_gesture_events 12_qa_overlays 15_video_features 13_mine_video 14_visual_evidence \
         16_train_video 20_fusion 17_train_final 21_evaluate; do step scripts/$s.py; done
echo "Done. Dashboard: streamlit run dashboard/app.py"
