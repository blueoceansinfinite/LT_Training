#!/usr/bin/env bash
# Text pipeline, in order. Heavy GPU steps are gated: fold 0 for all LTs first, then STOP.
# The full 18 LoRA adapters (3 LTs x 6 folds) need explicit approval: run with FULL=1.
# Windows: run from Git Bash / WSL, or copy the commands into PowerShell.
set -euo pipefail
PY=${PY:-python}
EXTRA=${EXTRA:-}            # e.g. EXTRA="--allow-draft" for smoke runs only

$PY scripts/00_ingest.py
$PY scripts/01_build_dataset.py
$PY scripts/02_mine_text.py
$PY scripts/03c_build_index.py
$PY scripts/04_run_baselines.py
$PY scripts/07_smoke_test.py $EXTRA          # must be GREEN before anything below

# fold 0, all LTs
$PY scripts/05_run_prompting.py --folds 0 $EXTRA
for L in behaviourism cognitivism constructivism; do
  $PY scripts/06_lora_finetune.py --label $L --fold 0 --max_train 6000 $EXTRA
done
$PY scripts/21_evaluate.py

if [[ "${FULL:-0}" != "1" ]]; then
  echo "Fold 0 done. Review work/reports/results.md, then rerun with FULL=1 for all folds."
  exit 0
fi

$PY scripts/05_run_prompting.py $EXTRA
$PY scripts/05_run_prompting.py --mined $EXTRA                      # mined-cue ablation
for F in 1 2 3 4 5; do
  for L in behaviourism cognitivism constructivism; do
    $PY scripts/06_lora_finetune.py --label $L --fold $F --max_train 6000 $EXTRA
  done
done
$PY scripts/21_evaluate.py
