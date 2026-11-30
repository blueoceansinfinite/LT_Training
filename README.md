# Learning-theory detection from classroom transcripts + video

Three **independent binary** classifiers — behaviourism, cognitivism, constructivism — for 48 human-coded
classroom episodes. Spec: `CLAUDE_CODE_BRIEF.md`. Working notes for Claude Code: `CLAUDE.md`.

## Framing (keep this)

- **YOLO is not being trained to "know" learning theories.** A pretrained YOLO-pose model gives people,
  skeletons and tracks; gesture detectors turn those into interpretable events (hand raised, pointing, group
  clusters, teacher circulating…); three small per-LT classifiers are trained on those features using the
  transcript labels. That is the realistic approach with 48 videos and no box annotations. Fine-tuning YOLO
  weights is optional and only makes sense with hand-annotated frames.
- Transcript labels are about **speech**. Many LT moments have no distinctive visual signature, so expect
  video-only models to be weaker than text, especially for BEH/COG. Video's main value is CON (group work)
  and as a complement in fusion — and CON is rare in this data, so its estimates will be uncertain.
- Coders labelled **activity chunks**: lines are not independent, so all CIs are episode-clustered.

## Status

Built: text pipeline (ingest → dataset/folds → rule loader + prompt builder → text mining + cue review →
baselines → Qwen prompting → QLoRA → smoke test → evaluation). Not built yet: A/V alignment (M1), video
pipeline (M5–M6), fusion/smoothing (M7), dashboard (M8). Hi-Design: stub only.

## Data and paths

Defaults are under `data/`; override with environment variables (GPU box example, PowerShell):

```
$env:LT_EXCEL="D:\kviiisc_mp4data_48epi\kviisc_48epi_compress\transcription.xlsx"
$env:LT_VIDEO_DIR="D:\kviiisc_mp4data_48epi\kviisc_48epi_compress"
```

`data/episode_map.csv` (`episode_id, episode_name, video_file, offset_sec, teacher_speaker, is_hidesign, notes`)
is generated as a template by `00_ingest.py` the first time; fill in `episode_name` with the recording names
used in the rule JSONs (separate aliases with `;`, e.g. `17_08_math_12a; 20220817_133239_Jkp_Math_12A`).

Rule files: `rules/<label>.json`, validated against `rules/schema.json`. They are human-owned: code never edits them except
`03b_apply_review.py`, which merges rows you approved in `rules/review/*.xlsx`.

## Run order

```
pip install -r requirements.txt
pytest -q

python scripts/00_ingest.py            # -> work/lines.parquet, work/reports/ingest.md (stops once for the episode map)
python scripts/01_build_dataset.py     # -> work/dataset.parquet, work/reports/folds.md
python scripts/02_mine_text.py         # trigger n-grams per LT (all-data + fold-specific)
python scripts/03_suggest_cues.py      # -> rules/review/<LT>_suggestions.xlsx  (human review)
python scripts/03b_apply_review.py --label <LT> --reviewer <name>
python scripts/03c_build_index.py      # bge embeddings
python scripts/04_run_baselines.py     # tfidf_lr, emb_lr
python scripts/07_smoke_test.py --allow-draft    # GATE: must be green; prints runtime projection
python scripts/05_run_prompting.py --folds 0     # zeroshot_rules, fewshot_rules, rag_rules (add --mined for the ablation)
python scripts/06_lora_finetune.py --label <LT> --fold 0
python scripts/21_evaluate.py          # -> work/reports/results.md, error-analysis xlsx
```

## Progress and resuming

`python scripts/status.py --watch 60` shows every stage, finished folds, adapters and live jobs (step/total, ETA).
Prompting saves scores every 512 lines; LoRA checkpoints every 25 steps, every 10 minutes and on Ctrl+C/crash.
Rerun the same command to resume. Windows: `run_all.ps1`, paths in a gitignored `local.env` (see HANDOFF.md).

## Performance notes

- Prompts put every static part (rules, mined cues, fixed few-shot block) first; the scorer encodes that shared prefix
  once and reuses its KV cache, running only each line's suffix (guarded by a token-identity check; the smoke test
  verifies cached == plain scores on the real model). `--no_prefix_cache` turns it off.
- LoRA: no fp32 up-cast of embeddings/lm_head, length-grouped batches, 8 validation passes per run, mid-fold
  checkpoints (`--ckpt_every`, resumes automatically), `--max_train N` (stratified subsample that keeps rare
  positives) and `--compact_rules` if the smoke-test projection is too long. When the validation episode has no
  positives (typical for constructivism) the final adapter is used instead of "best by val loss".
- `pytest -q` also runs the GPU code paths on CPU with a tiny random Qwen2 model (needs torch + transformers + peft).

`run_all.sh` runs this with fold 0 first and stops; the full 18 LoRA adapters need `FULL=1` (ask first).
Every heavy script takes `--bs`, `--device`, `--max-gpu-mem` (hard per-process cap on the shared GPU) and
resumes: finished folds are skipped. Rule files must have `status: approved`; `--allow-draft` is for smoke tests.
