# Handoff: running the LT pipeline on the GPU machine

Audience: the Claude Code session on the Windows GPU machine (RTX 4090, 24 GB, shared with other jobs).
Read this file first, then `CLAUDE.md` (non-negotiables) and `CLAUDE_CODE_BRIEF.md` (full spec; it wins on conflicts).

## 1. What exists (written on a Mac without CUDA)

- Text pipeline, milestones M0-M3 of the brief: `lt/` package + numbered CLIs in `scripts/`.
  ingest (00) -> dataset/folds (01) -> text mining (02) -> cue-review sheets (03/03b) -> embeddings (03c)
  -> baselines (04) -> Qwen prompting: zeroshot/fewshot/rag (05) -> QLoRA per LT per fold (06)
  -> smoke-test gate (07) -> evaluation (21). `scripts/status.py` shows progress. `22` is a stub (parked).
- Video side + fusion + dashboard (M1, M5-M8), see section 9: alignment (01b), YOLO-pose (10), gestures (11),
  QA overlays (12), video mining/evidence (13/14), per-line features (15), video models (16), final models (17),
  fusion + smoothing (20), inter-coder kappa (23), `dashboard/app.py`.
- 184 pytest tests (1 skipped: origin/main name-valued Episode column, not adopted). They include the GPU code paths run on CPU with a tiny random Qwen2 model
  (scoring, shared-prefix KV cache, 05, 06 train/crash/resume/score, 07).

## 2. What has NOT been verified (your first job)

1. The real coding sheet. `lt/ingest.py` was written from the brief's description and a derived copy of the
   data (no transcript text). Expect layout surprises. Inspect the real sheet with openpyxl BEFORE trusting the
   parser: header rows, where episode markers are, LT column names, label value styles, timestamp formats,
   annotation rows. Report every difference to the user; don't silently work around it. Fix the parser + add a
   test that reproduces each real quirk.
2. The real model: Qwen2.5-14B-Instruct in 4-bit NF4 (bitsandbytes on Windows), CUDA, peak memory, speed.
3. Windows specifics: paths, console encoding (handled in config.py), PowerShell, long runs.

Known data facts (from a derived sheet, verify on the real one): ~19.2k lines, 48 episodes (+1 vignette that
has no video), BEH ~45%, COG ~75%, **CON ~1.4% in only 4 episodes** (one episode is 100% CON). Two of six folds
will have no CON positives; the evaluator reports this. Speaker values include `Speaker1&2`.

## 3. Setup (adapt as needed, then report what you changed)

```powershell
git clone https://github.com/blueoceansinfinite/LT_Training.git ; cd LT_Training   # user's copy: D:\kviiisc_mp4data_48epi\LT_ICED\LT_Training
py -3.12 -m venv .venv                     # 3.11 also fine; NOT 3.13+ (torch/bitsandbytes wheels)
.venv\Scripts\Activate.ps1                 # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build FIRST (PyPI torch = CPU-only on Windows)
pip install -r requirements.txt            # text pipeline only; requirements-video.txt later (it pulls torchvision)
python -c "import torch, bitsandbytes, transformers; print(torch.cuda.get_device_name(0), transformers.__version__)"
nvidia-smi                                  # report GPU model, total VRAM and what other jobs are using
```

Create `local.env` in the repo root (gitignored; read by `config.py`; a BOM is tolerated). These lines are FILE CONTENT,
not commands; in PowerShell write them with `@"..."@ | Set-Content -Path local.env -Encoding ascii`:

```
LT_EXCEL=D:\kviiisc_mp4data_48epi\kviisc_48epi_compress\transcription.xlsx
LT_VIDEO_DIR=D:\kviiisc_mp4data_48epi\kviisc_48epi_compress
HF_HOME=D:\hf_cache
```

Pre-download models (~30 GB) so runs don't stall: `huggingface-cli download Qwen/Qwen2.5-14B-Instruct` and
`huggingface-cli download BAAI/bge-base-en-v1.5`. Check free disk space first. Disable Windows sleep during long runs
(`powercfg /change standby-timeout-ac 0`) and tell the user you did.

`transformers` is pinned `<5.40` (prefix-cache scoring passes `past_key_values`). Tested with 5.24.1 / torch 2.11 / peft 0.22.
Run `pytest -q` after setup; all tests must pass (the tiny-model tests run on CPU).

## 4. Run order and STOP gates (stop and wait for the user at every STOP)

| step | command | then |
|---|---|---|
| 0 | `pytest -q`, `nvidia-smi` | report |
| 1 | inspect the real sheet; `python scripts/00_ingest.py` | writes `work/reports/ingest.md` and a template `data/episode_map.csv`, exits 2. Show the report (episode count = 48?, markers, label styles, prevalence, anomalies). Help fill `episode_name` (recording names used in `rules/*.json` `source_episode`; `;` separates aliases, e.g. `17_08_math_12a; 20220817_133239_Jkp_Math_12A`) but **STOP: the user confirms the mapping and teacher speakers.** |
| 2 | rerun `00_ingest.py`, then `01_build_dataset.py`, `02_mine_text.py`, `03c_build_index.py`, `04_run_baselines.py` | show `folds.md`, baseline numbers |
| 3 | `python scripts/07_smoke_test.py --allow-draft` | GPU. Must be GREEN. Show `work/reports/smoke.md`: checks, exact Qwen token counts, peak memory, prefix-cache check, runtime projection. **STOP: user approves settings (MAX_PROMPT_TOKENS, bs, --max_train / --compact_rules / 7B) and the full run.** |
| 4 | `05_run_prompting.py --folds 0` and `06_lora_finetune.py --label <LT> --fold 0` for the 3 LTs, then `21_evaluate.py` | fold-0 results. **STOP.** |
| 5 | all folds (`run_all.ps1 -Full`) | only with explicit approval; full 18 adapters is the brief's "ASK ME" item |

Rule files are `status: draft`. Full runs refuse drafts; `--allow-draft` is for smoke tests only. The user must
review and set `status: approved` (via `03_suggest_cues.py` -> human review -> `03b_apply_review.py`, or by hand).
Never edit `rules/*.json` yourself.

## 4b. Folds 1-5 (fold 0 done 2026-12-01; see DEVLOG.md)

Run in your own PowerShell window, not a tool with a timeout. Every command can be rerun safely: finished folds are
skipped and LoRA resumes from its last checkpoint. Settings MUST match fold 0 (`--max_train 6000`, default lr/accum/epochs,
same rule files). `05`/`06` now refuse to start if they don't (DEVLOG 2026-12-01). Don't edit `rules/*.json` until all folds are done.

```powershell
cd D:\kviiisc_mp4data_48epi\LT_ICED\LT_Training
.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
powercfg /change standby-timeout-ac 0          # no sleep during the run (undo afterwards: powercfg /change standby-timeout-ac 30)

# A. prompting, folds 1-5, all 3 theories x 3 configs  (~5 h; fold 0 took ~1 h)
python scripts/05_run_prompting.py --folds 1 2 3 4 5 --allow-draft
python scripts/21_evaluate.py

# B. LoRA, one fold at a time (3 theories x ~3.8 h = ~11.5 h per fold), evaluate after each fold
foreach ($F in 1, 2, 3, 4, 5) {
    foreach ($L in "behaviourism", "cognitivism", "constructivism") {
        python scripts/06_lora_finetune.py --label $L --fold $F --max_train 6000 --allow-draft
        if ($LASTEXITCODE -ne 0) { throw "LoRA failed: $L fold $F (rerun the same command to resume)" }
    }
    python scripts/21_evaluate.py
}
```

Watch it from a second window: `python scripts/status.py --watch 60`, `nvidia-smi -l 10`,
`Get-Content work\logs\lora_behaviourism_f1.log -Wait -Tail 30`. Close the `work\reports\errors_*.xlsx` workbooks before `21`.
After each step, add a DEVLOG.md entry and commit.

## 5. Progress, checkpoints, resume (nothing should be lost)

- Prompting (05): scores are saved every 512 lines (`work/cache/prompting/...`); a fold's predictions are
  written to `work/preds/` when the fold finishes. Rerun the same command: finished folds are skipped,
  a half-done fold resumes from its last chunk.
- LoRA (06): checkpoint (adapter + optimizer + scheduler + data position) every 25 steps, every 10 minutes,
  and on Ctrl+C / crash (`work/adapters/<LT>_f<k>_lora_rules/ckpt/`). Rerun the same command to resume.
  Best adapter (by validation loss, only when the validation episode has positives) in `best/`, last in `final/`.
  Test-fold scoring is chunked and resumable too. A fully finished fold is skipped.
- Live view: `python scripts/status.py --watch 60`; per-run logs in `work/logs/*.log`
  (`Get-Content work\logs\lora_cognitivism_f0.log -Wait -Tail 30`); per-run JSON in `work/logs/progress/`
  (step/total, epoch, loss, ETA). GPU: `nvidia-smi -l 10`.
- Run long jobs in their own terminal (or `Start-Process`), never inside a command with a short timeout.

## 6. Things to check carefully on the real system

- `smoke.md` "prefix cache matches plain scoring" must PASS (max |dp| < 0.02, split_mismatch 0). If it fails,
  run with `--no_prefix_cache` and report.
- Peak GPU memory vs the other jobs on the card; every heavy script takes `--max-gpu-mem` (default 20GiB, a hard cap).
- If LoRA OOMs at bs 1: lower `MAX_PROMPT_TOKENS`, use `--compact_rules`, or propose Qwen2.5-7B (ask first).
- Token budgets (`config.py`): 2048 (LoRA) / 3072 (prompting) were raised from the brief's 1536 because the
  rules alone are ~1.6k tokens (estimate). The smoke test prints exact counts and how many prompts were trimmed;
  report this and let the user decide.
- The "annotation row" rule (no timestamp + no speaker) may misfire on the real sheet; `ingest.md` lists those rows.

## 7. Working rules (from the user)

One milestone at a time; at the end of each: run all tests, show real outputs (not descriptions), list open
issues, update `CLAUDE.md`, commit, stop. Never launch a full GPU run without approval; smoke test + projection
first. No invented numbers in reports. If the brief looks wrong given the real data, say so.

## 8. Open questions already raised with the user (unanswered)

- Is the vignette (49th "episode" in the derived sheet) excluded from the 48?
- How to handle CON's rarity (folds without positives; validation episodes without positives).
- `rules/*.json` `open_questions_for_reviewer` (day-to-day examples, exam tips, student at the board, MK vs BEH).

## 9. Video, fusion and dashboard (M1, M5-M8)

Setup once (already done in the GPU box's `.venv`: torch 2.11.0+cu128, torchvision 0.26.0+cu128):
`pip install torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128` (pinned to match torch 2.11;
an unpinned torchvision can replace the CUDA torch), then `pip install -r requirements-video.txt`, and ffmpeg on PATH
(`winget install Gyan.FFmpeg`, new terminal). Afterwards confirm `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
still prints `2.11.0+cu128 True`.
Check: `ffmpeg -version`, `python -c "import ultralytics, lightgbm, streamlit, faster_whisper"`.

Timeline from YOUR measurements: `python scripts/estimate_runtime.py` (hours left per config from finished folds).

Never `git pull`/merge into the folder while a job runs. If 01b (alignment) is running, let it finish (results are
saved after every episode), then continue with `.\run_video.ps1 -SkipAlign`. ASR caches (`work/align/asr/*.json`) stay valid.

Order (`.\run_video.ps1` runs steps 1-2 and stops; `.\run_video.ps1 -Go` runs everything). **Never run pose while LoRA trains.**

| step | command | what to check |
|---|---|---|
| 1 | `01b_align_check.py` | `work/reports/align.md`: offset per episode, flagged ones; watch a few `work/align/clips/*.mp4`. Copy confirmed offsets into `data/episode_map.csv` yourself (the script never edits it). If faster-whisper fails on CUDA (cuDNN/cuBLAS): `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"` or `--device cpu --compute_type int8 --asr_model small`. |
| 2 | `10_pose_extract.py --smoke 60` | frames/s, peak GPU memory, projected hours for all 48 videos. **STOP: user approves.** |
| 3 | `10_pose_extract.py` | resumable (part every 5 min of footage). Progress: `status.py --watch 60`, `work/logs/pose.log`. Try `--hwaccel cuda` if decoding is the bottleneck. |
| 4 | `11_gesture_events.py`, `12_qa_overlays.py` | `work/reports/gestures.md`; `work/qa/clips/*.mp4` + `work/qa/contact_*.jpg`. The USER tunes `rules/gestures.json` (all thresholds are GUESSES), then rerun 11 (it notices the changed file). Teacher wrong in a video: add `data/teacher_roi.csv` (`video_id,t,x,y`, x/y in 0-1). |
| 5 | `15_video_features.py`, `13_mine_video.py`, `14_visual_evidence.py` | `work/reports/video_mining.md` (incl. P(CON=1 / group_cluster)); `rules/review/<LT>_visual_evidence.xlsx` for the user to vet. |
| 6 | `16_train_video.py [--allow-draft]` | `work/preds/<LT>__video_rules.csv`, `__video_lgbm.csv`, SHAP in `work/reports/video_shap_*`. Refuses draft rule files unless `--allow-draft`. |
| 7 | `20_fusion.py [--extra_text fewshot_rag_rules]` | needs a text config that covers ALL 6 folds (auto-picks the best one, e.g. tfidf_lr/emb_lr if LoRA only has fold 0). Adds fusion, fusion_roll, fusion_hmm; with `--extra_text` also fusion_multi* (two text sources, e.g. LoRA + fewshot+RAG). |
| 8 | `17_train_final.py --allow-draft [--text_config lora_rules / fewshot_rag_rules]` | frozen models in `work/final/<LT>/` for the dashboard (lora_rules = fold-0 adapter; fewshot_rag_rules = base Qwen + retrieval from all 48 episodes). Threshold source recorded in bundle.json. |
| 9 | `21_evaluate.py` | full ablation table incl. video and fusion rows. |
| 10 | `streamlit run dashboard/app.py` | pick a video, Run. Training episodes default to cross-validated predictions. |

Verified on the Mac (CPU): pose + tracking + gestures + QA on a real 5-minute slice of `20220817 Math 12A`
(camera at the back; teacher found and stitched, writing-on-board detector 20/20 correct on its contact sheet);
the whole 11->21 chain + dashboard data path on synthetic data (tests). NOT verified: CUDA speed of pose,
faster-whisper on Windows, real offsets, every other classroom's camera angle.
