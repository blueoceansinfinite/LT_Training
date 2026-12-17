# Development log — LT detection

How the project changed over time: what was run, what broke, and what was fixed.
Newest entry at the bottom. **Every run step and every bug fix gets an entry** (date, what, result, files).
Numbers are copied from files the code wrote (`work/reports/*`, `work/preds/*.meta.json`, `work/logs/*`), never typed in by hand.

Format of an entry:

```
### YYYY-MM-DD HH:MM — <short title>
- Did: <command(s) or code change>
- Result: <numbers / outcome, with the file they came from>
- Bugs found: <symptom -> cause -> fix -> test that guards it>
- Next: <what should happen next>
```

---

## Phase 1 — Pipeline scaffold (Mac, no GPU), 2026-11-30

### 2026-11-30 11:18–11:56 — Text pipeline written (commits d6bb40d, bbde197, 15a2af4)
- Did: `lt/` package and numbered CLIs `00`–`07`, `21` for milestones M0–M3. Then a review pass with correctness fixes, and
  resumable checkpoints in every GPU job (prompting saves every 512 lines; LoRA checkpoints every 25 steps / 10 min).
- Result: tests pass on CPU with a tiny Qwen2 model. Real-model GPU paths had not been run.

## Phase 2 — Setup on the Windows GPU box, 2026-11-30

### 13:07–13:46 — Windows setup fixes (commits cbab50e, f232ae1, b088799)
- Bugs found:
  - `local.env` written by PowerShell/Notepad starts with a UTF-8 BOM, so the first key did not parse. Fix: `config.py` tolerates the BOM.
  - `pytest` collected `scripts/07_smoke_test.py` as a test. Fix: `pytest.ini` collects `tests/` only.
  - `requirements.txt` listed `torch`. On Windows the PyPI wheel is CPU-only and replaced the CUDA build. Fix: torch removed
    from requirements (install it first from the cu128 index); video requirements split into their own file.

### 15:12 — M0: ingest on the real coding sheet (commit 884ae1c)
- Result: 48 episodes, 19,141 lines (`work/reports/ingest.md`). The real sheet has 8 columns, which differs from the brief (see CLAUDE.md).
  Constructivism (CON) appears only in episodes 1, 13, 21, 30. 53 coder-note rows are kept as context and excluded from targets.
- User confirmed the layout and the episode numbering.

### 15:17 — Dataset, folds, baselines
- Did: `01_build_dataset.py`, `02_mine_text.py`, `03c_build_index.py`, `04_run_baselines.py`.
- Result: 6 episode-grouped folds (`work/reports/folds.md`). CON has no positives in folds 4 and 5. Fold 0 holds 114 of the 213 CON lines (episode 13).

### 15:31–16:37 — GPU scoring fixes (commits 05d0e1d, 2cb39e4, 0e22a81)
- Bugs found:
  - Plain (non-cached) scoring at bs 8 × ~3k tokens ran out of memory under the 17 GiB cap. Fix: batches are bounded by padded tokens (`PLAIN_BATCH_TOKENS`=6144).
  - Windows has no flash attention, and `enable_gqa` fell back to the slow math-kernel SDPA. Fix: repeat the KV heads instead.
- Smoke test (`work/reports/smoke.md`, 16:28): **RED** on two checks:
  1. "prefix cache matches plain scoring": max |dp| 0.062 against a 0.02 limit. `07b_prefix_cache_diag.py`
     (`work/reports/prefix_cache_diag.json`) showed that plain bs1 vs plain batched already differ by max |dp| 0.20, and that
     prefix vs plain flips 0 decisions at 0.5. So this is 4-bit/bf16 batch-shape noise, not a bug. Accepted; prefix cache kept.
  2. CON zeroshot/fewshot give near-constant scores (sd 0.001 / 0.000): the prompted model almost never says CON. This is a
     modelling/rules problem, not a code bug. Still open.
- LoRA smoke: loss 3.15 -> 0.48, peak 12.24 GiB.

## Phase 3 — Fold 0 GPU runs (M4 start), 2026-11-30 → 2026-12-01

### 2026-11-30 16:54 → 2026-12-01 03:52 — LoRA fold 0 for all three theories
- Did: `06_lora_finetune.py --label <LT> --fold 0 --max_train 6000 --allow-draft` (rules v0.1, status draft).
- Result (`work/preds/*__lora_rules.meta.json`): 6,000 training lines, 188 steps, about 71 s/step (CON 57 s), about 3.7 h per theory,
  peak 12.3 GiB. Scoring the test fold takes about 5 min.
  - BEH validation episode 38, COG 11: the best adapter (by validation loss) was used.
  - CON validation episode 37 has **no CON positives**, so the validation loss could not pick a best adapter and the final
    adapter was used. CON training had only 99 positives in 6,000 lines.
- Note: `config.py` `LORA_MAX_TRAIN = 0` (all lines) but fold 0 used `--max_train 6000`. Later folds MUST use 6000 too (see below).

### 2026-12-01 ~04:00–05:00 — Prompting fold 0 + first evaluation
- Did: `05_run_prompting.py --folds 0 --allow-draft`, then `21_evaluate.py`.
- Result: about 0.065–0.085 s per line, about 4 min per (theory, config). `results.md` written.

### 2026-12-01 — Review of the fold-0 results: three problems in evaluation, one risk in running
The run finished without errors, but parts of the `results.md` table were misleading.

- **Bug 1: the evaluator read its own output files.** `21_evaluate.py` globbed `work/preds/*__*.csv`, which also matches the
  `<name>.oof.csv` files that the evaluator itself writes. Every rerun added fake configs (`tfidf_lr.oof`, `emb_lr.oof`, exact
  duplicates of the real rows) and wrote `*.oof.oof.csv`. The next run would have added `lora_rules.oof` and the rest as well.
  Fix: skip stems ending in `.oof`. Removed the 6 stray `*.oof.oof.csv` files.
  Test: `test_pipeline_cpu.py` runs `21_evaluate.py` twice and asserts no `.oof` configs and no `.oof.oof.csv`.

- **Bug 2 (reporting): untuned threshold presented as tuned.** The threshold for fold k is tuned on the other folds. With only
  fold 0 done there are no other folds, so `tune_threshold` falls back to 0.5. Every LLM/LoRA row used thr = 0.5 (checked in the `.oof.csv` files),
  but the report said "thresholds tuned on the other folds". This caused e.g. CON fewshot F1 = 0 (its maximum score is 0.119),
  COG zeroshot recall 0.27 (the best in-fold threshold would be 0.05), and CON LoRA with only 14 of 3,101 lines at or above 0.5.
  Fix: `evaluate()` reports `thr` and `thr_tuned`. `results.md` shows `folds` and `thr` columns and prints a warning
  when a row covers fewer than 6 folds.
  Test: `test_single_fold_threshold_is_flagged_untuned`.

- **Bug 3 (reporting): rows scored on different lines were shown side by side.** The baselines were scored on all 19,088 lines,
  the LLM rows on fold 0 only (3,101 lines; BEH prevalence 0.277 vs 0.448 overall; CON from one episode). Fix: under each
  theory, `results.md` adds a table of every config restricted to the same folds, with threshold-free metrics only.
  Fair fold-0 comparison (ROC-AUC / PR-AUC):

  | theory | best baseline | lora_rules |
  |---|---|---|
  | behaviourism | tfidf 0.651 / 0.382 | 0.806 / 0.630 |
  | cognitivism | emb 0.785 / 0.917 | 0.847 / 0.943 |
  | constructivism | tfidf 0.650 / 0.118 | 0.793 / 0.397 |

- **Minor:** writing an error-analysis workbook that is open in Excel raises `PermissionError` and the whole step stopped.
  Fix: warn and skip that workbook.

- **Risk (now guarded): folds trained with different settings.** `run_all.ps1 -Full` calls `06` without `--max_train`, so
  folds 1–5 would have trained on ALL lines (about 2.7× longer) while fold 0 used 6,000. The same would happen if the rule files
  were edited between folds. The result files would have silently mixed two experiments.
  Fix: `lt/preds.setting_conflicts` + `_common.refuse_mixed`. Before loading the model, `05` and `06` compare the settings and rule
  SHA with the folds already saved and stop if they differ (override: `--allow-mixed-settings`). `05` now also stores the rule SHA per fold.
  Checked against the real fold-0 metadata: `--max_train 6000` passes; the default (0) is refused for all three theories.
  Test: `test_setting_conflicts_between_folds`.

- Tests: 158 passed (`pytest -q`, 258 s). `21_evaluate.py` rerun on the real data: no duplicate rows.
- Open (not code bugs):
  - Rule files are still `status: draft` (v0.1). Numbers for the paper should come from approved rules.
  - CON validation episode has no positives, so no adapter selection is possible.
  - CON prompting is near-constant.
- Next: folds 1–5 (prompting, then LoRA), with the same settings as fold 0. Commands are in `HANDOFF.md` §4b.

### 2026-12-01 ~13:00–18:44 — Step A: prompting folds 1–5 (zeroshot/fewshot/rag × 3 theories)
- Did: `05_run_prompting.py --folds 1 2 3 4 5 --allow-draft`, then `21_evaluate.py`. No errors.
  The only warning was that `errors_behaviourism__lora_rules.xlsx` was open in Excel, so it was not updated (this is the new graceful skip).
- Result (`work/results.csv`): prompting rows now cover all 6 folds (n=19,088), so thresholds are tuned on the other folds.
  Last fold timing: rag about 0.234 s/line, peak 15.16 GiB.

  | theory | config | F1 | kappa | ROC-AUC | PR-AUC |
  |---|---|---|---|---|---|
  | behaviourism | fewshot_rules | 0.612 | 0.175 | 0.633 | 0.559 |
  | behaviourism | emb_lr (baseline) | 0.626 | 0.143 | 0.668 | 0.593 |
  | cognitivism | rag_rules | 0.815 | 0.380 | 0.785 | 0.899 |
  | cognitivism | emb_lr (baseline) | 0.882 | 0.344 | 0.801 | 0.912 |
  | constructivism | rag_rules | 0.165 | 0.153 | 0.732 | 0.077 |
  | constructivism | zeroshot_rules | 0.150 | 0.142 | 0.780 | 0.082 |

  Prompting without training does NOT beat the baselines on ROC-/PR-AUC for BEH/COG. CON is better than the baselines
  (ROC-AUC 0.73–0.78 vs 0.53–0.56) but PR-AUC stays below 0.09.
- Observations (no action yet; evaluation-only, no GPU rerun needed):
  - The tuned threshold is often 0.05, the bottom of the search grid (`lt/evaluate.py GRID`), for COG prompting and for
    BEH zeroshot/fewshot. The best threshold may lie below the grid, so F1/kappa of those rows may be understated (AUCs are
    unaffected). Candidate fix: extend the grid downwards (or search on quantiles of p). Decide after LoRA.
  - CON thresholds swing from 0.05 to 0.95 between folds, which means CON F1 is unstable (the bootstrap CI includes 0).
- Next: LoRA folds 1–5 started 18:48 (`behaviourism fold 1`: val episode 48, 131 lines, 58 positives). The settings guard passed.

### 2026-12-01 18:48 – 2026-12-04 02:56 — Step B: LoRA folds 1–5 (3 theories) + evaluation
- Did: `06_lora_finetune.py --label <LT> --fold <F> --max_train 6000 --allow-draft` for folds 1–5, then `21_evaluate.py`
  (last predictions written 2026-12-04 02:54, `results.csv` 02:56). The settings guard passed: all 18 fold entries in
  `work/preds/*__lora_rules.meta.json` have n_train 6000, lr 1e-4, bs 1 × accum 32, 1 epoch, 188 steps, r 16 / alpha 32,
  max_prompt_tokens 2048, and one rule SHA per theory (BEH d7752ab8, COG 6862a962, CON 95b919a3). split_mismatch 0 everywhere.
- Cost (from the meta files, folds 1–5): training 18.4 h BEH, 18.9 h COG, 15.8 h CON (53.2 h total; 57–75 s/step),
  scoring 1.2 h in total (about 4.5 min per fold), peak GPU 11.9–12.3 GiB.
- Result (`work/results.csv`, all 6 folds, n=19,088; thresholds tuned on the other folds):

  | theory | config | F1 [95% CI] | kappa | ROC-AUC | PR-AUC [95% CI] | seg F1 |
  |---|---|---|---|---|---|---|
  | behaviourism | lora_rules | 0.638 [0.573, 0.692] | 0.287 | 0.743 | 0.732 [0.672, 0.784] | 0.561 |
  | behaviourism | tfidf_lr (best baseline by PR-AUC) | 0.615 | 0.066 | 0.658 | 0.606 | 0.563 |
  | cognitivism | lora_rules | 0.906 [0.882, 0.926] | 0.557 | 0.862 | 0.932 [0.888, 0.964] | 0.749 |
  | cognitivism | emb_lr (best baseline by PR-AUC) | 0.882 | 0.344 | 0.801 | 0.912 | 0.682 |
  | constructivism | lora_rules | 0.120 [0.000, 0.193] | 0.109 | 0.703 | 0.106 [0.021, 0.167] | 0.078 |
  | constructivism | fewshot_rules (best prompting by PR-AUC) | 0.163 | 0.157 | 0.772 | 0.085 | 0.223 |

  LoRA is the best config by PR-AUC for all three theories and the best by ROC-AUC for BEH and COG. For CON, the prompting
  configs have higher ROC-AUC (0.73–0.78 vs 0.70) and F1/kappa; every CON CI is wide, and folds 4 and 5 have no CON positives.
- Observations (no action yet):
  - CON LoRA never used validation selection: in all 6 folds the validation episode (37, or 3 in fold 4) has no CON
    positives, so `best_val_loss` stays inf and the final adapter is kept (`adapter_used: final`; by design, `06` line 97).
  - COG training prompts were trimmed to fit 2048 tokens in every fold (10–25 of 6,000 per fold); BEH and CON: 0.
  - LoRA thresholds are no longer stuck at the grid floor (BEH 0.225–0.45, COG 0.4–0.45); CON still swings 0.075–0.8.
- Next: video side (HANDOFF §9), starting with alignment (01b). Fusion: let `20_fusion.py` auto-pick the text config;
  `fewshot_rag_rules` and the `_mined` variants are skipped for now (user decision 2026-12-04).

## Phase 4 — Video side, reports (M1, M5–M8), 2026-12-04 → 2026-12-05

### 2026-12-04 — Pose, gestures, QA, alignment (run by the user)
- `10_pose_extract.py`: all 48 videos in 175 min (~17 frames/s at 2 fps, peak GPU 0.16 GiB in the smoke test).
- `11_gesture_events.py`, `12_qa_overlays.py`: `work/reports/gestures.md`, `work/qa/`. Video 34 has teacher_present 0.000
  (teacher never found); 38 (0.125), 32 (0.262), 18 (0.346) low. `rules/gestures.json` thresholds not yet tuned.
- `01b_align_check.py` (faster-whisper large-v3, after the Windows fixes in 2fbaa33): 37 of 48 episodes flagged.
  Most offsets are -0.1 to -3 s; a few are large with huge MAD (27: -235 s, 36: +134 s, 47: -141 s, 28: -58 s, 31: +17 s,
  14: +7 s), which look like bad ASR matches. Drift estimates are unusable (hundreds of s/10 min in many episodes).
  `data/episode_map.csv` NOT updated: all offsets still 0.0 (PROPOSED).

### 2026-12-05 — 15/13/14/16/20/17 run with offsets 0; bug: line_id used as a video-model feature
- Symptom: `work/reports/video_shap_*.csv` ranks `line_id` #1 (COG) or #2 (BEH, CON) by mean |SHAP|.
- Cause: `lt/video_features.feature_columns` keeps every column starting with `line_` (the ±1 s window prefix), which
  also matches the identifier `line_id`. line_ids run in sheet order across episodes, so the tree learns episode and
  position, not gestures. Affected: `video_lgbm` predictions (16), the fusion stacker that uses them (20), and the
  final dashboard models (17, `bundle.json video_cols`), where line_id on a new video is meaningless.
- Fix: `feature_columns` excludes `ID_COLUMNS = {"line_id"}`; `lgbm_cv` asserts that no identifier is passed.
  Tests: `test_feature_columns_exclude_identifiers`, extended `test_lgbm_cv_no_leakage` (signed SHAP).
  `tests/test_video.py`: 23 passed. 16 → 20 → 17 → 21 must be rerun; earlier video_lgbm / fusion numbers are void.
- New: `scripts/24_compare_report.py` (precision/recall/F1/kappa/ROC-AUC/PR-AUC per fold, pooled, mean±sd; md + xlsx)
  and `scripts/25_gesture_mining.py` (gesture × LT: weighted log-odds z like the text mining, MH OR, fold agreement,
  signed SHAP of the leak-free video_lgbm, gesture rate in text-model misses vs hits). `lgbm_cv(return_contrib=True)`
  returns per-row SHAP. Trial run on the leak-free features: video_lgbm OOF PR-AUC BEH 0.545, COG 0.862, CON 0.017
  (CON base rate ~0.014: no video signal for CON from the tree model).

### 2026-12-05 — Rerun 11/15/13/14/16/20/17/21 after the leak fix; two bugs
- Result (21 stdout; results.csv was NOT written, see bug 2): BEH fusion_hmm F1 0.673 / kappa 0.361 / PR-AUC 0.750 vs
  lora_rules 0.638 / 0.287 / 0.732; COG fusion_hmm 0.902 / 0.599 / 0.933 vs 0.906 / 0.557 / 0.932; CON video adds
  nothing (fusion PR-AUC 0.060 vs lora_rules 0.106; video_lgbm 0.017). Leak-free video_lgbm top SHAP: writing,
  moving_share, obj_chair, heads_down_share, facing_front_share (several are classroom-level, not activity-level).
- Bug 1: final CON model used a different video model than its threshold came from.
  Symptom: 20 chose video_rules for CON, 17 printed `video=lgbm` and took the 0.825 threshold from that fusion_hmm.
  Cause: 17 always fitted video_lgbm, and its "same config" check compared only whether SOME video model was used.
  Fix: 17 uses fusion_choice.json's video_config (`--video_config` to override); video_rules stores its rule weights in
  bundle.json and `lt/infer.video_scores` scores them; the OOF threshold is borrowed only when text AND video config
  match exactly. Test: `test_video_fusion_chain` (bundle video_config == fusion choice; forced mismatch -> in-sample
  threshold; video_rules bundle -> out-of-fold threshold, used by the dashboard path).
- Bug 2: `21_evaluate.py` crashed with PermissionError on results.csv (open in Excel) after rewriting the .oof.csv files,
  so 24 then merged stale CIs. Fix: 21 skips locked outputs with a warning and a summary line; 24 warns when
  results.csv is older than the .oof.csv files. Test: `test_video_fusion_chain` (read-only results.csv).
- Tests: test_video.py + test_video_pipeline.py 24 passed.

### 2026-12-06 — Dashboard: pyannote diarization when no sheet; speaker guide above the teacher box
- New: without a coding sheet (and no LT_TRANSCRIBE_PY), `lt/infer.transcribe` runs faster-whisper, then pyannote
  (`C.DIARIZATION_MODEL` = speaker-diarization-community-1, gated: needs HF_TOKEN + accepted licence). Each ASR
  segment takes the speaker with the most overlap (`assign_speakers`); raw labels are renamed Speaker1..N by talk
  time, so Speaker1 = most talk = teacher by default. Without pyannote (not installed in LT_Training/.venv; Voice_ASR's
  venv has 4.0.4) or without the token, the log says why and every line is Speaker1 (old behaviour).
  Caches: `asr_segments.csv` and `diarization.csv` separately (installing pyannote later reruns only diarization);
  the old `transcript.csv` cache is no longer read (user-module output is cached as `transcript_module.csv`).
  Diarization never emits `Speaker1&2` (one speaker per segment).
- Dashboard: Settings shows "Speaker1 = Teacher, Speaker2 = Student, Speaker1&2 = Teacher and Student together";
  a blank teacher box now means Speaker1 (training convention; was "most frequent speaker", still the fallback
  when no Speaker1 exists); the header shows the teacher used. `is_teacher` stays exact-match, so Speaker1&2 lines
  are not teacher lines (same as ingest/training).
- Tests: new `tests/test_diarization_speakers.py`; `test_video_fusion_chain` now seeds the ASR + diarization caches.
  Full suite: 189 passed, 1 skipped.

### 2026-12-06 — Lesson-relative group features (15 -> 16 -> 20 -> 21 -> 17 -> 24/25 rerun)
- Why: the user checked episodes 14, 12, 24, 2, 16. Students sit face to face at lab tables, the teacher uses slides,
  and the coders found no constructivism in any of them (CON = 0 lines; COG 89-95%). Yet `group_cluster` was active
  on 63-88% of their lines, so the detector measured seating, not group work. CON was coded only in episodes 1, 13,
  21, 30 (213 lines).
- New (`lt/video_features.add_lesson_relative`, applied in `line_features`, so the dashboard gets it too):
  rel_<c> = value minus the lesson's own mean (group_cluster, n_groups, facing_each_other, n_facing_pairs,
  student_standing_in_group, teacher_circulating, whole_class_facing_front, facing_front_share, moving_share,
  circulating_among_groups); group_after_move (clusters within C.GROUP_ONSET_SEC=120 s after mass movement);
  group_rise (group share in the next minus the previous C.GROUP_CHANGE_SEC=60 s); circulating_among_groups.
  Uses the lesson's own video only, no labels. Both window values are GUESS - tune. The absolute features are kept.
- Check (single-feature ROC-AUC for CON within a lesson): episode 30 0.74-0.76 (group_cluster, group_after_move);
  episode 1 group_cluster 0.26 (CON there is outdoor field work), group_rise 0.63; episode 21 ~0.5 (nothing detected).
  The seated rooms drop to a relative group share of -0.08 to 0.00.
- Result (`work/results.csv`, old -> new; old copy in `work/backup_2026-12-06_pre_relgroup/`):
  | theory | config | PR-AUC | ROC-AUC | kappa | F1 |
  |---|---|---|---|---|---|
  | BEH | video_lgbm | 0.545 -> 0.616 | 0.616 -> 0.670 | 0.029 -> 0.102 | 0.607 -> 0.634 |
  | BEH | fusion_hmm | 0.750 -> 0.762 [0.710, 0.810] | 0.763 -> 0.789 | 0.361 -> 0.407 | 0.673 -> 0.704 |
  | COG | fusion_hmm | 0.933 -> 0.935 | 0.871 -> 0.871 | 0.599 -> 0.595 | 0.902 -> 0.902 |
  | CON | video_lgbm | 0.017 -> 0.041 | 0.564 -> 0.788 | -0.015 -> 0.035 | 0.000 -> 0.051 |
  | CON | fusion_hmm | 0.066 -> 0.044 [0.012, 0.155] | 0.796 -> 0.802 | 0.046 -> 0.055 | 0.066 -> 0.074 |
  | CON | lora_rules (text only, unchanged) | 0.106 | 0.703 | 0.109 | 0.120 |
  BEH: top video SHAP is now line_rel_group_cluster_mean. CON: video alone improves but fusion still loses to text
  alone (all CON CIs overlap). 20 now picks video_lgbm for CON (was video_rules).
- 17 rerun: final bundles refit on the new feature set (CON dashboard model still fuses video; see open issue).
- Tests: `test_lesson_relative_group_features`. Full suite 190 passed, 1 skipped.
- Bug found while writing it: `has = S.columns.__contains__` was bound to the column Index before new columns were
  added, so rel_circulating_among_groups was silently skipped. Fix: look up `S.columns` on every call; the test
  now asserts that column exists.
- Open: for CON the dashboard should perhaps use text only (fusion PR-AUC 0.044 < lora_rules 0.106). User decision.

### 2026-12-06 — Dashboard "Teach the model": add labelled lessons, retrain the final models
- User decision: keep text + video for CON in the dashboard.
- New `lt/extra.py` + dashboard tab "Teach the model" (new lessons processed with Run; refused for the 48 episodes):
  codes come from time spans (table editor, "start from the model's predictions", or CSV/XLSX in long
  Start|End|Theory or wide Start|End|BEH|COG|CON 0/1 format) or from an uploaded coding sheet. Spans are video time;
  a line gets a code when its midpoint lies in a span, uncovered time = absent. "Add" stores work/extra/<hash>/
  (lines + codes + the p_text/p_video/pred the current models gave BEFORE learning it + video features + meta with
  F1/kappa before learning). "Retrain" runs 17_train_final.py.
- 17_train_final.py includes work/extra by default (`--no_extra` to skip): the video model and the HMM are refitted
  on 48 episodes + added lessons; the stacker gets the added lessons' stored probabilities (honest: scored before
  they were added) when they came from the same text config (video p only from the same video config). The text
  model is never refitted on added lessons (LoRA retraining is a multi-day GPU job); the threshold rule is unchanged.
  Added lessons never enter the CV evaluation (21). infer.run now saves features.parquet and records video_config.
- Bug caught by the new test: tfidf_lr was refitted on rows of added lessons (no window_text -> crash). Fix: `d`
  (48 episodes, text model) and `dx` (+ added lessons, video model + HMM) are separate.
- Tests: new tests/test_extra.py (time formats, long/wide spans, errors, midpoint + offset labelling);
  test_video_fusion_chain adds a lesson, retrains (stacker rows +40, extra_lessons 1), scores again, checks that
  results.csv still has n = 480, --no_extra, remove. Full suite 193 passed, 1 skipped. Real 17 rerun with no
  added lessons: unchanged (19,088 stacker rows; thresholds 0.050 / 0.050 / 0.225).

## 2026-12-07 fewshot_rag_rules smoke test (fold 0, 200 lines per LT; user ran it 2026-12-07 ~00:00-01:08)
- `05_run_prompting.py --config fewshot_rag_rules --folds 0 --limit 200 --allow-draft --out_dir work/smoke/fsr`.
  A rerun at 01:26 skipped all three (already done), so these are the numbers from the first run (meta.json files).
- Speed (sec/line): BEH 7.40, COG 10.44, CON 3.20 vs rag_rules 0.247/0.249/0.243 on the full fold 0. Tokens are NOT
  the cause (fewshot_rag suffix ~600 tokens/line, rag_rules ~935; prompts 2.6k mean, 2.8k max, none trimmed; peak GPU
  14.5 GiB). During this run C: was full (407 MB free at ~01:15; pagefile cannot grow) and the 14B weights took 4:45 to
  load; the GPU is shared. Speed figures are therefore not a valid projection; re-measure before any full run.
- Same 200 lines, ROC-AUC / PR-AUC: BEH fewshot_rag 0.620/0.368, rag_rules 0.609/0.358, fewshot_rules 0.681/0.428;
  COG 0.698/0.877, 0.694/0.855, 0.733/0.892; CON (5 positives) 0.767/0.069, 0.815/0.078, 0.753/0.109.
  200 lines from one fold: indicative only.
- Disk: freed C: (HF models moved to D:\hf_cache, three unused unsloth models deleted).
- Cause of the slow speed found (2026-12-07 04:11): NOT the full C: (fsr2 rerun with C: freed: 6.59 / 8.29 / 1.79
  s/line). The Streamlit dashboard (running since 2026-12-05 23:40) held ~5 GB of VRAM; with this job's 20 GiB cap
  that oversubscribes the 24 GB card and Windows (WDDM) spills GPU memory to system RAM. With the dashboard stopped:
  `--label behaviourism --folds 0 --limit 50 --out_dir work/smoke/fsr3` -> 0.211 s/line, peak 14.32 GiB.
  Rule: no dashboard (or other GPU process) during a GPU run. Projection for the full run: 19,088 lines x 3 LTs x
  ~0.21 s = ~3.3 h + model load (one BEH measurement on 50 lines; COG/CON not re-measured).

## 2026-12-07 fewshot_rag_rules full run (6 folds, 3 LTs; user ran it, dashboard closed; finished 07:02)
- `05_run_prompting.py --config fewshot_rag_rules --allow-draft`, then `21_evaluate.py` (n = 19,088 per LT).
  Last fold (CON fold 5): 0.165 s/line, prompt tokens mean 2168 / max 2376, none trimmed, peak 14.83 GiB.
- PR-AUC (fewshot_rag / fewshot_rules / rag_rules / lora_rules): BEH 0.546 / 0.559 / 0.523 / 0.732;
  COG 0.905 / 0.902 / 0.899 / 0.932; CON 0.087 / 0.085 / 0.077 / 0.106.
  F1 / kappa: BEH 0.634 / 0.163; COG 0.489 / 0.157; CON 0.162 / 0.150.
- Reading: combining few-shot and retrieval adds little over either alone (within noise); it does not reach LoRA
  on any LT, and fusion_hmm stays best for BEH (0.762) and COG (0.935). Fusion was NOT re-run with this config.

## 2026-12-12 Qwen2.5-VL activity-type features (code; GPU run pending)
- Why: pose features cannot see activity type (whole class / small group / individual / transition); Bueno et al.
  (2025) report zero-shot Qwen2.5-VL F1 0.854 whole class and 0.627 small group, the labels nearest to BEH and CON.
- New `lt/vlm.py`, `scripts/18_vlm_activity.py` (Qwen2.5-VL-7B, bf16, one clip every 10 s, 4 frames over 4 s,
  long side 448; scored on the first answer token after '{"activity": "', softmax over the 4 options, no
  generation), `scripts/19_vlm_features.py` (per line: mean probability per type within +-30 s, top-type share;
  missing -> 0.25, vlm_has = 0), `20_fusion.py --vlm` (adds vlm_p_* + vlm_has to the stacker; outputs
  fusion_vlm, fusion_vlm_roll, fusion_vlm_hmm; fusion_choice.json and existing fusion outputs untouched).
- No human codes are inputs, so no leakage path; the stacker stays nested by fold.
- Checked on CPU with the real processor and video 30: answer tokens distinct (66633/9004/54877/20454),
  778 input tokens per clip, frame reading 0.28 s/clip. Model speed not yet measured (smoke test pending).
- Tests: new tests/test_vlm.py (5). Full suite 210 passed, 1 skipped.

## 2026-12-12 Qwen2.5-VL activity-type run + fusion_vlm evaluation

Ran (user, `.\run_vlm.ps1 -Go`): 18_vlm_activity (Qwen2.5-VL-7B, 1 clip/10 s, 4 frames) on all 48 videos ->
19_vlm_features -> 20_fusion --vlm -> 21_evaluate. Outputs: work/vlm/*.parquet, work/vlm_features.parquet,
work/reports/fusion_vlm.md, work/results.csv. Other rows in results.csv unchanged.

F1 (95% CI), fusion_hmm -> fusion_vlm_hmm: BEH 0.704 [0.658,0.744] -> 0.694 [0.649,0.734];
COG 0.902 [0.874,0.925] -> 0.899 [0.871,0.923]; CON 0.074 [0.000,0.157] -> 0.089 [0.000,0.175].
PR-AUC: BEH 0.762 -> 0.767, COG 0.935 -> 0.934, CON 0.044 -> 0.046. All differences inside the CIs.
Stacker (fusion_vlm.md, mean over folds): BEH vlm_p_small_group +2.72 (sd 0.84), vlm_p_whole_class -1.78;
COG vlm_p_whole_class +1.85, vlm_p_individual -2.95; CON vlm_p_small_group +1.57, vlm_p_individual -2.42.
Logit p_text weight barely changed (BEH 0.626, COG 0.768, CON 0.282).

Decision: no gain; fusion_hmm stays the main model and fusion_choice.json is untouched. VLM features are kept as
an ablation (activity type is visible but mostly redundant with the text model).

## 2026-12-13 Bug fix: Whisper "Thank you." hallucination (alignment check + dashboard transcription)
Symptom: `work/reports/align.md` gave lesson 46 0 matches, and many lessons had absurd offsets/drift
(27: -235 s, 36: +134 s, 47: -141 s; drift of hundreds of s/10 min in 2, 6, 15, 19, 33, 34).
`work/align/asr/46.json` holds only "Thank you." segments.
Checks: lesson 46 audio is normal (mean -27.5 dB vs -29.7 dB for lesson 45); speech is English and matches the sheet
(transcript 100 s "so you have to write all possible, all the subsets of A"; faster-whisper small heard it at ~99-101 s).
Cause: faster-whisper large-v3 with the default condition_on_previous_text=True. On the ~38 s of noise before the
lesson starts it invents "Thank you very much."; that text is fed back as the prompt and repeated for the whole
window. Same 150 s of lesson 46, large-v3 int8 CPU: True -> "Thank you." at 0/38/102/132 s;
False -> "all possible / all the subsets of A / so what is the first answer / null set / A itself ...".
Fix: `config.ASR_DECODE` (language en, VAD, beam 5, condition_on_previous_text=False) used by `lt/align.py`
(transcribe_windows) and `lt/infer.py` (dashboard transcription, which had the same default).
Test: `tests/test_asr_decode.py` (3 tests); full suite 213 passed, 1 skipped.
Impact: the 48 coded lessons are unaffected (they use the sheet; all offsets in episode_map.csv are 0).
align.md offsets are not trustworthy until `01b_align_check.py` is rerun (GPU; smoke + projection first, needs approval).
Delete `work/align/asr/*.json` before the rerun, or the cached hallucinated ASR is reused. Lessons already
transcribed in the dashboard cache (work/infer/<hash>/asr_segments.csv) also keep their old ASR until deleted.

## 2026-12-13 Smoke test: 01b alignment rerun after the ASR fix (lessons 46, 27; --no_clips)
Old ASR cache, suggested_offsets.csv, matches/ and align.md backed up to work/backup_2026-12-13_align_pre_asrfix/.
Runtime: ~50 s per lesson on the RTX 4090 (large-v3, fp16), so ~40 min for all 48.
Results (offset / inliers), lesson 46 truth is ~0-3 s from manual check:
- large-v3 + fix: 46 -606.0 s (14/14), 27 -64.1 s (74/75). ASR still near-empty outside the first window.
- large-v3-turbo: 46 -432.3 s (18/18), 27 -27.3 s (72/88). Many hallucinated sentences.
- small: 46 -602.9 s (19/19), 27 -189.4 s (82/86). 14 segments for 15 min of audio.
Lesson 46 matches (small): the 6 matches near the lesson start have diff -3.2..+2.8 s (correct); the other 13
pair lines from 346-1705 s with ASR units at ~100-150 s.
Two bugs, not fixed yet: (1) match_lines compares each line with ASR units from ALL windows, so with sparse ASR
a line gets paired with speech from another window; (2) ASR on 300 s windows of this far-field audio returns
little real speech with any model tried. Full rerun NOT started.

## 2026-12-13 Bug fix: alignment matched lines across windows; ASR windows too long (smoke test green)
Fixes: (1) `lt/align.match_windowed`: each line is compared only with ASR units from its own window (+- 60 s,
config.ALIGN_MATCH_MARGIN, GUESS - tune), best match kept when a line is near two windows.
(2) ASR on 10 evenly spread 45 s clips (config.ALIGN_WINDOW_SEC/ALIGN_N_WINDOWS, GUESS - tune) instead of three
300 s windows; `windows()` generalised to n evenly spaced windows (old start/middle/end = n=3 case).
(3) ASR cache now stores {meta, segments}; a cache made with another model/window/decode setting is redone.
(4) Bug found in the smoke test: a window with ASR but no matches gave an empty object-dtype frame, concat made
`diff` object, scipy theilslopes raised "x must have real dtype" -> empty parts skipped, columns cast to float.
Tests: test_windows_spread_evenly, test_match_windowed_never_crosses_windows,
test_match_windowed_window_without_matches_keeps_numeric_dtype; full suite 216 passed, 1 skipped.
Smoke (large-v3, fp16, --no_clips): lesson 46 offset -0.35 s, drift -0.20 s/10min, 11/12 inliers, no flags
(manual check ~0-3 s; was -606 s / 0 matches). Lesson 27 offset -0.78 s, drift +1.09 s/10min, 35/46 inliers
(was -234.8 s). Runtime: 2 lessons 84 s incl. model load; clips ~9 s per lesson.
Projection for all 48 (ASR + offsets + clips): ~30-40 min. Full run awaits user approval.

## 2026-12-17 Dashboard: --view-only mode for the public reviewer site
`python dashboard/server.py --view-only`: anyone can open the coded episodes (cross-validated view) and already
processed lessons, browse them, answer the review queue in their browser and export Excel / review notes. The server
refuses (403) every non-GET request except /api/open and /api/results/<id>/teach/preview (deny by default, so new
endpoints are refused too): no uploads, runs, overlay rendering, adding lessons, removing lessons or retraining.
Results report can_teach=false and can_overlay only when overlay.mp4 already exists. The page hides those controls
(`dashboard/web/src/viewOnly.ts`, `/api/config` gives `view_only`). `dashboard/web/public/_redirects` added for a
Netlify front end that proxies /api/* to the GPU box (tunnel host still a placeholder).
Test: test_view_only_refuses_every_change (tests/test_dashboard_server.py). Checked in a browser with
--demo --view-only: Lessons (no upload, no run settings), lesson view, Review (no add/retrain/remove).
