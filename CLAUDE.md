# LT detection — project memory

Full spec: **CLAUDE_CODE_BRIEF.md** (it wins over anything else, including this file).
On the GPU machine start with **HANDOFF.md** (setup, run order, STOP gates, resume/monitoring).
**DEVLOG.md** is the project's history: add an entry after every run step and every bug fix (what ran, results from
files, bugs: symptom -> cause -> fix -> test). Commit after each entry.

## Summary
We detect three learning theories (behaviourism, cognitivism, constructivism) in 48
human-coded classroom episodes (transcript coding sheet + video). Text side: per-LT
classifiers built in stages (TF-IDF/embedding baselines → rule-JSON prompts → few-shot →
RAG → QLoRA on Qwen2.5-14B-Instruct). Video side: pretrained YOLO-pose → interpretable
gesture detectors → small per-LT classifiers. Then text+video fusion, temporal smoothing,
grouped-CV evaluation, and a local web dashboard (FastAPI + React). Hi-Design validation is parked (stub only).

## Non-negotiables
- **Three independent binary labels**, one model/prompt/adapter/RAG pool per LT. Never a 3-class label.
- **Unit of coding = activity chunk**, not the isolated sentence. Student one-word answers carry the chunk's label.
  Prompts must ask whether the *activity the TARGET line belongs to* follows the theory.
- **Folds grouped by video/episode** (N_FOLDS=6, one shared `fold` column everywhere). Hi-Design excluded before folding.
- **No leakage**: few-shot/negative examples from test-fold episodes are dropped at prompt time;
  RAG pool = training folds only; mined cues for CV are fold-specific (train folds only);
  stacker trained on out-of-fold preds only, nested by fold. Each path has a pytest that fails on leakage.
- **Rule JSONs are human-owned.** Code loads and validates them (jsonschema) but never writes/edits them.
  Suggestions go to `rules/review/*.xlsx`; only `03b_apply_review.py` merges *approved* rows.
  Model scripts refuse `status: draft` unless `--allow-draft` (smoke tests only).
- **Human codes are never model inputs**: Knowledge (F/C/P/M), Cognitive Process, 21st-CS columns (incl. MK)
  are kept as `x_*` columns for analysis reports only. Phrase SH-7/BEH-X1 by teacher behaviour, not "MK".
- **No invented numbers.** Every number in a report comes from code that ran. Guesses live in
  `config.py`/JSON marked `# GUESS - tune`.
- Keep sheet order (never re-sort lines by time); flag out-of-order timestamps.
- Heavy GPU jobs: smoke test + runtime projection first; never launch a full run without approval.

## Milestones
| M | deliverable | status |
|---|---|---|
| M0 | nvidia-smi report; ingest + episode detection + `work/reports/ingest.md`; episode map confirmed | done 2026-11-30: 48 episodes, 19,141 lines; user confirmed layout + episode numbering. Teacher = Speaker1 and annotation-row handling are defaults the user has not explicitly confirmed |
| M1 | A/V alignment check, offsets confirmed | code + tests (`01b`); not run on real videos |
| M2 | rule schema + loader, prompt builder, text mining, cue-suggestion sheets; JSONs approved | code + tests done; JSONs still draft |
| M3 | baselines + prompting + fixed LoRA; smoke test green | done 2026-11-30 on the RTX 4090; smoke RED only on prefix-cache tolerance (shown to be batch noise) and constant CON prompting |
| M4 | full text runs + evaluation (`results.md`) | draft rules v0.1. Prompting (zeroshot/fewshot/rag_rules) folds 0-5 done 2026-12-01; LoRA (`--max_train 6000`, settings guard in `scripts/_common.py`) fold 0 done 2026-12-01, folds 1-5 finished 2026-12-04 02:54; `21_evaluate` run 2026-12-04 02:56: all text configs cover 6 folds (n=19,088). DEVLOG entry for LoRA folds 1-5 still to write |
| M5 | pose + gesture detectors + QA overlays | code + tests; checked on a real 5-min slice (CPU); `gestures.json` GUESSES await user tuning |
| M6 | video mining + visual-cue evidence + video models | code + tests (synthetic) |
| M7 | fusion + smoothing + inter-coder kappa | code + tests (synthetic) |
| M8 | dashboard | FastAPI `dashboard/server.py` + React page `dashboard/web` (built to `dist/`, committed); old Streamlit `app.py` kept until verified on GPU box; API tested |

One milestone at a time; at the end of each: run all tests, show real outputs, list open issues,
update this file, commit, stop.

## Commands
```
pytest -q                      # all tests (~80 s; tiny-model GPU-path tests skip without torch)
pytest -q tests/test_ingest.py # ingest parsers only
python scripts/00_ingest.py    # -> work/lines.parquet + work/reports/ingest.md
python scripts/status.py --watch 60   # progress of every stage; all GPU jobs resume when rerun
.\run_video.ps1 [-Go]          # video -> fusion -> final models -> evaluation (HANDOFF.md section 9)
python dashboard/server.py     # dashboard on http://127.0.0.1:8501 (--demo: synthetic lesson, no data needed)
python dashboard/server.py --view-only   # public site for reviewers: browse only; uploads/runs/saves/retrain refused (403)
```

## Machines
- GPU box (Windows): NVIDIA RTX 4090, 24 GB VRAM (user-reported; confirm with `nvidia-smi` there), shared with
  other jobs. Data lives there: `D:\kviiisc_mp4data_48epi\kviisc_48epi_compress\{1..48}.mp4` + `transcription.xlsx`.
- Mac (M2 Pro, 16 GB, no CUDA): CPU-only work (ingest, tests). No Qwen/QLoRA/YOLO runs here.
- 24 GB plan (brief): 14B 4-bit inference OK (~10-12 GB); LoRA at bs 1-2 + higher grad accumulation;
  measure peak memory in the smoke test. GPU is shared, so always pass `--max-gpu-mem`.

## Real coding sheet (verified 2026-11-30; differs from the brief)
- 8 columns: A Speaker, B Transcript, C Time stamp, D-F Behaviourism/Cognitivism/Constructivism, G recording name
  (first row of each episode only; redundant, kept as `sheet_episode_name`), H Episode number (= video `<n>.mp4`).
- No Global encoding, Knowledge, Cognitive Process or 21st-CS columns -> `global_encoding` is empty, no `x_*` columns,
  MK analysis impossible. No marker rows; episodes come from column H. No vignette (exactly 48).
- Labels all 0/1, no blanks; no out-of-order timestamps. CON only in episodes 1, 13, 21, 30.
- 53 rows are whole-text coder notes WITH speaker/time/labels: kept as context, excluded from targets (user default).
- Data paths on the GPU box: `D:\kviiisc_mp4data_48epi\LT_ICED\{transcription.xlsx,1..48.mp4}` (set in local.env).

## Layout notes
- Package code in `lt/`, thin CLIs in `scripts/` (numbered), tests in `tests/`, caches in `work/` (gitignored).
- `Draft Code/` holds the original pre-brief scripts (reference only; superseded).
- Rule JSONs live in `rules/` (moved byte-identical). `pytest` includes tiny-Qwen2 CPU tests of the GPU paths.
- transformers pinned <5.40 (prefix-cache scoring passes `past_key_values`); tested with 5.24.1, torch 2.11, peft 0.22.
- MAX_PROMPT_TOKENS raised from brief's 1536 (rules alone ~1.6k tokens): 2048 LoRA / 3072 inference — confirm in smoke test.
- Folds: greedy, CON episodes spread first (`lt/folds.py`), not StratifiedGroupKFold.
- Offsets: video_time = transcript_time + offset_sec, applied at feature time (15), so pose never reruns for new offsets.
- YOLO is pretrained (not fine-tuned); gestures = rules on keypoints (`rules/gestures.json`, code never writes it).
  Camera is at the back: students seen from behind, so detectors compare each person with their own baseline.
- Dashboard: `dashboard/views.py` computes every number the page shows (tested), including the activity chapters and
  the review queue (display rules marked GUESS - tune there); the React page only draws. Pages: Lessons, Lesson
  workspace, Review (replaces Teach: answers become per-line codes for `lt/extra.save_lesson`), Insights. Results are
  saved by `dashboard/saved.py` in work/infer/<hash>/dashboard/ so processed lessons reopen without re-running.
  Edit the page in `dashboard/web/src`, then `npm run build` (Mac) and commit `dist/`. `--demo` redirects all data
  folders to `work/demo/` and uses synthetic lessons (`dashboard/demo.py`); Retrain is refused there.
