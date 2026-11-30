# Brief for Claude Code: Learning-Theory (LT) detection from classroom transcripts + video

Read this whole brief before writing any code. Build in the milestone order given near the end, stop after each milestone, and report what you found. Several assumptions about my data are marked **VERIFY**. Check them against the real files and ask me if they don't hold. Don't guess.

---

## What this project is

I have **48 classroom episodes**. Each one has a video and a human-coded transcript. Every transcript line is coded 0/1 for three learning theories:

- **behaviourism** (BEH)
- **cognitivism** (COG)
- **constructivism** (CON)

These are **three independent binary labels**, not one 3-class label. A line can be 1 for more than one LT (e.g. BEH=1 and COG=1 together).

I want:

1. **Three text classifiers**, one per LT. They are built in stages: codebook rules in a JSON file → few-shot → RAG → QLoRA fine-tune of Qwen2.5-14B-Instruct. Each LT gets its own rules file, prompts, retrieval and adapter.
2. **Three video classifiers**, one per LT. These use pose and gesture features from YOLO, aligned to the transcript timestamps, so each video window gets the 0/1 label of the transcript line spoken at that time.
3. **Visual rules too**: which gestures/scene patterns indicate which LT. They live in the `visual_cues` block of the same three rule JSONs, and include the rule *"constructivism happens in groups"*.
4. **Text mining and video mining**: which words/phrases trigger each LT and which gestures trigger each LT, all computed from the ground truth.
5. **Fusion** of text + video into one prediction per LT.
6. **Validation** on a held-out "Hi-Design" class. **Parked for now**: only leave a stub.
7. **A dashboard**: feed in a video (with its audio) and get per-line LT predictions with evidence (trigger words, gestures, rule hits) on a timeline.

Ignore the Knowledge, Cognitive Process and 21st-century-skills columns for now. Keep them in the parsed data, but don't model them. **Never use them as model inputs either**: they are human codes that won't exist for a new video. This matters for rules SH-7 and BEH-X1, which say "lines coded as Metacognitive Knowledge (MK) are Cognitivism, not Behaviourism". In prompts, phrase them by what the teacher does (shares or asks for a general learning strategy, self-planning, monitoring), not by the MK code. The MK column may be used only in analysis reports, e.g. to check how often MK lines are also coded Behaviourism.

### Important framing (keep this in the README)

- **YOLO is not being trained to "know" learning theories.** A pretrained YOLO-pose model gives us people, skeletons and tracks. Gesture detectors turn those into interpretable events (hand raised, pointing, group clusters, teacher circulating…). Three small classifiers, one per LT, are then trained on those features using the transcript labels. That is the realistic way to do this with 48 videos and no bounding-box annotations.
- Fine-tuning YOLO weights themselves is an **optional** later stage. It only makes sense if I hand-annotate frames, e.g. teacher vs student boxes. See Stage G-opt.
- The transcript labels are about **speech**. Many LT moments have no distinctive visual signature (e.g. a teacher explaining at the board looks similar whether the content is BEH or COG). So expect video-only models to be weaker than text, especially for BEH/COG. Video's main value is CON (group work, peer interaction) and as a complement in fusion. Report this honestly. Don't oversell.

---

## Existing code (already in the repo)

`config.py`, `utils.py`, `01_build_dataset.py`, `02_yolo_features.py`, `03_build_index.py`, `04_run_prompting.py`, `05_evaluate.py`, `06_lora_finetune.py`, `README.md`, `requirements.txt`.

Keep this design: video-grouped folds, out-of-fold threshold tuning, RAG from training folds only, P("1") scoring from the logits of the "0"/"1" tokens, and save_preds per label × config. But fix these known problems:

1. **Input format mismatch.** `01_build_dataset.py` expects `data/lines.csv` with `video_id,start,end`. My real data is an Excel coding sheet with a two-row header, a single timestamp per line and no end time (see Stage A). Add an ingest step that produces the canonical table, and make 01 consume it.
2. **LoRA truncation bug.** `06_lora_finetune.py` calls `tok(..., truncation=True, max_length=1536)` with the default right-side truncation. Over-long prompts would lose the end of the prompt, which is the answer instruction and the generation prompt. The model would then be trained to predict the label from the wrong position. Fix this by building prompts within a token budget: trim context lines first, then the few-shot examples, and never cut the target line or the instruction. Assert `len <= MAX_PROMPT_TOKENS`. Do this the same way in `score()`.
3. **YOLO sampling too coarse.** One frame every 5 s is coarser than most transcript lines (2–15 s). Move to pose at `VIDEO_FPS = 2` (configurable).
4. **Standing/seated heuristic.** Box aspect ratio is unreliable in classrooms because of occlusion by desks and camera angle. Replace it with keypoint geometry (Stage G).
5. **Seeking.** `cap.set(CAP_PROP_POS_MSEC)` per frame is slow and inaccurate on many codecs. Decode sequentially and keep every Nth frame.
6. **`yolo_text` fallback.** It grabs the nearest frame even when that frame is minutes away. Cap the distance, and otherwise say "no visual data".
7. **Missing baselines.** Add cheap per-LT baselines: TF-IDF + logistic regression, and bge embeddings + logistic regression. If the 14B model can't beat them, I need to know.
8. **Few-shot leakage risk.** Once rule JSONs contain examples, any example from a test-fold video must be filtered out at prompt time (Stage C).
9. **Smaller issues to fix while you're there:**
   - `06_lora_finetune.py`: micro-batches left over at the end of an epoch (when the batch count isn't divisible by `--accum`) are never stepped. Their gradients leak into the next epoch's first step, or are dropped after the last epoch. `total` also counts those partial steps. The printed loss is the last micro-batch only.
   - `01_build_dataset.py` `to_sec`: an Excel day-fraction float (e.g. `0.0161` for 0:23:13) would be read as 0.0161 seconds.
   - `02_yolo_features.py` never calls `cap.release()`.
   - `utils.score()` has no length check, so long RAG prompts can run out of GPU memory.

---

## Data I will provide

### Transcript coding sheet (Excel)

Layout, as seen in my screenshot:

| Col | Row-1 header | Row-2 header | Notes |
|---|---|---|---|
| A | Global encoding | | e.g. `Teaching`; taxonomy is Preassessment / Teaching / Assessment |
| B | Speaker | | `Speaker1`, `Speaker2`… (Speaker1 is usually the teacher, **VERIFY** per episode) |
| C | Transcript | | the line text; may contain notes like `(writing on board)` |
| D | Time stamp | | single start time like `0:23:13`, no end time |
| E–H | Knowledge | Factual, Conceptual, Procedural, Metacognitive | ignore for now |
| I–N | Cognitive Process | Remember, Understand, Apply, Analyze, Evaluate, Create | ignore for now |
| O–Q | LT | Behaviourism, Cognitivism, Constructivism | **the targets** (older sheets in the template place the three LT columns right after the timestamp, so map by name, never by letter) |
| R–U | 21st CS | PS, C, WC, CT | ignore for now |

- All episodes are in one long sheet (row numbers reach 11,000+) and **episodes are marked by numbers**. Expect a header-style row like `Episode 3- Increasing and Decreasing function` (seen in the template's screenshots), but also check for a number-only cell in column A or C. Parse the episode number and the title, and print every marker found with its row. Cross-check with **timestamp resets** (the time dropping back near 0:00) as an independent signal, and report any disagreement. Don't treat marker rows or repeated header rows as transcript lines.
- **Forward-fill `Global encoding` and `Speaker`.** Coders often write the section name only on the first line of a section and the speaker only when it changes; the blank cells below inherit the value above, within the same episode. Normalise spellings (`preassesment`, `Assesment`, `Assessment(Formative)` → Preassessment / Teaching / Assessment) and `Speaker 1` / `speaker1` / `Speaker1` → `Speaker1`.
- **Episode names.** The rule JSONs reference episodes by recording name (e.g. `20220817_124545_11b_chem_tr`, `17_08_math_12a`, `Vignette_Sci_7`). `data/episode_map.csv` must also have an `episode_name` column, so the leakage filter can map those names to episode numbers and folds.
- Headers are truncated in Excel (`Beha`, `Cogn`, `Constru`). Map columns by case-insensitive prefix match on the second header row within the LT group, not by fixed letters.
- Timestamps may load as `datetime.time`, `timedelta`, an Excel day-fraction float, or strings like `h:mm:ss`, `mm:ss` or `hh:mm:ss.cc` (centiseconds, e.g. `00:03:02.22`). Handle all of them.
- Some rows are **coder annotations with no timestamp and no speaker** (e.g. `Teacher giving time to write down the definition written on`), and many lines contain inline annotations like `(in unison)`, `(writing on board)`, `(students are showing the midrib)`, `'cleans boards'`, `(incomprehensible)`. Keep annotation-only rows as `is_annotation=True` with the previous line's time, and keep them out of the target set. Move inline annotations to the `annotation` column.
- The speaker cell is sometimes glued to the text (`Speaker 2:yes maam 245`). Split it.
- Timestamps are sometimes out of order inside an episode (e.g. 00:29:04 followed by 00:28:43). Don't re-sort lines by time: keep the sheet order, and flag them.
- **End time** = the next line's start within the same episode, capped at `start + MAX_LINE_SEC` (default 20 s). The last line gets `start + 5 s`, and so does a line whose next start is earlier than its own (out-of-order timestamps). Store `end_is_estimated = True`.
- Labels: some coded sheets use 0/1, others write the column's code instead of 1 (e.g. `2` in the Cognitivism column, `3` in Constructivism). **Any non-zero value = present (1).** Report per episode which coding style was found and any blanks or text values.
- Rows highlighted in yellow in the template screenshots were only for illustration. Ignore cell formatting.
- Labels appear in **runs**: coders seem to code activity segments, so consecutive lines share labels. Compute run-length statistics per LT. This matters for evaluation (lines are not independent) and for temporal smoothing later.

### Videos

`data/videos/`. I'll provide a mapping file `data/episode_map.csv` with the columns `episode_id, episode_name, video_file, offset_sec, teacher_speaker, is_hidesign`. **VERIFY**: if I don't provide it, generate a template from the files found, ask me to fill it in, and stop.

### LT template and the three rule JSONs (already drafted)

The coders' template is `Template_for_training_Learning_theories.docx`. It has already been turned into three draft rule files: `rules/behaviourism.json`, `rules/cognitivism.json` and `rules/constructivism.json`. **Read all three before writing any code.** Don't regenerate them from the docx. I am vetting them by hand, and the code must load whatever version I approve.

Each file has: `definition`, `core_idea`, `unit_of_coding`, role of instructor / learner / environment, `instructional_strategies`, `inclusion_criteria` (with cue phrases and strength), `exclusion_criteria`, `boundary_conditions` (with `also_code` for double-coding), `method_table`, `subject_patterns` (science / math), `global_encoding_guide`, `shared_rules` (SH-1…SH-7, the chunking and priority rules), `visual_cues` (for the video side), `few_shot_examples`, `negative_examples`, `open_questions_for_reviewer` and `review`.

- Write `rules/schema.json` that matches this structure, and validate all three files with `jsonschema` at load time.
- `status` is `draft` until I set it to `approved`. Model scripts refuse a draft unless `--allow-draft` is passed (smoke tests only).
- `few_shot_examples` and `negative_examples` carry `source_episode` (a recording name). Map it to the episode number through `episode_map.csv`, and drop any example whose episode is in the test fold. Examples whose `source_episode` isn't in `episode_map.csv` (expected: `Vignette_Sci_7` and the template's textbook examples) are never filtered. Print the list so I can confirm none of them is actually one of the 48 episodes under another name.
- These files replace the placeholder `CODEBOOK` in `config.py`.

### Gestures

There are no hand-coded gestures. The gesture rules are the `visual_cues` blocks inside the three rule JSONs, which I will vet. The detectors are validated by visual QA only (Stage G).

### Hi-Design class

**Ignore it for now.** Leave a stub `scripts/22_validate_hidesign.py` and the `is_hidesign` column, but build nothing else for it.

### Machine

Local NVIDIA GPU, shared with other jobs I run at the same time. I know the machine has 32 GB RAM, but that is probably system RAM, not GPU memory. **Before choosing any batch size or model setting, run `nvidia-smi` and report the GPU model and VRAM to me.** Qwen2.5-14B in 4-bit needs about 10–12 GB of VRAM for inference. LoRA training needs roughly 20 GB or more at batch size 4 with 1536-token prompts. With 16–24 GB, try batch size 1–2 with more gradient accumulation; under 16 GB, propose falling back to Qwen2.5-7B-Instruct for LoRA. Measure peak memory in the smoke test rather than trusting these estimates. Every heavy script needs `--bs`, `--device` and a `--max-gpu-mem` style limit, and must be resumable: cache per episode / per fold and skip finished work.

---

## Architecture

```
                  coding sheet (xlsx)                       videos (mp4)
                         │                                       │
                 [A] ingest + episode detection          [B] A/V alignment check
                         │                                       │
                    lines.parquet ◄────────── offsets ───────────┘
                         │                                       │
      ┌──────────────────┼───────────────────┐            [G] YOLO-pose + tracking
      │                  │                   │                   │
 [D] text mining   [C] rule JSONs (given)    folds (by video)   gesture detectors (rules/gestures.json)
      │            (draft → human review     │                   │
      │             → approved)              │            per-line video features
      └────────► prompts per LT ◄────────────┘                   │
                         │                                 [H] gesture mining
      [E] text models per LT:                           [G] visual_cues → rule features (incl. CON group rule)
          baselines · zero-shot+rules · few-shot+rules            │
          · RAG+rules · (+gesture text) · QLoRA          [G] video models per LT
                         │                                       │
                         └──────────► [I] fusion per LT ◄────────┘
                                         (+ temporal smoothing)
                                              │
                         [J] evaluation (CV)  (Hi-Design: parked)
                                              │
                                     [K] Streamlit dashboard
```

Everything is **per LT**: three rule files, three prompt variants, three RAG pools, three LoRA adapters, three video models, three fusion models.

### Repo layout

```
config.py                  # all paths, constants, model names, thresholds
lt/                        # importable package (move shared code from utils.py here)
  ingest.py  align.py  folds.py  rules.py  prompts.py  retrieval.py
  llm.py  baselines.py  mining_text.py
  video_pose.py  gestures.py  video_features.py  video_models.py  mining_video.py
  fusion.py  evaluate.py  report.py
scripts/                   # thin CLIs, numbered in run order
  00_ingest.py  01_build_dataset.py  01b_align_check.py
  02_mine_text.py  03_suggest_cues.py  03b_apply_review.py  03c_build_index.py
  04_run_baselines.py  05_run_prompting.py  06_lora_finetune.py  07_smoke_test.py
  10_pose_extract.py  11_gesture_events.py  12_qa_overlays.py  13_mine_video.py
  14_visual_evidence.py  15_video_features.py  16_train_video.py
  20_fusion.py  21_evaluate.py  22_validate_hidesign.py
rules/
  behaviourism.json  cognitivism.json  constructivism.json   # provided; text rules + visual_cues
  schema.json  gestures.json
  review/                  # xlsx review sheets for human checking
dashboard/app.py
work/                      # caches, preds, models (gitignored)
tests/                     # pytest: parsers, alignment math, leakage guards, prompt budget
```

---

## Stage A: Ingest

`scripts/00_ingest.py` → `work/lines.parquet` with these columns:
`line_id, episode_id, episode_name, episode_title, video_id, row_in_sheet, global_encoding, speaker, is_teacher, text, annotation, is_annotation, start, end, end_is_estimated, behaviourism, cognitivism, constructivism, label_coding_style` (+ the ignored code columns, prefixed `x_`).

Note: the existing `01_build_dataset.py` sorts by `start`. Change it to keep sheet order (see the out-of-order timestamps above).

- `is_teacher`: default Speaker1 = teacher. Allow per-episode overrides in `data/episode_map.csv` (`teacher_speaker` column).
- Strip coder annotations like `(writing on board)` into a separate `annotation` column. Keep them as features, because they are useful visual hints. Don't leave them inside `text` for the text model unless a config flag says so.
- The ingest report goes to `work/reports/ingest.md` and covers: episodes found and the detection method; lines and duration per episode; label prevalence per LT overall and per episode; co-occurrence matrix of the three LTs; run-length stats; timestamp anomalies (non-monotonic, duplicates, gaps > 60 s); unmapped videos.

## Stage B: Audio/video alignment check

The labels only transfer to video if the transcript timestamps line up with the video clock. Don't assume they do.

`scripts/01b_align_check.py`:
- Extract audio (ffmpeg). Run faster-whisper (`large-v3`, English, word timestamps) on three 5-minute windows per video (start / middle / end), not on the whole video.
- Fuzzy-match transcript lines to ASR segments (rapidfuzz, token_set_ratio ≥ 80). Then estimate a constant **offset** (median of matched differences) and a linear **drift** (slope).
- Write the suggested `offset_sec` to `work/align/suggested_offsets.csv`. Flag episodes with |offset| > 2 s, drift > 1 s per 10 min, or fewer than 10 matches.
- For manual checking: export 5 random 10-second clips per episode with the transcript line burned in as a subtitle (ffmpeg drawtext) to `work/align/clips/`. I'll eyeball them and confirm the offsets in `episode_map.csv`.

## Stage C: Rule JSONs → prompts (files provided, human-reviewed)

The three rule files already exist (see "LT template and the three rule JSONs" above). This stage turns them into prompts and keeps them in sync with my review.

### Prompt builder (`lt/prompts.py`)

From the approved JSON, build one prompt per target line. It contains:
1. The definition, core idea and **unit of coding**. The current `utils.make_prompt` says "1 = clearly present in the TARGET line". **That is wrong for this data**: coders label activity chunks, and student one-word answers carry the chunk's label. The instruction must say: decide whether the activity the TARGET line belongs to follows this theory.
2. The role of the instructor, then the inclusion criteria with cue phrases, the exclusion criteria, the boundary conditions, and the `global_encoding_guide` entry for this line's section.
3. The shared rules, especially SH-1 (teacher intention first) and SH-3/SH-4 (chunking). SH-7, BEH-X1 and BEH-EX/NEG notes that mention MK must be phrased by what the teacher does, not by the MK code (see the note at the top).
4. Few-shot examples (leakage-filtered), formatted the same way as the query: context before, TARGET, context after → label + why.
5. The line's global encoding section, the speaker, and ±`CONTEXT` lines.
6. Optionally, the gesture summary (Stage G).

Respect `MAX_PROMPT_TOKENS`. If the prompt is too long, drop items in this order: `method_table`, `subject_patterns`, weak-strength criteria, then few-shot examples (keep at least 2 per class), then context lines. Never drop the definition, the TARGET line or the answer instruction. Log what was dropped.

Raise `CONTEXT` to 5. The chunk-level labels need more surrounding lines than 3.

### The group rule for constructivism

It is already in `constructivism.json` as `CON-I1` (text) and `CON-V1` (video). **Don't hard-code it as an override.** It goes into the prompt as a criterion and into the video model as a feature. Stage H measures how often CON=1 actually holds when groups are present, so I can decide at review whether it stays "strong".

### Mined cue suggestions

`scripts/03_suggest_cues.py --label <LT>` adds candidate cue phrases from Stage D mining, plus 6 extra positive and 6 extra negative examples per LT taken from the ground truth. These are chosen by k-means for diversity, including hard negatives, and spread over at least 4 folds. They go to `rules/review/<LT>_suggestions.xlsx` with the columns `approve (y/n)`, `edit`, `comment`. **Never write them into the JSON automatically.**

### Review loop

`scripts/03b_apply_review.py` merges the approved rows from the xlsx into the JSON, bumps `version`, and sets the reviewer and date. Model scripts refuse a `draft` file unless `--allow-draft` is passed. Each prediction file records the rule-file version and hash it used.

### Leakage guards (write pytest tests for these)

- At prompt time, drop any `few_shot_examples` / `negative_examples` whose `source_episode` maps to a test-fold episode.
- RAG retrieves only from training-fold videos (already the case; keep the test).
- Mined cue phrases: for CV experiments, use **fold-specific** mining (train folds only) via `work/mining/text_<LT>_fold<k>.csv`. The all-data mining is used for human insight and the dashboard only. Run an ablation `rules_no_mined` to show how much mined cues contribute.

## Stage D: Text mining ("words that trigger BEH / COG / CON")

`scripts/02_mine_text.py`:
- Weighted log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008), for each LT, 1 vs 0, on unigrams to trigrams after light normalisation (lowercase, keep Indian-English forms like "na", "no?", "okay"), split by teacher vs student speech.
- Keep only n-grams that appear in **≥ 5 different episodes**, so one teacher's catchphrase isn't mistaken for a rule.
- Add question-type and speech-act features as interpretable counts: wh-questions, yes/no checks ("yes or no?", "okay?"), imperatives, praise words, evaluative feedback, "why/how" prompts, "discuss/group/partner/together", "remember/repeat/write down/test".
- Outputs: `work/mining/text_<LT>.csv` (n-gram, z-score, episode support, examples) and a bar chart per LT. The top items feed the cue-suggestion review sheet.

## Stage E: Text classifiers per LT

All configs write `work/preds/<LT>__<config>.csv` with `line_id, fold, y, p`, so one evaluator compares everything.

| config | what |
|---|---|
| `tfidf_lr` | TF-IDF (target ± 1 line) + logistic regression, class-balanced |
| `emb_lr` | bge-base embeddings of target + context → logistic regression |
| `zeroshot_rules` | Qwen, prompt built from the approved rule JSON by the Stage C prompt builder, no examples |
| `fewshot_rules` | + fixed few-shot examples from the JSON (leakage-filtered) |
| `rag_rules` | + K nearest positive and negative training lines per query (existing `retrieve`) |
| `rag_rules_gesture` | + a short text summary of the gesture events in the line's window (from Stage G; replaces the old COCO `yolo_text`) |
| `lora_rules` | QLoRA adapter per LT per fold, prompt = rules + context (no examples) |
| `lora_rules_gesture` | same + gesture summary |

- The prompt builder (`lt/prompts.py`) reads the rule JSON and enforces `MAX_PROMPT_TOKENS` using the drop order defined in Stage C. Log the trims.
- Include `global_encoding` and speaker role in the prompt.
- Model: `Qwen/Qwen2.5-14B-Instruct` in 4-bit NF4 (already in `config.py`).
- LoRA: keep the current 2-way cross-entropy on the "0"/"1" logits with mild class reweighting. Hold out one training video per fold as a small validation set, log the validation loss every N steps, keep the best adapter, and save the adapter + config + rule-file hash.
- Compute is heavy: 3 LTs × 6 folds = 18 adapters. Provide `--folds` and a `run_all.sh` that does fold 0 for all LTs first. **ASK ME** before launching the full 18.

## Smoke-test gate (run before full runs and before any YOLO work)

`scripts/07_smoke_test.py` must pass before full runs and before any YOLO work starts:
- Fold 0, 200 random lines per LT, every text config, plus a short LoRA run with `--limit_train 500` (about 16 optimizer steps at batch 4 × accumulation 8; log the loss per micro-batch so the trend is visible).
- Checks: rule JSONs validate; no leakage (assert); prompts render and stay within budget; every p is in [0,1] and not constant (sd > 0.01); the LoRA loss goes down; baselines produce sensible AUCs.
- Prints a **runtime projection** (seconds per line × total lines) for each config, so I know how long the full runs will take.
- Writes `work/reports/smoke.md`.

## Stage G: Video pipeline

### Pose extraction (`scripts/10_pose_extract.py`)

- `yolo11m-pose` (or `yolov8m-pose`) at `imgsz=1280` with tracking (`model.track(persist=True, tracker="bytetrack.yaml")`), at `VIDEO_FPS = 2`. Decode sequentially and skip frames; don't seek.
- Optionally, run a separate COCO detection pass at 0.5 fps for objects (book, laptop, cell phone, bottle, chair).
- Cache per video as `work/pose/<video_id>.parquet`, one row per person per frame: `t, track_id, box, conf, 17 keypoints (x,y,conf)`, coordinates normalised to [0,1].
- Shift times by the `offset_sec` from Stage B so video time = transcript time.

### Teacher identification

Heuristic: the track that is standing the largest share of the time and moves the most along the front of the room. Allow manual override via `data/teacher_roi.csv` (a frame time + click point per video), and show the chosen teacher in the QA overlays.

### Gesture vocabulary (`rules/gestures.json`)

Each gesture is defined by a keypoint rule with tunable thresholds and a minimum duration, and every detector reads its thresholds from this file.

| gesture | actor | detector idea |
|---|---|---|
| `standing` / `seated` | any | hip–knee–ankle geometry and torso/leg length ratio, not box aspect ratio |
| `hand_raised` | student | wrist above nose/shoulder by margin, ≥ 1 s |
| `pointing` | teacher | elbow angle > 150°, wrist far from torso, ≥ 0.5 s |
| `gesticulating` | teacher | wrist motion energy above per-video percentile |
| `facing_board` | teacher | standing at front, face keypoints low-confidence while shoulders visible, ≥ 3 s (proxy for writing on board) |
| `teacher_moving` | teacher | centroid speed above threshold |
| `teacher_circulating` | teacher | teacher within X of seated student clusters away from front |
| `student_standing` | student | non-teacher standing ≥ 2 s (answering / presenting) |
| `heads_down` | students | share of students with nose below shoulder line (writing/reading) |
| `facing_each_other` | students | shoulder-orientation vectors of neighbours pointing toward each other |
| `group_cluster` | students | DBSCAN on seated positions, min size 3, with orientation check, sustained ≥ 20 s |
| `whole_class_facing_front` | students | share of students oriented toward the front |
| `mass_movement` | students | many student tracks moving at once (forming groups, going outside); needed for `CON-V2` |
| `teacher_arm_extended_to_class` | teacher | arm raised toward the class, a weak proxy for showing an object (`COG-V1`). The COCO detector has no class for leaf, map or model, so the object itself can't be identified |

`CON-V6` (outdoor, manipulating materials) is **not** detectable with these detectors. Skip it in the video model and leave it for human coding.

Output: `work/gestures/<video_id>.parquet` (per-second gesture states) and an event list (`start, end, gesture, actor, confidence`).

### Visual QA (manual check)

`scripts/12_qa_overlays.py` renders 3 random 1-minute clips per episode with skeletons, track IDs, the teacher marker and active gesture labels drawn on the frame. It also renders a contact sheet per gesture with 20 random positive detections. I review these and tune `gestures.json`.

### Visual cues (the `visual_cues` block in each rule JSON)

The video rules live inside the same three files as the text rules, in `visual_cues`. Each cue has an id (`BEH-V1`, `COG-V3`, `CON-V1`…), a description, `detectable_from` (which gesture detectors it maps to), a direction (`supports` / `argues_against`), a strength and an origin. Implement each cue as a rule-hit feature built from the `gestures.json` detectors. Then Stage H attaches measured evidence (odds ratio + CI) to each cue in `rules/review/<LT>_visual_evidence.xlsx` for me to vet. Don't edit the JSON automatically.

The text in these files is also what fills the `gesture summary` in `rag_rules_gesture` prompts.

### Per-line video features (`scripts/15_video_features.py`)

For each transcript line, compute aggregates over two windows: the **line window** `[start − 1 s, end + 1 s]` and an **activity window** `±30 s`, because group work spans minutes. Aggregates: fraction of time each gesture is active, counts, max cluster count, teacher speed stats, student standing count, people visible, object presence, and rule-hit flags from each JSON's `visual_cues`.

### Video models, one per LT (`scripts/16_train_video.py --label <LT>`)

- `video_rules`: weighted sum of rule hits from the JSON (no training). This is the interpretable baseline.
- `video_lgbm`: LightGBM on per-line features, class-balanced, same folds, small trees (small data). Report SHAP.
- `video_seq` (optional, only if lgbm shows signal): a tiny 1D-CNN/GRU over the per-second gesture sequence in the ±30 s window.
- Labels = the line's transcript label. Lines with no video coverage are excluded and counted.
- Save predictions in the same `preds/` format so the evaluator handles them.

### G-opt: fine-tuning YOLO itself (only if I decide to annotate)

If teacher/student confusion or "board" detection turns out to be the bottleneck, set up a Label Studio export → YOLO dataset pipeline for about 300 frames with the classes `teacher, student, whiteboard`, and fine-tune `yolo11m`. Don't build this until I ask.

## Stage H: Video mining ("which gestures trigger BEH / COG / CON")

`scripts/13_mine_video.py`:
- For each gesture feature and each LT: prevalence when LT=1 vs LT=0, with an odds ratio and a **video-clustered bootstrap CI**. Episodes differ a lot (camera angle, class size), so resample whole episodes, not lines.
- Also compute within-episode comparisons (is the gesture more common in LT=1 lines than in LT=0 lines *of the same episode*), to remove between-classroom confounds.
- Report `P(CON=1 | group_cluster)` vs the base rate, explicitly, as the evidence for the group rule.
- Outputs: `work/mining/video_<LT>.csv` + plots, fed into `rules/review/<LT>_visual_evidence.xlsx`.

## Stage I: Fusion per LT

`scripts/20_fusion.py`:
- Stacker = logistic regression on `[logit p_text_best, logit p_video_best, rule-hit flags, global_encoding one-hot, is_teacher]`. It is trained only on **out-of-fold** predictions, nested by fold (for fold k, fit on the other folds' OOF preds).
- **Temporal smoothing** within each episode, because labels come in runs: compare (a) a rolling mean over ±2 lines and (b) a 2-state HMM per LT, with transition probabilities estimated on training folds. Report both, with and without smoothing.

## Stage J: Evaluation and validation

Extend the current `05_evaluate.py` into `lt/evaluate.py` + `scripts/21_evaluate.py`:
- Per LT × config: F1, precision, recall, Cohen's κ, ROC-AUC, **PR-AUC** (prevalence varies), F1 SD across folds, and **video-clustered bootstrap 95% CIs**.
- Thresholds are tuned on the other folds (keep the current logic).
- Per-episode κ distribution (a box plot), so I can see which classrooms fail.
- Segment-level metrics: merge runs into segments and score segment overlap, since the coders worked at activity level.
- Human inter-coder κ doesn't exist yet. Build `scripts/23_intercoder_kappa.py`: it takes two coders' sheets for the same episodes, aligns them by episode + row, and reports Cohen's κ per LT (line-level and segment-level) with a confusion table and the disagreeing lines. Once it exists, show it as the ceiling line in every comparison plot.
- Error analysis export: the 50 most confident false positives and false negatives per LT, as an xlsx with the line, context, gesture summary and which rules fired, for me to review.
- One markdown report, `work/reports/results.md`, with the ablation table: baselines → rules → few-shot → RAG → +gesture → LoRA → video → fusion → smoothing.

`scripts/22_validate_hidesign.py`: stub only for now (parked). When it's built later, it runs frozen models once on that class, and an assert must keep its data out of every training artefact.

## Stage K: Dashboard

`dashboard/app.py` (Streamlit, runs locally on the GPU machine):

- **Input**: a video file. Optionally I also upload its coding sheet; if I do, ground truth is shown alongside the predictions.
- **Transcription**: if no transcript is uploaded, extract the audio and transcribe it with my existing `transcribe.py` pipeline, which outputs `Global encoding | Speaker | Transcript | Time stamp`. Import it as a module and don't rewrite it. If it isn't importable, fall back to faster-whisper + pyannote diarization, producing the same table format.
- **Run**: pose → gestures → per-line features → text model per LT (default: the best config from the results) → video model → fusion → smoothing. Cache every step by file hash, and show progress.
- **Views**:
  - **Timeline**: three LT tracks (probability bands + thresholded segments), plus a gesture event track below them. Clicking a point seeks the video player there.
  - **Transcript table**: per-line p for each LT, with the triggering cue phrases highlighted and the rule IDs that fired shown as hover details.
  - **Video player** at the selected time, with an optional skeleton-overlay toggle using the cached render.
  - **Episode summary**: % of time per LT, number of transitions, longest CON (group-work) stretches.
  - **Insights tab**: text and video mining charts (trigger words and gestures per LT) from the training data.
- **Export**: an xlsx in the **same layout as my coding sheet**, with the three LT columns filled with predictions and an extra column of probabilities. That way coders can correct it in their usual tool.
- **Visual style**: bright, well-rounded palette with clear distinct colours for the three LTs; not muted. Avoid all of these: cream backgrounds, colored left borders on cards, everything wrapped in cards, three icon cards in a row, pills above headings, sparkle icons, pulsing dots, glows, fading sections on scroll, Instrument Serif, eyebrows overuse, dot separators between words, arrows on buttons.

---

## Config additions (`config.py`)

`EXCEL_PATH, SHEET_NAME, EPISODE_MAP, MAX_LINE_SEC=20, VIDEO_FPS=2, POSE_WEIGHTS="yolo11m-pose.pt", POSE_IMGSZ=1280, MAX_PROMPT_TOKENS=1536, K_PER_CLASS=4, LINE_PAD_SEC=1, ACTIVITY_WIN_SEC=30, N_FOLDS=6, SEED=42, RULES_DIR, HIDESIGN_IDS`.

Keep `N_FOLDS = 6` grouped by video. Exclude Hi-Design episodes before the folds are made.

## requirements.txt additions

`openpyxl, pyarrow, jsonschema, lightgbm, shap, rapidfuzz, faster-whisper, streamlit, plotly, pytest`. Also system `ffmpeg`. Pin versions once everything works.

---

## Milestones (stop and report after each)

| M | deliverable | acceptance check |
|---|---|---|
| M0 | `nvidia-smi` report; ingest + episode detection + ingest report | episode count = 48; label-coding style per episode; prevalence table; anomalies listed; **I confirm episode mapping** |
| M1 | alignment check | offsets per episode; subtitle clips exported; **I confirm offsets** |
| M2 | rule JSONs load + validate, prompt builder, text mining + cue-suggestion sheets | every example's `source_episode` maps to an episode; leakage tests pass; 3 rendered sample prompts per LT shown to me; **I approve the 3 JSONs** |
| M3 | baselines + prompting configs + LoRA script with fixes; smoke test passes | `smoke.md` green, runtime projection shown; **I approve the full run** |
| M4 | full text runs (fold 0 all LTs first, then all folds) + evaluation | `results.md` ablation table with CIs |
| M5 | pose extraction + gesture detectors + QA overlays | **I review overlays and tune `gestures.json`** |
| M6 | video mining + visual-cue evidence sheets (incl. CON group rule) + video models | **I vet the visual_cues**; video results added to the table |
| M7 | fusion + smoothing + inter-coder kappa script | final table |
| M8 | dashboard | end-to-end on one held-out video in ≤ 1 click after upload |

## Working rules for you (Claude Code)

- Don't invent data, label meanings or thresholds and present them as facts. Anything guessed goes in `config.py` or a JSON file with a `# GUESS - tune` note.
- Every number in a report comes from code that ran. Don't hand-type results.
- Use the same `fold` column everywhere. Write tests that fail on any leakage path: few-shot examples, RAG pool, mined cues, stacker training, Hi-Design.
- Keep scripts resumable and idempotent. Log to `work/logs/`.
- Ask me rather than guess about: episode markers that don't fit the expected pattern, episode name ↔ number mapping, which speaker is the teacher when Speaker1 isn't, and anything in the rule JSONs' `open_questions_for_reviewer` that blocks you.
