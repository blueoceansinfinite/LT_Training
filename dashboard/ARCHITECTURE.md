# LT detection dashboard: architecture

Local web app on the GPU machine. A FastAPI backend serves JSON, video and Server-Sent Events. A prebuilt React page
(`dashboard/web/dist`, committed) draws it. The old Streamlit app (`dashboard/app.py`) is kept until the new one is
verified on the GPU box.

Start: `python dashboard/server.py` → http://127.0.0.1:8501 (`--demo` for a synthetic lesson, `--host`, `--port`).

## 1. System context

```mermaid
flowchart LR
    U([Reviewer / researcher]) --> B[Browser: React page]
    B -- "REST /api/*  (JSON)" --> S[FastAPI server.py]
    B -- "SSE /api/jobs/id/stream" --> S
    B -- "video range requests" --> S
    S --> V[views.py<br/>pure functions → JSON]
    S --> SV[saved.py<br/>result persistence]
    S --> I[lt.infer<br/>run, cv_results, cache, bundles, export]
    S --> X[lt.extra<br/>teach-the-model lessons]
    S --> Q[lt.qa + lt.video_pose<br/>overlay rendering]
    S -- subprocess --> T[scripts/17_train_final.py<br/>retrain]
    I --> W[(work/infer/hash/...)]
    SV --> W
    X --> L[(work/ added lessons)]
    V --> M[(work/mining/*.csv)]
    S --> D[(video folder + infer/uploads)]
```

Design rules:
- **Server computes, page draws.** Every number on screen comes from `views.py` (tested in
  `tests/test_dashboard_server.py`) or the mining CSVs. The browser never computes codes; the server re-derives labels
  for teaching from the request (`_labels`).
- **One GPU job at a time.** `State.gpu_lock` guards Run and Retrain (HTTP 409 if busy). Overlay rendering takes no lock.
- **Results live in memory** (`State.results`, keyed by a 12-char id) plus disk (`saved.py`, `infer` cache), so a
  restart loses only the ids. Opening a lesson again takes seconds.

## 2. Backend modules

| Module | Role |
|---|---|
| [server.py](server.py) | FastAPI app, `State`, `Job` (event list + lock), `_start` (worker thread + GPU lock), upload handling, path sandboxing (`_inside`, `_video_path`), static mount of `web/dist`, CLI |
| [views.py](views.py) | Pure functions: `result_payload`, `summary`, `segments`, `minute_strip`, `activities`, `review_items`, `lines_payload`, `events_payload`, `highlight_spans`, `warnings`, `meta_payload`, `insights`, `labels_summary`, `agreement_rows`, `prediction_spans`. Display rules `MIN_ACTIVITY_SEC`, `BORDER`, `BORDER_SHARE`, `AGREE` are marked `GUESS - tune` |
| [saved.py](saved.py) | Saves/loads a result to `work/infer/<hash>/dashboard/{lines,seconds,events}.parquet` + `info.json` (info and run settings) |
| [demo.py](demo.py) | `--demo`: redirects data folders to `work/demo/`, makes two synthetic lessons (`demo_new_lesson.mp4` behaves like a new Run, `demo_episode.mp4` like a coded episode), refuses Retrain |
| [app.py](app.py) | Legacy Streamlit version (`streamlit run dashboard/app.py`) |

External code the backend calls: `lt.infer` (`run`, `cv_results`, `episode_for_video`, `cache_dir`, `video_hash`,
`load_bundle`, `export_xlsx`), `lt.extra` (`normalise_spans`, `spans_to_labels`, `save_lesson`, `list_lessons`,
`remove_lesson`, `agreement`), `lt.qa` / `lt.video_pose` (overlay), `scripts/17_train_final.py` (retrain).

## 3. API surface

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | demo flag, video dir, labels/short names, devices (`cuda:0`, `cpu`), default teacher speaker |
| `GET /api/videos` | video list from the video folder + uploads, with episode number and uploaded flag |
| `GET /api/videos/status` | which videos already have a saved result and when they were last run (hashes memoised by path/size/mtime) |
| `POST /api/upload/video`, `/api/upload/sheet` | chunked upload to `work/infer/uploads` (`.mp4 .m4v .mov .mkv .avi`; coding sheet `.xlsx`); identical re-upload keeps the file so its cache hash stays valid |
| `POST /api/run` | start a Run job: video, optional coding sheet, offset, teacher speaker, device, `use_cv` |
| `POST /api/open` | open a lesson without re-running: coded episode → cross-validated predictions, otherwise the saved result |
| `GET /api/jobs/{id}/stream` | SSE: `progress` (step, frac, msg), `log`, `done` (result id), `error` (message, trace) |
| `GET /api/results/{id}` | full lesson payload for the page |
| `GET /api/results/{id}/video[?overlay=1]` | the video, or the skeleton-overlay video |
| `POST /api/results/{id}/overlay` | render the overlay once per lesson (job; not in the cross-validation view) |
| `GET /api/results/{id}/export` | `.xlsx` in coding-sheet layout: one row per line, 0/1 per theory plus probabilities |
| `GET /api/insights` | trigger phrases and gestures from mining CSVs |
| `POST /api/teach/parse` | read an uploaded spans file (xlsx/csv) into columns and rows |
| `GET /api/results/{id}/teach/predicted-spans` | the model's predicted segments as editable rows (mm:ss video time) |
| `POST /api/results/{id}/teach/preview` | codes a body would give: lines and % time per theory |
| `POST /api/results/{id}/teach/add` | save the lesson as training data; returns agreement before learning |
| `GET /api/lessons`, `DELETE /api/lessons/{key}` | list / remove added lessons (flag `in_model`) |
| `POST /api/retrain` | job: runs `scripts/17_train_final.py` (adds `--allow-draft` if a rule file is a draft), streams its output |

## 4. Run sequence

```mermaid
sequenceDiagram
    participant P as Page
    participant S as server.py
    participant J as Worker thread
    participant I as lt.infer
    P->>S: POST /api/run
    S->>S: gpu_lock (409 if busy)
    S-->>P: {job}
    P->>S: GET /api/jobs/{job}/stream
    S->>J: start
    J->>I: run(video, sheet, offset, teacher, device, progress, log)
    I-->>J: (df, S, ev, info)
    J->>J: saved.save, State.results[rid]
    S-->>P: SSE progress / log ...
    S-->>P: SSE done {rid}
    P->>S: GET /api/results/{rid}
    S-->>P: result_payload (views.py)
    P->>S: GET /api/results/{rid}/video
```

## 5. Result payload (what the page receives)

`views.result_payload` returns: video name, offset, duration, `cv_episode`, `has_truth`, `has_video_track`, `can_teach`,
`can_overlay`, run `meta` (transcript source, teacher speaker, per-theory config: text/video, threshold and its
source, rules status, extra lessons), `warnings` (draft rules, optimistic thresholds), `speakers`, per-line rows
(probabilities, thresholds, predictions, human codes, rule cues, highlight spans, gestures), predicted and human
`segments`, gesture `events` in transcript time, per-theory `summary`, `con_longest`, per-minute `minutes`, median
`thresholds`, `activities`, `review` items and the display `rules` constants.

## 6. Frontend

React + TypeScript + Vite. Sources in `dashboard/web/src`; after edits run `npm run build` and commit `dist/`.

```mermaid
flowchart TB
    App --> Rail
    App --> LessonsPage
    App --> Workspace
    App --> ReviewPage
    App --> InsightsView
    App --> Drawer
    Workspace --> VideoPlayer
    Workspace --> NowLine
    Workspace --> Timeline
    Workspace --> Activities
    Workspace --> TranscriptList
    Workspace --> SummaryBlock
    ReviewPage --> CodesPanel
    ReviewPage --> SpanEditor
    ReviewPage --> AddedLessons
    Drawer --> LineDetail
    Drawer --> SegmentDetail
    Drawer --> AboutRun
    subgraph State [store.tsx: context]
      direction LR
      res; page; t; drawer; run; recent; decisions
    end
```

Files: `api.ts` (typed client, `upload` with progress, `follow` for SSE), `store.tsx` (state and navigation),
`types.ts`, `fmt.ts`, `components/{Frame,Lessons,Lesson,Timeline,Summary,Review,Teach,Insights,Drawer,ui}.tsx`,
`styles.css`.

State and navigation (`store.tsx`):
- Pages: `lessons`, `workspace`, `review`, `insights`.
- The address hash keeps page, lesson (`video`), mode (`cv`) and playhead (`t`): reload, back/forward and shared links
  return to the same moment (`#/workspace?video=...&cv=1&t=123`).
- One playhead `t` (transcript time) shared by video, timeline, transcript and line card. Seeking converts with the
  offset (video time = transcript time + offset).
- Run state (progress, log, error) lives in the store, so a run continues while you browse.
- Recent lessons (last 6) in memory; review decisions in `localStorage`, key `lt-review:<video>:<cv|final>`.

## 7. Features

### Lessons page
- Video list from the video folder and uploads; filter by name; episode number; uploaded marker.
- Status per video: processed or not, last run time.
- **Open** (one click): coded episodes open cross-validated predictions by default; any processed video opens its saved
  result. A coded episode can also be opened as a final-model result.
- **Upload video** with progress.
- **Run settings** for a video: optional coding sheet upload (.xlsx), A/V offset in ±0.5 s steps, teacher speaker
  (default `Speaker1`), device (`cuda:0` / `cpu`), use cross-validated predictions.
- **Run progress and log**: step, fraction, message, streamed log; error box with trace; the run keeps going when you
  switch pages.
- Skeleton loaders, error boxes for server not answering, list unreadable, upload failed, lesson cannot be opened.

### Lesson workspace
- **Video player** driving the shared playhead; **skeleton overlay** toggle (rendered once per lesson, cached).
- **This moment** card: line at the playhead with its evidence, previous/next line (J/K).
- **Lesson timeline**: overview bar with drag-to-zoom, reset zoom, per-theory tracks with predicted segments (and coder
  segments when the lesson has codes), gesture rows for teacher and students, keyboard (arrows 5 s, Shift 1 min).
- **Activities** (chapters): maximal runs of the same predicted theory set; runs under 30 s fold into the activity
  before them and are listed as brief changes. Per activity: theory chips, mean probability, borderline share,
  clear/borderline confidence, cue words, top gestures, coder share and agreement for coded lessons, match flag.
- **Transcript**: search (text, speaker, rule id), line filter, theory selector, probability bars with threshold ticks,
  rule-cue highlights, coder marks, gesture tags.
- **Summary** (below the workspace): % of lesson time per theory (and coder %, kappa, F1 when coded), segments,
  transitions, longest stretch; predicted vs coder share; where each theory sits; **longest group-work stretches**
  (constructivism) with jump-to-time.
- **Minute strip**: dominant theory per minute from mean probability against that theory's median threshold.
- **Drawer** (side panel): *Line detail* (probabilities, human code, rule cues, nearby gestures, step through lines),
  *Segment detail* (rule cues, gestures and lines in a stretch, jump to start), *About this run* (transcript source,
  teacher, offset, per-theory text/video use, threshold and source, rule status, video config, extra lessons).
- **Issues popover**: draft rule files and optimistic thresholds ("check before trusting").
- **Export** the predictions as `.xlsx` in coding-sheet layout.
- Keyboard: Space play/pause, J/K lines, `[` `]` activities (ignored while typing); R in Review.

### Review page
- Queue of what deserves a human look: **borderline** theories, **brief** changes, and (coded episodes) **disagreements**.
- Per item: clip (seek, play) beside the question and answer buttons; evidence panel ("what the model saw": mean
  probability in the activity, cues, gestures) with a link back to the workspace.
- Decisions: keep (model is right), set the activity's theories, make a brief change follow its surroundings; on coded
  episodes only notes (model / coder / unsure), nothing is trained. Stored locally, clearable, **Download notes**.
- **Codes for training**: the decisions become per-line codes (predictions, changed where the reviewer said so), with a
  preview and coverage confirmation, then **Add this lesson to the training data**. Not available on the 48 coded
  episodes (already in training).
- **Span editor** (advanced): codes from typed or uploaded time spans (Start/End `mm:ss`, Theory, combinations such as
  "A + B"), start from the model's predictions, or use the uploaded coding sheet.
- **Added lessons**: list with lines, label source, in-model flag, agreement (kappa/F1) before the model learned it,
  remove, and **Retrain** (runs `scripts/17_train_final.py`: video model, fusion and smoothing on 48 episodes plus the
  added lessons; streams the log; refused in demo mode).

### Insights page
- Across the 48 coded episodes: per theory, **trigger phrases** (z-score bars) and **gestures** (odds ratio with 95%
  interval). Shows how to run the mining step when its CSVs are missing.

### Cross-cutting
- Warnings on draft rules and optimistic thresholds; About this run.
- Accessibility labels on charts and controls; keyboard navigation.
- Safe paths: videos only from the video folder or uploads; coding sheet only from uploads; lesson keys alphanumeric.
- Demo mode with a banner, synthetic data only.

## 8. Data on disk

| Path | Content |
|---|---|
| `work/infer/<video hash>/` | infer's per-video cache (`overlay.mp4`, `persons.parquet`, `pose/`) |
| `work/infer/<hash>/dashboard/` | `lines.parquet`, `seconds.parquet`, `events.parquet`, `info.json` |
| `work/infer/uploads/` | uploaded videos and coding sheets |
| `work/mining/` | `text_<lab>.csv`, `video_<lab>.csv` for Insights |
| added lessons (`lt.extra`) | lessons the Review page added, used by Retrain |
| final models (`C.FINAL_DIR`) | bundles read for `in_model` and rule status |
| `work/demo/` | everything in `--demo` mode |

## 9. Known limits (from the code)
- Results are in memory only; after a server restart the old result id returns 404 and the lesson must be reopened.
- The cross-validation view has no overlay and no teaching.
- Only one Run or Retrain at a time.
- Review thresholds (`MIN_ACTIVITY_SEC`, `BORDER`, `BORDER_SHARE`, `AGREE`) are guesses awaiting tuning.
