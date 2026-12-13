"""Stage B (M1): audio/video alignment check.

  python scripts/01b_align_check.py                    # all episodes: ASR windows, offsets, subtitle clips
  python scripts/01b_align_check.py --episodes 1 2     # some episodes
  python scripts/01b_align_check.py --no_clips         # offsets only
  python scripts/01b_align_check.py --clips_only --offset_source map   # re-render clips with episode_map offsets

Outputs: work/align/suggested_offsets.csv, work/align/matches/<video>.csv, work/align/clips/*.mp4,
work/reports/align.md. Convention: video_time = transcript_time + offset_sec.
It NEVER edits data/episode_map.csv: copy the offsets you confirm into its offset_sec column yourself.
ASR results are cached per video (work/align/asr/<video>.json), so reruns are cheap.
"""
import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

import config as C
from lt import align as A
from lt import progress
from lt.ingest import load_episode_map
from lt.report import md_table
from lt.video_io import VideoWriter, frames, probe, put_text_block

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, nargs="*")
ap.add_argument("--no_clips", action="store_true")
ap.add_argument("--clips_only", action="store_true")
ap.add_argument("--offset_source", choices=["suggested", "map"], default="suggested",
                help="offset used to place subtitles in the clips")
ap.add_argument("--asr_model", default=C.ASR_MODEL)
ap.add_argument("--device", default="cuda")
ap.add_argument("--compute_type", default="float16", help="float16 on GPU, int8 on CPU")
ap.add_argument("--asr_json", default="", help="dir with precomputed <video>.json ASR segments (tests)")
ap.add_argument("--margin", type=float, default=C.ALIGN_MATCH_MARGIN,
                help="a line is matched only with ASR from its own window, +- this many s")
ap.add_argument("--clip_fps", type=int, default=10)
a = ap.parse_args()

for d in ("asr", "matches", "clips"):
    (C.ALIGN_DIR / d).mkdir(parents=True, exist_ok=True)
C.REPORTS.mkdir(parents=True, exist_ok=True)
lines = pd.read_parquet(C.LINES_PARQUET)
lines = lines[~lines.is_annotation]
emap = load_episode_map(C.EPISODE_MAP)
emap = emap[~emap.is_hidesign]
if a.episodes:
    emap = emap[emap.episode_id.isin(a.episodes)]

model = None


def asr_for(video, vid, dur):
    global model
    cache = C.ALIGN_DIR / "asr" / f"{vid}.json"
    if a.asr_json:
        return json.loads((Path(a.asr_json) / f"{vid}.json").read_text())
    meta = dict(model=a.asr_model, win=C.ALIGN_WINDOW_SEC, n=C.ALIGN_N_WINDOWS, decode=C.ASR_DECODE)
    if cache.exists():
        c = json.loads(cache.read_text())
        if isinstance(c, dict) and c.get("meta") == meta:        # old list-format caches / other settings: redo
            return c["segments"]
    if model is None:
        from faster_whisper import WhisperModel
        print(f"loading faster-whisper {a.asr_model} on {a.device} ({a.compute_type})", flush=True)
        from lt.video_io import whisper_cuda_dlls
        whisper_cuda_dlls()
        model = WhisperModel(a.asr_model, device=a.device, compute_type=a.compute_type)
    with tempfile.TemporaryDirectory() as td:
        segs = A.transcribe_windows(model, video, A.windows(dur, C.ALIGN_WINDOW_SEC, C.ALIGN_N_WINDOWS), Path(td))
    cache.write_text(json.dumps(dict(meta=meta, segments=segs)))
    return segs


prev = C.ALIGN_DIR / "suggested_offsets.csv"
old = pd.read_csv(prev) if prev.exists() else pd.DataFrame()


def _save(rows):
    """Merge this run's rows into suggested_offsets.csv (rows of episodes not in this run are kept)."""
    R = pd.DataFrame(rows)
    if len(old) and "episode_id" in old:
        R = pd.concat([old[~old.episode_id.isin(R.episode_id)], R])
    R = R.sort_values("episode_id")
    tmp = prev.with_suffix(".tmp")
    R.to_csv(tmp, index=False)
    tmp.replace(prev)
    return R
rows = []
t0 = time.time()
for i, e in enumerate(emap.itertuples()):
    video = C.VIDEO_DIR / e.video_file
    vid = Path(e.video_file).stem
    if not video.exists():
        print(f"episode {e.episode_id}: video {video} not found, skipped")
        rows.append(dict(episode_id=e.episode_id, video_id=vid, flags="video missing"))
        continue
    dur = probe(video)["duration"]
    L = lines[lines.episode_id == e.episode_id]
    if a.clips_only and len(old) and (old.episode_id == e.episode_id).any():
        r = old[old.episode_id == e.episode_id].iloc[0].to_dict()
    else:
        wins = A.windows(dur, C.ALIGN_WINDOW_SEC, C.ALIGN_N_WINDOWS)
        segs = asr_for(video, vid, dur)
        near = pd.Series(False, index=L.index)
        for s, d in wins:
            near |= (L.start >= s - a.margin) & (L.start <= s + d + a.margin)
        m = A.match_windowed(L, segs, wins, a.margin, C.ALIGN_MIN_RATIO, C.ALIGN_MIN_WORDS)
        m.to_csv(C.ALIGN_DIR / "matches" / f"{vid}.csv", index=False)
        r = dict(episode_id=e.episode_id, video_id=vid, video_sec=round(dur, 1), n_lines_checked=int(near.sum()),
                 asr_segments=len(segs), **A.fit_offset(m))
        r["flags"] = A.flags(r, C.ALIGN_FLAG_OFFSET, C.ALIGN_FLAG_DRIFT, C.ALIGN_MIN_MATCHES)
    r["map_offset_sec"] = float(e.offset_sec)
    rows.append(r)
    print(f"episode {e.episode_id:>3} {vid}: offset {r.get('offset_sec', float('nan')):+.2f}s drift "
          f"{r.get('drift_sec_per_10min', float('nan')):+.2f}s/10min inliers {r.get('n_inliers', 0)}"
          f"/{r.get('n_matches', 0)} {r.get('flags', '')}", flush=True)

    if not a.no_clips and len(L):
        off = r.get("offset_sec") if a.offset_source == "suggested" else float(e.offset_sec)
        off = 0.0 if off is None or off != off else float(off)
        rng = random.Random(f"{C.SEED}-{e.episode_id}")
        cand = L[(L.text.str.split().str.len() >= 3) & L.start.notna()]
        for k, ln in enumerate(rng.sample(list(cand.itertuples()), min(C.ALIGN_N_CLIPS, len(cand)))):
            s = max(float(ln.start) + off - 1.0, 0.0)
            if s >= dur:
                continue
            out = C.ALIGN_DIR / "clips" / f"ep{e.episode_id:02d}_{k}_{int(ln.start)}s_off{off:+.1f}.mp4"
            if out.exists():                                  # same line, same offset: already rendered
                continue
            w = None
            for t, fr in frames(video, a.clip_fps, start=s, end=min(s + 10, dur), max_w=960):
                if w is None:
                    w = VideoWriter(out, fr.shape[1], fr.shape[0], a.clip_fps, audio_from=(video, s, 10.0))
                fr = fr.copy()
                put_text_block(fr, [f"episode {e.episode_id}  video {t:7.1f}s  transcript {t - off:7.1f}s  "
                                    f"offset {off:+.1f}s", A.active_line(L, t - off)],
                               org=(12, fr.shape[0] - 80), scale=0.55, max_chars=95)
                w.write(fr)
            if w:
                w.close()
    _save(rows)                                              # after every episode: a crash loses nothing
    progress.write("align", stage="align", done=i + 1, total=len(emap),
                   eta=progress.fmt_eta((time.time() - t0) / (i + 1) * (len(emap) - i - 1)))

R = _save(rows)
cols = [c for c in ["episode_id", "video_id", "offset_sec", "drift_sec_per_10min", "n_inliers", "n_matches",
                    "mad", "map_offset_sec", "flags"] if c in R.columns]
n_flag = int((R.get("flags", pd.Series(dtype=str)).fillna("") != "").sum())
rep = ["# A/V alignment check", "",
       f"Convention: video_time = transcript_time + offset_sec. ASR: faster-whisper {a.asr_model} on "
       f"{C.ALIGN_N_WINDOWS} windows of {C.ALIGN_WINDOW_SEC}s spread over the video; each line matched only with ASR from "
       f"its own window (+-{a.margin:g}s). Match: rapidfuzz token_set_ratio >= {C.ALIGN_MIN_RATIO}, "
       f"lines with >= {C.ALIGN_MIN_WORDS} words. Offset = median of inlier differences; drift = Theil-Sen slope.",
       f"Flags: |offset| > {C.ALIGN_FLAG_OFFSET}s, drift > {C.ALIGN_FLAG_DRIFT}s/10min, < {C.ALIGN_MIN_MATCHES} matches. "
       f"**{n_flag} of {len(R)} episodes flagged.**", "",
       "Next: watch work/align/clips/ (subtitle = transcript line placed with the offset), then copy the offsets "
       "you confirm into data/episode_map.csv offset_sec. This script never edits that file.", "",
       md_table(R[cols])]
(C.REPORTS / "align.md").write_text("\n".join(rep), encoding="utf-8")
print(f"\n{prev}\n{C.REPORTS / 'align.md'}  ({n_flag} flagged)")
