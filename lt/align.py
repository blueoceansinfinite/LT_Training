"""Stage B: does the transcript clock match the video clock?

Convention used everywhere: video_time = transcript_time + offset_sec.

ASR (faster-whisper) runs on three short windows per video. Transcript lines are fuzzy-matched to ASR units
(rapidfuzz token_set_ratio), then offset = median(asr_t - line_t) after outlier removal, drift = Theil-Sen slope.
"""
import re

import numpy as np
import pandas as pd

import config as C

_W = re.compile(r"[a-z0-9']+")


def norm(s):
    return " ".join(_W.findall((s or "").lower()))


def windows(duration, win=300.0, n=3):
    """n windows [(start, dur)] spread evenly from the start to the end of the video (first starts at 0, last ends at
    the end); one window covering everything when the video is short."""
    if duration <= win * n:
        return [(0.0, float(duration))]
    return [(float(s), float(win)) for s in np.linspace(0.0, duration - win, n)]


def asr_units(segments, pause=0.6):
    """Split ASR segments at pauses >= `pause` s using word timestamps -> units closer to sheet lines.
    segments: [{start, end, text, words: [{start, end, word}]}] (times in video seconds)."""
    out = []
    for s in segments:
        words = s.get("words") or []
        if not words:
            out.append(dict(start=s["start"], end=s["end"], text=s["text"], words=[]))
            continue
        cur = [words[0]]
        for w in words[1:]:
            if w["start"] - cur[-1]["end"] >= pause:
                out.append(_unit(cur))
                cur = []
            cur.append(w)
        out.append(_unit(cur))
    return out


def _unit(ws):
    return dict(start=float(ws[0]["start"]), end=float(ws[-1]["end"]), text=" ".join(w["word"].strip() for w in ws),
                words=ws)


def match_lines(lines, units, min_ratio=80, min_words=4):
    """lines: DataFrame with line_id, start (transcript s), text. units: asr_units(...).
    Each transcript line with >= min_words words is compared with every ASR unit; the best unit is kept when
    token_set_ratio >= min_ratio. The match time is refined to the first word of the unit that equals the line's
    first word (else the unit start). Returns DataFrame line_id, line_t, asr_t, score, diff."""
    from rapidfuzz import fuzz, process
    U = [norm(u["text"]) for u in units]
    keep = [i for i, u in enumerate(U) if len(u.split()) >= 2]
    if not keep:
        return pd.DataFrame(columns=["line_id", "line_t", "asr_t", "score", "diff"])
    choices = [U[i] for i in keep]
    rows = []
    for r in lines.itertuples():
        t = norm(r.text)
        if len(t.split()) < min_words or r.start != r.start:
            continue
        best = process.extractOne(t, choices, scorer=fuzz.token_set_ratio, score_cutoff=min_ratio)
        if best is None:
            continue
        u = units[keep[best[2]]]
        first = t.split()[0]
        at = u["start"]
        for w in u["words"][: max(1, len(u["words"]) // 2 + 1)]:
            if norm(w["word"]) == first:
                at = float(w["start"])
                break
        rows.append(dict(line_id=r.line_id, line_t=float(r.start), asr_t=float(at), score=float(best[1])))
    m = pd.DataFrame(rows, columns=["line_id", "line_t", "asr_t", "score"])
    m["diff"] = m.asr_t - m.line_t
    return m


def fit_offset(m, mad_k=3.0, min_band=3.0):
    """Robust offset/drift from matches. Outliers (repeated phrases matched to the wrong place) are removed with
    a median +- max(mad_k * MAD, min_band) band. drift = Theil-Sen slope of diff vs line time, in s per 10 min."""
    if len(m) == 0:
        return dict(offset_sec=np.nan, drift_sec_per_10min=np.nan, n_matches=0, n_inliers=0, mad=np.nan)
    d = m["diff"].to_numpy(dtype=float)
    med = np.median(d)
    mad = np.median(np.abs(d - med)) * 1.4826
    ok = np.abs(d - med) <= max(mad_k * mad, min_band)
    di, ti = d[ok], m.line_t.to_numpy(dtype=float)[ok]
    off = float(np.median(di))
    drift = np.nan
    if len(di) >= 5 and np.ptp(ti) > 60:
        from scipy.stats import theilslopes
        drift = float(theilslopes(di, ti)[0] * 600)
    return dict(offset_sec=off, drift_sec_per_10min=drift, n_matches=int(len(d)), n_inliers=int(ok.sum()),
                mad=float(np.median(np.abs(di - off)) * 1.4826) if len(di) else np.nan)


def flags(r, max_offset=2.0, max_drift=1.0, min_matches=10):
    f = []
    if not r["n_inliers"] or r["n_inliers"] < min_matches:
        f.append(f"few matches ({r['n_inliers']})")
    if r["offset_sec"] == r["offset_sec"] and abs(r["offset_sec"]) > max_offset:
        f.append(f"|offset| {r['offset_sec']:.1f}s > {max_offset}s")
    if r["drift_sec_per_10min"] == r["drift_sec_per_10min"] and abs(r["drift_sec_per_10min"]) > max_drift:
        f.append(f"drift {r['drift_sec_per_10min']:.2f}s/10min > {max_drift}")
    return "; ".join(f)


def match_windowed(lines, segments, wins, margin=60.0, min_ratio=80, min_words=4):
    """match_lines window by window: a line is compared only with ASR units from the window it falls in
    (line start within [s - margin, s + d + margin]). Without this, sparse ASR in one window lets lines from another
    part of the lesson match the same few phrases and the offset becomes hundreds of seconds (lesson 46).
    A line near two windows keeps its best-scoring match."""
    units = asr_units(segments)
    parts = []
    for s, d in wins:
        U = [u for u in units if s - 1e-6 <= u["start"] <= s + d + 1e-6]
        L = lines[(lines.start >= s - margin) & (lines.start <= s + d + margin)]
        if U and len(L):
            p = match_lines(L, U, min_ratio, min_words)
            if len(p):                                   # empty parts are object dtype and would poison concat
                parts.append(p)
    if not parts:
        return pd.DataFrame(columns=["line_id", "line_t", "asr_t", "score", "diff"])
    m = pd.concat(parts, ignore_index=True).astype(dict(line_t=float, asr_t=float, score=float, diff=float))
    m = m.sort_values("score", ascending=False).drop_duplicates("line_id").sort_values("line_t")
    return m.reset_index(drop=True)


def transcribe_windows(model, video, wins, tmp_dir):
    """faster-whisper on each (start, dur) window -> segments in video time (with word timestamps)."""
    from lt.video_io import extract_audio, read_wav
    segs = []
    for k, (s, d) in enumerate(wins):
        wav = extract_audio(video, tmp_dir / f"w{k}.wav", s, d)
        it, _ = model.transcribe(read_wav(wav), word_timestamps=True, **C.ASR_DECODE)
        for g in it:
            segs.append(dict(start=s + g.start, end=s + g.end, text=g.text,
                             words=[dict(start=s + w.start, end=s + w.end, word=w.word) for w in (g.words or [])]))
        wav.unlink(missing_ok=True)
    return segs


def active_line(lines, t_tr):
    """Text of the transcript line active at transcript time t_tr (start <= t < end), or ''."""
    m = (lines.start <= t_tr) & (t_tr < lines.end)
    if not m.any():
        return ""
    r = lines[m].iloc[-1]
    return f"{r.speaker}: {r.text}"
