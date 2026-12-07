"""Pure functions that turn an inference result (df, S, ev, info) into the JSON the dashboard draws.

Every number the page shows is computed here (or read from the mining CSVs), never in the browser, so it can be
tested. The rules are the ones the Streamlit app used (dashboard/app.py): same segments, same % of lesson time,
same transitions, same "longest stretch", same mining filters.
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config as C


def _num(v, nd=None):
    """float or None (JSON has no NaN)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd) if nd is not None else f


def _str(v):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def prepared(df):
    """Same start/end handling as the Streamlit app: end defaults to start + 5 s."""
    df = df.copy()
    df["start"] = df.start.astype(float)
    df["end"] = df.end.fillna(df.start + 5).astype(float)
    return df


def has_truth(df):
    return all(lab in df and df[lab].notna().any() for lab in C.LABELS)


def segments(df, col):
    """Runs of consecutive lines with col > 0 -> [(start of first line, end of last line)], in sheet order."""
    if col not in df:
        return []
    v = df[col].fillna(0).to_numpy() > 0
    out, s = [], None
    for i, on in enumerate(np.r_[v, False]):
        if on and s is None:
            s = i
        elif not on and s is not None:
            out.append((float(df.start.iloc[s]), float(df.end.iloc[i - 1])))
            s = None
    return out


def summary(df):
    """Per theory: % of lesson time predicted (and coded), segments, on/off transitions, longest stretch (s)."""
    dur = (df.end - df.start).clip(lower=0)
    total = max(float(dur.sum()), 1e-9)
    truth = has_truth(df)
    out = {}
    for lab in C.LABELS:
        pr = df[f"pred_{lab}"].fillna(0).to_numpy() > 0
        segs = segments(df, f"pred_{lab}")
        r = dict(pct_time=100 * float(dur[pr].sum()) / total, segments=len(segs),
                 transitions=int(np.abs(np.diff(pr.astype(int))).sum()),
                 longest_sec=max([b - a for a, b in segs], default=0.0),
                 lines_predicted=int(pr.sum()), lines=len(df), pct_time_human=None, lines_human=None,
                 kappa=None, f1=None)
        if truth:
            from lt.extra import agreement           # same agreement numbers as "teach the model"
            hu = df[lab].fillna(0).to_numpy() > 0
            r["pct_time_human"] = 100 * float(dur[hu].sum()) / total
            r["lines_human"] = int(hu.sum())
            a = agreement(hu.astype(int), pr.astype(int))
            r["kappa"] = _num(a["kappa"], 3)
            r["f1"] = _num(a["F1"], 3)
        out[lab] = r
    return out


def longest_stretches(df, lab="constructivism", n=5):
    segs = sorted(segments(df, f"pred_{lab}"), key=lambda ab: ab[0] - ab[1])[:n]
    return [dict(start=a, end=b, minutes=round((b - a) / 60, 1)) for a, b in segs]


def minute_strip(df):
    """One cell per minute of transcript time. For each theory: mean probability of the lines that start in that
    minute. The cell's theory = the one with the highest mean among those whose mean is at or above that theory's
    (median) threshold; None when no theory clears its threshold or the minute has no lines."""
    if not len(df):
        return []
    n = int(math.floor(float(df.end.max()) / 60)) + 1
    minute = (df.start // 60).astype(int)
    thr = {lab: float(df[f"thr_{lab}"].median()) for lab in C.LABELS}
    out = []
    for m in range(n):
        sel = df[minute == m]
        means = {lab: _num(sel[f"p_{lab}"].mean(), 3) if len(sel) else None for lab in C.LABELS}
        above = {lab: v for lab, v in means.items() if v is not None and v >= thr[lab]}
        out.append(dict(minute=m, lines=len(sel), means=means,
                        dominant=max(above, key=above.get) if above else None))
    return out


def rules_fired(row):
    return " ".join(sorted({c.split(":")[0] for lab in C.LABELS
                            for c in _str(row.get(f"cues_{lab}")).split(", ") if ":" in c}))


def cue_words(cues):
    """'BEH-3:repeat after me, COG-1:why' -> ['repeat after me', 'why'] (the text the rule matched)."""
    return [c.split(":", 1)[1] for c in _str(cues).split(", ") if ":" in c]


def highlight_spans(text, words):
    """Character spans [start, end) of every cue word in text (case-insensitive, whole words), merged."""
    spans = []
    for w in words:
        for m in re.finditer(rf"(?i)\b{re.escape(w)}\b", text):
            spans.append([m.start(), m.end()])
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def lines_payload(df):
    truth = has_truth(df)
    rows = []
    for i, r in df.iterrows():
        cues = {lab: _str(r.get(f"cues_{lab}")) for lab in C.LABELS}
        words = [w for lab in C.LABELS for w in cue_words(cues[lab])]
        text = _str(r.text)
        rows.append(dict(
            i=int(i), start=float(r.start), end=float(r.end), speaker=_str(r.speaker), text=text,
            p={lab: _num(r.get(f"p_{lab}"), 4) for lab in C.LABELS},
            thr={lab: _num(r.get(f"thr_{lab}"), 4) for lab in C.LABELS},
            pred={lab: int(r.get(f"pred_{lab}") or 0) for lab in C.LABELS},
            human={lab: (None if pd.isna(r[lab]) else int(r[lab])) for lab in C.LABELS} if truth else None,
            cues=cues, rules=rules_fired(r), highlight=highlight_spans(text, words),
            gestures=_str(r.get("gestures"))))
    return rows


def events_payload(ev, offset):
    """Gesture events in TRANSCRIPT time (video time - offset), grouped in first-seen order of gesture."""
    if ev is None or not len(ev):
        return []
    e = ev.copy()
    e["start"] = e.start.astype(float) - offset
    e["end"] = e.end.astype(float) - offset
    out = []
    for g in dict.fromkeys(e.gesture):
        sub = e[e.gesture == g]
        out.append(dict(gesture=str(g), actor=str(sub.actor.iloc[0]),
                        spans=[[round(a, 2), round(b, 2)] for a, b in zip(sub.start, sub.end)]))
    return out


def warnings(info):
    """Draft rule files and optimistic thresholds, one entry each (same conditions as the Streamlit app)."""
    out = []
    for lab in C.LABELS:
        cfg = info.get(f"{lab}_config", {}) or {}
        if cfg.get("rules_status") == "draft":
            out.append(dict(label=lab, kind="draft", text="rule file is a draft"))
        if "optimistic" in str(cfg.get("threshold_source", "")):
            out.append(dict(label=lab, kind="threshold", text=f"threshold {cfg['threshold_source']}"))
    return out


def meta_payload(info):
    cfgs = {}
    for lab in C.LABELS:
        c = info.get(f"{lab}_config", {}) or {}
        cfgs[lab] = dict(text=c.get("text"), video=bool(c.get("video")), threshold=_num(c.get("threshold"), 4),
                         threshold_source=c.get("threshold_source"), rules_status=c.get("rules_status"),
                         video_config=c.get("video_config"), extra_lessons=c.get("extra_lessons"))
    return dict(transcript_source=info.get("transcript_source", ""), teacher_speaker=info.get("teacher_speaker"),
                offset=_num(info.get("offset"), 3) or 0.0, configs=cfgs)


def result_payload(res, video, offset, cv_episode=None, can_overlay=False):
    """Everything the Lesson / Transcript / Summary views need for one result."""
    df, S, ev, info = res
    df = prepared(df)
    off = float(info.get("offset", offset))          # CV view: offset from episode_map
    duration = float(df.end.max()) if len(df) else 0.0
    return dict(
        video_name=Path(video).name, offset=off, duration=duration, cv_episode=cv_episode,
        has_truth=has_truth(df), has_video_track=ev is not None and len(ev) > 0,
        can_teach=all(f"p_text_{lab}" in df for lab in C.LABELS) and cv_episode is None,
        can_overlay=can_overlay,
        meta=meta_payload(info), warnings=warnings(info),
        labels=C.LABELS, short=C.SHORT,
        speakers=[str(s) for s in df.speaker.value_counts().index] if len(df) else [],
        lines=lines_payload(df),
        segments={lab: segments(df, f"pred_{lab}") for lab in C.LABELS},
        human_segments={lab: segments(df, lab) for lab in C.LABELS} if has_truth(df) else None,
        events=events_payload(ev, off),
        summary=summary(df), con_longest=longest_stretches(df),
        minutes=minute_strip(df),
        thresholds={lab: _num(df[f"thr_{lab}"].median(), 4) for lab in C.LABELS},
        **_chapters(df, ev, off))


def _chapters(df, ev, off):
    ch = activities(df, ev, off)
    return dict(activities=ch, review=review_items(ch),
                rules=dict(min_activity_sec=MIN_ACTIVITY_SEC, border=BORDER, border_share=BORDER_SHARE, agree=AGREE))


# ------------------------------------------------------------------ insights (mining CSVs)

def insights(mining_dir):
    """Per theory: top trigger phrases (role == all, z > 1.96, top 15 by file order) and gestures (activity window,
    n_x >= 20, by odds ratio, top 12). None when that mining step has not been run."""
    mining_dir = Path(mining_dir)
    out = {}
    for lab in C.LABELS:
        f = mining_dir / f"text_{lab}.csv"
        text = None
        if f.exists():
            m = pd.read_csv(f)
            m = m[(m.role == "all") & (m.z > 1.96)].head(15)
            text = [dict(ngram=str(r.ngram), z=_num(r.z, 3)) for r in m.itertuples()]
        f = mining_dir / f"video_{lab}.csv"
        video = None
        if f.exists():
            v = pd.read_csv(f)
            v = v[(v.window == "act") & (v.n_x >= 20)].dropna(subset=["OR"]).sort_values("OR").tail(12)[::-1]
            video = [dict(feature=str(r.feature), OR=_num(r.OR, 4), log2_OR=_num(np.log2(r.OR), 4) if r.OR > 0 else None,
                          OR_lo=_num(r.OR_lo, 4), OR_hi=_num(r.OR_hi, 4), n_x=int(r.n_x)) for r in v.itertuples()]
        out[lab] = dict(text=text, video=video)
    return out


# ------------------------------------------------------------------ teach the model

def labels_summary(df, labels):
    """Lines and % of lesson time each theory gets from the given 0/1 labels (the 'Codes this gives' preview)."""
    df = prepared(df)
    dur = (df.end - df.start).clip(lower=0)
    total = max(float(dur.sum()), 1e-9)
    return {lab: dict(lines=int(labels[lab].sum()),
                      pct_time=round(100 * float(dur[labels[lab].to_numpy() > 0].sum()) / total, 1))
            for lab in C.LABELS}


def agreement_rows(before):
    return {lab: dict(positives=v["positives"], predicted=v["predicted"], F1=_num(v["F1"], 2),
                      kappa=_num(v["kappa"], 2)) for lab, v in before.items()}


def prediction_spans(df, offset):
    """'Start from the model's predictions': one row per predicted segment, in VIDEO time (mm:ss)."""
    df = prepared(df)
    rows = [dict(Start=mmss(a + offset), End=mmss(b + offset), Theory=lab.capitalize())
            for lab in C.LABELS for a, b in segments(df, f"pred_{lab}")]
    return rows


def mmss(s):
    s = int(max(s, 0))
    return f"{s // 60}:{s % 60:02d}"


# ------------------------------------------------------------------ activities and review (display rules, not models)
# An "activity" is a maximal run of consecutive lines with the same set of predicted theories (the coding unit is the
# activity, not the line). Runs shorter than MIN_ACTIVITY_SEC are folded into the activity before them and listed as
# brief changes, so a 10-second flicker does not become a chapter of its own.
MIN_ACTIVITY_SEC = 30.0       # GUESS - tune
BORDER = 0.10                 # GUESS - tune: a line is "borderline" when |p - threshold| < BORDER
BORDER_SHARE = 0.25           # GUESS - tune: an activity is borderline for a theory when this share of its lines is
AGREE = 0.80                  # GUESS - tune: coded episodes, share of lines where model and coder agree to count as a match


def _line_sets(df):
    return [tuple(lab for lab in C.LABELS if (r.get(f"pred_{lab}") or 0) > 0) for _, r in df.iterrows()]


def _runs(df):
    sets = _line_sets(df)
    runs = []
    for i, s in enumerate(sets):
        if runs and runs[-1]["labs"] == s:
            runs[-1]["i1"] = i
        else:
            runs.append(dict(i0=i, i1=i, labs=s))
    for r in runs:
        r["start"], r["end"] = float(df.start.iloc[r["i0"]]), float(df.end.iloc[r["i1"]])
    return runs


def activities(df, ev=None, offset=0.0):
    """Chapters of the lesson for the dashboard. Every number comes from df / ev; see the rules above."""
    df = prepared(df)
    if not len(df):
        return []
    truth = has_truth(df)
    chapters = []
    for r in _runs(df):
        short = r["end"] - r["start"] < MIN_ACTIVITY_SEC
        if chapters and short:
            c = chapters[-1]
            c["brief"].append(dict(start=r["start"], end=r["end"], labs=list(r["labs"])))
            c["i1"], c["end"] = r["i1"], r["end"]
        elif chapters and tuple(chapters[-1]["labs"]) == r["labs"]:
            c = chapters[-1]
            c["i1"], c["end"] = r["i1"], r["end"]
        else:
            chapters.append(dict(i0=r["i0"], i1=r["i1"], start=r["start"], end=r["end"], labs=list(r["labs"]), brief=[]))

    evs = events_payload(ev, offset)
    for k, c in enumerate(chapters):
        sel = df.iloc[c["i0"]:c["i1"] + 1]
        c["index"] = k
        c["lines"] = len(sel)
        th = {}
        for lab in C.LABELS:
            p = sel[f"p_{lab}"].astype(float)
            thr = sel[f"thr_{lab}"].astype(float)
            ok = p.notna()
            near = float(((p - thr).abs() < BORDER)[ok].mean()) if ok.any() else 0.0
            t = dict(mean_p=_num(p.mean(), 3), predicted_share=_num((sel[f"pred_{lab}"].fillna(0) > 0).mean(), 3),
                     borderline_share=_num(near, 3), confidence="borderline" if near >= BORDER_SHARE else "clear",
                     human_share=None, agreement=None)
            if truth:
                hu = sel[lab].fillna(0).to_numpy() > 0
                pr = sel[f"pred_{lab}"].fillna(0).to_numpy() > 0
                t["human_share"] = _num(hu.mean(), 3)
                t["agreement"] = _num((hu == pr).mean(), 3)
            th[lab] = t
        c["theories"] = th
        cue_counts = {}
        for lab in (c["labs"] or C.LABELS):
            for cues in sel[f"cues_{lab}"].fillna(""):
                for w in cue_words(cues):
                    cue_counts[w] = cue_counts.get(w, 0) + 1
        c["cues"] = [w for w, _ in sorted(cue_counts.items(), key=lambda kv: -kv[1])[:4]]
        ges = []
        for g in evs:
            sec = sum(max(0.0, min(b, c["end"]) - max(a, c["start"])) for a, b in g["spans"])
            if sec > 0:
                ges.append(dict(gesture=g["gesture"], actor=g["actor"], seconds=round(sec, 1)))
        c["gestures"] = sorted(ges, key=lambda x: -x["seconds"])[:4]
        if truth:
            c["human_labs"] = [lab for lab in C.LABELS if (th[lab]["human_share"] or 0) >= 0.5]
            c["matches"] = all((th[lab]["agreement"] or 0) >= AGREE for lab in C.LABELS)
        else:
            c["human_labs"], c["matches"] = None, None
    return chapters


def review_items(chapters):
    """What is worth a human look: borderline theories, brief changes, and (coded episodes) disagreements."""
    items = []
    for c in chapters:
        for lab in C.LABELS:
            t = c["theories"][lab]
            if t["confidence"] == "borderline":
                items.append(dict(kind="borderline", activity=c["index"], start=c["start"], end=c["end"], lab=lab,
                                  predicted=lab in c["labs"], share=t["borderline_share"]))
        for b in c["brief"]:
            items.append(dict(kind="brief", activity=c["index"], start=b["start"], end=b["end"], labs=b["labs"]))
        if c["matches"] is False:
            bad = [lab for lab in C.LABELS if (c["theories"][lab]["agreement"] or 0) < AGREE]
            items.append(dict(kind="disagree", activity=c["index"], start=c["start"], end=c["end"], labs=bad))
    items.sort(key=lambda x: (x["start"], x["kind"]))
    for k, it in enumerate(items):
        it["id"] = f"{it['kind']}-{it['activity']}-{k}"
    return items
