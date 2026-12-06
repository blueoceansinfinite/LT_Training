"""User-added labelled lessons ("teach the model" in the dashboard) -> work/extra/<video hash>/

A lesson is added AFTER the dashboard has scored it with the current final models. Those models never saw it, so
its stored text/video probabilities are honest out-of-sample inputs for the stacker, exactly like the out-of-fold
predictions of the 48 coded episodes. scripts/17_train_final.py then refits the video model, the stacker and the
HMM on the 48 episodes + every added lesson. Added lessons never enter the cross-validated evaluation (21).

Per lesson:  lines.parquet     line_id (remapped, >= 1e9), episode_id (< 0), text, speaker, start, end, labels,
                               p_text_<LT>, p_video_<LT>, pred_<LT> (before learning), global_encoding, is_teacher
             features.parquet  per-line video features (same columns as work/video_features.parquet)
             meta.json         video, date, label source, configs used for the stored probabilities, agreement
"""
import datetime as dt
import json
import re
import shutil

import numpy as np
import pandas as pd

import config as C

EXTRA_DIR = C.WORK / "extra"
LINE_ID_BASE = 1_000_000_000
_NAMES = {"behaviourism": ("behaviourism", "behaviorism", "beh", "b"),
          "cognitivism": ("cognitivism", "cog", "c"),
          "constructivism": ("constructivism", "con", "cons")}


# ------------------------------------------------------------------ time spans -> line labels

def parse_time(v):
    """'12:30', '1:02:03', '750', 750, 750.5, datetime.time -> seconds (float). NaN when empty/unreadable."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (dt.time, dt.datetime)):
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6
    if isinstance(v, dt.timedelta):
        return v.total_seconds()
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip()
    if not s:
        return np.nan
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)", s)
    if not m:
        raise ValueError(f"cannot read time {v!r} (use mm:ss, h:mm:ss or seconds)")
    h, mi, se = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + float(se)


def _theories(cell):
    """'Behaviourism', 'BEH + CON', 'cognitivism, constructivism' -> set of labels."""
    out = set()
    for part in re.split(r"[,+;/&]| and ", str(cell).lower()):
        p = part.strip()
        if not p:
            continue
        hit = [lab for lab, names in _NAMES.items() if p in names or p.startswith(names[0][:5])]
        if not hit:
            raise ValueError(f"unknown theory {part.strip()!r} (use Behaviourism, Cognitivism or Constructivism)")
        out.update(hit)
    return out


def normalise_spans(T):
    """Long format  Start | End | Theory                      (one or more theories per row)
    or wide format  Start | End | Behaviourism | Cognitivism | Constructivism   (0/1 per row)
    -> DataFrame start, end (s), label (one row per theory). Times are VIDEO times, as in the player."""
    cols = {str(c).strip().lower(): c for c in T.columns}
    s_col = next((cols[k] for k in ("start", "from", "start time", "begin") if k in cols), None)
    e_col = next((cols[k] for k in ("end", "to", "end time", "stop") if k in cols), None)
    if s_col is None or e_col is None:
        raise ValueError("the table needs Start and End columns")
    rows = []
    t_col = next((cols[k] for k in ("theory", "label", "learning theory", "lt") if k in cols), None)
    wide = {lab: next((cols[n] for n in names if n in cols), None) for lab, names in _NAMES.items()}
    for i, r in T.iterrows():
        a, b = parse_time(r[s_col]), parse_time(r[e_col])
        if np.isnan(a) and np.isnan(b):
            continue                                            # empty editor row
        if np.isnan(a) or np.isnan(b) or b <= a:
            raise ValueError(f"row {i + 1}: End must be after Start ({r[s_col]!r} - {r[e_col]!r})")
        if t_col is not None:
            labs = _theories(r[t_col]) if str(r[t_col]).strip() not in ("", "nan", "None") else set()
        else:
            labs = {lab for lab, c in wide.items() if c is not None and str(r[c]).strip() in ("1", "1.0", "True", "yes")}
        if not labs:
            raise ValueError(f"row {i + 1}: no theory given")
        rows += [dict(start=a, end=b, label=lab) for lab in sorted(labs)]
    return pd.DataFrame(rows, columns=["start", "end", "label"])


def spans_to_labels(lines, spans, offset=0.0):
    """lines: start, end in TRANSCRIPT time; spans: start, end, label in VIDEO time (video = transcript + offset).
    A line gets 1 for a theory when its midpoint falls inside one of that theory's spans, else 0 (unit of coding =
    the activity: every line inside the span carries it, including student one-word answers)."""
    end = lines.end.where(lines.end.notna(), lines.start + 5)
    mid = (lines.start.astype(float) + end.astype(float)) / 2 + offset
    out = pd.DataFrame(index=lines.index)
    for lab in C.LABELS:
        sp = spans[spans.label == lab]
        hit = np.zeros(len(lines), bool)
        for a, b in zip(sp.start, sp.end):
            hit |= (mid >= a).to_numpy() & (mid < b).to_numpy()
        out[lab] = hit.astype(int)
    return out


# ------------------------------------------------------------------ store

def _ids(key):
    k = int(key[:6], 16)
    return LINE_ID_BASE + k * 100_000, -(k + 1)


def agreement(y, pred):
    from sklearn.metrics import cohen_kappa_score, f1_score
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    return dict(n=int(len(y)), positives=int(y.sum()), predicted=int(pred.sum()),
                F1=float(f1_score(y, pred, zero_division=0)),
                kappa=float(cohen_kappa_score(y, pred)) if len(set(y) | set(pred)) > 1 else float("nan"))


def save_lesson(video, df, info, labels, source):
    """video: path; df: infer.run() results (p_text_/p_video_/pred_ per LT); labels: DataFrame of 0/1 per LT
    aligned with df; source: text for the record. Overwrites an earlier copy of the same video."""
    from lt.infer import cache_dir, episode_for_video, video_hash
    if episode_for_video(video) is not None:
        raise ValueError("this video is one of the 48 coded episodes; it is already in the training data")
    missing = [f"p_text_{lab}" for lab in C.LABELS if f"p_text_{lab}" not in df]
    if missing:
        raise ValueError("run the final models on this video first (not the cross-validated view)")
    key = video_hash(video)
    fpath = cache_dir(video) / "features.parquet"
    if not fpath.exists():
        raise ValueError("video features missing: press Run again for this video")
    base, ep = _ids(key)
    idmap = dict(zip(df.line_id, base + np.arange(len(df))))
    keep = ["line_id", "start", "end", "speaker", "text", "global_encoding", "is_teacher", "target_text", "window_text"]
    L = df[[c for c in keep if c in df]].copy()
    for lab in C.LABELS:
        L[lab] = labels[lab].to_numpy().astype(int)
        for c in (f"p_text_{lab}", f"p_video_{lab}", f"pred_{lab}", f"p_{lab}"):
            L[c] = df[c].to_numpy()
    L["line_id"] = L.line_id.map(idmap).astype("int64")
    L["episode_id"] = ep
    F = pd.read_parquet(fpath)
    F = F[F.line_id.isin(idmap)].copy()
    F["line_id"] = F.line_id.map(idmap).astype("int64")
    F["episode_id"] = ep
    cfg = {lab: dict(text_config=info.get(f"{lab}_config", {}).get("text"),
                     video_config=info.get(f"{lab}_config", {}).get("video_config")) for lab in C.LABELS}
    meta = dict(key=key, video=str(video), video_name=getattr(video, "name", str(video)),
                added=dt.datetime.now().isoformat(timespec="seconds"), label_source=source,
                offset=float(info.get("offset", 0.0)), teacher_speaker=info.get("teacher_speaker"),
                transcript_source=info.get("transcript_source"), lines=len(L), episode_id=ep, configs=cfg,
                before_learning={lab: agreement(L[lab], L[f"pred_{lab}"]) for lab in C.LABELS})
    out = EXTRA_DIR / key
    out.mkdir(parents=True, exist_ok=True)
    L.to_parquet(out / "lines.parquet", index=False)
    F.to_parquet(out / "features.parquet", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return meta


def list_lessons():
    if not EXTRA_DIR.exists():
        return []
    return [json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in sorted(EXTRA_DIR.iterdir())
            if (p / "meta.json").exists() and (p / "lines.parquet").exists()]


def remove_lesson(key):
    p = EXTRA_DIR / key
    if p.exists() and p.parent == EXTRA_DIR:
        shutil.rmtree(p)


def load_extra():
    """-> (lines, features, metas) of every added lesson; (None, None, []) when there are none."""
    metas = list_lessons()
    if not metas:
        return None, None, []
    L = pd.concat([pd.read_parquet(EXTRA_DIR / m["key"] / "lines.parquet") for m in metas], ignore_index=True)
    F = pd.concat([pd.read_parquet(EXTRA_DIR / m["key"] / "features.parquet") for m in metas], ignore_index=True)
    for m in metas:                                     # config the stored probabilities came from, per line
        sel = L.episode_id == m["episode_id"]
        for lab in C.LABELS:
            L.loc[sel, f"text_config_{lab}"] = m["configs"][lab]["text_config"]
            L.loc[sel, f"video_config_{lab}"] = m["configs"][lab]["video_config"] or ""
    return L, F, metas
