"""Line-level dataset: sheet order kept, context windows, folds."""
import numpy as np
import pandas as pd

from lt.folds import assign_folds, episode_stats

LABELS = ["behaviourism", "cognitivism", "constructivism"]


def fmt_line(speaker, text, annotation=""):
    t = text or ""
    if annotation:
        t = (t + " " if t else "") + f"[{annotation}]"
    return f"{speaker}: {t}" if speaker else t


def context_lists(df, k):
    """For every row, up to k rows before/after in the same episode (sheet order), as list of dicts.
    Annotation rows are included as context ('speaker' = '(note)'), so visual hints stay visible."""
    before = [None] * len(df)
    after = [None] * len(df)
    for _, g in df.groupby("episode_id", sort=False):
        idx = g.index.to_numpy()
        teach = g.is_teacher if "is_teacher" in g else pd.Series(False, index=g.index)
        items = [dict(speaker="(note)" if a else s, text=(t if not a else ""), annotation=n,
                      role="" if a else ("teacher" if bool(tt) else "student"))
                 for s, t, n, a, tt in zip(g.speaker, g.text, g.annotation, g.is_annotation, teach)]
        for p, i in enumerate(idx):
            before[i] = items[max(0, p - k):p]
            after[i] = items[p + 1:p + 1 + k]
    return before, after


def build(lines, context, n_folds, seed, hidesign_ids=()):
    df = lines.sort_values(["line_id"]).reset_index(drop=True)      # line_id is sheet order
    if "is_hidesign" not in df:
        df["is_hidesign"] = False
    df["ctx_before"], df["ctx_after"] = context_lists(df, context)
    fmap = assign_folds(episode_stats(df), n_folds, seed, hidesign_ids=hidesign_ids)
    df["fold"] = df.episode_id.map(fmap).fillna(-1).astype(int)
    df["target_text"] = [fmt_line(s, t, n) for s, t, n in zip(df.speaker, df.text, df.annotation)]
    prev = df.groupby("episode_id").target_text.shift(1).fillna("")
    nxt = df.groupby("episode_id").target_text.shift(-1).fillna("")
    df["window_text"] = "PREV " + prev + " TARGET " + df.target_text + " NEXT " + nxt
    out = df[~df.is_annotation].reset_index(drop=True)
    return out


def train_test_idx(df, fold, label=None):
    """Row positions of train (fold != k, fold >= 0) and test (fold == k); rows with a missing label dropped."""
    ok = np.ones(len(df), bool) if label is None else df[label].notna().to_numpy()
    f = df.fold.to_numpy()
    tr = np.where(ok & (f >= 0) & (f != fold))[0]
    te = np.where(ok & (f == fold))[0]
    return tr, te
