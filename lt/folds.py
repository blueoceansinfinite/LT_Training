"""Video/episode-grouped folds, shared by every stage via the `fold` column.

Deterministic greedy assignment instead of StratifiedGroupKFold: constructivism is concentrated in a
few episodes, so those are spread across folds first (fewest CON positives, then fewest lines),
then the rest balance line counts, with at most ceil(n/k) episodes per fold.
Hi-Design episodes are excluded before folding (fold = -1).
"""
import math

import numpy as np
import pandas as pd

LABELS = ["behaviourism", "cognitivism", "constructivism"]


def episode_stats(df):
    T = df[~df.is_annotation]
    g = T.groupby("episode_id")
    st = pd.DataFrame({"n_lines": g.size()})
    for lab in LABELS:
        st[lab] = g[lab].apply(lambda s: int(s.fillna(0).astype(int).sum()))
    hd = df.groupby("episode_id")["is_hidesign"].max() if "is_hidesign" in df else False
    st["is_hidesign"] = hd if isinstance(hd, pd.Series) else False
    return st.reset_index()


def assign_folds(st, n_folds, seed=42, rare="constructivism", hidesign_ids=()):
    st = st.copy()
    st["is_hidesign"] = st.is_hidesign.astype(bool) | st.episode_id.isin(list(hidesign_ids))
    pool = st[~st.is_hidesign].copy()
    rng = np.random.default_rng(seed)
    pool["_tie"] = rng.random(len(pool))
    cap = math.ceil(len(pool) / n_folds)
    lines = np.zeros(n_folds)
    rare_pos = np.zeros(n_folds)
    count = np.zeros(n_folds, int)
    fold = {}
    order = pool.sort_values([rare, "n_lines", "_tie"], ascending=[False, False, True])
    for r in order.itertuples():
        ok = [f for f in range(n_folds) if count[f] < cap]
        if getattr(r, rare) > 0:
            f = min(ok, key=lambda f: (rare_pos[f], lines[f], f))
        else:
            f = min(ok, key=lambda f: (lines[f], f))
        fold[int(r.episode_id)] = f
        lines[f] += r.n_lines
        rare_pos[f] += getattr(r, rare)
        count[f] += 1
    for ep in st[st.is_hidesign].episode_id:
        fold[int(ep)] = -1
    return fold


def fold_table(df):
    T = df[(~df.is_annotation) & (df.fold >= 0)]
    g = T.groupby("fold")
    out = pd.DataFrame({"episodes": g.episode_id.nunique(), "lines": g.size()})
    for lab in LABELS:
        out[lab[:3] + "_pos"] = g[lab].apply(lambda s: int(s.fillna(0).astype(int).sum()))
        out[lab[:3] + "_prev"] = g[lab].apply(lambda s: float(s.astype(float).mean()))
    return out.reset_index()


def assert_grouped(df):
    """No episode may appear in two folds."""
    n = df.groupby("episode_id").fold.nunique()
    bad = n[n > 1]
    assert bad.empty, f"episodes split across folds: {bad.index.tolist()}"
