"""Stage J metrics. Threshold for fold k is tuned on the OTHER folds' predictions only."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, cohen_kappa_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


def f1_grid(y, p, grid=GRID):
    """F1 at every threshold in one vectorised pass."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p)[None, :] >= np.asarray(grid)[:, None]
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = y.sum() - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def tune_threshold(y, p):
    if len(y) == 0 or len(set(np.asarray(y).tolist())) < 2:
        return 0.5
    f = f1_grid(y, p)
    best = np.flatnonzero(np.isclose(f, f.max()))
    return float(GRID[best[np.argmin(np.abs(GRID[best] - 0.5))]])        # ties -> closest to 0.5


def oof_predictions(d):
    """d: line_id, fold, y, p. Returns d with thr and pred columns (thresholds from the other folds)."""
    d = d.copy()
    d["thr"] = np.nan
    for f in sorted(d.fold.unique()):
        m = d.fold == f
        o = d[~m]
        d.loc[m, "thr"] = tune_threshold(o.y.to_numpy(), o.p.to_numpy())
    d["pred"] = (d.p >= d.thr).astype(int)
    return d


def _safe(fn, *a):
    try:
        return float(fn(*a))
    except ValueError:
        return np.nan


def point_metrics(y, p, pred):
    two = len(set(y)) > 1
    return dict(F1=f1_score(y, pred, zero_division=0), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                kappa=_safe(cohen_kappa_score, y, pred) if two or len(set(pred)) > 1 else np.nan,
                ROC_AUC=_safe(roc_auc_score, y, p) if two else np.nan,
                PR_AUC=_safe(average_precision_score, y, p) if two else np.nan)


def fast_roc_auc(y, p):
    """Tie-aware ROC AUC (Mann-Whitney U with average ranks) == sklearn.roc_auc_score."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fast_average_precision(y, p):
    """Tie-aware average precision == sklearn.average_precision_score (step-wise, thresholds = distinct scores)."""
    y = np.asarray(y).astype(float)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-np.asarray(p), kind="mergesort")
    ps, ys = np.asarray(p)[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]       # end of each tie group
    tps = np.cumsum(ys)[last]
    fps = (last + 1) - tps
    prec = tps / (tps + fps)
    rec = tps / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def _from_counts(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return f1, kappa


def clustered_bootstrap(d, B=1000, seed=0, keys=("F1", "kappa", "ROC_AUC", "PR_AUC")):
    """95% CI by resampling whole episodes with replacement (lines within an episode are not independent).
    F1/kappa from summed per-episode confusion counts; AUCs on the concatenated resample."""
    rng = np.random.default_rng(seed)
    y, p, pr = d.y.to_numpy().astype(int), d.p.to_numpy(), d.pred.to_numpy().astype(int)
    codes, eps = pd.factorize(d.episode_id)
    idx = [np.flatnonzero(codes == i) for i in range(len(eps))]
    cnt = np.array([[(y[ix] & pr[ix]).sum(), ((1 - y[ix]) & pr[ix]).sum(), (y[ix] & (1 - pr[ix])).sum(),
                     ((1 - y[ix]) & (1 - pr[ix])).sum()] for ix in idx], float)
    vals = {k: np.full(B, np.nan) for k in keys}
    for b in range(B):
        s = rng.integers(0, len(idx), len(idx))
        tp, fp, fn, tn = cnt[s].sum(0)
        f1, kappa = _from_counts(tp, fp, fn, tn)
        vals["F1"][b], vals["kappa"][b] = f1, kappa
        if "ROC_AUC" in keys or "PR_AUC" in keys:
            ix = np.concatenate([idx[i] for i in s])
            vals["ROC_AUC"][b] = fast_roc_auc(y[ix], p[ix])
            vals["PR_AUC"][b] = fast_average_precision(y[ix], p[ix])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any()
            else (np.nan, np.nan) for k, v in vals.items()}


def per_episode_kappa(d):
    out = []
    for e, g in d.groupby("episode_id"):
        y, pr = g.y.to_numpy(), g.pred.to_numpy()
        k = np.nan if len(set(y)) < 2 and len(set(pr)) < 2 else _safe(cohen_kappa_score, y, pr)
        out.append(dict(episode_id=e, n=len(g), prevalence=float(y.mean()), kappa=k))
    return pd.DataFrame(out)


def segments(v):
    """[(start, end_exclusive)] of runs of 1 in a 0/1 sequence."""
    v = list(v) + [0]
    out, s = [], None
    for i, x in enumerate(v):
        if x and s is None:
            s = i
        elif not x and s is not None:
            out.append((s, i))
            s = None
    return out


def segment_metrics(d, min_overlap=0.5):
    """Coders worked at activity level: merge runs into segments, a segment counts as found when >= min_overlap of
    it is covered by the other side's positives. Within episode, sheet order (line_id order)."""
    tp_t = n_t = tp_p = n_p = 0
    for _, g in d.sort_values("line_id").groupby("episode_id"):
        y, pr = g.y.to_numpy(), g.pred.to_numpy()
        for a, b in segments(y):
            n_t += 1
            tp_t += pr[a:b].mean() >= min_overlap
        for a, b in segments(pr):
            n_p += 1
            tp_p += y[a:b].mean() >= min_overlap
    rec = tp_t / n_t if n_t else np.nan
    prec = tp_p / n_p if n_p else np.nan
    f1 = 2 * prec * rec / (prec + rec) if n_t and n_p and (prec + rec) > 0 else np.nan
    return dict(seg_precision=prec, seg_recall=rec, seg_F1=f1, true_segments=n_t, pred_segments=n_p)


def evaluate(d, B=1000):
    """d: line_id, fold, y, p, episode_id. Returns (summary dict, per-episode kappa df, oof df)."""
    o = oof_predictions(d)
    y, p, pr = o.y.to_numpy(), o.p.to_numpy(), o.pred.to_numpy()
    s = dict(n=len(o), folds=o.fold.nunique(), episodes=o.episode_id.nunique(), prevalence=float(y.mean()))
    # With a single fold there are no "other folds" to tune on: the threshold falls back to 0.5 and
    # F1/precision/recall/kappa are NOT tuned (ROC/PR-AUC are threshold-free and still comparable).
    s["thr"] = ", ".join(f"{t:g}" for t in sorted(o.thr.unique()))
    s["thr_tuned"] = bool(o.fold.nunique() > 1)
    s.update(point_metrics(y, p, pr))
    fold_f1 = [f1_score(g.y, g.pred, zero_division=0) for _, g in o.groupby("fold") if g.y.sum() > 0]
    s["F1_fold_sd"] = float(np.std(fold_f1)) if fold_f1 else np.nan
    s["folds_without_positives"] = sorted(int(f) for f, g in o.groupby("fold") if g.y.sum() == 0)
    for k, (lo, hi) in clustered_bootstrap(o, B).items():
        s[f"{k}_lo"], s[f"{k}_hi"] = lo, hi
    s.update(segment_metrics(o))
    return s, per_episode_kappa(o), o
