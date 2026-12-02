"""Stage H: which gestures go with BEH / COG / CON?

For a binary gesture feature x (present in the window) and an LT label y:
  pooled odds ratio (Haldane +0.5) with an EPISODE-clustered bootstrap CI (episodes differ a lot: camera, class size),
  Mantel-Haenszel odds ratio stratified by episode (within-episode comparison, removes between-classroom confounds),
  P(y=1 | x) vs the base rate.
"""
import numpy as np
import pandas as pd


def _counts(x, y, codes, n_ep):
    """per-episode [a, b, c, d] = [x&y, x&~y, ~x&y, ~x&~y]"""
    k = codes * 4 + (1 - x) * 2 + (1 - y)          # a=0 b=1 c=2 d=3
    return np.bincount(k, minlength=n_ep * 4).reshape(n_ep, 4).astype(float)


def _or(t):
    a, b, c, d = t
    return (a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5))


def _mh(cnt):
    n = cnt.sum(1)
    ok = n > 0
    num = (cnt[ok, 0] * cnt[ok, 3] / n[ok]).sum()
    den = (cnt[ok, 1] * cnt[ok, 2] / n[ok]).sum()
    return num / den if den > 0 else (np.inf if num > 0 else np.nan)


def gesture_stats(x, y, episodes, B=1000, seed=0):
    x = np.asarray(x).astype(int)
    y = np.asarray(y).astype(int)
    codes, eps = pd.factorize(pd.Series(episodes))
    cnt = _counts(x, y, codes, len(eps))
    a, b, c, d = cnt.sum(0)
    rng = np.random.default_rng(seed)
    ors, mhs = np.full(B, np.nan), np.full(B, np.nan)
    for i in range(B):
        s = cnt[rng.integers(0, len(eps), len(eps))]
        ors[i] = _or(s.sum(0))
        mhs[i] = _mh(s)
    fin = lambda v: v[np.isfinite(v) & (v > 0)]  # noqa: E731
    q = lambda v, p: float(np.exp(np.percentile(np.log(fin(v)), p))) if len(fin(v)) else np.nan  # noqa: E731
    n = a + b + c + d
    return dict(n=int(n), n_x=int(a + b), episodes_with_x=int((cnt[:, 0] + cnt[:, 1] > 0).sum()),
                prev_when_1=a / (a + c) if a + c else np.nan, prev_when_0=b / (b + d) if b + d else np.nan,
                OR=_or((a, b, c, d)), OR_lo=q(ors, 2.5), OR_hi=q(ors, 97.5),
                MH_OR=_mh(cnt), MH_lo=q(mhs, 2.5), MH_hi=q(mhs, 97.5),
                p_y_given_x=a / (a + b) if a + b else np.nan, base_rate=(a + c) / n if n else np.nan)


def binary_features(F):
    """Gesture-present indicators per window from the per-line feature table."""
    out = {}
    for c in F.columns:
        if (c.startswith("line_") or c.startswith("act_")) and c.endswith("_mean"):
            name = c[:-5]
            if any(k in name for k in ("n_people", "n_students", "teacher_speed", "teacher_energy", "_share",
                                       "teacher_present")):
                continue
            if "_cue_" in c:
                continue
            out[name] = (F[c].fillna(0) > 0).astype(int)
        elif c.endswith("_hit"):
            out[c[:-4]] = F[c].fillna(0).astype(int)
    return pd.DataFrame(out, index=F.index)


def mine(F, y, episodes, B=1000):
    X = binary_features(F)
    rows = []
    for c in X.columns:
        win, feat = c.split("_", 1)
        rows.append(dict(window=win, feature=feat, **gesture_stats(X[c].to_numpy(), y, episodes, B)))
    return pd.DataFrame(rows).sort_values(["window", "OR"], ascending=[True, False])
