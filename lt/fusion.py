"""Stage I: per-LT stacker on out-of-fold predictions + temporal smoothing (rolling mean, 2-state HMM).

Leakage rules (tested): for fold k the stacker is fitted only on rows of the OTHER folds, whose inputs are
themselves out-of-fold predictions; HMM transition probabilities and priors come from the other folds' labels.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def design(D, sections, cue_cols, extra_text=()):
    """Stacker inputs: logit p_text, logit p_video (imputed 0 = p 0.5 when no video) + has_video, cue hit flags,
    global_encoding one-hot (fixed category list), is_teacher."""
    X = [logit(D.p_text)[:, None]]
    names = ["logit_p_text"]
    for c in extra_text:                                   # further text configs, e.g. fewshot_rag_rules next to LoRA
        X.append(logit(D[f"p_{c}"])[:, None])
        names.append(f"logit_p_{c}")
    if "p_video" in D:
        hv = D.p_video.notna().to_numpy()
        X += [np.where(hv, logit(D.p_video.fillna(0.5)), 0.0)[:, None], hv[:, None].astype(float)]
        names += ["logit_p_video", "has_video"]
    for c in cue_cols:
        X.append(D[c].fillna(0).to_numpy(float)[:, None])
        names.append(c)
    sec = D.global_encoding.fillna("").astype(str).str.strip().str.lower() if "global_encoding" in D else None
    for s in sections:
        X.append((sec == s).to_numpy(float)[:, None])
        names.append(f"section={s}")
    if "is_teacher" in D:
        X.append(D.is_teacher.astype(float).to_numpy()[:, None])
        names.append("is_teacher")
    return np.hstack(X), names


def fit_stacker(X, y, C=1.0):
    if len(set(y)) < 2:
        return None
    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


def predict_stacker(m, X, prior):
    return m.predict_proba(X)[:, 1] if m is not None else np.full(len(X), prior)


def transitions(D, label_col="y"):
    """2x2 transition matrix (Laplace +1) and prior P(y=1) from label sequences within episodes (sheet order)."""
    cnt = np.ones((2, 2))
    for _, g in D.sort_values("line_id").groupby("episode_id"):
        v = g[label_col].to_numpy().astype(int)
        np.add.at(cnt, (v[:-1], v[1:]), 1)
    return cnt / cnt.sum(1, keepdims=True), float(D[label_col].mean())


def hmm_smooth(p, A, prior):
    """Forward-backward with scaled likelihoods e(1) = p/prior, e(0) = (1-p)/(1-prior) (hybrid HMM).
    p: posteriors of one episode in sheet order. Returns smoothed P(state = 1)."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    prior = min(max(prior, EPS), 1 - EPS)
    E = np.stack([(1 - p) / (1 - prior), p / prior], 1)
    n = len(p)
    al = np.zeros((n, 2))
    be = np.ones((n, 2))
    al[0] = np.array([1 - prior, prior]) * E[0]
    al[0] /= al[0].sum()
    for t in range(1, n):
        al[t] = (al[t - 1] @ A) * E[t]
        al[t] /= al[t].sum()
    for t in range(n - 2, -1, -1):
        be[t] = A @ (E[t + 1] * be[t + 1])
        be[t] /= be[t].sum()
    g = al * be
    return g[:, 1] / g.sum(1)


def rolling(D, col, k):
    return D.groupby("episode_id")[col].transform(lambda s: s.rolling(2 * k + 1, center=True, min_periods=1).mean())


def stack_cv(D, sections, cue_cols, roll_k=2, extra_text=()):
    """D: line_id, episode_id, fold, y, p_text, [p_video], cue cols, global_encoding, is_teacher.
    Returns D with p_fusion, p_fusion_roll, p_fusion_hmm (NaN for folds that could not be fitted) and the
    per-fold coefficients."""
    D = D.sort_values("line_id").reset_index(drop=True)
    X, names = design(D, sections, cue_cols, extra_text)
    y = D.y.to_numpy().astype(int)
    f = D.fold.to_numpy()
    for c in ("p_fusion", "p_fusion_roll", "p_fusion_hmm"):
        D[c] = np.nan
    coefs = []
    for k in sorted(set(f[f >= 0])):
        tr, te = np.flatnonzero((f >= 0) & (f != k)), np.flatnonzero(f == k)
        assert k not in set(f[tr]), "stacker leakage"
        if len(tr) == 0 or len(te) == 0:
            continue
        m = fit_stacker(X[tr], y[tr])
        prior = float(y[tr].mean())
        D.loc[te, "p_fusion"] = predict_stacker(m, X[te], prior)
        if m is not None:
            coefs.append(dict(fold=int(k), intercept=float(m.intercept_[0]), **dict(zip(names, m.coef_[0]))))
        A, pr = transitions(D.iloc[tr])
        for _, g in D.iloc[te].groupby("episode_id"):
            D.loc[g.index, "p_fusion_hmm"] = hmm_smooth(g.p_fusion.to_numpy(), A, pr)
    D["p_fusion_roll"] = rolling(D, "p_fusion", roll_k)
    return D, pd.DataFrame(coefs)
