"""Video models per LT: video_rules (no training) and video_lgbm (per fold, class-balanced, small trees)."""
import numpy as np
import pandas as pd

LGBM_PARAMS = dict(objective="binary", learning_rate=0.05, n_estimators=300, num_leaves=15, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
                   n_jobs=1)  # GUESS - tune. n_jobs=1: a second OpenMP runtime next to torch segfaults (seen on macOS)


def rule_weights(rules, strength_weight):
    """{cue_id: signed weight} from the rule JSON's visual_cues (direction x strength)."""
    w = {}
    for c in rules.get("visual_cues", []):
        s = strength_weight.get(c.get("strength"), 1)
        w[c["id"]] = -s if c.get("direction") == "argues_against" else s
    return w


def video_rules_p(F, weights):
    """Weighted sum of activity-window rule-hit fractions -> p = sigmoid(score - 1). Rank-based metrics and the
    out-of-fold threshold make the exact squashing irrelevant; no parameters are fitted."""
    score = np.zeros(len(F))
    used = []
    for cid, w in weights.items():
        c = f"act_cue_{cid}_mean"
        if c in F:
            score += w * F[c].fillna(0).to_numpy()
            used.append(cid)
    return 1 / (1 + np.exp(-(score - 1))), used


def fit_lgbm(X, y, seed=42):
    import lightgbm as lgb
    pos = max(int(y.sum()), 1)
    m = lgb.LGBMClassifier(**LGBM_PARAMS, scale_pos_weight=(len(y) - pos) / pos, random_state=seed)
    m.fit(X, y)
    return m


def lgbm_cv(F, y, folds, cols, seed=42, return_contrib=False):
    """Per fold: fit on the other (non-negative) folds, predict fold k. Returns p (NaN for unused rows) and
    mean |SHAP| per feature (LightGBM pred_contrib) over the test folds. With return_contrib=True also the
    per-row SHAP matrix (rows x cols, log-odds units, NaN for rows not scored by a fitted model)."""
    assert not set(cols) & {"line_id", "episode_id", "fold"}, "identifier columns passed as features"
    p = np.full(len(F), np.nan)
    contrib_all = np.full((len(F), len(cols)), np.nan) if return_contrib else None
    shap_sum, n = np.zeros(len(cols)), 0
    X = F[cols].to_numpy(float)
    for k in sorted(set(folds[folds >= 0])):
        tr, te = np.flatnonzero((folds >= 0) & (folds != k)), np.flatnonzero(folds == k)
        if len(te) == 0:
            continue
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        m = fit_lgbm(X[tr], y[tr], seed)
        p[te] = m.predict_proba(X[te])[:, 1]
        contrib = m.booster_.predict(X[te], pred_contrib=True, num_threads=1)[:, :-1]
        shap_sum += np.abs(contrib).sum(0)
        n += len(te)
        if return_contrib:
            contrib_all[te] = contrib
    shap = pd.Series(shap_sum / max(n, 1), index=cols).sort_values(ascending=False)
    return (p, shap, contrib_all) if return_contrib else (p, shap)
