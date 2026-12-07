"""Gesture mining per LT: the video counterpart of the text trigger-word mining (02_mine_text.py), plus what the
trained video model actually uses.

  python scripts/15_video_features.py      # per-line gesture features (after any offset / gestures.json change)
  python scripts/13_mine_video.py          # pooled OR + Mantel-Haenszel OR with episode-bootstrap CIs (reused here)
  python scripts/21_evaluate.py            # text OOF predictions (for the 'missed by text' column)
  python scripts/25_gesture_mining.py [--text_config lora_rules] [--min_episodes 5]

For every gesture/state/object/visual-cue indicator ("present in the window"; line = line +-1 s, act = +-30 s)
and every LT, one row with three kinds of evidence:

  DATA MINING (like the words)
    z, delta         weighted log-odds with informative Dirichlet prior (Monroe et al. 2008), the SAME formula as
                     the text n-gram mining: lines of LT=1 vs LT=0, prior from the gesture's overall frequency.
    lift             P(LT | gesture) / base rate
    OR [CI], MH_OR [CI]   from 13_mine_video (pooled; within-episode Mantel-Haenszel). MH is the honest one:
                     it compares lines of the same lesson, so camera angle / class size cannot fake an effect.
    folds_agree      in how many of the 6 training splits (all folds but k, like text_<LT>_fold<k>.csv) the
                     within-episode MH log-OR has the same sign as on all data.
  MODEL (video_lgbm, retrained here per fold exactly as in 16_train_video.py; SHAP on test folds only)
    shap_importance  mean |SHAP| (log-odds) summed over the gesture's columns in that window (mean/max/hit)
    shap_shift       mean SHAP when the gesture is present minus when absent: + pushes the model towards the LT
  TEXT MODEL GAP
    missed_by_text   P(gesture | LT line the text model MISSED) / P(gesture | LT line it found)  (>1: the gesture
                     marks LT activity that the transcript model misses -> where video can add to fusion)

verdict: robust+ / robust- = MH CI excludes 1 AND >= 5/6 folds agree AND the model uses it in the same direction;
between-class = pooled OR CI excludes 1 but MH does not (differs between lessons, not within one);
too rare = < min_episodes episodes or < 20 lines. Descriptive evidence for the human review of rules/*.json
visual_cues; gestures.json thresholds are still GUESSES until the QA review is done.

Outputs: work/mining/gesture_<LT>.csv, work/reports/gesture_mining.md, work/reports/gesture_mining.xlsx
(one sheet per LT + 'gesture_x_LT' matrix).
"""
import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import load_dataset
from lt.mining_video import _counts, _mh, binary_features
from lt.report import md_table
from lt.video_features import feature_columns
from lt.video_models import lgbm_cv

ap = argparse.ArgumentParser()
ap.add_argument("--text_config", default="lora_rules", help="text config whose OOF errors fill missed_by_text")
ap.add_argument("--min_episodes", type=int, default=C.MIN_EPISODE_SUPPORT)
ap.add_argument("--min_lines", type=int, default=20)
ap.add_argument("--top", type=int, default=15)
a = ap.parse_args()


def kind(feat):
    if feat.startswith("cue_"):
        return "rule visual cue"
    if feat.startswith("obj_"):
        return "object"
    if feat.startswith(("teacher_", "standing_teacher", "pointing", "writing", "gesticulating", "facing_board")):
        return "teacher"
    if feat.startswith(("student_", "hand_raised", "heads_down")):
        return "student"
    return "class"


def log_odds(x, y, prior_scale=C.MINING_PRIOR_SCALE):
    """Monroe et al. weighted log-odds of 'gesture present' in LT=1 vs LT=0 lines (same form as lt/mining_text)."""
    y1, y0 = float((x & y).sum()), float((x & (1 - y)).sum())
    n1, n0 = float(y.sum()), float((1 - y).sum())
    alpha, a0 = prior_scale * (y1 + y0), prior_scale * (n1 + n0)
    if y1 + y0 == 0:
        return np.nan, np.nan
    delta = np.log((y1 + alpha) / (n1 + a0 - y1 - alpha)) - np.log((y0 + alpha) / (n0 + a0 - y0 - alpha))
    return float(delta / np.sqrt(1.0 / (y1 + alpha) + 1.0 / (y0 + alpha))), float(delta)


def mh_log(x, y, codes, n_ep):
    v = _mh(_counts(x, y, codes, n_ep))
    return np.log(v) if v and np.isfinite(v) and v > 0 else np.nan


def gesture_key(col):
    """'act_hand_raised_max' -> 'act_hand_raised'; 'act_cue_BEH-V3_hit' -> 'act_cue_BEH-V3'."""
    for suf in ("_mean", "_max", "_hit"):
        if col.endswith(suf):
            return col[:-len(suf)]
    return col


df = load_dataset()
F = pd.read_parquet(C.VIDEO_FEATURES).merge(df[["line_id"] + C.LABELS], on="line_id")
F = F[F.has_video & (F.fold >= 0)].reset_index(drop=True)
X = binary_features(F)
cols = feature_columns(F)
keys = pd.Series([gesture_key(c) for c in cols], index=cols)
codes, eps = pd.factorize(F.episode_id)
folds = F.fold.to_numpy()
print(f"{len(F)} lines with video, {F.episode_id.nunique()} episodes, {X.shape[1]} gesture indicators, "
      f"{len(cols)} model features")

tables = {}
for lab in C.LABELS:
    y = F[lab].astype(int).to_numpy()
    # ---- model: per-fold video_lgbm, signed SHAP on test folds
    p, _, contrib = lgbm_cv(F, y, folds, cols, C.SEED, return_contrib=True)
    scored = np.isfinite(contrib).all(1)
    G = pd.DataFrame(contrib, columns=cols).T.groupby(keys).sum(min_count=1).T     # rows x gesture keys
    from sklearn.metrics import average_precision_score
    model_pr = average_precision_score(y[scored], p[scored]) if scored.any() and len(set(y[scored])) > 1 else np.nan
    # ---- text model errors
    tp_ = C.PREDS / f"{lab}__{a.text_config}.oof.csv"
    T = pd.read_csv(tp_)[["line_id", "pred"]] if tp_.exists() else None
    tpred = F[["line_id"]].merge(T, on="line_id", how="left").pred.to_numpy() if T is not None else None
    # ---- association table from 13 (bootstrap CIs)
    vm = C.WORK / "mining" / f"video_{lab}.csv"
    M = pd.read_csv(vm) if vm.exists() else None
    if M is None:
        print(f"WARNING: {vm} missing - run scripts/13_mine_video.py for the OR/MH CIs")
    rows = []
    for c in X.columns:
        x = X[c].to_numpy().astype(int)
        win, feat = c.split("_", 1)
        n_x, ep_x = int(x.sum()), int(len(set(codes[x == 1])))
        z, delta = log_odds(x, y)
        full = mh_log(x, y, codes, len(eps))
        agree = n_def = 0
        for k in sorted(set(folds)):
            tr = folds != k
            s = mh_log(x[tr], y[tr], codes[tr], len(eps))
            if np.isfinite(s) and np.isfinite(full):
                n_def += 1
                agree += np.sign(s) == np.sign(full)
        r = dict(label=lab, window=win, gesture=feat, kind=kind(feat), n_x=n_x, episodes_with_x=ep_x,
                 p_lt_given_x=(x & y).sum() / n_x if n_x else np.nan, base_rate=y.mean(),
                 z=z, delta=delta, folds_agree=f"{agree}/{n_def}" if n_def else "", _agree=agree)
        r["lift"] = r["p_lt_given_x"] / r["base_rate"] if r["base_rate"] else np.nan
        if c in G.columns:
            g = G[c].to_numpy()
            ok = scored & np.isfinite(g)
            r["shap_importance"] = float(np.abs(g[ok]).mean()) if ok.any() else np.nan
            on, off = ok & (x == 1), ok & (x == 0)
            r["shap_shift"] = float(g[on].mean() - g[off].mean()) if on.any() and off.any() else np.nan
        if tpred is not None:
            fn = (y == 1) & (tpred == 0)
            tp = (y == 1) & (tpred == 1)
            pf, pt = x[fn].mean() if fn.any() else np.nan, x[tp].mean() if tp.any() else np.nan
            r["missed_by_text"] = pf / pt if pt and pt == pt else np.nan
        rows.append(r)
    R = pd.DataFrame(rows)
    if M is not None:
        R = R.merge(M.rename(columns={"feature": "gesture"})[["window", "gesture", "OR", "OR_lo", "OR_hi", "MH_OR",
                                                              "MH_lo", "MH_hi"]], on=["window", "gesture"], how="left")

    def verdict(r):
        if r.n_x < a.min_lines or r.episodes_with_x < a.min_episodes:
            return "too rare"
        mh_lo, mh_hi = r.get("MH_lo", np.nan), r.get("MH_hi", np.nan)
        shift = r.get("shap_shift", np.nan)
        if mh_lo > 1 and r._agree >= 5 and not shift < 0:
            return "robust+"
        if mh_hi < 1 and r._agree >= 5 and not shift > 0:
            return "robust-"
        if r.get("OR_lo", np.nan) > 1 or r.get("OR_hi", np.nan) < 1:
            return "between-class"
        return "weak / none"

    R["verdict"] = R.apply(verdict, axis=1)
    R = R.drop(columns="_agree").sort_values(["window", "z"], ascending=[True, False])
    R.attrs["model_pr"] = model_pr
    (C.WORK / "mining").mkdir(parents=True, exist_ok=True)
    R.to_csv(C.WORK / "mining" / f"gesture_{lab}.csv", index=False)
    tables[lab] = R
    top = R[(R.window == "act") & (R.verdict != "too rare")]
    print(f"{lab}: video_lgbm OOF PR-AUC {model_pr:.3f} | top + {top.head(5).gesture.tolist()} | "
          f"top - {top.tail(3).gesture.tolist()[::-1]}")

# ---------------------------------------------------------------- report
show = ["gesture", "kind", "n_x", "episodes_with_x", "p_lt_given_x", "lift", "z", "OR", "MH_OR", "MH_lo", "MH_hi",
        "folds_agree", "shap_importance", "shap_shift", "missed_by_text", "verdict"]
out = ["# Gesture mining: which gestures go with each LT (data mining + video model)", "",
       f"{len(F)} lines with video from {F.episode_id.nunique()} episodes. Activity window (+-30 s) shown; the line "
       "window (+-1 s) is in the CSV / xlsx. z = weighted log-odds (same formula as the text n-gram mining). "
       "MH_OR = within-lesson odds ratio with episode-bootstrap 95% CI. folds_agree = training splits with the same "
       "MH direction. shap_* from video_lgbm on test folds (log-odds). missed_by_text > 1: the gesture is more common "
       f"in LT lines that {a.text_config} missed than in those it found. Offsets and gestures.json thresholds are "
       "as configured when 15_video_features.py last ran.", ""]
for lab, R in tables.items():
    r = R[(R.window == "act") & (R.verdict != "too rare")]
    cols_ = [c for c in show if c in r.columns]
    out += [f"## {lab} (base rate {R.base_rate.iloc[0]:.3f}; video_lgbm OOF PR-AUC {R.attrs['model_pr']:.3f})", "",
            "Verdicts: " + ", ".join(f"{v} {n}" for v, n in R[R.window == "act"].verdict.value_counts().items()), "",
            f"### Gestures that go WITH {lab} (top {a.top} by z)", "", md_table(r[r.z > 0].head(a.top)[cols_]), "",
            f"### Gestures that go AGAINST {lab}", "", md_table(r[r.z < 0].sort_values("z").head(a.top)[cols_]), "",
            "### What the video model relies on most (mean |SHAP|)", "",
            md_table(R[R.window == "act"].sort_values("shap_importance", ascending=False).head(10)
                     [["gesture", "kind", "shap_importance", "shap_shift", "z", "verdict"]]), ""]
allR = pd.concat(tables.values())
act = allR[allR.window == "act"]
mat = act.pivot_table(index=["gesture", "kind"], columns="label", values="z", aggfunc="first")
ver = act.pivot_table(index=["gesture", "kind"], columns="label", values="verdict", aggfunc="first")
mat = mat.round(2).astype(str) + " (" + ver.reindex_like(mat).fillna("") + ")"
out += ["## Gesture x LT (z, verdict), activity window", "", md_table(mat.reset_index()), ""]
(C.REPORTS / "gesture_mining.md").write_text("\n".join(out), encoding="utf-8")
xl = C.REPORTS / "gesture_mining.xlsx"
try:
    with pd.ExcelWriter(xl) as w:
        for lab, R in tables.items():
            R.to_excel(w, sheet_name=lab[:31], index=False)
        mat.reset_index().to_excel(w, sheet_name="gesture_x_LT", index=False)
except PermissionError:
    print(f"WARNING: {xl.name} is open in Excel - not updated. Close it and rerun.")
print(f"\nreport: {C.REPORTS / 'gesture_mining.md'}\n        {xl}")
