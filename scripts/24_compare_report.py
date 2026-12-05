"""Comparative report: precision / recall / F1 / kappa / ROC-AUC / PR-AUC for EVERY config, per fold and combined.

  python scripts/21_evaluate.py          # first: writes the work/preds/<LT>__<cfg>.oof.csv files used here
  python scripts/24_compare_report.py

Outputs
  work/reports/comparison.md             summary per LT + one fold-by-fold table per metric
  work/reports/comparison.xlsx           sheets: summary, per_fold, and one wide sheet per metric
  work/reports/comparison_per_fold.csv   long table (label, config, fold, metrics)
  work/reports/comparison_summary.csv    pooled + mean/sd over folds

Definitions
  per fold   metrics on that fold's test lines, with the threshold tuned on the OTHER folds (same as 21_evaluate).
  pooled     all folds concatenated (= the numbers in results.csv).
  mean / sd  macro average over the folds where the metric is defined. Recall, F1 and the AUCs are undefined on a
             fold without positives (CON folds 4 and 5): those folds are left out of mean/sd and shown as blank,
             never as 0. Precision is undefined when the fold has no predicted positives.
Video configs (video_*) are scored only on lines with video coverage (see n).
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

import config as C
from lt.report import md_table

ORDER = ["tfidf_lr", "emb_lr", "zeroshot_rules", "fewshot_rules", "rag_rules", "fewshot_rag_rules", "lora_rules",
         "video_rules", "video_lgbm", "fusion", "fusion_roll", "fusion_hmm", "fusion_multi", "fusion_multi_roll",
         "fusion_multi_hmm"]
METRICS = ["precision", "recall", "F1", "kappa", "ROC_AUC", "PR_AUC"]


def family(cfg):
    if cfg in ("tfidf_lr", "emb_lr"):
        return "baseline"
    if cfg.startswith("lora"):
        return "lora"
    if cfg.endswith("_rules") or cfg.endswith("_mined"):
        return "video" if cfg.startswith("video") else "prompting"
    if cfg.startswith("video"):
        return "video"
    if cfg.startswith("fusion"):
        return "fusion"
    return "other"


def metrics(y, p, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp, fp = int((y & pred).sum()), int(((1 - y) & pred).sum())
    fn, tn = int((y & (1 - pred)).sum()), int(((1 - y) & (1 - pred)).sum())
    pos, ppos = tp + fn, tp + fp
    prec = tp / ppos if ppos else np.nan
    rec = tp / pos if pos else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if pos else np.nan        # undefined without positives
    two = 0 < pos < len(y)
    kap = cohen_kappa_score(y, pred) if two else np.nan     # kappa vs an all-negative truth is meaningless
    return dict(n=len(y), positives=pos, prevalence=pos / len(y) if len(y) else np.nan, TP=tp, FP=fp, FN=fn, TN=tn,
                precision=prec, recall=rec, F1=f1, kappa=kap,
                ROC_AUC=roc_auc_score(y, p) if two else np.nan,
                PR_AUC=average_precision_score(y, p) if two else np.nan)


ap = argparse.ArgumentParser()
ap.add_argument("--preds_dir", default=str(C.PREDS))
a = ap.parse_args()

files = sorted(p for p in Path(a.preds_dir).glob("*__*.oof.csv") if p.name.count(".") == 2)
rows, summ = [], []
for path in files:
    label, cfg = path.name[:-len(".oof.csv")].split("__")
    if "_limit" in cfg or label not in C.LABELS:
        continue
    o = pd.read_csv(path)
    for k, g in o.groupby("fold"):
        rows.append(dict(label=label, config=cfg, family=family(cfg), fold=int(k),
                         episodes=" ".join(str(e) for e in sorted(g.episode_id.unique())),
                         thr=float(g.thr.iloc[0]), **metrics(g.y, g.p, g.pred)))
    pooled = metrics(o.y, o.p, o.pred)
    summ.append(dict(label=label, config=cfg, family=family(cfg), folds=o.fold.nunique(), **pooled))
if not rows:
    raise SystemExit(f"no *.oof.csv in {a.preds_dir}: run scripts/21_evaluate.py first")

PF = pd.DataFrame(rows)
S = pd.DataFrame(summ)
for m in METRICS:                                 # macro over folds where the metric is defined
    g = PF.groupby(["label", "config"])[m]
    S = S.merge(g.mean().rename(f"{m}_mean").reset_index(), on=["label", "config"])
    S = S.merge(g.std(ddof=0).rename(f"{m}_sd").reset_index(), on=["label", "config"])
    S = S.merge(g.count().rename(f"{m}_folds").reset_index(), on=["label", "config"])
RC = C.WORK / "results.csv"
if RC.exists() and RC.stat().st_mtime < max(p.stat().st_mtime for p in files) - 60:
    print(f"WARNING: {RC.name} is older than the .oof.csv files (21_evaluate.py could not write it?): the F1 CI / "
          "seg_F1 columns are from the previous run. Close results.csv in Excel and rerun 21_evaluate.py.")
if RC.exists():                                    # episode-clustered bootstrap CIs from 21_evaluate
    ci = pd.read_csv(RC)[["label", "config", "F1_lo", "F1_hi", "PR_AUC_lo", "PR_AUC_hi", "seg_F1"]]
    S = S.merge(ci, on=["label", "config"], how="left")
rank = lambda c: ORDER.index(c) if c in ORDER else len(ORDER)  # noqa: E731
for D in (PF, S):
    D["_o"] = D.config.map(rank)
PF = PF.sort_values(["label", "_o", "config", "fold"]).drop(columns="_o")
S = S.sort_values(["label", "_o", "config"]).drop(columns="_o")
C.REPORTS.mkdir(parents=True, exist_ok=True)
PF.to_csv(C.REPORTS / "comparison_per_fold.csv", index=False)
S.to_csv(C.REPORTS / "comparison_summary.csv", index=False)


def wide(metric):
    w = PF.pivot_table(index=["label", "config"], columns="fold", values=metric, aggfunc="first")
    w.columns = [f"fold{c}" for c in w.columns]
    w = w.reset_index().merge(S[["label", "config", metric, f"{metric}_mean", f"{metric}_sd"]]
                              .rename(columns={metric: "pooled", f"{metric}_mean": "mean", f"{metric}_sd": "sd"}),
                              on=["label", "config"])
    w["_o"] = w.config.map(rank)
    return w.sort_values(["label", "_o"]).drop(columns="_o")


xl = C.REPORTS / "comparison.xlsx"
try:
    with pd.ExcelWriter(xl) as w:
        S.to_excel(w, sheet_name="summary", index=False)
        PF.to_excel(w, sheet_name="per_fold", index=False)
        for m in METRICS:
            wide(m).to_excel(w, sheet_name=m, index=False)
except PermissionError:
    print(f"WARNING: {xl.name} is open in Excel - not updated. Close it and rerun.")

# ---------------------------------------------------------------- markdown
fold_eps = PF[PF.config == PF.config.iloc[0]].drop_duplicates("fold")[["fold", "episodes"]]
out = ["# Comparative report: all configs, per fold and combined", "",
       "Per fold = that fold's test episodes, threshold tuned on the other folds. Pooled = all folds together "
       "(same as results.csv). mean ± sd = over folds where the metric is defined; blank = undefined "
       "(no positives in the fold, or no predicted positives for precision). F1 95% CI = episode-clustered bootstrap "
       "from 21_evaluate. Video configs are scored on lines with video only.", "",
       "Folds (test episodes): " + "; ".join(f"fold {int(r.fold)}: {r.episodes}" for r in fold_eps.itertuples()), ""]
for lab in C.LABELS:
    s = S[S.label == lab]
    if s.empty:
        continue
    t = s[["config", "family", "n", "prevalence", "precision", "recall", "F1"]].copy()
    if "F1_lo" in s:
        t["F1 95% CI"] = [f"[{lo:.3f}, {hi:.3f}]" if lo == lo else "" for lo, hi in zip(s.F1_lo, s.F1_hi)]
    t["F1 mean±sd (folds)"] = [f"{m:.3f} ± {d:.3f} ({int(k)})" if m == m else "" for m, d, k in
                               zip(s.F1_mean, s.F1_sd, s.F1_folds)]
    t["kappa"], t["ROC_AUC"], t["PR_AUC"] = s.kappa.values, s.ROC_AUC.values, s.PR_AUC.values
    best = {m: s.loc[s[m].idxmax(), "config"] for m in ("F1", "ROC_AUC", "PR_AUC") if s[m].notna().any()}
    out += [f"## {lab}", "", f"Base rate {s.prevalence.max():.3f}. Best pooled: "
            + ", ".join(f"{m} = **{c}**" for m, c in best.items()), "", "### Combined (all folds)", "", md_table(t), ""]
    no_pos = sorted(PF[(PF.label == lab) & (PF.positives == 0)].fold.unique())
    if no_pos:
        out += [f"Folds without {lab} positives: {[int(f) for f in no_pos]} (recall/F1/AUC undefined there).", ""]
    for m in METRICS:
        wm = wide(m)
        wm = wm[wm.label == lab].drop(columns="label")
        out += [f"### {m} per fold", "", md_table(wm), ""]
(C.REPORTS / "comparison.md").write_text("\n".join(out), encoding="utf-8")

with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(S[["label", "config", "n", "precision", "recall", "F1", "F1_mean", "F1_sd", "ROC_AUC", "PR_AUC"]]
          .round(3).to_string(index=False))
print(f"\nreport: {C.REPORTS / 'comparison.md'}\n        {xl}")
