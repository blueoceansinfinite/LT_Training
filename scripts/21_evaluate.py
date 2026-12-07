"""Compare every saved configuration per LT -> work/results.csv, work/reports/results.md,
per-episode kappa box plots, and error-analysis workbooks (top-50 FP/FN per LT).

  python scripts/21_evaluate.py [--B 1000] [--preds_dir work/preds]
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

import config as C
from _common import load_dataset
from lt.dataset import fmt_line
from lt.evaluate import evaluate, point_metrics
from lt.report import md_table
from lt.rules import cue_hits, load_rules

ABLATION = ["tfidf_lr", "emb_lr", "zeroshot_rules", "zeroshot_rules_mined", "fewshot_rules", "fewshot_rules_mined",
            "rag_rules", "rag_rules_mined", "fewshot_rag_rules", "fewshot_rag_rules_mined", "lora_rules",
            "lora_rules_compact", "video_rules", "video_lgbm", "fusion", "fusion_roll", "fusion_hmm",
            "fusion_multi", "fusion_multi_roll", "fusion_multi_hmm"]

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=1000, help="bootstrap resamples (episodes)")
ap.add_argument("--preds_dir", default=str(C.PREDS))
ap.add_argument("--top", type=int, default=50)
a = ap.parse_args()
LOCKED = []


def save(write, path):
    """Write one output; a file open in Excel (Windows locks it) is reported and skipped instead of crashing."""
    try:
        write(path)
    except PermissionError:
        LOCKED.append(Path(path).name)
        print(f"WARNING: {Path(path).name} is open in another program (Excel?) - NOT updated. Close it and rerun.")

df = load_dataset()
info = df.set_index("line_id")
res, per_ep = [], []
files = sorted(p for p in Path(a.preds_dir).glob("*__*.csv") if not p.name.endswith(".oof.csv"))
for path in files:
    label, cfg = path.stem.split("__")
    if "_limit" in cfg or "." in cfg:
        continue        # smoke/partial runs and dotted names (e.g. '.oof' = our own output from a previous run)
    d = pd.read_csv(path)
    d["episode_id"] = d.line_id.map(info.episode_id)
    hd = d.line_id.map(info.fold) < 0
    assert not hd.any(), f"{path.name}: Hi-Design lines in predictions"
    s, pe, o = evaluate(d, a.B)
    res.append(dict(label=label, config=cfg, **s))
    per_ep.append(pe.assign(label=label, config=cfg))
    o.to_csv(path.with_name(path.stem + ".oof.csv"), index=False)
    print(f"{label:15s} {cfg:22s} F1 {s['F1']:.3f} [{s['F1_lo']:.3f},{s['F1_hi']:.3f}] kappa {s['kappa']:.3f} "
          f"PR-AUC {s['PR_AUC']:.3f} n={s['n']}")
if not res:
    raise SystemExit(f"no prediction files in {a.preds_dir}")
R = pd.DataFrame(res)
R["_o"] = R.config.map(lambda c: ABLATION.index(c) if c in ABLATION else len(ABLATION))
R = R.sort_values(["label", "_o", "config"]).drop(columns="_o")
save(lambda f: R.to_csv(f, index=False), C.WORK / "results.csv")
PE = pd.concat(per_ep)
save(lambda f: PE.to_csv(f, index=False), C.WORK / "per_episode_kappa.csv")

cols = ["config", "folds", "n", "prevalence", "thr", "F1", "F1_lo", "F1_hi", "precision", "recall", "kappa", "kappa_lo", "kappa_hi",
        "ROC_AUC", "PR_AUC", "PR_AUC_lo", "PR_AUC_hi", "F1_fold_sd", "seg_F1", "folds_without_positives"]
out = ["# Results (cross-validated, episode-grouped folds)", "",
       f"Thresholds for fold k tuned on the other folds only. 95% CIs: episode-clustered bootstrap (B={a.B}). "
       "Segment F1: activity segments (runs) matched at >= 50% overlap. Video configs (video_*) are scored on the "
       "lines with video coverage only (see n). fusion_* = stacker on out-of-fold text + video predictions "
       "(scripts/20_fusion.py); _roll / _hmm = temporal smoothing.", ""]
IC = C.WORK / "intercoder.csv"
ic = pd.read_csv(IC).set_index("label") if IC.exists() else None
out += [("Human inter-coder kappa (ceiling): " + ", ".join(f"{l} {ic.loc[l, 'kappa_line']:.3f}" for l in ic.index)
         if ic is not None else "Human inter-coder kappa: not available (run scripts/23_intercoder_kappa.py with two "
         "coders' sheets)."), ""]
partial = R[R.folds < C.N_FOLDS]
if len(partial):
    out += [f"**Warning: {len(partial)} row(s) cover fewer than {C.N_FOLDS} folds** "
            f"({', '.join(sorted(set(partial.config)))}). They are scored on different lines from the full-CV rows "
            "(compare n and prevalence), so rows are not directly comparable. Rows with 1 fold use a FIXED threshold "
            "of 0.5 (nothing to tune on), so their F1/precision/recall/kappa are untuned: compare ROC_AUC/PR_AUC.", ""]
for lab in C.LABELS:
    r = R[R.label == lab]
    if len(r):
        out += [f"## {lab}", "", md_table(r[[c for c in cols if c in r.columns]]), ""]
        if C.N_FOLDS > 1 and len(r[r.folds < C.N_FOLDS]) and len(r[r.folds == C.N_FOLDS]):
            f_sub = sorted(pd.read_csv(Path(a.preds_dir) / f"{lab}__{r[r.folds < C.N_FOLDS].config.iloc[0]}.csv",
                                       usecols=["fold"]).fold.unique())
            m_rows = []
            for cfg in r.config:                  # every config restricted to the same folds -> same lines
                o = pd.read_csv(Path(a.preds_dir) / f"{lab}__{cfg}.oof.csv")
                o = o[o.fold.isin(f_sub)]
                if len(o):
                    pm = point_metrics(o.y.to_numpy(), o.p.to_numpy(), o.pred.to_numpy())
                    m_rows.append(dict(config=cfg, n=len(o), ROC_AUC=pm["ROC_AUC"], PR_AUC=pm["PR_AUC"]))
            out += [f"Same lines only (folds {[int(f) for f in f_sub]}), threshold-free metrics:", "",
                    md_table(pd.DataFrame(m_rows)), ""]
save(lambda f: f.write_text("\n".join(out), encoding="utf-8"), C.REPORTS / "results.md")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for lab in C.LABELS:
        p = PE[(PE.label == lab)].dropna(subset=["kappa"])
        if p.empty:
            continue
        cfgs = [c for c in R[R.label == lab].config]
        fig, ax = plt.subplots(figsize=(1.2 * len(cfgs) + 2, 4))
        ax.boxplot([p[p.config == c].kappa for c in cfgs])
        if ic is not None and lab in ic.index:
            ax.axhline(ic.loc[lab, "kappa_line"], color="#F2542D", ls="--", lw=1.2, label="human inter-coder kappa")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xticks(range(1, len(cfgs) + 1), cfgs)
        ax.set_ylabel("per-episode kappa")
        ax.set_title(lab)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(C.REPORTS / f"kappa_per_episode_{lab}.png", dpi=120)
        plt.close(fig)
except ImportError:
    pass

# error analysis for the best config per LT (by PR-AUC)
VF = pd.read_parquet(C.VIDEO_FEATURES).set_index("line_id") if C.VIDEO_FEATURES.exists() else None


def gsum(line_id):
    from lt.video_features import gesture_summary
    if VF is None:
        return "(video features not built: scripts/15_video_features.py)"
    return gesture_summary(VF.loc[line_id]) if line_id in VF.index and VF.loc[line_id, "has_video"] else "(no video)"


for lab in C.LABELS:
    r = R[R.label == lab].dropna(subset=["PR_AUC"])
    if r.empty:
        continue
    best = r.sort_values("PR_AUC", ascending=False).config.iloc[0]
    o = pd.read_csv(Path(a.preds_dir) / f"{lab}__{best}.oof.csv")
    try:
        rules = load_rules(lab, allow_draft=True)
    except Exception:  # noqa: BLE001
        rules = None
    sheets = {}
    for kind, sel in (("false_positives", o[(o.y == 0)].sort_values("p", ascending=False)),
                      ("false_negatives", o[(o.y == 1)].sort_values("p"))):
        rows = []
        for t in sel.head(a.top).itertuples():
            ln = info.loc[t.line_id]
            rows.append(dict(line_id=t.line_id, episode_id=ln.episode_id, row_in_sheet=ln.row_in_sheet, fold=t.fold,
                             p=t.p, thr=t.thr, y=t.y, section=ln.global_encoding,
                             context_before="\n".join(fmt_line(c["speaker"], c["text"], c["annotation"]) for c in list(ln.ctx_before)),
                             target=fmt_line(ln.speaker, ln.text, ln.annotation),
                             context_after="\n".join(fmt_line(c["speaker"], c["text"], c["annotation"]) for c in list(ln.ctx_after)),
                             rules_fired=", ".join(cue_hits(rules, ln.text)) if rules else "",
                             gesture_summary=gsum(t.line_id), reviewer_comment=""))
        sheets[kind] = pd.DataFrame(rows)
    xl = C.REPORTS / f"errors_{lab}__{best}.xlsx"
    try:
        with pd.ExcelWriter(xl) as w:
            for k, v in sheets.items():
                v.to_excel(w, sheet_name=k, index=False)
    except PermissionError:                       # workbook open in Excel (Windows locks it)
        LOCKED.append(xl.name)
        print(f"WARNING: {xl.name} is open in Excel - not updated. Close it and rerun 21_evaluate.py.")
        continue
    print(f"error analysis: {xl}")
print(f"results: {C.REPORTS / 'results.md'}")
if LOCKED:
    print(f"\nWARNING: {len(LOCKED)} output(s) NOT updated because they were open: {', '.join(LOCKED)}. "
          "Close them and rerun 21_evaluate.py (24_compare_report.py reads results.csv).")
