"""Stage I (M7): text + video fusion per LT, nested by fold, plus temporal smoothing.

  python scripts/20_fusion.py                                   # auto-pick the best text / video configs
  python scripts/20_fusion.py --text_config lora_rules --video_config video_lgbm
  python scripts/20_fusion.py --no_video                        # text + metadata only
  python scripts/20_fusion.py --text_config lora_rules --extra_text fewshot_rag_rules   # two text sources
  python scripts/20_fusion.py --vlm      # + Qwen2.5-VL activity-type features (18/19) -> fusion_vlm*

-> work/preds/<LT>__fusion.csv, __fusion_roll.csv, __fusion_hmm.csv; work/reports/fusion.md; work/fusion_choice.json
Auto-pick = highest out-of-fold PR-AUC among configs that cover EVERY fold (the stacker for fold k needs the other
folds' out-of-fold predictions). Picking the config on the same folds is a small optimistic bias; the report says so.
"""
import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import load_dataset
from lt.evaluate import fast_average_precision
from lt.fusion import stack_cv
from lt.preds import save_preds
from lt.report import md_table

ap = argparse.ArgumentParser()
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
ap.add_argument("--text_config", default="auto")
ap.add_argument("--video_config", default="auto")
ap.add_argument("--no_video", action="store_true")
ap.add_argument("--extra_text", nargs="*", default=[],
                help="more text configs as extra stacker inputs (each must cover every fold), e.g. fewshot_rag_rules; "
                     "outputs are then named fusion_multi*, so the single-text fusion stays comparable")
ap.add_argument("--vlm", action="store_true",
                help="add the per-line activity-type features of 19_vlm_features.py; outputs are named *_vlm")
ap.add_argument("--preds_dir", default=str(C.PREDS))
a = ap.parse_args()
pdir = Path(a.preds_dir)
NOT_TEXT = ("video_", "fusion")

df = load_dataset()
all_folds = set(df.fold[df.fold >= 0])
F = pd.read_parquet(C.VIDEO_FEATURES) if C.VIDEO_FEATURES.exists() and not a.no_video else None
VLM = None
if a.vlm:
    if not (C.WORK / "vlm_features.parquet").exists():
        raise SystemExit("work/vlm_features.parquet missing: run scripts/18_vlm_activity.py and 19_vlm_features.py")
    VLM = pd.read_parquet(C.WORK / "vlm_features.parquet")
    VLM = VLM[["line_id", "vlm_has"] + [c for c in VLM.columns if c.startswith("vlm_p_")]]
sections = sorted(df.global_encoding.fillna("").astype(str).str.strip().str.lower().unique())


def candidates(lab, video):
    out = []
    for f in pdir.glob(f"{lab}__*.csv"):
        cfg = f.stem.split("__")[1]
        if f.name.endswith(".oof.csv") or "_limit" in cfg:
            continue
        if video != cfg.startswith("video_") or (not video and cfg.startswith("fusion")):
            continue
        d = pd.read_csv(f)
        if not video and set(d.fold) != all_folds:
            continue
        out.append((fast_average_precision(d.y, d.p), cfg, d))
    return sorted(out, key=lambda t: -np.nan_to_num(t[0], nan=-1))


rep = ["# Fusion (stacker on out-of-fold predictions, nested by fold) + smoothing", "",
       "Stacker: logistic regression on logit p_text, logit p_video (+ has_video), activity-window visual-cue hit "
       "flags of this LT, global_encoding one-hot, is_teacher. For fold k it is fitted on the other folds only. "
       "Smoothing within episode (sheet order): rolling mean over +-2 lines; 2-state HMM with transitions from the "
       "other folds' labels. Config choice uses out-of-fold PR-AUC on the same folds (slight optimism).", ""]
choice = {}
for lab in a.label:
    tc = candidates(lab, False)
    tc_all = list(tc)
    if a.text_config != "auto":
        tc = [t for t in tc if t[1] == a.text_config]
    if not tc:
        print(f"{lab}: no text predictions covering all folds {sorted(all_folds)} "
              f"({a.text_config}); run the text models on every fold first (e.g. 04_run_baselines.py)")
        continue
    pr_t, tname, T = tc[0]
    D = T.rename(columns={"p": "p_text"})[["line_id", "fold", "y", "p_text"]]
    vname, pr_v = None, np.nan
    if not a.no_video:
        vc = candidates(lab, True)
        if a.video_config != "auto":
            vc = [t for t in vc if t[1] == a.video_config]
        if vc:
            pr_v, vname, V = vc[0]
            D = D.merge(V[["line_id", "p"]].rename(columns={"p": "p_video"}), on="line_id", how="left")
    extra = []
    for ec in a.extra_text:
        hit = [t for t in tc_all if t[1] == ec]
        if not hit or ec == tname:
            print(f"{lab}: extra text config {ec} skipped (missing, not covering every fold, or same as main)")
            continue
        D = D.merge(hit[0][2][["line_id", "p"]].rename(columns={"p": f"p_{ec}"}), on="line_id", how="inner")
        extra.append(ec)
    D = D.merge(df[["line_id", "episode_id", "global_encoding", "is_teacher"]], on="line_id")
    pref = C.SHORT[lab] + "-V"
    cue_cols = []
    if F is not None:
        cue_cols = [c for c in F.columns if c.startswith(f"act_cue_{pref}") and c.endswith("_hit")]
        D = D.merge(F[["line_id"] + cue_cols], on="line_id", how="left")
    if VLM is not None:
        D = D.merge(VLM, on="line_id", how="left")
        cue_cols = cue_cols + [c for c in VLM.columns if c != "line_id"]
    out, coefs = stack_cv(D, sections, cue_cols, C.ROLL_LINES, extra)
    tag = ("fusion_multi" if extra else "fusion") + ("_vlm" if a.vlm else "")
    for cfg, col in ((tag, "p_fusion"), (f"{tag}_roll", "p_fusion_roll"), (f"{tag}_hmm", "p_fusion_hmm")):
        o = out.dropna(subset=[col])
        save_preds(pdir, lab, cfg, pd.DataFrame(dict(line_id=o.line_id, fold=o.fold, y=o.y.astype(int), p=o[col])),
                   meta=dict(text_config=tname, extra_text=extra, video_config=vname, cue_cols=cue_cols))
    rep += [f"## {lab}", "", f"text: **{tname}**{' + ' + ', '.join(extra) if extra else ''} (OOF PR-AUC {pr_t:.3f}); "
            f"video: **{vname}** (PR-AUC on lines with video {pr_v:.3f}); {len(out)} lines, "
            f"{int(out.p_video.notna().sum()) if 'p_video' in out else 0} with video.", ""]
    if len(coefs):
        m = coefs.drop(columns="fold").mean().rename("mean coefficient").to_frame()
        m["sd over folds"] = coefs.drop(columns="fold").std()
        rep += [md_table(m.reset_index().rename(columns={"index": "input"})), ""]
    print(f"{lab}: text={tname}{' + ' + str(extra) if extra else ''} video={vname} -> {tag}, {tag}_roll, {tag}_hmm")
    if not extra and not a.vlm:     # fusion_choice.json describes the single-text fusion (used by 17 / dashboard)
        choice[lab] = dict(text_config=tname, text_pr_auc=pr_t, video_config=vname, video_pr_auc=pr_v,
                           cue_cols=cue_cols)
if choice:
    old = json.loads((C.WORK / "fusion_choice.json").read_text()) if (C.WORK / "fusion_choice.json").exists() else {}
    (C.WORK / "fusion_choice.json").write_text(json.dumps({**old, **choice}, indent=1, default=float))
REPORT = C.REPORTS / ((("fusion_multi" if a.extra_text else "fusion") + ("_vlm" if a.vlm else "")) + ".md")
REPORT.write_text("\n".join(rep), encoding="utf-8")
print(f"report: {REPORT}  (run scripts/21_evaluate.py for the comparison table)")
