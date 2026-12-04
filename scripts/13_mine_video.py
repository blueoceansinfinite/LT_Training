"""Stage H (M6): video mining -> work/mining/video_<LT>.csv, work/reports/video_mining_<LT>.png, work/reports/video_mining.md

  python scripts/13_mine_video.py [--B 1000]

Uses all non-Hi-Design lines with video (descriptive evidence for the human review of visual_cues; the video
MODELS in 16 are trained per fold). Run 15_video_features.py first.
"""
import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import load_dataset
from lt.mining_video import binary_features, gesture_stats, mine
from lt.report import md_table

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args()

df = load_dataset()
F = pd.read_parquet(C.VIDEO_FEATURES)
F = F.merge(df[["line_id"] + C.LABELS], on="line_id")
F = F[F.has_video & (F.fold >= 0)].reset_index(drop=True)
(C.WORK / "mining").mkdir(parents=True, exist_ok=True)
rep = ["# Video mining: which gestures go with each LT", "",
       f"{len(F)} lines with video from {F.episode_id.nunique()} episodes. OR = pooled odds ratio (Haldane +0.5) with "
       f"episode-clustered bootstrap 95% CI (B={a.B}); MH_OR = Mantel-Haenszel OR stratified by episode "
       "(within-episode comparison). Windows: line = line +-1 s, act = +-30 s. Descriptive only: thresholds in "
       "rules/gestures.json are still GUESSES.", ""]
for lab in C.LABELS:
    d = F.dropna(subset=[lab])
    R = mine(d, d[lab].astype(int).to_numpy(), d.episode_id.to_numpy(), a.B)
    R.insert(0, "label", lab)
    R.to_csv(C.WORK / "mining" / f"video_{lab}.csv", index=False)
    show = R[(R.window == "act") & (R.n_x >= 20)].head(12)
    rep += [f"## {lab} (base rate {d[lab].mean():.3f})", "",
            md_table(show[["feature", "n_x", "episodes_with_x", "prev_when_1", "prev_when_0", "OR", "OR_lo", "OR_hi",
                           "MH_OR", "MH_lo", "MH_hi", "p_y_given_x"]]), ""]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = R[(R.window == "act") & (R.n_x >= 20)].dropna(subset=["OR_lo"]).sort_values("OR")
        if len(p):
            fig, ax = plt.subplots(figsize=(7, 0.32 * len(p) + 1.5))
            yy = np.arange(len(p))
            ax.errorbar(p.OR, yy, xerr=[p.OR - p.OR_lo, p.OR_hi - p.OR], fmt="o", color="#1F7AE0", ecolor="#9BB8E8")
            ax.axvline(1, color="#888", lw=1)
            ax.set_xscale("log")
            ax.set_yticks(yy, p.feature)
            ax.set_xlabel("odds ratio (episode-clustered 95% CI), activity window")
            ax.set_title(lab)
            fig.tight_layout()
            fig.savefig(C.REPORTS / f"video_mining_{lab}.png", dpi=120)
            plt.close(fig)
    except ImportError:
        pass

# the group rule, explicitly
if "constructivism" in F:
    X = binary_features(F)
    rep += ["## Group rule evidence: P(CON=1 | group_cluster) vs base rate", ""]
    rows = []
    for c in ["act_group_cluster", "line_group_cluster", "act_cue_CON-V1", "act_facing_each_other"]:
        if c in X:
            s = gesture_stats(X[c].to_numpy(), F.constructivism.astype(int).to_numpy(), F.episode_id.to_numpy(), a.B)
            rows.append(dict(feature=c, **{k: s[k] for k in ("n_x", "episodes_with_x", "p_y_given_x", "base_rate",
                                                                 "OR", "OR_lo", "OR_hi", "MH_OR")}))
    rep += [md_table(pd.DataFrame(rows)) if rows else "(no group features)", ""]
(C.REPORTS / "video_mining.md").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep[-12:]))
print(f"\nreport: {C.REPORTS / 'video_mining.md'}")
