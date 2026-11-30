"""Stage D: trigger words/phrases per LT.

  python scripts/02_mine_text.py                  # all LTs: all-data mining (insight) + one file per fold (CV)
Outputs work/mining/text_<LT>.csv, text_<LT>_fold<k>.csv (train folds only), speech_acts_<LT>.csv, text_<LT>.png
"""
import argparse
import json

import _common  # noqa: F401
import pandas as pd
import config as C
from _common import load_dataset
from lt.mining_text import NgramIndex, speech_act_table

ap = argparse.ArgumentParser()
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
a = ap.parse_args()

df = load_dataset()
df = df[df.fold >= 0]                                   # Hi-Design never mined
out = C.WORK / "mining"
out.mkdir(parents=True, exist_ok=True)
kw = dict(min_episodes=C.MIN_EPISODE_SUPPORT, prior_scale=C.MINING_PRIOR_SCALE)
idx = NgramIndex(df, C.NGRAM_MAX)                       # n-grams computed once for all LTs and folds
for lab in a.label:
    m = idx.mine(lab, **kw)
    m.to_csv(out / f"text_{lab}.csv", index=False)
    speech_act_table(df, lab).to_csv(out / f"speech_acts_{lab}.csv", index=False)
    for k in sorted(df.fold.unique()):
        tr = df[df.fold != k]
        idx.mine(lab, episodes=sorted(tr.episode_id.unique()), **kw).to_csv(out / f"text_{lab}_fold{k}.csv", index=False)
        (out / f"text_{lab}_fold{k}.meta.json").write_text(json.dumps(
            dict(label=lab, test_fold=int(k), train_folds=sorted(int(f) for f in tr.fold.unique()),
                 train_episodes=sorted(int(e) for e in tr.episode_id.unique()))))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a_ = m[m.role == "all"]
        top = pd.concat([a_.head(20), a_.tail(10)])
        fig, ax = plt.subplots(figsize=(7, 8))
        ax.barh(top.ngram[::-1], top.z[::-1], color=["#2a9d8f" if z > 0 else "#e76f51" for z in top.z[::-1]])
        ax.set_xlabel("weighted log-odds z (LT=1 vs 0)")
        ax.set_title(f"{lab}: trigger n-grams (>= {C.MIN_EPISODE_SUPPORT} episodes)")
        fig.tight_layout()
        fig.savefig(out / f"text_{lab}.png", dpi=120)
        plt.close(fig)
    except ImportError:
        pass
    print(f"{lab}: {len(m)} n-gram rows; top +: {m[m.role == 'all'].ngram.head(10).tolist()}")
