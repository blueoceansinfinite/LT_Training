"""Stage G (M6): video models per LT -> work/preds/<LT>__video_rules.csv, <LT>__video_lgbm.csv (+ SHAP)

  python scripts/16_train_video.py                       # all LTs
  python scripts/16_train_video.py --label constructivism

Same episode-grouped folds as the text models. Only lines with video coverage are used; the excluded count is
printed and stored in the .meta.json. video_seq (1D-CNN/GRU) is not built: the brief makes it optional and
only worth doing if video_lgbm shows signal.
"""
import argparse
import json

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import get_logger, load_dataset
from lt.preds import save_preds
from lt.rules import load_rules
from lt.video_features import feature_columns
from lt.video_models import lgbm_cv, rule_weights, video_rules_p

ap = argparse.ArgumentParser()
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
ap.add_argument("--out_dir", default=str(C.PREDS))
ap.add_argument("--allow-draft", dest="allow_draft", action="store_true",
                help="accept rule files with status=draft (video_rules weights come from their visual_cues)")
a = ap.parse_args()
log = get_logger("video_models")
from pathlib import Path  # noqa: E402

df = load_dataset()
F0 = pd.read_parquet(C.VIDEO_FEATURES).merge(df[["line_id"] + C.LABELS], on="line_id")
G = json.loads(C.GESTURES_JSON.read_text(encoding="utf-8"))
cols = feature_columns(F0)
for lab in a.label:
    F = F0[(F0.fold >= 0) & F0[lab].notna()]
    n_all = len(F)
    F = F[F.has_video].reset_index(drop=True)
    y = F[lab].astype(int).to_numpy()
    folds = F.fold.to_numpy()
    meta = dict(lines_total=n_all, lines_with_video=len(F), excluded_no_video=n_all - len(F))
    w = rule_weights(load_rules(lab, allow_draft=a.allow_draft), G.get("strength_weight", {}))
    p, used = video_rules_p(F, w)
    save_preds(Path(a.out_dir), lab, "video_rules", pd.DataFrame(dict(line_id=F.line_id, fold=folds, y=y, p=p)),
               meta=dict(**meta, cues_used=used, weights=w))
    p2, shap = lgbm_cv(F, y, folds, cols, C.SEED)
    ok = ~np.isnan(p2)
    save_preds(Path(a.out_dir), lab, "video_lgbm",
               pd.DataFrame(dict(line_id=F.line_id[ok], fold=folds[ok], y=y[ok], p=p2[ok])),
               meta=dict(**meta, n_features=len(cols)))
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    shap.rename("mean_abs_shap").to_csv(C.REPORTS / f"video_shap_{lab}.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = shap.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(s) + 1.2))
        ax.barh(s.index, s.values, color="#14B866")
        ax.set_xlabel("mean |SHAP| (log-odds), test folds")
        ax.set_title(f"video_lgbm {lab}")
        fig.tight_layout()
        fig.savefig(C.REPORTS / f"video_shap_{lab}.png", dpi=120)
        plt.close(fig)
    except ImportError:
        pass
    log.info(f"{lab}: {len(F)} lines with video ({n_all - len(F)} excluded), pos={int(y.sum())}; "
             f"top SHAP: {', '.join(shap.head(5).index)}")
