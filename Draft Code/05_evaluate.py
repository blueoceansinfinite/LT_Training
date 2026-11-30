"""Compare every saved configuration. Threshold for fold f is tuned on the OTHER folds' predictions
(never on the fold being scored)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, cohen_kappa_score, roc_auc_score, precision_score, recall_score
from config import *

grid = np.linspace(0.05, 0.95, 19)
out = []
for path in sorted((WORK / "preds").glob("*.csv")):
    label, cfg = path.stem.split("__")
    d = pd.read_csv(path)
    pred = np.zeros(len(d), int)
    fold_f1 = []
    for f in sorted(d.fold.unique()):
        m = (d.fold == f).values
        o = d[~m]
        thr = 0.5 if len(o) == 0 or o.y.nunique() < 2 else max(
            grid, key=lambda t: f1_score(o.y, o.p >= t, zero_division=0))
        pred[m] = (d.p[m] >= thr).astype(int)
        fold_f1.append(f1_score(d.y[m], pred[m], zero_division=0))
    out.append(dict(label=label, config=cfg, n=len(d), folds=d.fold.nunique(), prevalence=round(d.y.mean(), 3),
                    F1=round(f1_score(d.y, pred, zero_division=0), 3),
                    precision=round(precision_score(d.y, pred, zero_division=0), 3),
                    recall=round(recall_score(d.y, pred, zero_division=0), 3),
                    kappa=round(cohen_kappa_score(d.y, pred), 3),
                    AUC=round(roc_auc_score(d.y, d.p), 3) if d.y.nunique() > 1 else np.nan,
                    F1_fold_sd=round(float(np.std(fold_f1)), 3)))
res = pd.DataFrame(out).sort_values(["label", "F1"], ascending=[True, False])
res.to_csv(WORK / "results.csv", index=False)
print(res.to_string(index=False))
