"""Per-LT baselines on the same folds: tfidf_lr (target +- 1 line) and emb_lr (bge window embeddings).

  python scripts/04_run_baselines.py                          # both configs, all LTs, all folds
  python scripts/04_run_baselines.py --config tfidf_lr --label constructivism --folds 0
"""
import argparse
import time

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import get_logger, load_dataset
from lt.baselines import emb_lr, tfidf_lr
from lt.dataset import train_test_idx
from lt.preds import save_preds

ap = argparse.ArgumentParser()
ap.add_argument("--config", choices=["tfidf_lr", "emb_lr"], nargs="*", default=["tfidf_lr", "emb_lr"])
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
ap.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
ap.add_argument("--out_dir", default=str(C.PREDS))
ap.add_argument("--limit", type=int, default=0, help="max test lines per fold (smoke)")
a = ap.parse_args()
log = get_logger("baselines")
from pathlib import Path  # noqa: E402

out = Path(a.out_dir)
df = load_dataset()
Ew = None
if "emb_lr" in a.config:
    from lt.embed import load_or_build
    _, Ew = load_or_build(df, C.WORK, C.EMB)

for cfg in a.config:
    for lab in a.label:
        for f in a.folds:
            tr, te = train_test_idx(df, f, lab)
            if a.limit:
                te = np.sort(np.random.default_rng(f).choice(te, min(a.limit, len(te)), replace=False))
            y = df[lab].to_numpy()
            ytr = y[tr].astype(int)
            t0 = time.time()
            if cfg == "tfidf_lr":
                p = tfidf_lr(df.window_text.iloc[tr].tolist(), ytr, df.window_text.iloc[te].tolist())
            else:
                p = emb_lr(Ew[tr], ytr, Ew[te])
            preds = pd.DataFrame(dict(line_id=df.line_id.to_numpy()[te], fold=f, y=y[te].astype(int), p=p))
            save_preds(out, lab, cfg, preds, meta=dict(folds={f: dict(n=len(te), sec=time.time() - t0)}))
            log.info(f"{cfg} {lab} fold {f}: n={len(te)} pos={int(y[te].sum())} {time.time() - t0:.1f}s")
