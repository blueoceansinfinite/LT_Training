"""Few-shot / RAG (+ optional YOLO text) scoring for ONE label, no training.

  python 04_run_prompting.py --label constructivism                  # fixed few-shot
  python 04_run_prompting.py --label constructivism --rag
  python 04_run_prompting.py --label constructivism --rag --yolo
  add --folds 0 --limit 500 for a quick trial
"""
import argparse
import random
import numpy as np
import pandas as pd
from utils import *

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, choices=LABELS)
ap.add_argument("--rag", action="store_true")
ap.add_argument("--yolo", action="store_true")
ap.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
ap.add_argument("--limit", type=int, default=0, help="max test lines per fold (0 = all)")
ap.add_argument("--bs", type=int, default=4)
a = ap.parse_args()

df = load_lines()
E = np.load(WORK / "emb.npy")
y = df[a.label].values
rows = list(df.itertuples())
tok, model, ids = load_llm()
cfg = ("rag" if a.rag else "fewshot") + ("+yolo" if a.yolo else "")
rng = np.random.default_rng(0)
random.seed(0)

for f in a.folds:
    te = np.where(df.fold.values == f)[0]
    tr = np.where(df.fold.values != f)[0]
    if a.limit:
        te = np.sort(rng.choice(te, min(a.limit, len(te)), replace=False))
    if a.rag:
        picks = retrieve(E, te, tr, y[tr], K_PER_CLASS)
    else:  # same random examples for every query in this fold
        fixed = [(int(i), int(y[i])) for c in (0, 1)
                 for i in rng.choice(tr[y[tr] == c], K_PER_CLASS, replace=False)]
        random.shuffle(fixed)
        picks = [fixed] * len(te)
    prompts = []
    for i, pk in zip(te, picks):
        ex = [(fmt_line(rows[j].speaker, rows[j].text), yy) for j, yy in pk]
        prompts.append(make_prompt(tok, rows[i], a.label, ex, a.yolo))
    print(f"fold {f}: {len(prompts)} prompts, e.g. length {len(tok(prompts[0]).input_ids)} tokens")
    p = score(model, tok, prompts, ids, a.bs)
    save_preds(a.label, cfg, pd.DataFrame(dict(line_id=df.line_id.values[te], fold=f, y=y[te], p=p)))
