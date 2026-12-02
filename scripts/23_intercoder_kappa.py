"""Human inter-coder agreement (the ceiling for every model comparison).

  python scripts/23_intercoder_kappa.py --sheet_a coderA.xlsx --sheet_b coderB.xlsx [--sheet NAME]

Both sheets are parsed with the same ingest code, aligned by episode + sheet row, and compared per LT:
  line-level Cohen's kappa, segment-level kappa (elementary segments between the change points of either coder,
  one vote each), a confusion table and every disagreeing line.
-> work/intercoder.csv (read by 21_evaluate.py as the ceiling line), work/reports/intercoder.md,
   work/reports/intercoder_disagreements.xlsx
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import config as C
from lt import ingest as I
from lt.report import md_table

ap = argparse.ArgumentParser()
ap.add_argument("--sheet_a", type=Path, required=True)
ap.add_argument("--sheet_b", type=Path, required=True)
ap.add_argument("--sheet", default=None)
a = ap.parse_args()


def parse(p):
    rows, _, _ = I.read_rows(p, a.sheet)
    df, _ = I.parse_rows(rows)
    return df[~df.is_annotation]


A, B = parse(a.sheet_a), parse(a.sheet_b)
key = ["episode_id", "row_in_sheet"]
M = A.merge(B, on=key, suffixes=("_a", "_b"))
print(f"lines: A {len(A)}, B {len(B)}, aligned {len(M)}")
if len(M) == 0:
    raise SystemExit("no lines aligned by episode + sheet row: are these two copies of the same sheet layout?")


def segment_kappa(m, lab):
    """Elementary segments = runs between change points of either coder (within episode)."""
    va, vb = [], []
    for _, g in m.sort_values(key).groupby("episode_id"):
        x, y = g[f"{lab}_a"].to_numpy(), g[f"{lab}_b"].to_numpy()
        cut = np.flatnonzero((np.diff(x) != 0) | (np.diff(y) != 0)) + 1
        for s in np.split(np.arange(len(g)), cut):
            va.append(x[s[0]])
            vb.append(y[s[0]])
    return cohen_kappa_score(va, vb) if len(set(va) | set(vb)) > 1 else np.nan, len(va)


res, dis = [], []
for lab in C.LABELS:
    m = M.dropna(subset=[f"{lab}_a", f"{lab}_b"])
    ya, yb = m[f"{lab}_a"].astype(int), m[f"{lab}_b"].astype(int)
    k_line = cohen_kappa_score(ya, yb) if len(set(ya) | set(yb)) > 1 else np.nan
    k_seg, n_seg = segment_kappa(m.assign(**{f"{lab}_a": ya, f"{lab}_b": yb}), lab)
    cm = confusion_matrix(ya, yb, labels=[0, 1])
    res.append(dict(label=lab, n=len(m), kappa_line=k_line, kappa_segment=k_seg, segments=n_seg,
                    agree=float((ya == yb).mean()), a1_b1=int(cm[1, 1]), a1_b0=int(cm[1, 0]), a0_b1=int(cm[0, 1]),
                    a0_b0=int(cm[0, 0])))
    d = m[ya != yb]
    dis.append(d[key + ["speaker_a", "text_a", f"{lab}_a", f"{lab}_b"]].assign(label=lab))
R = pd.DataFrame(res)
R.to_csv(C.WORK / "intercoder.csv", index=False)
C.REPORTS.mkdir(parents=True, exist_ok=True)
(C.REPORTS / "intercoder.md").write_text(
    f"# Inter-coder agreement\n\n{a.sheet_a.name} vs {a.sheet_b.name}: {len(M)} aligned lines from "
    f"{M.episode_id.nunique()} episodes.\n\n" + md_table(R), encoding="utf-8")
with pd.ExcelWriter(C.REPORTS / "intercoder_disagreements.xlsx") as w:
    for d in dis:
        d.to_excel(w, sheet_name=d.label.iloc[0] if len(d) else "none", index=False)
print(R.round(3).to_string(index=False))
