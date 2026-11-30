"""Candidate cue phrases (from text mining) + 6 positive and 6 negative example lines per LT for human review.
Writes rules/review/<LT>_suggestions.xlsx. NEVER writes the rule JSON (see 03b_apply_review.py).

  python scripts/03_suggest_cues.py --label constructivism
"""
import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import load_dataset
from lt.dataset import fmt_line
from lt.rules import load_rules

ap = argparse.ArgumentParser()
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
ap.add_argument("--n_cues", type=int, default=40)
ap.add_argument("--n_examples", type=int, default=6)
ap.add_argument("--min_folds", type=int, default=4)
a = ap.parse_args()

df = load_dataset()
df = df[df.fold >= 0].reset_index(drop=True)
(C.RULES_DIR / "review").mkdir(parents=True, exist_ok=True)


def features():
    p = C.WORK / "emb.npz"
    if p.exists():
        z = np.load(p)
        pos = pd.Series(np.arange(len(z["line_id"])), index=z["line_id"])
        return z["window"][pos.loc[df.line_id].to_numpy()]
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform(df.window_text)
    return TruncatedSVD(min(50, X.shape[1] - 1), random_state=C.SEED).fit_transform(X)


def diverse_pick(idx, X, n, min_folds):
    """k-means on candidates, nearest-to-centroid per cluster, then swap to cover >= min_folds folds."""
    from sklearn.cluster import KMeans
    idx = np.asarray(idx)
    if len(idx) <= n:
        return list(idx)
    km = KMeans(n, n_init=10, random_state=C.SEED).fit(X[idx])
    d = km.transform(X[idx])
    order = [list(idx[np.argsort(d[:, c])]) for c in range(n)]
    pick = [o[0] for o in order]
    folds = set(df.fold.iloc[pick])
    for c in range(n):
        if len(folds) >= min_folds:
            break
        for cand in order[c][1:20]:
            f = df.fold.iloc[cand]
            if f not in folds and (df.fold.iloc[pick] == df.fold.iloc[pick[c]]).sum() > 1:
                pick[c] = cand
                folds = set(df.fold.iloc[pick])
                break
    return pick


X = features()
emap = pd.read_csv(C.EPISODE_MAP) if C.EPISODE_MAP.exists() else None
names = dict(zip(emap.episode_id, emap.episode_name.fillna(""))) if emap is not None else {}

for lab in a.label:
    rules = load_rules(lab, allow_draft=True)
    have = {c.lower() for crit in rules["inclusion_criteria"] for c in crit["cue_phrases"]}
    mp = C.WORK / "mining" / f"text_{lab}.csv"
    cues = pd.DataFrame()
    if mp.exists():
        m = pd.read_csv(mp)
        m = m[(m.role == "all") & (m.z > 1.96) & ~m.ngram.str.lower().isin(have)].head(a.n_cues)
        cues = m[["ngram", "z", "count1", "count0", "episode_support", "examples"]].copy()
        cues.insert(0, "type", "cue_phrase")
        cues["target_rule (criterion id)"] = ""
    else:
        print(f"{mp} missing: run 02_mine_text.py first; skipping cue phrases")
    y = df[lab]
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    hp = C.PREDS / f"{lab}__tfidf_lr.csv"
    if hp.exists():                                     # hard negatives: confident baseline false positives
        pp = pd.read_csv(hp).set_index("line_id").p
        s = df.line_id.iloc[neg_idx].map(pp).fillna(0).to_numpy()
        neg_idx = neg_idx[np.argsort(-s)[:300]]
        hard = "tfidf_lr out-of-fold p (highest)"
    else:
        hard = "random negatives (run 04_run_baselines.py --config tfidf_lr for hard negatives)"
        neg_idx = np.random.default_rng(C.SEED).choice(neg_idx, min(300, len(neg_idx)), replace=False)
    ex_rows = []
    for kind, idx in (("positive", pos_idx), ("negative", neg_idx)):
        for i in diverse_pick(idx, X, a.n_examples, a.min_folds):
            r = df.iloc[i]
            ex_rows.append({"type": kind, "line_id": int(r.line_id), "episode_id": int(r.episode_id),
                            "episode_name": names.get(r.episode_id, ""), "row_in_sheet": int(r.row_in_sheet),
                            "fold": int(r.fold), "section": r.global_encoding,
                            "context_before": "\n".join(fmt_line(c["speaker"], c["text"], c["annotation"]) for c in list(r.ctx_before)[-2:]),
                            "target": fmt_line(r.speaker, r.text, r.annotation),
                            "context_after": "\n".join(fmt_line(c["speaker"], c["text"], c["annotation"]) for c in list(r.ctx_after)[:2]),
                            **{l[:3]: int(r[l]) if pd.notna(r[l]) else "" for l in C.LABELS},
                            "why": "", "rule_ids": ""})
    ex = pd.DataFrame(ex_rows)
    for t in (cues, ex):
        if len(t):
            t["approve (y/n)"] = ""
            t["edit"] = ""
            t["comment"] = ""
    out = C.RULES_DIR / "review" / f"{lab}_suggestions.xlsx"
    with pd.ExcelWriter(out) as w:
        pd.DataFrame({"how to review": [
            f"Rule file {lab}.json v{rules['version']} ({rules['status']}). Nothing here is applied automatically.",
            "cues sheet: set approve=y, optionally put a corrected phrase in 'edit', and the criterion id it belongs to.",
            "examples sheet: set approve=y and fill 'why' (and rule_ids, comma separated) for every approved example.",
            f"Hard negatives: {hard}. Examples were chosen by k-means for diversity across >= {a.min_folds} folds.",
            "Then run: python scripts/03b_apply_review.py --label " + lab + " --reviewer <name>"]}).to_excel(w, sheet_name="README", index=False)
        cues.to_excel(w, sheet_name="cues", index=False)
        ex.to_excel(w, sheet_name="examples", index=False)
    print(f"{out}: {len(cues)} cue phrases, {len(ex)} examples (folds {sorted(ex.fold.unique()) if len(ex) else []})")
