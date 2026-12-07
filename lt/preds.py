"""work/preds/<LT>__<config>.csv with line_id, fold, y, p  (+ <LT>__<config>.meta.json)."""
import json

import pandas as pd


def pred_path(out_dir, label, cfg):
    return out_dir / f"{label}__{cfg}.csv"


def save_preds(out_dir, label, cfg, new, meta=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    f = pred_path(out_dir, label, cfg)
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old.fold.isin(new.fold.unique())], new])
    new.sort_values("line_id").to_csv(f, index=False)
    if meta is not None:
        mf = f.with_suffix(".meta.json")
        m = json.loads(mf.read_text()) if mf.exists() else {}
        for k, v in meta.items():
            if k == "folds":
                m.setdefault("folds", {}).update({str(a): b for a, b in v.items()})
            else:
                m[k] = v
        mf.write_text(json.dumps(m, indent=1, default=str))


def setting_conflicts(out_dir, label, cfg, current, skip_folds=()):
    """Folds of one result file must be produced with the same settings (rules, model, budgets, LoRA
    hyper-parameters), otherwise the cross-validated table mixes different experiments.
    Compares `current` {key: value} with what is stored for every already-saved fold not in skip_folds
    (per-fold value first, else the file-level value). Returns [(fold, key, stored, now)]."""
    mf = pred_path(out_dir, label, cfg).with_suffix(".meta.json")
    if not mf.exists():
        return []
    m = json.loads(mf.read_text())
    out = []
    for f, fm in sorted(m.get("folds", {}).items()):
        if int(f) in set(skip_folds):
            continue
        for k, now in current.items():
            stored = fm.get(k, m.get(k))
            if stored is not None and stored != now:
                out.append((int(f), k, stored, now))
    return out


def done_folds(out_dir, label, cfg, expected_counts=None):
    """Folds already scored (resumability). If expected_counts {fold: n} is given, a fold only counts as
    done when all its lines are present."""
    f = pred_path(out_dir, label, cfg)
    if not f.exists():
        return set()
    d = pd.read_csv(f, usecols=["fold"])
    c = d.fold.value_counts().to_dict()
    if expected_counts is None:
        return set(c)
    return {k for k, n in c.items() if expected_counts.get(k) == n}
