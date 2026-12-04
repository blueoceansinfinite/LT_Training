"""How long will the remaining folds take? Projection from what has ALREADY run on this machine (no guesses).

  python scripts/estimate_runtime.py

For every LT x config with at least one finished fold: measured seconds per test line (prompting / baselines)
or seconds per optimizer step + scoring (LoRA), and the projected time for the folds still missing.
"""
import json

import _common  # noqa: F401
import pandas as pd

import config as C
from _common import load_dataset
from lt.progress import fmt_eta

df = load_dataset()
df = df[df.fold >= 0]
n_fold = {(lab, f): int(df[df[lab].notna() & (df.fold == f)].shape[0]) for lab in C.LABELS for f in range(C.N_FOLDS)}
rows = []
for mf in sorted(C.PREDS.glob("*__*.meta.json")):
    lab, cfg = mf.name[:-len(".meta.json")].split("__")
    if lab not in C.LABELS or "_limit" in cfg or cfg.startswith(("video_", "fusion")):
        continue
    m = json.loads(mf.read_text())
    folds = {int(k): v for k, v in m.get("folds", {}).items()}
    if not folds:
        continue
    done = sorted(folds)
    todo = [f for f in range(C.N_FOLDS) if f not in folds]
    if cfg.startswith("lora_rules"):
        per = []
        for f, v in folds.items():
            train = v.get("steps", 0) * v.get("sec_per_step", 0)
            per.append((train + v.get("score_sec", 0)) / max(n_fold[(lab, f)], 1))
        basis = "train steps x sec/step + scoring"
    else:
        per = [(v.get("sec") or v.get("score_sec", 0) + v.get("build_sec", 0)) / max(v.get("n", 1), 1)
               for v in folds.values()]
        basis = "measured sec per test line"
    spl = sum(per) / len(per)
    left = sum(n_fold[(lab, f)] for f in todo) * spl
    rows.append(dict(label=lab, config=cfg, folds_done=" ".join(map(str, done)), folds_todo=" ".join(map(str, todo)),
                     sec_per_line=round(spl, 3), projected_remaining=fmt_eta(left), hours=round(left / 3600, 2),
                     basis=basis))
if not rows:
    raise SystemExit("nothing has run yet: no work/preds/*.meta.json")
R = pd.DataFrame(rows).sort_values(["config", "label"])
print(R.to_string(index=False))
tot = R.groupby("config").hours.sum()
print("\nhours still needed per config (all LTs, one GPU job at a time):")
print(tot.round(2).to_string())
print("\nNotes: LoRA folds scale with training size (folds differ a little). LoRA and pose must not run together.")
