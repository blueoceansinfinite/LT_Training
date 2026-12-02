"""Where is the study? One-screen overview of every stage, from the files on disk.

  python scripts/status.py            # once
  python scripts/status.py --watch 60 # refresh every 60 s (Ctrl+C to stop)
"""
import argparse
import json
import time

import _common  # noqa: F401
import pandas as pd

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--watch", type=int, default=0)
a = ap.parse_args()


def show():
    print(f"\n===== LT study status  {time.strftime('%Y-%m-%d %H:%M:%S')}  (work = {C.WORK}) =====")
    steps = [("ingest", C.LINES_PARQUET), ("dataset", C.DATASET_PARQUET), ("alignment", C.ALIGN_DIR / "suggested_offsets.csv"),
             ("mining", C.WORK / "mining"), ("embeddings", C.WORK / "emb.npz"), ("smoke report", C.REPORTS / "smoke.md"),
             ("video feats", C.VIDEO_FEATURES), ("fusion", C.WORK / "fusion_choice.json"),
             ("final models", C.FINAL_DIR), ("results", C.REPORTS / "results.md")]
    for name, p in steps:
        print(f"  {name:13s} {'done' if p.exists() else '-'}")
    if (C.REPORTS / "smoke.md").exists():
        print("  smoke test:", (C.REPORTS / "smoke.md").read_text(encoding="utf-8").splitlines()[0].replace("# ", ""))
    if C.POSE_DIR.exists():
        n_p = len(list(C.POSE_DIR.glob("*.meta.json")))
        n_g = len(list(C.GESTURE_DIR.glob("*.gmeta.json"))) if C.GESTURE_DIR.exists() else 0
        part = [d.name for d in C.POSE_DIR.glob("*.parts")]
        print(f"  pose          {n_p} videos done" + (f", in progress: {', '.join(part)}" if part else "")
              + f"; gestures {n_g}")
    # predictions: folds done per LT x config
    rows = []
    for f in sorted(C.PREDS.glob("*__*.csv")) if C.PREDS.exists() else []:
        if ".oof" in f.name:
            continue
        lab, cfg = f.stem.split("__")
        d = pd.read_csv(f, usecols=["fold"])
        rows.append(dict(label=lab, config=cfg, folds_done=" ".join(str(x) for x in sorted(d.fold.unique())), lines=len(d)))
    if rows:
        print("\n  predictions (folds finished):")
        print(pd.DataFrame(rows).to_string(index=False))
    # adapters
    ad = C.WORK / "adapters"
    if ad.exists():
        arows = []
        for d in sorted(ad.iterdir()):
            st = "done" if (d / "done.json").exists() else "trained, scoring" if (d / "final").exists() else \
                "checkpoint" if (d / "ckpt" / "ckpt.pt").exists() else "started"
            arows.append(dict(adapter=d.name, state=st))
        print("\n  LoRA adapters:")
        print(pd.DataFrame(arows).to_string(index=False))
    # live progress
    pdir = C.LOGS / "progress"
    if pdir.exists():
        live = []
        for f in sorted(pdir.glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            age = time.time() - r.get("updated_ts", 0)
            if r.get("stage") == "done" and age > 3600:
                continue
            pos = f"{r.get('step', r.get('done'))}/{r.get('total')}"
            extra = (f"epoch {r['epoch']}/{r['epochs']} loss {r.get('train_loss', 0):.4f}" if r.get("stage") == "train" else "")
            live.append(dict(run=f.stem, stage=r.get("stage"), progress=pos, eta=r.get("eta", ""), info=extra,
                             updated=f"{int(age // 60)} min ago" + ("  (STALE?)" if age > 1800 and r.get("stage") != "done" else "")))
        if live:
            print("\n  running / recent jobs:")
            print(pd.DataFrame(live).to_string(index=False))


while True:
    show()
    if not a.watch:
        break
    time.sleep(a.watch)
