"""Freeze the models the dashboard uses on NEW videos -> work/final/<LT>/  (never used in any evaluation)

  python scripts/17_train_final.py                               # text config per LT from work/fusion_choice.json
  python scripts/17_train_final.py --text_config tfidf_lr        # force one (tfidf_lr | emb_lr | lora_rules*)
  python scripts/17_train_final.py --adapter_fold 0              # which fold's LoRA adapter to use (lora_rules)

Per LT:
  text model   tfidf_lr / emb_lr refitted on all 48 episodes; lora_rules = an existing fold adapter (trained on
               5/6 of the episodes; retraining on all data is a multi-hour GPU job, not done here)
  video model  video_lgbm refitted on all lines with video
  stacker      logistic regression on the OUT-OF-FOLD text/video predictions of every line that has them
  HMM          transitions + prior from all labels
  threshold    tuned on the out-of-fold fusion_hmm predictions (from 20_fusion.py); 0.5 if those do not exist
"""
import argparse
import json
import pickle

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import load_dataset
from lt.evaluate import tune_threshold
from lt.fusion import design, fit_stacker, transitions

ap = argparse.ArgumentParser()
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
ap.add_argument("--text_config", default="auto")
ap.add_argument("--adapter_fold", type=int, default=0)
a = ap.parse_args()

df = load_dataset()
df = df[df.fold >= 0].reset_index(drop=True)
choice = json.loads((C.WORK / "fusion_choice.json").read_text()) if (C.WORK / "fusion_choice.json").exists() else {}
F = pd.read_parquet(C.VIDEO_FEATURES) if C.VIDEO_FEATURES.exists() else None
sections = sorted(df.global_encoding.fillna("").astype(str).str.strip().str.lower().unique())

for lab in a.label:
    out = C.FINAL_DIR / lab
    out.mkdir(parents=True, exist_ok=True)
    d = df[df[lab].notna()].reset_index(drop=True)
    y = d[lab].astype(int).to_numpy()
    tcfg = a.text_config if a.text_config != "auto" else choice.get(lab, {}).get("text_config", "tfidf_lr")
    bundle = dict(label=lab, text_config=tcfg, sections=sections, n_lines=len(d), episodes=int(d.episode_id.nunique()))
    # ---- text
    if tcfg == "tfidf_lr":
        from sklearn.feature_extraction.text import TfidfVectorizer

        from lt.baselines import _lr
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                              token_pattern=r"(?u)\b\w+\b|\?")
        m = _lr().fit(vec.fit_transform(d.window_text), y)
        pickle.dump(dict(vec=vec, lr=m), open(out / "text_tfidf_lr.pkl", "wb"))
    elif tcfg == "emb_lr":
        from lt.baselines import _lr
        from lt.embed import load_or_build
        full = load_dataset()
        _, Ew = load_or_build(full, C.WORK, C.EMB)
        pos = full.reset_index(drop=True).set_index("line_id").index.get_indexer(d.line_id)
        pickle.dump(dict(lr=_lr().fit(Ew[pos], y), emb=C.EMB), open(out / "text_emb_lr.pkl", "wb"))
    elif tcfg.startswith("lora_rules"):
        ad = C.WORK / "adapters" / f"{lab}_f{a.adapter_fold}_{tcfg}"
        use = ad / "best" if (ad / "best").exists() else ad / "final"
        if not use.exists():
            raise SystemExit(f"{lab}: adapter {use} not found (train it with 06_lora_finetune.py)")
        cfg = json.loads((ad / "config.json").read_text())
        bundle.update(adapter=str(use), llm=cfg.get("model", C.LLM), compact_rules=bool(cfg.get("compact_rules")))
    else:
        raise SystemExit(f"{lab}: text config {tcfg} is not supported on new videos (use tfidf_lr, emb_lr or lora_rules)")
    # ---- video
    cue_cols = []
    if F is not None:
        from lt.video_features import feature_columns
        from lt.video_models import fit_lgbm
        V = F.merge(d[["line_id", lab]], on="line_id")
        V = V[V.has_video]
        cols = feature_columns(F)
        if len(V) and V[lab].nunique() == 2:
            fit_lgbm(V[cols].to_numpy(float), V[lab].astype(int).to_numpy(), C.SEED).booster_.save_model(
                str(out / "video_lgbm.txt"))
            bundle.update(video_cols=cols)
        cue_cols = [c for c in F.columns if c.startswith(f"act_cue_{C.SHORT[lab]}-V") and c.endswith("_hit")]
    bundle["cue_cols"] = cue_cols
    # ---- stacker on out-of-fold predictions
    tp = C.PREDS / f"{lab}__{tcfg}.csv"
    if not tp.exists():
        raise SystemExit(f"{lab}: {tp} missing (the stacker needs the out-of-fold text predictions)")
    D = pd.read_csv(tp).rename(columns={"p": "p_text"})[["line_id", "p_text"]].merge(
        d[["line_id", "episode_id", "global_encoding", "is_teacher", lab]], on="line_id")
    vp = C.PREDS / f"{lab}__video_lgbm.csv"
    use_video = vp.exists() and "video_cols" in bundle
    if use_video:
        D = D.merge(pd.read_csv(vp)[["line_id", "p"]].rename(columns={"p": "p_video"}), on="line_id", how="left")
    if F is not None and cue_cols:
        D = D.merge(F[["line_id"] + cue_cols], on="line_id", how="left")
    X, names = design(D, sections, cue_cols)
    st = fit_stacker(X, D[lab].astype(int).to_numpy())
    pickle.dump(st, open(out / "stacker.pkl", "wb"))
    A, prior = transitions(d.assign(y=y))
    fh = C.PREDS / f"{lab}__fusion_hmm.csv"
    thr = tune_threshold(*(lambda o: (o.y.to_numpy(), o.p.to_numpy()))(pd.read_csv(fh))) if fh.exists() else 0.5
    bundle.update(use_video=use_video, stacker_inputs=names, stacker_rows=len(D), hmm_A=A.tolist(), prior=prior,
                  threshold=thr, threshold_source="OOF fusion_hmm" if fh.exists() else "default 0.5")
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1, default=float))
    print(f"{lab}: text={tcfg} video={'lgbm' if use_video else 'none'} stacker on {len(D)} OOF rows, "
          f"threshold {thr:.3f} ({bundle['threshold_source']}) -> {out}")
