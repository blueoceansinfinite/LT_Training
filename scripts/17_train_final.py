"""Freeze the models the dashboard uses on NEW videos -> work/final/<LT>/  (never used in any evaluation)

  python scripts/17_train_final.py                               # text config per LT from work/fusion_choice.json
  python scripts/17_train_final.py --text_config tfidf_lr        # force one (tfidf_lr | emb_lr | lora_rules*)
  python scripts/17_train_final.py --adapter_fold 0              # which fold's LoRA adapter to use (lora_rules)

Per LT:
  text model   tfidf_lr / emb_lr refitted on all 48 episodes; lora_rules = an existing fold adapter (trained on
               5/6 of the episodes; retraining on all data is a multi-hour GPU job, not done here)
  video model  the SAME video config 20_fusion.py chose (work/fusion_choice.json; override with --video_config):
               video_lgbm = refitted on all lines with video; video_rules = no training, the rule files' visual_cues
               weights are stored in the bundle; none = text + metadata only
  stacker      logistic regression on the OUT-OF-FOLD text/video predictions of every line that has them
  HMM          transitions + prior from all labels
  threshold    from the out-of-fold fusion_hmm predictions (20_fusion.py) when that fusion used the same text AND
               video configs; otherwise tuned in-sample on this stacker + HMM (flagged in bundle.json)
Rule files must be approved, or pass --allow-draft (recorded in the bundle).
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
ap.add_argument("--video_config", default="auto", choices=["auto", "video_lgbm", "video_rules", "none"],
                help="auto = the video config 20_fusion.py used for this LT (fusion_choice.json)")
ap.add_argument("--adapter_fold", type=int, default=0)
ap.add_argument("--allow-draft", dest="allow_draft", action="store_true",
                help="freeze models built on draft rule files (recorded in the bundle; the dashboard shows it)")
ap.add_argument("--no_extra", action="store_true",
                help="ignore the lessons added in the dashboard (work/extra/); default: include them")
a = ap.parse_args()

df = load_dataset()
df = df[df.fold >= 0].reset_index(drop=True)
choice = json.loads((C.WORK / "fusion_choice.json").read_text()) if (C.WORK / "fusion_choice.json").exists() else {}
F = pd.read_parquet(C.VIDEO_FEATURES) if C.VIDEO_FEATURES.exists() else None

# lessons added in the dashboard: labels + out-of-sample text/video probabilities + video features (lt/extra.py)
from lt.extra import load_extra  # noqa: E402

XL, XF, xmeta = (None, None, []) if a.no_extra else load_extra()
if XL is not None:
    print(f"including {len(xmeta)} added lesson(s), {len(XL)} lines: " + ", ".join(m["video_name"] for m in xmeta))
    if F is not None:
        F = pd.concat([F, XF[[c for c in XF.columns if c in F.columns]]], ignore_index=True)
sections = sorted(df.global_encoding.fillna("").astype(str).str.strip().str.lower().unique())

from lt.rules import load_rules, rule_meta  # noqa: E402

for lab in a.label:
    rules = load_rules(lab, allow_draft=a.allow_draft)        # refuses drafts unless --allow-draft
    out = C.FINAL_DIR / lab
    out.mkdir(parents=True, exist_ok=True)
    d = df[df[lab].notna()].reset_index(drop=True)    # the 48 episodes: text model (never refitted on added lessons)
    y = d[lab].astype(int).to_numpy()
    dx = d if XL is None else pd.concat(               # + added lessons: video model, HMM
        [d, XL[["line_id", "episode_id", "global_encoding", "is_teacher", lab]]], ignore_index=True)
    tcfg = a.text_config if a.text_config != "auto" else choice.get(lab, {}).get("text_config", "tfidf_lr")
    bundle = dict(label=lab, text_config=tcfg, sections=sections, n_lines=len(d), episodes=int(d.episode_id.nunique()),
                  rules_status=rules.get("status"), **{k: v for k, v in rule_meta(rules).items() if "sha" in k})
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
    elif tcfg in ("fewshot_rag_rules", "rag_rules", "fewshot_rules", "zeroshot_rules"):
        bundle.update(llm=C.LLM)                       # no training: base Qwen + rules (+ retrieval from all 48 episodes)
    elif tcfg.startswith("lora_rules"):
        ad = C.WORK / "adapters" / f"{lab}_f{a.adapter_fold}_{tcfg}"
        use = ad / "best" if (ad / "best").exists() else ad / "final"
        if not use.exists():
            raise SystemExit(f"{lab}: adapter {use} not found (train it with 06_lora_finetune.py)")
        cfg = json.loads((ad / "config.json").read_text())
        bundle.update(adapter=str(use), llm=cfg.get("model", C.LLM), compact_rules=bool(cfg.get("compact_rules")))
    else:
        raise SystemExit(f"{lab}: text config {tcfg} is not supported on new videos "
                         "(tfidf_lr, emb_lr, zeroshot/fewshot/rag/fewshot_rag_rules, lora_rules)")
    # ---- video: the same config the out-of-fold fusion used (a different one would make its threshold meaningless)
    vcfg = a.video_config if a.video_config != "auto" else (choice.get(lab, {}).get("video_config") or "none")
    cue_cols, video_ready = [], False
    if F is not None and vcfg == "video_lgbm":
        from lt.video_features import feature_columns
        from lt.video_models import fit_lgbm
        V = F.merge(dx[["line_id", lab]], on="line_id")
        V = V[V.has_video]
        cols = feature_columns(F)
        if len(V) and V[lab].nunique() == 2:
            fit_lgbm(V[cols].to_numpy(float), V[lab].astype(int).to_numpy(), C.SEED).booster_.save_model(
                str(out / "video_lgbm.txt"))
            bundle.update(video_cols=cols)
            video_ready = True
    elif F is not None and vcfg == "video_rules":
        from lt.video_models import rule_weights
        G = json.loads(C.GESTURES_JSON.read_text(encoding="utf-8"))
        bundle.update(video_rule_weights=rule_weights(rules, G.get("strength_weight", {})))
        video_ready = True
    if F is not None:
        cue_cols = [c for c in F.columns if c.startswith(f"act_cue_{C.SHORT[lab]}-V") and c.endswith("_hit")]
    bundle["cue_cols"] = cue_cols
    # ---- stacker on out-of-fold predictions
    tp = C.PREDS / f"{lab}__{tcfg}.csv"
    if not tp.exists():
        raise SystemExit(f"{lab}: {tp} missing (the stacker needs the out-of-fold text predictions)")
    D = pd.read_csv(tp).rename(columns={"p": "p_text"})[["line_id", "p_text"]].merge(
        d[["line_id", "episode_id", "global_encoding", "is_teacher", lab]], on="line_id")
    vp = C.PREDS / f"{lab}__{vcfg}.csv"
    use_video = video_ready and vp.exists()
    bundle["video_config"] = vcfg if use_video else None
    if use_video:
        D = D.merge(pd.read_csv(vp)[["line_id", "p"]].rename(columns={"p": "p_video"}), on="line_id", how="left")
    n_extra = 0
    if XL is not None:
        # an added lesson's stored probabilities are out-of-sample (scored before it was added). They are usable
        # only if they came from the same text config; video ones only from the same video config (else no video).
        Xs = XL[XL[f"text_config_{lab}"] == tcfg]
        if len(Xs):
            E = Xs[["line_id", "episode_id", "global_encoding", "is_teacher", lab]].assign(p_text=Xs[f"p_text_{lab}"])
            if use_video:
                E["p_video"] = np.where(Xs[f"video_config_{lab}"] == vcfg, Xs[f"p_video_{lab}"], np.nan)
            D = pd.concat([D, E], ignore_index=True)
            n_extra = int(Xs.episode_id.nunique())
        if len(Xs) < len(XL):
            print(f"  {lab}: {XL.episode_id.nunique() - n_extra} added lesson(s) scored with another text config "
                  f"than {tcfg}: used for the video model and HMM only (re-add them after a new Run)")
    if F is not None and cue_cols:
        D = D.merge(F[["line_id"] + cue_cols], on="line_id", how="left")
    X, names = design(D, sections, cue_cols)
    st = fit_stacker(X, D[lab].astype(int).to_numpy())
    pickle.dump(st, open(out / "stacker.pkl", "wb"))
    A, prior = transitions(dx.assign(y=dx[lab].astype(int)))
    # threshold: from 20_fusion's out-of-fold fusion_hmm ONLY if that fusion used this same text config;
    # otherwise tuned on this stacker + HMM applied to the out-of-fold inputs (in-sample for the stacker: optimistic)
    fh = C.PREDS / f"{lab}__fusion_hmm.csv"
    same = (choice.get(lab, {}).get("text_config") == tcfg
            and (choice.get(lab, {}).get("video_config") or None) == bundle["video_config"])
    if fh.exists() and same:
        o = pd.read_csv(fh)
        thr, thr_src = tune_threshold(o.y.to_numpy(), o.p.to_numpy()), "out-of-fold fusion_hmm (20_fusion.py)"
    else:
        from lt.fusion import hmm_smooth, predict_stacker
        D = D.sort_values("line_id")
        X, _ = design(D, sections, cue_cols)
        D["pf"] = predict_stacker(st, X, float(D[lab].mean()))
        ph = np.concatenate([hmm_smooth(g.pf.to_numpy(), A, prior) for _, g in D.groupby("episode_id", sort=False)])
        yy = np.concatenate([g[lab].to_numpy() for _, g in D.groupby("episode_id", sort=False)])
        thr, thr_src = tune_threshold(yy.astype(int), ph), "in-sample stacker + HMM (optimistic)"
    bundle.update(use_video=use_video, stacker_inputs=names, stacker_rows=len(D), hmm_A=A.tolist(), prior=prior,
                  threshold=thr, threshold_source=thr_src, extra_lessons=n_extra,
                  extra_lesson_keys=[m["key"] for m in xmeta], extra_lines=0 if XL is None else len(XL))
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1, default=float))
    print(f"{lab}: text={tcfg} video={bundle['video_config'] or 'none'} stacker on {len(D)} OOF rows "
          f"({n_extra} added lesson(s)), "
          f"threshold {thr:.3f} ({bundle['threshold_source']}) -> {out}")
