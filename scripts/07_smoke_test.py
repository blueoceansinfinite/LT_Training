"""Smoke-test gate: must pass before full runs (and before any YOLO work).

Fold 0, 200 random test lines per LT, every text config, plus a short LoRA run (--limit_train 500).
Checks: rule JSONs validate; no leakage (assert); prompts within budget; p in [0,1] and sd > 0.01;
LoRA loss goes down; baseline AUCs. Prints a runtime projection for the full runs. Writes work/reports/smoke.md.

  python scripts/07_smoke_test.py --allow-draft            # drafts allowed only here
  python scripts/07_smoke_test.py --allow-draft --skip_lora
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C
from _common import add_gpu_args, load_dataset, name_map
from lt.baselines import tfidf_lr
from lt.dataset import train_test_idx
from lt.lora import total_steps
from lt.report import md_table
from lt.retrieval import retrieve
from lt.rules import load_rules, source_episode_id, unmapped_sources

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--limit_train", type=int, default=500)
ap.add_argument("--lora_label", default="cognitivism", choices=C.LABELS)
ap.add_argument("--lora_bs", type=int, default=C.LORA_BS)
ap.add_argument("--lora_accum", type=int, default=C.LORA_ACCUM)
ap.add_argument("--skip_lora", action="store_true")
ap.add_argument("--skip_llm", action="store_true", help="only rules/leakage/baselines (no GPU)")
ap.add_argument("--model", default=C.LLM)
add_gpu_args(ap, bs_default=8)
a = ap.parse_args()

SM = C.WORK / "smoke"
SM.mkdir(parents=True, exist_ok=True)
checks, runtime, rows = [], [], []


def check(name, ok, detail=""):
    checks.append(dict(check=name, result="PASS" if ok else "FAIL", detail=detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return ok


df = load_dataset()
name2ep = name_map()
k = a.fold
_, te_all = train_test_idx(df, k)
test_eps = set(df.episode_id.iloc[te_all])

# ---- rules ----
rules = {}
for lab in C.LABELS:
    try:
        rules[lab] = load_rules(lab, allow_draft=a.allow_draft)
        check(f"rules/{lab}.json validates", True, f"v{rules[lab]['version']} status={rules[lab]['status']}")
    except Exception as e:  # noqa: BLE001
        check(f"rules/{lab}.json validates", False, str(e)[:200])
if len(rules) < 3:
    sys.exit("rule files failed; fix before continuing")
un = unmapped_sources(rules.values(), name2ep)
check("few-shot sources not in episode_map listed", True, json.dumps(un))

# ---- leakage ----
from lt.prompts import select_fewshot  # noqa: E402
for lab, r in rules.items():
    kept, dropped = select_fewshot(r, test_eps, name2ep)
    by_id = {x["id"]: x for x in r["few_shot_examples"] + r["negative_examples"]}
    leak = [e.id for e in kept if source_episode_id(by_id[e.id], name2ep) in test_eps]
    check(f"few-shot leakage {lab}", not leak, f"dropped for fold {k}: {dropped}; leaked: {leak}")
y_all = df["cognitivism"].to_numpy()
tr, te = train_test_idx(df, k, "cognitivism")
try:
    Efake = np.random.default_rng(0).normal(size=(len(df), 8)).astype("float32")
    retrieve(Efake, te[:50], tr, y_all[tr].astype(int), 4, episodes=df.episode_id.to_numpy())
    check("RAG pool = training folds only", True)
except AssertionError as e:
    check("RAG pool = training folds only", False, str(e))
mm = C.WORK / "mining" / f"text_cognitivism_fold{k}.meta.json"
if mm.exists():
    meta = json.loads(mm.read_text())
    check("mined cues are fold-specific", not (set(meta["train_episodes"]) & test_eps), f"{mm.name}")
else:
    check("mined cues are fold-specific", False, "run scripts/02_mine_text.py first")
check("Hi-Design excluded from training", not (df.fold.iloc[tr] < 0).any())

# ---- baselines (CPU) ----
sample = {}
for lab in C.LABELS:
    tr, te = train_test_idx(df, k, lab)
    s = np.sort(np.random.default_rng(C.SEED + k).choice(te, min(a.n, len(te)), replace=False))
    sample[lab] = s
    y = df[lab].to_numpy()
    t0 = time.time()
    p = tfidf_lr(df.window_text.iloc[tr].tolist(), y[tr].astype(int), df.window_text.iloc[s].tolist())
    ys = y[s].astype(int)
    auc = roc_auc_score(ys, p) if len(set(ys)) > 1 else float("nan")
    rows.append(dict(label=lab, config="tfidf_lr", n=len(s), pos=int(ys.sum()), AUC=auc, p_sd=float(np.std(p))))
    check(f"tfidf_lr {lab} sensible", np.isnan(auc) or auc > 0.55, f"AUC {auc:.3f} on {len(s)} lines ({int(ys.sum())} pos)")

# ---- LLM configs ----
if not a.skip_llm:
    from lt.embed import load_or_build
    from lt.llm import counter, load_llm, peak_mem_gib, renderer
    from lt.prompting import CONFIGS, run_fold
    E, _ = load_or_build(df, C.WORK, C.EMB)
    t0 = time.time()
    tok, model, ids = load_llm(a.model, a.device, a.max_gpu_mem, a.quant)
    print(f"model loaded in {time.time() - t0:.0f}s, peak {peak_mem_gib()} GiB")
    render, count = renderer(tok), counter(tok)

    # prefix-KV-cache scoring must match plain scoring on the real model / tokenizer
    from lt.llm import score
    from lt.prompting import build_fold_prompts
    from lt.prompts import PromptBuilder
    tr, te = train_test_idx(df, k, "cognitivism")
    pb = PromptBuilder(rules["cognitivism"], render, count, C.MAX_PROMPT_TOKENS_INFER)
    pr, inf, _ = build_fold_prompts(df, "cognitivism", "fewshot_rules", rules["cognitivism"], pb, te[:12], tr, name2ep)
    st = {}
    p_plain = score(model, tok, pr, ids, C.MAX_PROMPT_TOKENS_INFER, a.bs, log_every=0)
    p_cache = score(model, tok, pr, ids, C.MAX_PROMPT_TOKENS_INFER, a.bs, log_every=0,
                    prefix_chars=[i["prefix_chars"] for i in inf], stats=st)
    diff = float(np.abs(p_plain - p_cache).max())
    check("prefix cache matches plain scoring", diff < 0.02 and st["split_mismatch"] == 0,
          f"max |dp| {diff:.4f} (4-bit/bf16 noise expected < 0.02); {st}")
    for lab in C.LABELS:
        tr, te = train_test_idx(df, k, lab)
        n_total = sum(len(train_test_idx(df, f, lab)[1]) for f in range(C.N_FOLDS))
        for cfg in CONFIGS:
            try:
                preds, meta = run_fold(df, lab, cfg, k, rules[lab], tok, model, ids, render, count,
                                       C.MAX_PROMPT_TOKENS_INFER, name2ep, E, C.K_PER_CLASS, None, a.bs, a.n,
                                       seed=C.SEED, min_per_class=C.MIN_FEWSHOT_PER_CLASS, max_per_episode=C.RAG_MAX_PER_EPISODE)
            except Exception as e:  # noqa: BLE001
                check(f"{cfg} {lab} runs", False, repr(e)[:300])
                continue
            p, ys = preds.p.to_numpy(), preds.y.to_numpy()
            auc = roc_auc_score(ys, p) if len(set(ys)) > 1 else float("nan")
            check(f"{cfg} {lab} p in [0,1] and not constant", bool(((p >= 0) & (p <= 1)).all() and p.std() > 0.01),
                  f"sd {p.std():.3f}")
            check(f"{cfg} {lab} prompts within budget", meta["tokens_max"] <= C.MAX_PROMPT_TOKENS_INFER,
                  f"tokens mean {meta['tokens_mean']:.0f} max {meta['tokens_max']}, trimmed {meta['lines_trimmed']}/{meta['n']}, drops {meta['drops']}")
            rows.append(dict(label=lab, config=cfg, n=len(p), pos=int(ys.sum()), AUC=auc, p_sd=float(p.std())))
            runtime.append(dict(config=cfg, label=lab, sec_per_line=meta["sec_per_line"], lines_all_folds=n_total,
                                projected_hours=meta["sec_per_line"] * n_total / 3600, peak_gpu_gib=peak_mem_gib(),
                                prefix_tokens=meta.get("prefix_tokens", 0) // max(meta.get("prefix_groups", 1), 1),
                                suffix_tokens_mean=meta.get("suffix_tokens", 0) / max(meta.get("prefix_lines", 1), 1)))
    del model
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()

# ---- LoRA ----
if not a.skip_lora and not a.skip_llm:
    cmd = [sys.executable, str(Path(__file__).parent / "06_lora_finetune.py"), "--label", a.lora_label, "--fold", str(k),
           "--limit_train", str(a.limit_train), "--log_micro", "--no_score", "--force", "--out_dir", str(SM),
           "--device", a.device, "--max-gpu-mem", a.max_gpu_mem, "--model", a.model, "--n_evals", "2",
           "--bs", str(a.lora_bs), "--accum", str(a.lora_accum), "--quant", a.quant]
    if a.allow_draft:
        cmd.append("--allow-draft")
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    adir = SM / "adapters" / f"{a.lora_label}_f{k}_lora_rules"
    if check("LoRA smoke run completes", r.returncode == 0 and (adir / "history.json").exists(), f"exit {r.returncode}"):
        h = json.loads((adir / "history.json").read_text())
        cfg = json.loads((adir / "config.json").read_text())
        mic = np.array(h["micro"])
        q = max(1, len(mic) // 4)
        first, last = float(mic[:q].mean()), float(mic[-q:].mean())
        check("LoRA loss goes down", last < first, f"first-quarter mean {first:.4f} -> last-quarter {last:.4f} "
              f"over {len(mic)} micro-batches / {cfg['steps']} steps; peak {cfg['peak_gpu_gib']} GiB")
        for lab in C.LABELS:
            n_tr = int(sum(len(train_test_idx(df, f, lab)[0]) for f in range(C.N_FOLDS)) / C.N_FOLDS)
            for cap in (0, 6000, 3000):
                n_use = min(n_tr, cap) if cap else n_tr
                steps = total_steps(n_use, cfg["bs"], cfg["accum"], C.LORA_EPOCHS)
                runtime.append(dict(config=f"lora_rules train, 6 folds{f', --max_train {cap}' if cap else ''}", label=lab,
                                    sec_per_line=cfg["sec_per_step"] / (cfg["bs"] * cfg["accum"]),
                                    lines_all_folds=n_use * C.N_FOLDS,
                                    projected_hours=cfg["sec_per_step"] * steps * C.N_FOLDS / 3600,
                                    peak_gpu_gib=cfg["peak_gpu_gib"]))

# ---- report ----
ok = all(c["result"] == "PASS" for c in checks)
rep = [f"# Smoke test  ({'GREEN' if ok else 'RED'})", "",
       f"- generated: {dt.datetime.now().isoformat(timespec='seconds')}", f"- fold {k}, {a.n} test lines per LT, model {a.model}",
       f"- MAX_PROMPT_TOKENS (LoRA) {C.MAX_PROMPT_TOKENS}, MAX_PROMPT_TOKENS_INFER {C.MAX_PROMPT_TOKENS_INFER}, bs {a.bs}", "",
       "## Checks", "", md_table(pd.DataFrame(checks)), "", "## Scores on the smoke sample", "", md_table(pd.DataFrame(rows)), ""]
if runtime:
    rt = pd.DataFrame(runtime)
    rep += ["## Runtime projection (full runs, all 6 folds)", "",
            "LoRA projection = sec/step measured at --limit_train x steps for a full fold x 6 folds, per LT "
            "(test-fold scoring not included; use the zeroshot_rules rate as a lower bound).", "",
            md_table(rt, nd=3), "",
            f"Total projected hours (prompting configs + full-data LoRA): "
            f"{rt[~rt.config.str.contains('max_train')].projected_hours.sum():.1f}", ""]
(C.REPORTS).mkdir(parents=True, exist_ok=True)
(C.REPORTS / "smoke.md").write_text("\n".join(rep), encoding="utf-8")
print(f"\nsmoke test {'GREEN' if ok else 'RED'} -> {C.REPORTS / 'smoke.md'}")
sys.exit(0 if ok else 1)
