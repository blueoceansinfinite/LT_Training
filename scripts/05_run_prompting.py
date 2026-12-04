"""Qwen prompting per LT (no training): zeroshot_rules, fewshot_rules (leakage-filtered), rag_rules.
Resumable: folds already fully scored are skipped. One model load serves every label/config requested.

  python scripts/05_run_prompting.py --config zeroshot_rules fewshot_rules rag_rules --folds 0
  python scripts/05_run_prompting.py --config rag_rules --mined          # + fold-specific mined cues
  add --limit 200 for a quick look (written as a separate *_limit config, never mixed with full runs)
"""
import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import config as C
from _common import add_gpu_args, get_logger, load_dataset, name_map, refuse_mixed
from lt.dataset import train_test_idx
from lt.llm import counter, load_llm, peak_mem_gib, renderer
from lt.preds import done_folds, save_preds, setting_conflicts
from lt.prompting import CONFIGS, mined_for_fold, run_fold
from lt.rules import load_rules, rule_meta, unmapped_sources

ap = argparse.ArgumentParser()
ap.add_argument("--config", choices=CONFIGS, nargs="*", default=list(CONFIGS))
ap.add_argument("--label", choices=C.LABELS, nargs="*", default=C.LABELS)
ap.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
ap.add_argument("--mined", action="store_true", help="append fold-specific mined cue phrases (ablation)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--model", default=C.LLM)
ap.add_argument("--out_dir", default=str(C.PREDS))
ap.add_argument("--force", action="store_true", help="re-score folds that are already done")
ap.add_argument("--no_prefix_cache", action="store_true", help="score every prompt in full (debug)")
add_gpu_args(ap, bs_default=8)     # suffix-only batches (prefix KV cache) are short
a = ap.parse_args()
log = get_logger("prompting")
out = Path(a.out_dir)

df = load_dataset()
name2ep = name_map()
rules = {lab: load_rules(lab, allow_draft=a.allow_draft) for lab in a.label}
un = unmapped_sources(rules.values(), name2ep)
log.info("few-shot source_episode names NOT in episode_map (never filtered; confirm none is one of the 48): "
         + json.dumps({k: v for k, v in un.items()}))

E = None
if {"rag_rules", "fewshot_rag_rules"} & set(a.config):
    from lt.embed import load_or_build
    E, _ = load_or_build(df, C.WORK, C.EMB)

for cfg in a.config:                       # refuse before the (slow) model load
    for lab in a.label:
        name = cfg + ("_mined" if a.mined else "") + (f"_limit{a.limit}" if a.limit else "")
        refuse_mixed(setting_conflicts(out, lab, name, dict(model=a.model, max_prompt_tokens=C.MAX_PROMPT_TOKENS_INFER,
                                                            **rule_meta(rules[lab])),
                                       skip_folds=a.folds if a.force else []),
                     log, a.allow_mixed, f"{lab} {name}")

tok, model, ids = load_llm(a.model, a.device, a.max_gpu_mem, a.quant)
render, count = renderer(tok), counter(tok)

for cfg in a.config:
    for lab in a.label:
        name = cfg + ("_mined" if a.mined else "") + (f"_limit{a.limit}" if a.limit else "")
        expected = {f: len(train_test_idx(df, f, lab)[1]) for f in a.folds} if not a.limit else None
        done = set() if a.force else done_folds(out, lab, name, expected)
        log.info(f"=== {lab} {name}: folds {a.folds}, done already {sorted(done)} ===")
        for f in a.folds:
            if f in done:
                log.info(f"skip {lab} {name} fold {f} (done)")
                continue
            mined = mined_for_fold(C.WORK, lab, f, C.N_MINED_CUES) if a.mined else None
            preds, meta = run_fold(df, lab, cfg, f, rules[lab], tok, model, ids, render, count,
                                   C.MAX_PROMPT_TOKENS_INFER, name2ep, E, C.K_PER_CLASS, mined, a.bs, a.limit,
                                   min_per_class=C.MIN_FEWSHOT_PER_CLASS, max_per_episode=C.RAG_MAX_PER_EPISODE,
                                   prefix_cache=not a.no_prefix_cache,
                                   cache_dir=C.WORK / "cache" / "prompting" / f"{lab}__{name}__{rule_meta(rules[lab])['rules_sha256']}" / f"fold{f}",
                                   progress_name=f"prompting__{lab}__{name}", log=log.info)
            meta["peak_gpu_gib"] = peak_mem_gib()
            meta.update(rule_meta(rules[lab]), model=a.model, max_prompt_tokens=C.MAX_PROMPT_TOKENS_INFER)  # per fold
            save_preds(out, lab, name, preds, meta=dict(**rule_meta(rules[lab]), model=a.model,
                                                        max_prompt_tokens=C.MAX_PROMPT_TOKENS_INFER, folds={f: meta}))
            import shutil
            shutil.rmtree(C.WORK / "cache" / "prompting" / f"{lab}__{name}__{rule_meta(rules[lab])['rules_sha256']}" / f"fold{f}",
                          ignore_errors=True)                          # fold saved: its chunk cache is no longer needed
            log.info(f"{lab} {name} fold {f}: n={meta['n']} {meta['sec_per_line']:.3f}s/line tokens "
                     f"mean {meta['tokens_mean']:.0f} max {meta['tokens_max']} trimmed {meta['lines_trimmed']} "
                     f"drops {meta['drops']} peak {meta['peak_gpu_gib']} GiB")
