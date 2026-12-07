"""Diagnose the smoke test's 'prefix cache matches plain scoring' check.

Scores the same fold-0 few-shot prompts four ways and compares them pairwise:
  plain_bs1   one prompt per forward pass (no padding)       - the reference
  plain_batch token-bounded batches (left padding)          - what plain scoring does
  prefix_bs1  shared-prefix KV cache, one suffix per pass
  prefix_bs8  shared-prefix KV cache, batches of 8          - what 05_run_prompting does
If plain_bs1 vs plain_batch already differs as much as plain vs prefix, the gap is 4-bit/bf16 numerical noise
(batch shape / padding change the kernels' rounding), not a cache bug.

    python scripts/07b_prefix_cache_diag.py --allow-draft --max-gpu-mem 17GiB [--n 48 --label cognitivism]
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from _common import add_gpu_args, load_dataset, name_map  # noqa: E402
from lt.dataset import train_test_idx  # noqa: E402
from lt.rules import load_rules  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--label", default="cognitivism", choices=C.LABELS)
ap.add_argument("--config", default="fewshot_rules")
ap.add_argument("--model", default=C.LLM)
add_gpu_args(ap, bs_default=8)
a = ap.parse_args()

from lt.llm import counter, load_llm, renderer, score  # noqa: E402
from lt.prompting import build_fold_prompts  # noqa: E402
from lt.prompts import PromptBuilder  # noqa: E402

df = load_dataset()
rules = load_rules(a.label, allow_draft=a.allow_draft)
tr, te = train_test_idx(df, a.fold, a.label)
tok, model, ids = load_llm(a.model, a.device, a.max_gpu_mem, a.quant)
pb = PromptBuilder(rules, renderer(tok), counter(tok), C.MAX_PROMPT_TOKENS_INFER)
sel = np.sort(np.random.default_rng(C.SEED).choice(te, min(a.n, len(te)), replace=False))
pr, inf, _ = build_fold_prompts(df, a.label, a.config, rules, pb, sel, tr, name_map())
pc = [i["prefix_chars"] for i in inf]
M = C.MAX_PROMPT_TOKENS_INFER

P = {}
for name, kw in (("plain_bs1", dict(bs=1)), ("plain_batch", dict(bs=a.bs)),
                 ("prefix_bs1", dict(bs=1, prefix_chars=pc)), ("prefix_bs8", dict(bs=a.bs, prefix_chars=pc))):
    t0, st = time.time(), {}
    P[name] = score(model, tok, pr, ids, M, log_every=0, stats=st, **kw)
    print(f"{name:<12} {time.time() - t0:6.1f}s  {st}", flush=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


rows = []
for x, y in itertools.combinations(P, 2):
    dp = np.abs(P[x] - P[y])
    dl = np.abs(logit(P[x]) - logit(P[y]))
    flip = int(((P[x] >= 0.5) != (P[y] >= 0.5)).sum())
    rows.append(dict(a=x, b=y, max_dp=round(float(dp.max()), 4), mean_dp=round(float(dp.mean()), 4),
                     max_dlogit=round(float(dl.max()), 3), mean_dlogit=round(float(dl.mean()), 3), flips_at_0_5=flip))
print(f"\n{a.label} {a.config}, fold {a.fold}, {len(pr)} prompts")
for r in rows:
    print(f"  {r['a']:<12} vs {r['b']:<12} max|dp| {r['max_dp']:.4f}  mean|dp| {r['mean_dp']:.4f}  "
          f"max|dlogit| {r['max_dlogit']:.3f}  mean|dlogit| {r['mean_dlogit']:.3f}  flips@0.5 {r['flips_at_0_5']}")
out = C.REPORTS / "prefix_cache_diag.json"
out.write_text(json.dumps(dict(label=a.label, config=a.config, fold=a.fold, n=len(pr), pairs=rows,
                               p={k: v.tolist() for k, v in P.items()}), indent=1))
print(f"-> {out}")
