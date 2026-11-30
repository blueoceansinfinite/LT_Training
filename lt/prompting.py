"""Shared by scripts/05_run_prompting.py and the smoke test: build + score prompts for one LT, one fold."""
import time
from collections import Counter

import numpy as np
import pandas as pd

from lt.dataset import train_test_idx
from lt.mining_text import top_cues
from lt.prompts import Example, PromptBuilder, mined_text, select_fewshot
from lt.retrieval import retrieve

CONFIGS = ("zeroshot_rules", "fewshot_rules", "rag_rules")


def mined_for_fold(work, label, fold, n):
    p = work / "mining" / f"text_{label}_fold{fold}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/02_mine_text.py first (fold-specific mining)")
    return mined_text(label, *top_cues(pd.read_csv(p), n))


def build_fold_prompts(df, label, config, rules, builder, te, tr, name2ep, E=None, k=4, mined=None,
                       max_per_episode=None):
    rows = list(df.itertuples(index=False))
    test_eps = set(df.episode_id.iloc[te].tolist())
    extra = {}
    if config == "fewshot_rules":
        fixed, dropped = select_fewshot(rules, test_eps, name2ep)
        extra["fewshot_dropped_for_leakage"] = dropped
        extra["fewshot_used"] = [e.id for e in fixed]
    if config == "rag_rules":
        y = df[label].to_numpy()
        picks = retrieve(E, te, tr, y[tr].astype(int), k, episodes=df.episode_id.to_numpy(), max_per_episode=max_per_episode)
    prompts, infos = [], []
    for n, i in enumerate(te):
        if config == "fewshot_rules":
            ex = fixed
        elif config == "rag_rules":
            ex = [Example.from_row(rows[j], label) for j, _ in picks[n]]
        else:
            ex = []
        p, info = builder.build(rows[i], ex, mined=mined, static_examples=(config == "fewshot_rules"))
        prompts.append(p)
        infos.append(info)
    return prompts, infos, extra


def trim_summary(infos):
    n = np.array([i["n_tokens"] for i in infos])
    drops = Counter(d.split(":")[0] if d.startswith(("example", "ctx")) else d for i in infos for d in i["dropped"])
    return dict(tokens_mean=float(n.mean()), tokens_max=int(n.max()), lines_trimmed=int(sum(bool(i["dropped"]) for i in infos)),
                drops=dict(drops), examples_mean=float(np.mean([i["n_examples"] for i in infos])))


def run_fold(df, label, config, fold, rules, tok, model, ids, render, count, max_tokens, name2ep, E=None,
             k=4, mined=None, bs=4, limit=0, seed=0, min_per_class=2, prefix_cache=True, max_per_episode=None):
    tr, te = train_test_idx(df, fold, label)
    if limit:
        te = np.sort(np.random.default_rng(seed + fold).choice(te, min(limit, len(te)), replace=False))
    from lt.llm import score
    builder = PromptBuilder(rules, render, count, max_tokens, min_per_class=min_per_class)
    t0 = time.time()
    prompts, infos, extra = build_fold_prompts(df, label, config, rules, builder, te, tr, name2ep, E, k, mined,
                                               max_per_episode)
    t1 = time.time()
    st = {}
    p = score(model, tok, prompts, ids, max_tokens, bs,
              prefix_chars=[i["prefix_chars"] for i in infos] if prefix_cache else None, stats=st)
    t2 = time.time()
    y = df[label].to_numpy()[te].astype(int)
    preds = pd.DataFrame(dict(line_id=df.line_id.to_numpy()[te], fold=fold, y=y, p=p))
    meta = dict(n=len(te), build_sec=t1 - t0, score_sec=t2 - t1, sec_per_line=(t2 - t0) / max(len(te), 1),
                exact_tokenizations=builder.n_exact_calls, **st, **trim_summary(infos), **extra)
    return preds, meta
