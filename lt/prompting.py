"""Shared by scripts/05_run_prompting.py and the smoke test: build + score prompts for one LT, one fold."""
import time
from collections import Counter

import numpy as np
import pandas as pd

from lt.dataset import train_test_idx
from lt.mining_text import top_cues
from lt.prompts import Example, PromptBuilder, mined_text, select_fewshot
from lt.retrieval import retrieve

CONFIGS = ("zeroshot_rules", "fewshot_rules", "rag_rules", "fewshot_rag_rules")
import os  # noqa: E402

CHUNK = int(os.environ.get("LT_SCORE_CHUNK", 512))   # lines per saved scoring chunk (a crash loses at most one chunk)


def chunked_score(model, tok, prompts, ids, max_tokens, bs, line_ids, prefix_chars=None, cache_dir=None,
                  chunk=CHUNK, progress_name=None, progress_info=None, log=print):
    """score() in chunks; each finished chunk is saved to cache_dir, so a restarted run resumes mid-fold.
    The cache is keyed by the exact line ids (manifest); a mismatch clears it."""
    import hashlib
    import json

    from lt import progress
    from lt.llm import score
    n = len(prompts)
    out = np.zeros(n)
    stats = Counter()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(np.asarray(line_ids, dtype=np.int64).tobytes()).hexdigest()[:16]
        man = cache_dir / "manifest.json"
        if man.exists() and json.loads(man.read_text()).get("lines") != key:
            for f in cache_dir.glob("part_*.npy"):
                f.unlink()
        man.write_text(json.dumps(dict(lines=key, n=n, chunk=chunk)))
    t0 = time.time()
    scored_now = 0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        f = cache_dir / f"part_{c0:06d}_{c1:06d}.npy" if cache_dir is not None else None
        if f is not None and f.exists():
            out[c0:c1] = np.load(f)
            log(f"  chunk {c0}-{c1} loaded from checkpoint")
            continue
        st = {}
        out[c0:c1] = score(model, tok, prompts[c0:c1], ids, max_tokens, bs, log_every=0,
                           prefix_chars=prefix_chars[c0:c1] if prefix_chars is not None else None, stats=st)
        stats.update({k: v for k, v in st.items() if isinstance(v, (int, float))})
        if f is not None:
            with open(f.with_suffix(".tmp"), "wb") as fh:
                np.save(fh, out[c0:c1])
            f.with_suffix(".tmp").replace(f)
        scored_now += c1 - c0
        rate = (time.time() - t0) / scored_now
        eta = rate * (n - c1)
        log(f"  scored {c1}/{n} lines  {rate:.3f}s/line  ETA {progress.fmt_eta(eta)}")
        if progress_name:
            progress.write(progress_name, stage="score", done=c1, total=n, sec_per_line=rate, eta=progress.fmt_eta(eta),
                           **(progress_info or {}))
    return out, dict(stats)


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
    import config as C
    if config in ("fewshot_rules", "fewshot_rag_rules"):
        fixed, dropped = select_fewshot(rules, test_eps, name2ep)
        if config == "fewshot_rag_rules":                # a few fixed examples per class; the rest of the budget is RAG
            n_keep = C.FEWSHOT_RAG_FIXED_PER_CLASS
            pos = [e for e in fixed if e.label == 1][:n_keep]
            neg = [e for e in fixed if e.label == 0][:n_keep]
            fixed = [e for i in range(n_keep) for e in (pos[i:i + 1] + neg[i:i + 1])]    # interleave pos/neg
        extra["fewshot_dropped_for_leakage"] = dropped
        extra["fewshot_used"] = [e.id for e in fixed]
    if config in ("rag_rules", "fewshot_rag_rules"):
        y = df[label].to_numpy()
        kk = C.FEWSHOT_RAG_K if config == "fewshot_rag_rules" else k
        picks = retrieve(E, te, tr, y[tr].astype(int), kk, episodes=df.episode_id.to_numpy(), max_per_episode=max_per_episode)
    prompts, infos = [], []
    for n, i in enumerate(te):
        if config == "fewshot_rules":
            p, info = builder.build(rows[i], fixed, mined=mined, static_examples=True)
        elif config == "rag_rules":
            p, info = builder.build(rows[i], [Example.from_row(rows[j], label) for j, _ in picks[n]], mined=mined)
        elif config == "fewshot_rag_rules":
            p, info = builder.build(rows[i], [Example.from_row(rows[j], label) for j, _ in picks[n]], mined=mined,
                                    fixed_examples=fixed)
        else:
            p, info = builder.build(rows[i], [], mined=mined)
        prompts.append(p)
        infos.append(info)
    return prompts, infos, extra


def trim_summary(infos):
    n = np.array([i["n_tokens"] for i in infos])
    drops = Counter(d.split(":")[0] if d.startswith(("example", "ctx")) else d for i in infos for d in i["dropped"])
    return dict(tokens_mean=float(n.mean()), tokens_max=int(n.max()), lines_trimmed=int(sum(bool(i["dropped"]) for i in infos)),
                drops=dict(drops), examples_mean=float(np.mean([i["n_examples"] for i in infos])))


def run_fold(df, label, config, fold, rules, tok, model, ids, render, count, max_tokens, name2ep, E=None,
             k=4, mined=None, bs=4, limit=0, seed=0, min_per_class=2, prefix_cache=True, max_per_episode=None,
             cache_dir=None, progress_name=None, log=print):
    tr, te = train_test_idx(df, fold, label)
    if limit:
        te = np.sort(np.random.default_rng(seed + fold).choice(te, min(limit, len(te)), replace=False))
    builder = PromptBuilder(rules, render, count, max_tokens, min_per_class=min_per_class)
    t0 = time.time()
    prompts, infos, extra = build_fold_prompts(df, label, config, rules, builder, te, tr, name2ep, E, k, mined,
                                               max_per_episode)
    t1 = time.time()
    p, st = chunked_score(model, tok, prompts, ids, max_tokens, bs, df.line_id.to_numpy()[te],
                          prefix_chars=[i["prefix_chars"] for i in infos] if prefix_cache else None,
                          cache_dir=cache_dir, progress_name=progress_name,
                          progress_info=dict(label=label, config=config, fold=fold), log=log)
    t2 = time.time()
    y = df[label].to_numpy()[te].astype(int)
    preds = pd.DataFrame(dict(line_id=df.line_id.to_numpy()[te], fold=fold, y=y, p=p))
    meta = dict(n=len(te), build_sec=t1 - t0, score_sec=t2 - t1, sec_per_line=(t2 - t0) / max(len(te), 1),
                exact_tokenizations=builder.n_exact_calls, **st, **trim_summary(infos), **extra)
    return preds, meta
