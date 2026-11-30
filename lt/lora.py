"""Pure helpers for the QLoRA trainer (unit-tested without torch)."""
import math

import numpy as np


def accumulation_groups(n_micro, accum):
    """Split n_micro micro-batches into optimizer-step groups of size accum; the last group may be smaller
    and IS stepped (fixes the old leftover-gradient bug). e.g. (10, 4) -> [4, 4, 2]."""
    full, rest = divmod(n_micro, accum)
    return [accum] * full + ([rest] if rest else [])


def total_steps(n_train, bs, accum, epochs):
    return epochs * len(accumulation_groups(math.ceil(n_train / bs), accum))


def class_weights(y, max_pos_weight):
    """Mild reweighting: w0 = 1, w1 = min(sqrt(neg/pos), max_pos_weight)."""
    pos = float(np.mean(y))
    return [1.0, float(min(((1 - pos) / max(pos, 1e-6)) ** 0.5, max_pos_weight))]


def choose_val_episode(df, train_idx, label, min_lines=100):
    """One training episode held out for validation: the one whose prevalence is closest to the pooled
    training prevalence (ties -> larger episode). Episodes with < min_lines lines are skipped when possible."""
    d = df.iloc[train_idx]
    pooled = float(d[label].astype(float).mean())
    st = d.groupby("episode_id").agg(n=(label, "size"), prev=(label, lambda s: float(s.astype(float).mean())))
    cand = st[st.n >= min_lines] if (st.n >= min_lines).any() else st
    cand = cand.assign(dist=(cand.prev - pooled).abs()).sort_values(["dist", "n"], ascending=[True, False])
    return int(cand.index[0])


def subsample_train(df, idx, label, n, seed=0):
    """At most n training rows. Labels come in long runs, so neighbouring lines are near-duplicates; subsampling
    costs little signal and cuts LoRA time linearly. Keeps every positive if positives <= n/2 (rare labels),
    otherwise samples each class proportionally; within a class, rows are spread evenly over episodes."""
    idx = np.asarray(idx)
    if not n or len(idx) <= n:
        return np.sort(idx)
    rng = np.random.default_rng(seed)
    y = df[label].to_numpy()[idx].astype(int)
    pos, neg = idx[y == 1], idx[y == 0]
    if len(pos) <= n // 2:
        n_pos = len(pos)
    else:
        n_pos = int(round(n * len(pos) / len(idx)))
    n_neg = n - n_pos

    def spread(rows, k):
        if k >= len(rows):
            return rows
        ep = df.episode_id.to_numpy()[rows]
        order = rng.permutation(len(rows))
        rank = np.empty(len(rows))
        for e in np.unique(ep):                      # round-robin over episodes
            m = np.where(ep[order] == e)[0]
            rank[order[m]] = np.arange(len(m)) + rng.random()
        return rows[np.argsort(rank, kind="stable")[:k]]

    return np.sort(np.r_[spread(pos, n_pos), spread(neg, n_neg)])


def length_grouped_batches(lengths, bs, seed, mega=50):
    """Shuffle, then sort by length inside mega-batches of bs*mega rows (less padding when bs > 1)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lengths))
    if bs == 1:
        return [perm[i:i + 1] for i in range(len(perm))]
    out = []
    for s in range(0, len(perm), bs * mega):
        chunk = perm[s:s + bs * mega]
        chunk = chunk[np.argsort([-lengths[i] for i in chunk], kind="stable")]
        out += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    order = rng.permutation(len(out))                # do not train on length-sorted order
    return [out[i] for i in order]


def eval_every(n_total, n_evals):
    return max(1, n_total // max(n_evals, 1))
