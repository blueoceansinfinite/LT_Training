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
