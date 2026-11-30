"""RAG: nearest positive and negative TRAINING lines per query (training-fold episodes only)."""
import numpy as np


class LeakageError(AssertionError):
    pass


def retrieve(E, te, tr, ytr, k, episodes=None):
    """For each test row: top-k most similar train rows of class 0 and of class 1.
    Returns, per test row, a list of (row_index, label) sorted ascending by similarity (most similar last).
    If `episodes` (array aligned with E) is given, asserts that no pool row shares an episode with a test row."""
    te, tr, ytr = np.asarray(te), np.asarray(tr), np.asarray(ytr)
    if episodes is not None:
        ep = np.asarray(episodes)
        shared = set(ep[te]) & set(ep[tr])
        if shared:
            raise LeakageError(f"RAG pool contains test episodes {sorted(shared)}")
    sims = E[te] @ E[tr].T
    out = [[] for _ in te]
    for c in (0, 1):
        cols = np.where(ytr == c)[0]
        if not len(cols):
            continue
        kk = min(k, len(cols))
        s = sims[:, cols]
        top = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
        for i in range(len(te)):
            for j in top[i]:
                out[i].append((float(s[i, j]), int(tr[cols[j]]), c))
    return [[(ix, c) for _, ix, c in sorted(items)] for items in out]
