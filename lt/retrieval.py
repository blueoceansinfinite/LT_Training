"""RAG: nearest positive and negative TRAINING lines per query (training-fold episodes only)."""
import numpy as np


class LeakageError(AssertionError):
    pass


def retrieve(E, te, tr, ytr, k, episodes=None, max_per_episode=None):
    """For each test row: top-k most similar train rows of class 0 and of class 1.
    Returns, per test row, a list of (row_index, label) sorted ascending by similarity (most similar last).
    episodes (array aligned with E): asserts no pool row shares an episode with a test row, and enables
    max_per_episode: at most that many examples per class from one episode (labels come in runs, so the nearest
    neighbours are often consecutive lines of the same chunk; capping keeps the examples diverse)."""
    te, tr, ytr = np.asarray(te), np.asarray(tr), np.asarray(ytr)
    ep = None if episodes is None else np.asarray(episodes)
    if ep is not None:
        shared = set(ep[te]) & set(ep[tr])
        if shared:
            raise LeakageError(f"RAG pool contains test episodes {sorted(shared)}")
    cap = max_per_episode if (max_per_episode and ep is not None) else None
    sims = E[te] @ E[tr].T
    out = [[] for _ in te]
    for c in (0, 1):
        cols = np.where(ytr == c)[0]
        if not len(cols):
            continue
        cand = min(len(cols), k * 4 if cap else k)
        s = sims[:, cols]
        top = np.argpartition(-s, cand - 1, axis=1)[:, :cand]
        for i in range(len(te)):
            row = top[i][np.argsort(-s[i, top[i]])]
            picked, per, skipped = [], {}, []
            for j in row:
                g = tr[cols[j]]
                if cap:
                    e = ep[g]
                    if per.get(e, 0) >= cap:
                        skipped.append(j)
                        continue
                    per[e] = per.get(e, 0) + 1
                picked.append((float(s[i, j]), int(g), c))
                if len(picked) == k:
                    break
            for j in skipped[:k - len(picked)]:          # too few episodes among the candidates: fill up
                picked.append((float(s[i, j]), int(tr[cols[j]]), c))
            out[i] += picked
    return [[(ix, c) for _, ix, c in sorted(items)] for items in out]
