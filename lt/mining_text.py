"""Stage D: which words/phrases trigger each LT (weighted log-odds, informative Dirichlet prior;
Monroe, Colaresi & Quinn 2008), plus interpretable speech-act counts.

For CV, mining must use training folds only (fold-specific files); all-data mining is for human insight."""
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

_TOK = re.compile(r"[a-z0-9']+|\?")


def tokens(text):
    return _TOK.findall((text or "").lower())


def ngrams(toks, nmax):
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            yield " ".join(toks[i:i + n])


class NgramIndex:
    """n-grams of every line computed once; counts kept per (episode, role, class) so any subset of episodes
    (all data, or the training folds of fold k) is mined by summing, without re-tokenizing."""

    def __init__(self, df, nmax=3):
        self.df = df.reset_index(drop=True)
        self.grams = [list(ngrams(tokens(t), nmax)) for t in self.df.text]
        self._per_ep = {}

    def per_episode(self, label, role):
        key = (label, role)
        if key in self._per_ep:
            return self._per_ep[key]
        d = self.df
        m = d[label].notna().to_numpy().copy()
        if role == "teacher":
            m &= d.is_teacher.to_numpy().astype(bool)
        elif role == "student":
            m &= ~d.is_teacher.to_numpy().astype(bool)
        per = defaultdict(lambda: (Counter(), Counter(), defaultdict(list)))
        ys = d[label].to_numpy()
        eps = d.episode_id.to_numpy()
        texts = d.text.tolist()
        for i in np.flatnonzero(m).tolist():          # plain Python ints / lists: no pandas access in the loop
            c1, c0, ex = per[eps[i]]
            g = self.grams[i]
            if ys[i] == 1:
                c1.update(g)
                for x in set(g):
                    if len(ex[x]) < 3:
                        ex[x].append(texts[i][:120])
            else:
                c0.update(g)
        self._per_ep[key] = dict(per)
        return self._per_ep[key]

    def _totals(self, label, role):
        key = ("tot", label, role)
        if key not in self._per_ep:
            per = self.per_episode(label, role)
            c1, c0, sup = Counter(), Counter(), Counter()
            for a, b, _ in per.values():
                c1.update(a)
                c0.update(b)
                sup.update(a.keys() | b.keys())
            self._per_ep[key] = (c1, c0, sup)
        return self._per_ep[key]

    def log_odds(self, label, episodes=None, role=None, min_episodes=5, prior_scale=0.01):
        per = self.per_episode(label, role)
        eps = list(per) if episodes is None else [e for e in episodes if e in per]
        t1, t0, tsup = self._totals(label, role)
        drop = [e for e in per if e not in set(eps)]
        # fold k = all episodes minus the test fold: subtract the few held-out episodes from cached totals
        c1, c0, sup = t1.copy(), t0.copy(), tsup.copy()
        for e in drop:
            a, b, _ = per[e]
            c1.subtract(a)
            c0.subtract(b)
            sup.subtract(Counter(a.keys() | b.keys()))
        ex = defaultdict(list)
        for e in eps:
            for g, v in per[e][2].items():
                if len(ex[g]) < 3:
                    ex[g] += v[:3 - len(ex[g])]
        vocab = [g for g, n in sup.items() if n >= min_episodes]
        cols = ["ngram", "role", "z", "delta", "count1", "count0", "episode_support", "examples"]
        if not vocab:
            return pd.DataFrame(columns=cols)
        y1 = np.array([c1[g] for g in vocab], float)
        y0 = np.array([c0[g] for g in vocab], float)
        n1, n0 = y1.sum(), y0.sum()
        alpha = prior_scale * (y1 + y0)                               # informative prior ~ background frequency
        a0 = alpha.sum()
        delta = (np.log((y1 + alpha) / (n1 + a0 - y1 - alpha)) - np.log((y0 + alpha) / (n0 + a0 - y0 - alpha)))
        z = delta / np.sqrt(1.0 / (y1 + alpha) + 1.0 / (y0 + alpha))
        out = pd.DataFrame(dict(ngram=vocab, role=role or "all", z=z, delta=delta, count1=y1.astype(int),
                                count0=y0.astype(int), episode_support=[sup[g] for g in vocab],
                                examples=[" || ".join(ex[g]) for g in vocab]))
        return out.sort_values("z", ascending=False).reset_index(drop=True)

    def mine(self, label, episodes=None, min_episodes=5, prior_scale=0.01):
        return pd.concat([self.log_odds(label, episodes, role, min_episodes, prior_scale)
                          for role in (None, "teacher", "student")], ignore_index=True)


def log_odds(df, label, nmax=3, min_episodes=5, prior_scale=0.01, role=None):
    """df: target lines with columns text, episode_id, is_teacher, <label>. Returns a DataFrame sorted by z."""
    return NgramIndex(df, nmax).log_odds(label, None, role, min_episodes, prior_scale)


def mine(df, label, nmax=3, min_episodes=5, prior_scale=0.01):
    return NgramIndex(df, nmax).mine(label, None, min_episodes, prior_scale)


def top_cues(mined, n, role="all"):
    m = mined[mined.role == role]
    pos = m[m.z > 1.96].sort_values("z", ascending=False).ngram.head(n).tolist()
    neg = m[m.z < -1.96].sort_values("z").ngram.head(n).tolist()
    return pos, neg


# ---------------- speech acts ----------------
SPEECH_ACTS = {
    "wh_question": r"\b(what|which|who|where|when|whose)\b.*\?|^\s*(what|which|who|where|when)\b",
    "why_how_prompt": r"\b(why|how)\b",
    "yesno_check": r"\b(yes or no|okay\s*\?|ok\s*\?|right\s*\?|na\s*\?|no\s*\?|understood\s*\?|clear\s*\?)",
    "imperative": r"^\s*(write|note|copy|sit|stand|listen|look|open|close|keep|come|go|read|repeat|tell|solve|draw|take|do|don't|stop)\b",
    "praise": r"\b(good|very good|excellent|well done|nice|great|super|clap)\b",
    "evaluative_feedback": r"\b(correct|wrong|right answer|not correct|exactly|no no)\b",
    "group_talk": r"\b(discuss|group|groups|partner|together|team|leader|members)\b",
    "recall_drill": r"\b(remember|repeat|write down|note down|test|exam|marks|by heart|memori[sz]e)\b",
}
_SA = {k: re.compile(v, re.I) for k, v in SPEECH_ACTS.items()}


def speech_act_features(texts):
    return pd.DataFrame({k: [int(bool(p.search(t or ""))) for t in texts] for k, p in _SA.items()})


def speech_act_table(df, label):
    d = df[df[label].notna()]
    F = speech_act_features(d.text.tolist())
    y = d[label].astype(int).to_numpy()
    rows = []
    for k in F.columns:
        x = F[k].to_numpy()
        a, b = ((x == 1) & (y == 1)).sum() + .5, ((x == 1) & (y == 0)).sum() + .5
        c, e = ((x == 0) & (y == 1)).sum() + .5, ((x == 0) & (y == 0)).sum() + .5
        rows.append(dict(feature=k, prev_when_1=float(x[y == 1].mean()) if (y == 1).any() else np.nan,
                         prev_when_0=float(x[y == 0].mean()) if (y == 0).any() else np.nan,
                         log_odds_ratio=float(np.log(a * e / (b * c)))))
    return pd.DataFrame(rows)
