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


def log_odds(df, label, nmax=3, min_episodes=5, prior_scale=0.01, role=None):
    """df: target lines with columns text, episode_id, is_teacher, <label>. Returns a DataFrame sorted by z."""
    d = df[df[label].notna()]
    if role == "teacher":
        d = d[d.is_teacher]
    elif role == "student":
        d = d[~d.is_teacher]
    c1, c0, eps = Counter(), Counter(), defaultdict(set)
    ex = defaultdict(list)
    for text, ep, y in zip(d.text, d.episode_id, d[label].astype(int)):
        grams = list(ngrams(tokens(text), nmax))
        (c1 if y == 1 else c0).update(grams)
        for g in set(grams):
            eps[g].add(ep)
            if y == 1 and len(ex[g]) < 3:
                ex[g].append(text[:120])
    vocab = [g for g in set(c1) | set(c0) if len(eps[g]) >= min_episodes]
    if not vocab:
        return pd.DataFrame(columns=["ngram", "role", "z", "delta", "count1", "count0", "episode_support", "examples"])
    y1 = np.array([c1[g] for g in vocab], float)
    y0 = np.array([c0[g] for g in vocab], float)
    n1, n0 = y1.sum(), y0.sum()
    bg = y1 + y0
    alpha = prior_scale * bg                                       # informative prior ~ background frequency
    a0 = alpha.sum()
    delta = (np.log((y1 + alpha) / (n1 + a0 - y1 - alpha)) - np.log((y0 + alpha) / (n0 + a0 - y0 - alpha)))
    var = 1.0 / (y1 + alpha) + 1.0 / (y0 + alpha)
    z = delta / np.sqrt(var)
    out = pd.DataFrame(dict(ngram=vocab, role=role or "all", z=z, delta=delta, count1=y1.astype(int),
                            count0=y0.astype(int), episode_support=[len(eps[g]) for g in vocab],
                            examples=[" || ".join(ex[g]) for g in vocab]))
    return out.sort_values("z", ascending=False).reset_index(drop=True)


def mine(df, label, nmax=3, min_episodes=5, prior_scale=0.01):
    return pd.concat([log_odds(df, label, nmax, min_episodes, prior_scale, role) for role in (None, "teacher", "student")],
                     ignore_index=True)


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
