"""Cheap per-LT baselines: TF-IDF + LR and bge embeddings + LR (class-balanced)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def _lr():
    return LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0)


def tfidf_lr(train_texts, ytr, test_texts):
    if len(set(ytr)) < 2:
        return np.full(len(test_texts), float(np.mean(ytr)))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                          token_pattern=r"(?u)\b\w+\b|\?")
    Xtr = vec.fit_transform(train_texts)
    m = _lr().fit(Xtr, ytr)
    return m.predict_proba(vec.transform(test_texts))[:, 1]


def emb_lr(Xtr, ytr, Xte):
    if len(set(ytr)) < 2:
        return np.full(len(Xte), float(np.mean(ytr)))
    m = _lr().fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]
