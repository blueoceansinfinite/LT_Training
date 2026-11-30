"""Embed every line once (used for RAG retrieval). Output: work/emb.npy"""
import numpy as np
from sentence_transformers import SentenceTransformer
from config import *
from utils import load_lines, fmt_line

df = load_lines()
texts = [fmt_line(s, t) for s, t in zip(df.speaker, df.text)]
E = SentenceTransformer(EMB).encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
np.save(WORK / "emb.npy", E.astype("float32"))
print(E.shape)
