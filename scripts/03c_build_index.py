"""Embed every dataset line once (bge): target-only for RAG, window for emb_lr. Output work/emb.npz"""
import argparse

import _common  # noqa: F401
import config as C
from _common import load_dataset
from lt.embed import load_or_build

ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
a = ap.parse_args()
df = load_dataset()
Et, Ew = load_or_build(df, C.WORK, C.EMB, a.device)
print("target", Et.shape, "window", Ew.shape)
