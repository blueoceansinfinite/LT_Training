"""Build the line-level dataset: sorted lines, context windows, video-grouped folds.

Expected data/lines.csv columns:
  video_id, start, end, text, behaviourism, cognitivism, constructivism   (+ optional: speaker)
start/end can be seconds (12.5) or timestamps ("01:02:03", "02:03").
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import *


def to_sec(x):
    if isinstance(x, (int, float)):
        return float(x)
    s = 0.0
    for p in str(x).strip().split(":"):
        s = s * 60 + float(p)
    return s


df = pd.read_csv(DATA_CSV)
if "speaker" not in df.columns:
    df["speaker"] = ""
df["speaker"] = df["speaker"].fillna("").astype(str)
df["text"] = df["text"].fillna("").astype(str).str.strip()
df["start"] = df["start"].map(to_sec)
df["end"] = df["end"].map(to_sec)
for l in LABELS:
    df[l] = df[l].astype(int)
df = df.sort_values(["video_id", "start"]).reset_index(drop=True)
df["line_id"] = df.index


def fmt(s, t):
    return f"{s}: {t}" if s else t


before, after = [""] * len(df), [""] * len(df)
for _, g in df.groupby("video_id"):
    idx = g.index.tolist()
    lines = [fmt(df.at[i, "speaker"], df.at[i, "text"]) for i in idx]
    for k, i in enumerate(idx):
        before[i] = "\n".join(lines[max(0, k - CONTEXT):k])
        after[i] = "\n".join(lines[k + 1:k + 1 + CONTEXT])
df["ctx_before"], df["ctx_after"] = before, after

# folds grouped by video, roughly balanced on the label combination
combo = df["behaviourism"] * 4 + df["cognitivism"] * 2 + df["constructivism"]
df["fold"] = -1
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
for f, (_, te) in enumerate(sgkf.split(df, combo, groups=df["video_id"])):
    df.loc[te, "fold"] = f

df.to_pickle(WORK / "lines.pkl")
print(f"{len(df)} lines, {df.video_id.nunique()} videos")
print(df[LABELS].mean().round(3).rename("prevalence").to_string())
print(df.groupby("fold").agg(lines=("text", "size"), videos=("video_id", "nunique"),
                             **{l[:4]: (l, "mean") for l in LABELS}).round(3))
