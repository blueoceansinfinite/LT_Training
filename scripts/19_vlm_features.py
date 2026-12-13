"""Stage G3: per-line activity-type features from the Qwen2.5-VL labels -> work/vlm_features.parquet

  python scripts/19_vlm_features.py

For each transcript line: mean probability of each activity type over the clips within +-ACTIVITY_WIN_SEC of
the line's midpoint (video time = transcript time + offset), the share of clips where it is the top type, and the
clip count. Lines without clips get the uniform value 0.25 and vlm_has = 0.
"""
import _common  # noqa: F401
import pandas as pd

import config as C
from _common import load_dataset
from lt.ingest import load_episode_map
from lt.vlm import ACTIVITIES, line_features

df = load_dataset()
emap = load_episode_map(C.EPISODE_MAP).set_index("episode_id")
parts, missing = [], []
for ep, L in df.groupby("episode_id"):
    if ep not in emap.index:
        continue
    vid = str(emap.loc[ep, "video_file"]).rsplit(".", 1)[0]
    f = C.WORK / "vlm" / f"{vid}.parquet"
    if not f.exists():
        missing.append(ep)
        continue
    parts.append(line_features(L[["line_id", "start", "end"]], pd.read_parquet(f), float(emap.loc[ep, "offset_sec"]),
                               C.ACTIVITY_WIN_SEC))
if not parts:
    raise SystemExit("no work/vlm/*.parquet: run scripts/18_vlm_activity.py first")
F = df[["line_id", "episode_id", "fold"]].merge(pd.concat(parts, ignore_index=True), on="line_id", how="left")
F["vlm_has"] = (F.vlm_n.fillna(0) > 0).astype(float)
for a in ACTIVITIES:
    F[f"vlm_p_{a}"] = F[f"vlm_p_{a}"].fillna(0.25)
    F[f"vlm_top_{a}"] = F[f"vlm_top_{a}"].fillna(0.25)
F = F.drop(columns="vlm_n")
F.to_parquet(C.WORK / "vlm_features.parquet", index=False)
print(f"{int(F.vlm_has.sum())}/{len(F)} lines with activity labels; episodes without labels: {missing or 'none'}")
print(F.groupby("episode_id")[[f"vlm_top_{a}" for a in ACTIVITIES]].mean().round(2).to_string())
