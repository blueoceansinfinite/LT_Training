"""Stage G: per-line video features -> work/video_features.parquet (+ coverage in work/reports/video_features.md)

  python scripts/15_video_features.py

Offsets are read from data/episode_map.csv now (video_time = transcript_time + offset_sec), so confirming new
offsets only needs this script (and later stages) rerun, not pose extraction.
Lines whose video window has no gesture data are kept with has_video = False; models exclude and count them.
"""
import _common  # noqa: F401
import pandas as pd

import config as C
from _common import load_dataset
from lt.ingest import load_episode_map
from lt.report import md_table
from lt.video_features import line_features

df = load_dataset()
emap = load_episode_map(C.EPISODE_MAP).set_index("episode_id")
parts, cov = [], []
for ep, L in df.groupby("episode_id"):
    if ep not in emap.index:
        continue
    vid = str(emap.loc[ep, "video_file"]).rsplit(".", 1)[0]
    f = C.GESTURE_DIR / f"{vid}.parquet"
    if not f.exists():
        cov.append(dict(episode_id=ep, video_id=vid, lines=len(L), with_video=0, note="no gesture table"))
        continue
    S = pd.read_parquet(f)
    F = line_features(L[["line_id", "start", "end"]], S, float(emap.loc[ep, "offset_sec"]), C.LINE_PAD_SEC,
                      C.ACTIVITY_WIN_SEC, C.GROUP_ONSET_SEC, C.GROUP_CHANGE_SEC)
    parts.append(F)
    cov.append(dict(episode_id=ep, video_id=vid, lines=len(L), with_video=int(F.has_video.sum()),
                    offset_sec=float(emap.loc[ep, "offset_sec"]), note=""))
if not parts:
    raise SystemExit("no gesture tables found: run scripts/10_pose_extract.py and 11_gesture_events.py")
F = pd.concat(parts, ignore_index=True)
F = df[["line_id", "episode_id", "fold"]].merge(F, on="line_id", how="left")
F["has_video"] = F.has_video.fillna(False).astype(bool)
F.to_parquet(C.VIDEO_FEATURES, index=False)
CV = pd.DataFrame(cov)
C.REPORTS.mkdir(parents=True, exist_ok=True)
(C.REPORTS / "video_features.md").write_text(
    f"# Per-line video features\n\n{int(F.has_video.sum())} of {len(F)} lines have video coverage; "
    f"{F.shape[1] - 4} features.\n\n" + md_table(CV), encoding="utf-8")
print(CV.to_string(index=False))
print(f"\n{int(F.has_video.sum())}/{len(F)} lines with video -> {C.VIDEO_FEATURES}")
