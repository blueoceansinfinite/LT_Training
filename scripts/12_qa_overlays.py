"""Stage G (M5): visual QA. YOU review these and tune rules/gestures.json.

  python scripts/12_qa_overlays.py                 # 3 random 1-minute overlay clips per video + contact sheets
  python scripts/12_qa_overlays.py --videos 1 --n_clips 1
  python scripts/12_qa_overlays.py --sheets_only

work/qa/clips/<video>_<k>.mp4   skeletons, track ids, TEACHER marker (orange), per-person states, active gestures
work/qa/contact_<gesture>.jpg   20 random seconds where the gesture fired (teacher gestures cropped on the teacher)
Clips play at the pose rate (2 fps): exactly the frames the detectors saw.
"""
import argparse
import random

import _common  # noqa: F401
import cv2
import numpy as np
import pandas as pd

import config as C
from _common import get_logger
from lt import qa
from lt.gestures import EVENT_GESTURES, SECOND_COLS
from lt.video_io import frame_at
from lt.video_pose import load

ap = argparse.ArgumentParser()
ap.add_argument("--videos", nargs="*")
ap.add_argument("--n_clips", type=int, default=3)
ap.add_argument("--clip_sec", type=float, default=60)
ap.add_argument("--per_sheet", type=int, default=20)
ap.add_argument("--sheets_only", action="store_true")
ap.add_argument("--video_dir", default=None, help="where the videos are (default: from pose meta)")
a = ap.parse_args()
log = get_logger("qa")
from pathlib import Path  # noqa: E402

out = C.WORK / "qa"
(out / "clips").mkdir(parents=True, exist_ok=True)
vids = a.videos or sorted(p.name[:-len(".gmeta.json")] for p in C.GESTURE_DIR.glob("*.gmeta.json"))
if not vids:
    raise SystemExit("no gesture tables: run scripts/11_gesture_events.py first")

cache = {}


def get(v):
    if v not in cache:
        pose, meta, _ = load(C.POSE_DIR, v)
        persons = pd.read_parquet(C.GESTURE_DIR / f"{v}.persons.parquet")
        S = pd.read_parquet(C.GESTURE_DIR / f"{v}.parquet").set_index("sec")
        video = Path(a.video_dir) / Path(meta["video"]).name if a.video_dir else Path(meta["video"])
        cache[v] = (qa.person_overlay_table(pose, persons), S, meta, video)
    return cache[v]


if not a.sheets_only:
    for v in vids:
        P, S, meta, video = get(v)
        if not video.exists():
            log.warning(f"{v}: video {video} not found (pass --video_dir)")
            continue
        rng = random.Random(f"{C.SEED}-{v}")
        dur = meta["duration"]
        starts = sorted(rng.uniform(0, max(dur - a.clip_sec, 0)) for _ in range(a.n_clips))
        for k, s in enumerate(starts):
            f = out / "clips" / f"{v}_{k}.mp4"
            if f.exists():
                continue
            qa.render_clip(video, P, S, s, min(s + a.clip_sec, dur), f, meta["fps"], header=v)
            log.info(f"clip {f}")

rng = np.random.default_rng(C.SEED)
for g in EVENT_GESTURES:
    pos = []
    for v in vids:
        P, S, meta, video = get(v)
        on = S.index[(S[g].fillna(0) > 0).to_numpy()]
        pos += [(v, int(s)) for s in on]
    if not pos:
        log.info(f"{g}: never fired")
        continue
    pick = [pos[i] for i in sorted(rng.choice(len(pos), min(a.per_sheet, len(pos)), replace=False))]
    tiles = []
    for v, s in pick:
        P, S, meta, video = get(v)
        if not video.exists():
            continue
        t = s + 0.25
        img = frame_at(video, t, max_w=1280)
        if img is None:
            continue
        img = img.copy()
        f = int(round(t * meta["fps"]))
        rows = P[P.frame == f]
        qa.draw(img, rows)
        if SECOND_COLS[g][1] == "teacher" and (rows.role == "teacher").any():
            img = qa.crop_box(img, rows[rows.role == "teacher"].iloc[0])
        tiles.append(qa.tile(img, text=f"{v} {s // 60}:{s % 60:02d}"))
    sheet = qa.contact_sheet(tiles)
    if sheet is not None:
        cv2.imwrite(str(out / f"contact_{g}.jpg"), sheet)
        log.info(f"{g}: {len(pos)} positive seconds, sheet with {len(tiles)}")
print(f"QA output in {out}")
