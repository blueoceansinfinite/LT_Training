"""Stage G (M5): gesture detectors on cached pose -> work/gestures/<video_id>{.parquet,.events.parquet,.persons.parquet}

  python scripts/11_gesture_events.py            # every video with a pose cache (CPU, about a minute per video)
  python scripts/11_gesture_events.py --force    # recompute after tuning rules/gestures.json

Thresholds: rules/gestures.json (all GUESS - tune with the QA overlays). Teacher override: data/teacher_roi.csv.
A video is recomputed automatically when gestures.json changed since its last run.
"""
import argparse
import hashlib
import json
import time

import _common  # noqa: F401
import pandas as pd

import config as C
from _common import get_logger
from lt import gestures as GS
from lt.report import md_table
from lt.video_pose import load

ap = argparse.ArgumentParser()
ap.add_argument("--videos", nargs="*", help="video ids (default: all pose caches)")
ap.add_argument("--force", action="store_true")
ap.add_argument("--pose_dir", default=str(C.POSE_DIR))
ap.add_argument("--out_dir", default=str(C.GESTURE_DIR))
a = ap.parse_args()
log = get_logger("gestures")
from pathlib import Path  # noqa: E402

pose_dir, out_dir = Path(a.pose_dir), Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
G = GS.load_config(C.GESTURES_JSON)
gsha = hashlib.sha256(C.GESTURES_JSON.read_bytes()).hexdigest()[:12]
over = GS.load_overrides(C.TEACHER_ROI)
vids = a.videos or sorted(p.name[:-len(".meta.json")] for p in pose_dir.glob("*.meta.json"))
if not vids:
    raise SystemExit(f"no pose caches in {pose_dir}: run scripts/10_pose_extract.py first")

summary = []
for v in vids:
    out = out_dir / f"{v}.parquet"
    mf = out_dir / f"{v}.gmeta.json"
    if out.exists() and mf.exists() and not a.force and json.loads(mf.read_text()).get("gestures_sha") == gsha:
        S = pd.read_parquet(out)
    else:
        t0 = time.time()
        pose, meta, objs = load(pose_dir, v)
        S, ev, persons = GS.compute(pose, meta, G, objs, over.get(v))
        S.to_parquet(out, index=False)
        ev.to_parquet(out_dir / f"{v}.events.parquet", index=False)
        persons.to_parquet(out_dir / f"{v}.persons.parquet", index=False)
        mf.write_text(json.dumps(dict(gestures_sha=gsha, fps=meta["fps"], duration=meta["duration"],
                                      teacher_override=over.get(v), n_events=len(ev))))
        log.info(f"{v}: {len(S)} s, {len(ev)} events, {time.time() - t0:.1f}s")
    row = dict(video=v, seconds=len(S), teacher_present=S.teacher_present.mean(), people=S.n_people.mean())
    for g in ["facing_board", "writing", "pointing", "gesticulating", "teacher_moving", "teacher_circulating", "hand_raised",
              "student_standing", "heads_down", "whole_class_facing_front", "group_cluster", "mass_movement"]:
        row[g] = float((S[g] > 0).mean())
    summary.append(row)
D = pd.DataFrame(summary)
C.REPORTS.mkdir(parents=True, exist_ok=True)
(C.REPORTS / "gestures.md").write_text(
    "# Gesture detectors: share of seconds each state is active\n\n"
    f"rules/gestures.json sha {gsha} (status: {G.get('status')}). Every threshold is a GUESS until you review "
    "work/qa (scripts/12_qa_overlays.py). teacher_present / people are means over seconds.\n\n" + md_table(D),
    encoding="utf-8")
print(D.round(3).to_string(index=False))
print(f"\nreport: {C.REPORTS / 'gestures.md'}")
