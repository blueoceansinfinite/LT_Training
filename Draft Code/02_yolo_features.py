"""Run YOLO once over every video (1 frame every YOLO_STEP_SEC seconds) and cache per-frame features.
Output: work/yolo/<video_id>.json
"""
import json
import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from ultralytics import YOLO
from config import *

OBJ = {"book", "laptop", "cell phone", "tv", "chair", "backpack", "bottle", "scissors", "keyboard", "clock"}
model = YOLO(YOLO_WEIGHTS)
(WORK / "yolo").mkdir(exist_ok=True)


def frame_feats(res, W, H):
    people, objs = [], {}
    for b in res.boxes:
        name, conf = res.names[int(b.cls)], float(b.conf)
        if conf < 0.4:
            continue
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        if name == "person":
            people.append((x1, y1, x2, y2))
        elif name in OBJ:
            objs[name] = objs.get(name, 0) + 1
    n = len(people)
    standing = groups = 0
    spread = 0.0
    if n:
        c = np.array([[(x1 + x2) / 2 / W, (y1 + y2) / 2 / H] for x1, y1, x2, y2 in people])
        # crude posture heuristic (tall/narrow box = standing). Validate on a few frames and tune.
        standing = sum((y2 - y1) / max(x2 - x1, 1) > 2.0 for x1, y1, x2, y2 in people)
        if n >= 2:
            groups = len(set(DBSCAN(eps=0.12, min_samples=2).fit(c).labels_) - {-1})
        spread = float(c[:, 0].std())
    return dict(n_persons=n, n_standing=int(standing), n_groups=int(groups), x_spread=spread, objects=objs)


for path in sorted(VIDEO_DIR.glob("*")):
    if path.suffix.lower() not in {".mp4", ".mkv", ".avi", ".mov"}:
        continue
    out = WORK / "yolo" / f"{path.stem}.json"
    if out.exists():
        continue
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    for t in np.arange(0, dur, YOLO_STEP_SEC):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        d = frame_feats(model(fr, verbose=False, imgsz=YOLO_IMGSZ)[0], W, H)
        d["t"] = float(t)
        frames.append(d)
    json.dump(frames, open(out, "w"))
    print(f"{path.stem}: {len(frames)} frames")
