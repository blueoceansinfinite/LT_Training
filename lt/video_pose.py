"""Stage G: YOLO-pose + ByteTrack over a whole video at VIDEO_FPS, cached as parquet.

work/pose/<video_id>.parquet: one row per person per frame
    t (VIDEO seconds; the transcript offset is applied later, so offsets can change without re-running pose),
    frame, track_id, conf, x1 y1 x2 y2 (0-1), k{0..16}_{x,y,c} (x,y in 0-1), W, H
work/pose/<video_id>.meta.json: fps, duration, W, H, n_frames, weights, ...
work/pose/<video_id>.objects.parquet (optional): t, cls, conf, x1 y1 x2 y2

Resumable: a parquet part is flushed every POSE_PART_SEC of video into <video_id>.parts/; a rerun continues
after the last finished part (ByteTrack restarts there, so track ids get a per-run offset to stay unique).
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

KP = ["nose", "leye", "reye", "lear", "rear", "lsho", "rsho", "lelb", "relb", "lwri", "rwri",
      "lhip", "rhip", "lknee", "rknee", "lank", "rank"]
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
KCOLS = [f"k{i}_{a}" for i in range(17) for a in "xyc"]
TRACK_RUN_OFFSET = 1_000_000


def result_rows(r, t, frame, tid_offset=0):
    """ultralytics Results -> list of row dicts (normalised coords)."""
    b = r.boxes
    if b is None or len(b) == 0:
        return []
    xyxyn = b.xyxyn.cpu().numpy()
    conf = b.conf.cpu().numpy()
    ids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
    kp = r.keypoints
    kxy = kp.xyn.cpu().numpy() if kp is not None else np.zeros((len(b), 17, 2))
    kc = kp.conf.cpu().numpy() if (kp is not None and kp.conf is not None) else np.zeros((len(b), 17))
    rows = []
    for j in range(len(b)):
        d = dict(t=round(float(t), 3), frame=int(frame),
                 track_id=int(ids[j] + tid_offset) if ids[j] >= 0 else -1, conf=float(conf[j]),
                 x1=float(xyxyn[j, 0]), y1=float(xyxyn[j, 1]), x2=float(xyxyn[j, 2]), y2=float(xyxyn[j, 3]))
        for i in range(17):
            d[f"k{i}_x"], d[f"k{i}_y"], d[f"k{i}_c"] = float(kxy[j, i, 0]), float(kxy[j, i, 1]), float(kc[j, i])
        rows.append(d)
    return rows


def _empty():
    return pd.DataFrame(columns=["t", "frame", "track_id", "conf", "x1", "y1", "x2", "y2"] + KCOLS)


def extract(video, out_dir, weights, fps=2, imgsz=1280, device="cuda:0", conf=0.25, tracker="bytetrack.yaml",
            part_sec=300, max_w=1280, half=None, obj_weights=None, obj_fps=0.5, obj_classes=None, hwaccel=None,
            progress_name=None, log=print, stop_after_parts=None):
    """Pose-track one video. Returns the final parquet path. Skips work already done."""
    from ultralytics import YOLO

    from lt import progress
    from lt.video_io import frames, out_size, probe
    video, out_dir = Path(video), Path(out_dir)
    vid = video.stem
    out = out_dir / f"{vid}.parquet"
    if out.exists():
        return out
    info = probe(video)
    W, H = out_size(info["width"], info["height"], max_w)
    parts = out_dir / f"{vid}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    done = sorted(parts.glob("part*.parquet"))
    run = len(done)
    start = run * part_sec
    n_parts = int(np.ceil(info["duration"] / part_sec))
    half = str(device).startswith("cuda") if half is None else half
    model = YOLO(weights)
    det = YOLO(obj_weights) if obj_weights else None
    obj_every = max(1, int(round(fps / obj_fps))) if det else 0
    rows, objs = [], []
    k = run
    t0 = time.time()
    frame = int(round(start * fps))
    n_new = 0
    if start < info["duration"]:
        log(f"{vid}: {info['duration'] / 60:.1f} min, {W}x{H} @ {fps} fps, parts {run}/{n_parts} done, "
            f"starting at {start:.0f}s")
    for t, img in frames(video, fps, start=start, max_w=max_w, hwaccel=hwaccel):
        while t >= (k + 1) * part_sec:                     # flush finished part(s)
            _flush(parts, k, rows, objs)
            rows, objs = [], []
            k += 1
            el = time.time() - t0
            rate = n_new / max(el, 1e-6)
            left = (info["duration"] - t) * fps / max(rate, 1e-6)
            log(f"{vid}: part {k}/{n_parts} saved ({t / 60:.1f} min of video, {rate:.1f} frames/s, "
                f"ETA {progress.fmt_eta(left)})")
            if progress_name:
                progress.write(progress_name, stage="pose", video=vid, done=k, total=n_parts,
                               frames_per_sec=round(rate, 2), eta=progress.fmt_eta(left))
            if stop_after_parts and k - run >= stop_after_parts:
                return None
        r = model.track(img, persist=True, tracker=tracker, imgsz=imgsz, conf=conf, device=device, half=half,
                        verbose=False)[0]
        rows += result_rows(r, t, frame, tid_offset=run * TRACK_RUN_OFFSET)
        if det is not None and frame % obj_every == 0:
            d = det.predict(img, imgsz=imgsz, conf=0.3, device=device, half=half, verbose=False,
                            classes=list(obj_classes) if obj_classes else None)[0]
            if d.boxes is not None and len(d.boxes):
                for c, s, bb in zip(d.boxes.cls.cpu().numpy(), d.boxes.conf.cpu().numpy(), d.boxes.xyxyn.cpu().numpy()):
                    objs.append(dict(t=round(float(t), 3), cls=(obj_classes or {}).get(int(c), str(int(c))),
                                     conf=float(s), x1=float(bb[0]), y1=float(bb[1]), x2=float(bb[2]), y2=float(bb[3])))
        frame += 1
        n_new += 1
    if start < info["duration"]:
        _flush(parts, k, rows, objs)
    # merge
    P = [pd.read_parquet(p) for p in sorted(parts.glob("part*.parquet"))]
    P = [p for p in P if len(p)]
    df = pd.concat(P, ignore_index=True) if P else _empty()
    df["W"], df["H"] = W, H
    df.to_parquet(out, index=False)
    O = [pd.read_parquet(p) for p in sorted(parts.glob("obj*.parquet"))]
    O = [o for o in O if len(o)]
    if O:
        pd.concat(O, ignore_index=True).to_parquet(out_dir / f"{vid}.objects.parquet", index=False)
    n_frames = int(np.floor(info["duration"] * fps)) + 1
    meta = dict(video=str(video), video_id=vid, fps=fps, duration=info["duration"], W=W, H=H, src_w=info["width"],
                src_h=info["height"], n_frames=n_frames, weights=str(weights), imgsz=imgsz, conf=conf, tracker=tracker,
                n_rows=len(df), objects=bool(det), sec_last_run=round(time.time() - t0, 1))
    (out_dir / f"{vid}.meta.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(parts, ignore_errors=True)
    if progress_name:
        progress.write(progress_name, stage="done", video=vid, done=n_parts, total=n_parts, eta="0")
    log(f"{vid}: done, {len(df)} person rows, {df.track_id.nunique() if len(df) else 0} tracks -> {out}")
    return out


def _flush(parts, k, rows, objs):
    df = pd.DataFrame(rows) if rows else _empty()
    tmp = parts / f"part{k:04d}.parquet.tmp"
    df.to_parquet(tmp, index=False)
    if objs:
        pd.DataFrame(objs).to_parquet(parts / f"obj{k:04d}.parquet", index=False)
    tmp.replace(parts / f"part{k:04d}.parquet")            # the part only "exists" once fully written


def load(pose_dir, vid):
    p = Path(pose_dir) / f"{vid}.parquet"
    m = json.loads((Path(pose_dir) / f"{vid}.meta.json").read_text())
    o = Path(pose_dir) / f"{vid}.objects.parquet"
    return pd.read_parquet(p), m, (pd.read_parquet(o) if o.exists() else None)
