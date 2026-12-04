"""Stage G (M5): YOLO-pose + ByteTrack for every episode video -> work/pose/<video_id>.parquet

  python scripts/10_pose_extract.py --smoke 60          # FIRST: 60 s of one video, prints speed + projected runtime
  python scripts/10_pose_extract.py                     # all episodes (resumable; finished videos skipped)
  python scripts/10_pose_extract.py --episodes 1 2 --no_objects
  python scripts/10_pose_extract.py --video D:\\x\\new_lesson.mp4      # any file (dashboard uses the same code)

Every video is checkpointed every POSE_PART_SEC (5 min) of footage; Ctrl+C and rerun continues from there.
Progress: work/logs/progress/pose.json (python scripts/status.py --watch 60), log: work/logs/pose.log.
Tracking is sequential (ByteTrack needs frames in order), so there is no batch size; --max-gpu-mem caps memory.
"""
import argparse
import time
from pathlib import Path

import _common  # noqa: F401

import config as C
from _common import get_logger
from lt.ingest import load_episode_map

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, nargs="*")
ap.add_argument("--video", nargs="*", default=[], help="explicit video files instead of the episode map")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--max-gpu-mem", dest="max_gpu_mem", default="6GiB")
ap.add_argument("--weights", default=C.POSE_WEIGHTS)
ap.add_argument("--fps", type=float, default=C.VIDEO_FPS)
ap.add_argument("--imgsz", type=int, default=C.POSE_IMGSZ)
ap.add_argument("--conf", type=float, default=C.POSE_CONF)
ap.add_argument("--no_objects", action="store_true", help="skip the 0.5 fps COCO object pass")
ap.add_argument("--hwaccel", default=None, help="e.g. cuda (NVDEC decoding in ffmpeg) if your ffmpeg supports it")
ap.add_argument("--smoke", type=float, default=0, help="seconds of one video to time, then exit with a projection")
ap.add_argument("--stop_after_parts", type=int, default=0, help="tests: stop after N new parts")
ap.add_argument("--out_dir", default=str(C.POSE_DIR))
a = ap.parse_args()
log = get_logger("pose")

if a.video:
    vids = [Path(v) for v in a.video]
else:
    emap = load_episode_map(C.EPISODE_MAP)
    emap = emap[~emap.is_hidesign]
    if a.episodes:
        emap = emap[emap.episode_id.isin(a.episodes)]
    vids = [C.VIDEO_DIR / f for f in emap.video_file]
missing = [v for v in vids if not v.exists()]
for v in missing:
    log.warning(f"video not found: {v}")
vids = [v for v in vids if v.exists()]
if not vids:
    raise SystemExit("no videos found (check LT_VIDEO_DIR / episode_map video_file)")

if a.device.startswith("cuda"):
    from lt.llm import limit_gpu_memory
    limit_gpu_memory(a.device, a.max_gpu_mem)

if a.smoke:
    from ultralytics import YOLO

    from lt.progress import fmt_eta
    from lt.video_io import frames, probe
    v = vids[0]
    dur = probe(v)["duration"]
    m = YOLO(a.weights)
    s = max(dur / 2 - a.smoke / 2, 0)
    n, people, t0 = 0, 0, None
    for t, img in frames(v, a.fps, start=s, end=s + a.smoke, max_w=C.POSE_MAX_W, hwaccel=a.hwaccel):
        r = m.track(img, persist=True, tracker=C.POSE_TRACKER, imgsz=a.imgsz, conf=a.conf, device=a.device,
                    half=a.device.startswith("cuda"), verbose=False)[0]
        if t0 is None:
            t0 = time.time()                          # exclude model warm-up
        else:
            n += 1
        people += len(r.boxes) if r.boxes is not None else 0
    rate = n / max(time.time() - t0, 1e-6)
    total = sum(probe(x)["duration"] for x in vids)
    obj = 1.0 if a.no_objects else 1.0 + C.OBJ_FPS / a.fps
    mem = ""
    if a.device.startswith("cuda"):
        import torch
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
    log.info(f"SMOKE {v.name}: {n} frames in {a.smoke:.0f}s of video, {rate:.2f} frames/s (decode+pose+track), "
             f"{people / max(n + 1, 1):.1f} people/frame{mem}")
    log.info(f"projection: {len(vids)} videos, {total / 3600:.1f} h of video at {a.fps} fps -> "
             f"{fmt_eta(total * a.fps / rate * obj)} (objects pass {'off' if a.no_objects else 'on'})")
    raise SystemExit(0)

from lt.video_pose import extract  # noqa: E402

t_all = time.time()
for i, v in enumerate(vids):
    log.info(f"[{i + 1}/{len(vids)}] {v.name}")
    extract(v, a.out_dir, a.weights, fps=a.fps, imgsz=a.imgsz, device=a.device, conf=a.conf, tracker=C.POSE_TRACKER,
            part_sec=C.POSE_PART_SEC, max_w=C.POSE_MAX_W, obj_weights=None if a.no_objects else C.OBJ_WEIGHTS,
            obj_fps=C.OBJ_FPS, obj_classes=C.OBJECT_CLASSES, hwaccel=a.hwaccel, progress_name="pose", log=log.info,
            stop_after_parts=a.stop_after_parts or None)
log.info(f"all done in {(time.time() - t_all) / 60:.1f} min")
