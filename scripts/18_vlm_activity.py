"""Stage G2: zero-shot activity type (whole class / small group / individual / transition) from Qwen2.5-VL,
one clip every --every seconds -> work/vlm/<video>.parquet (t, p_whole_class, p_small_group, p_individual,
p_transition, top). Resumes: finished videos are skipped unless their settings differ (or --force).

  # smoke test first (2 lessons, 60 clips): prints ms/clip and the projected time for all 48 lessons
  python scripts/18_vlm_activity.py --episodes 1 30 --limit 60
  # full run (after looking at the smoke output)
  python scripts/18_vlm_activity.py
  # then per-line features and the fusion with them
  python scripts/19_vlm_features.py
  python scripts/20_fusion.py --vlm
  python scripts/21_evaluate.py

No human codes are used, so the labels can feed the cross-validated fusion without leakage.
"""
import argparse
import json
import time

import _common  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from _common import get_logger
from lt.ingest import load_episode_map
from lt.vlm import ACTIVITIES, PREFIX, PROMPT, option_token_ids, read_clip, sample_times, softmax_options

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--episodes", type=int, nargs="*", default=None, help="default: all episodes in the episode map")
ap.add_argument("--every", type=float, default=10.0, help="seconds between clip centres")       # GUESS - tune
ap.add_argument("--frames", type=int, default=4, help="frames per clip")                          # GUESS - tune
ap.add_argument("--span", type=float, default=4.0, help="seconds covered by one clip's frames")    # GUESS - tune
ap.add_argument("--long_side", type=int, default=448, help="frame long side in pixels (multiple of 28)")
ap.add_argument("--limit", type=int, default=0, help="smoke test: stop after this many clips in total")
ap.add_argument("--quant", choices=["none", "4bit"], default="none", help="7B in bf16 needs ~17 GB")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--max-gpu-mem", dest="max_gpu_mem", default=C.MAX_GPU_MEM)
ap.add_argument("--force", action="store_true", help="recompute videos that are already done")
a = ap.parse_args()

import cv2  # noqa: E402
import torch  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

try:
    from transformers import Qwen2_5_VLForConditionalGeneration as VLM  # noqa: E402
except ImportError:                                                     # newer naming
    from transformers import AutoModelForImageTextToText as VLM  # noqa: E402

log = get_logger("18_vlm_activity")
OUT = C.WORK / "vlm"
OUT.mkdir(parents=True, exist_ok=True)
settings = dict(model=a.model, every=a.every, frames=a.frames, span=a.span, long_side=a.long_side, quant=a.quant,
                prompt=PROMPT)

emap = load_episode_map(C.EPISODE_MAP)
emap = emap[~emap.is_hidesign]
if a.episodes:
    emap = emap[emap.episode_id.isin(a.episodes)]

kw = dict(torch_dtype=torch.bfloat16, device_map={"": a.device},
          max_memory={int(a.device.split(":")[-1]) if ":" in a.device else 0: a.max_gpu_mem})
if a.quant == "4bit":
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16)
log.info(f"loading {a.model} ({a.quant})")
model = VLM.from_pretrained(a.model, **kw).eval()
proc = AutoProcessor.from_pretrained(a.model)
ids = option_token_ids(proc.tokenizer)
log.info(f"answer tokens: {ids}")


def build_text(n_images):
    msgs = [{"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": PROMPT}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + PREFIX


@torch.inference_mode()
def score(frames):
    inp = proc(text=[build_text(len(frames))], images=frames, return_tensors="pt").to(model.device)
    logits = model(**inp).logits[0, -1].float().cpu().numpy()
    return softmax_options(logits, ids)


done_clips, t_start, timed, total_secs = 0, None, 0.0, 0.0
for r in emap.itertuples():
    vid = str(r.video_file).rsplit(".", 1)[0]
    f_out, f_meta = OUT / f"{vid}.parquet", OUT / f"{vid}.meta.json"
    path = C.VIDEO_DIR / str(r.video_file)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        log.warning(f"episode {r.episode_id}: cannot open {path}")
        continue
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    total_secs += duration
    if not a.force and not a.limit and f_out.exists() and f_meta.exists() \
            and json.loads(f_meta.read_text()).get("settings") == settings:
        log.info(f"episode {r.episode_id}: done, skipping")
        cap.release()
        continue
    rows = []
    for t in sample_times(duration, a.every):
        if a.limit and done_clips >= a.limit:
            break
        frames = read_clip(cap, fps, float(t), a.span, a.frames, a.long_side)
        if not frames:
            continue
        t0 = time.perf_counter()
        p = score(frames)
        if done_clips >= 3:                     # skip warm-up clips in the timing
            timed += time.perf_counter() - t0
        if t_start is None:
            t_start = time.perf_counter()
        done_clips += 1
        rows.append(dict(t=float(t), **{f"p_{k}": v for k, v in p.items()}, top=max(p, key=p.get)))
        if done_clips % 100 == 0:
            log.info(f"{done_clips} clips; model {1000 * timed / max(done_clips - 3, 1):.0f} ms/clip")
    cap.release()
    V = pd.DataFrame(rows)
    if a.limit:                                  # smoke test: never mistaken for a finished video
        V.to_parquet(OUT / f"{vid}.smoke.parquet", index=False)
    else:
        V.to_parquet(f_out, index=False)
        f_meta.write_text(json.dumps(dict(settings=settings, clips=len(V), duration_sec=duration), indent=1))
    log.info(f"episode {r.episode_id} ({vid}): {len(V)} clips; top activity counts "
             f"{V.top.value_counts().to_dict() if len(V) else {}}")
    if a.limit and done_clips >= a.limit:
        break

wall = time.perf_counter() - t_start if t_start else 0.0
if done_clips:
    per = wall / done_clips
    log.info(f"{done_clips} clips in {wall:.0f} s -> {per:.2f} s/clip wall (incl. video reading), "
             f"model {1000 * timed / max(done_clips - 3, 1):.0f} ms/clip; "
             f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if a.limit:
        allmap = load_episode_map(C.EPISODE_MAP)
        n_all = 0.0
        for r in allmap[~allmap.is_hidesign].itertuples():
            cap = cv2.VideoCapture(str(C.VIDEO_DIR / str(r.video_file)))
            if cap.isOpened():
                n_all += len(sample_times(cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0),
                                          a.every))
            cap.release()
        log.info(f"projection: {int(n_all)} clips for all lessons at --every {a.every} -> "
                 f"{n_all * per / 3600:.1f} h")
        print(pd.concat([pd.read_parquet(p) for p in OUT.glob("*.smoke.parquet")]).round(2).head(30).to_string())
