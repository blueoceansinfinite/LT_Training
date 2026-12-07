"""SYNTHETIC demo data for working on the dashboard UI without the real videos, models or GPU.

Only used with `python dashboard/server.py --demo`. Every number it produces is generated here from a fixed random
seed: none of it is a model output or a measurement, and the page says so in a banner. It redirects the dashboard's
data folders to work/demo/ so nothing in work/ (cache, added lessons, final models, mining) is read or written.

Two lessons:
  demo_new_lesson.mp4   behaves like a new lesson processed with Run (text + video probabilities, teachable)
  demo_episode.mp4      behaves like a coded training episode (cross-validated view, with human codes)
"""
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from lt import extra as XT
from lt import infer

BASE = C.WORK / "demo"
NEW, EPI = "demo_new_lesson.mp4", "demo_episode.mp4"
EPISODE_ID = 7

# activity blocks of the made-up lesson: (start s, end s, theories, teacher lines, student lines)
BLOCKS = [
    (0, 300, {"behaviourism"},
     ["Good morning. Sit down quickly and take out your notebooks.", "Repeat after me: photosynthesis.",
      "Again, louder this time.", "Who remembers yesterday's three parts of a plant?", "Correct, well done.",
      "No, try again. Roots, stem and leaves.", "Write the date on the top line.", "Everyone, together now."],
     ["Photosynthesis.", "Roots.", "Yes ma'am.", "Stem and leaves.", "Leaves."]),
    (300, 780, {"cognitivism"},
     ["Let us see why a leaf is green.", "Think about what the plant needs to make food.",
      "If there is no sunlight, what happens to the plant?", "Look at this diagram on the board.",
      "So the chlorophyll traps the light. How is that connected to the colour?",
      "Compare this with the plant we kept in the cupboard.", "Why do you think the leaves turned yellow?",
      "Explain it in your own words."],
     ["Because of chlorophyll.", "It cannot make food.", "The light is less.", "Sunlight and water.", "Yellow."]),
    (780, 1260, {"constructivism", "behaviourism"},
     ["Make groups of four. Move your benches.", "Each group gets two leaves and a lens.",
      "Discuss in your group what you notice.", "Write down everything your group observes.",
      "What did your group find? Talk to each other first.", "Try to plan your own experiment."],
     ["We saw lines on the leaf.", "This one is darker.", "Let me see.", "Our group thinks it is veins.",
      "Can we cut it?", "Look, it is wet inside."]),
    (1260, 1500, {"cognitivism"},
     ["Now let us connect what you saw with the diagram.", "Why are the veins there?",
      "How does water reach the leaf?", "Think about the roots again."],
     ["Through the stem.", "The veins carry water.", "From the roots."]),
    (1500, 1800, {"behaviourism"},
     ["Close your books. Question one.", "Hands up if you know.", "Correct. Next question.",
      "Copy these five questions for homework.", "Repeat after me: chlorophyll."],
     ["Chlorophyll.", "Sunlight.", "Yes ma'am.", "Water and air."]),
]
CUES = {"behaviourism": {"repeat after me": "BEH-2", "again": "BEH-4", "correct": "BEH-1", "together": "BEH-2",
                         "copy": "BEH-6", "hands up": "BEH-3"},
        "cognitivism": {"why": "COG-1", "think about": "COG-3", "compare": "COG-5", "explain": "COG-2",
                        "connected": "COG-4", "connect": "COG-4"},
        "constructivism": {"groups": "CON-1", "discuss": "CON-2", "your group": "CON-2", "plan your own": "CON-4",
                           "talk to each other": "CON-3"}}
CONFIG_NEW = {"behaviourism": dict(text="lora_rules", video=True, threshold=0.46, threshold_source="out-of-fold median",
                                   rules_status="approved", video_config="video_lgbm", extra_lessons=0),
              "cognitivism": dict(text="fewshot_rag_rules", video=False, threshold=0.52,
                                  threshold_source="in-sample stacker + HMM (optimistic)", rules_status="approved",
                                  video_config=None, extra_lessons=0),
              "constructivism": dict(text="lora_rules", video=True, threshold=0.41,
                                     threshold_source="out-of-fold median", rules_status="draft",
                                     video_config="video_rules", extra_lessons=0)}
TEACHER_G = ["writing", "pointing", "facing_board", "teacher_circulating", "gesticulating"]
STUDENT_G = ["hand_raised", "group_cluster", "facing_each_other", "student_standing"]


def _lines(rng, duration):
    rows, t, k = [], 0.0, 0
    while t < duration - 4:
        blk = next(b for b in BLOCKS if b[0] <= t < b[1])
        teacher = rng.random() < (0.45 if "constructivism" in blk[2] else 0.62)
        pool = blk[3] if teacher else blk[4]
        text = pool[rng.integers(len(pool))]
        d = float(rng.uniform(4, 11) if teacher else rng.uniform(2, 5))
        spk = "Speaker1" if teacher else ("Speaker2" if rng.random() < 0.85 else "Speaker1&2")
        rows.append(dict(line_id=k + 1, start=round(t, 1), end=round(t + d, 1), speaker=spk, text=text,
                         global_encoding="", is_teacher=teacher, block=BLOCKS.index(blk)))
        t += d + float(rng.uniform(0.3, 2.5))
        k += 1
    return pd.DataFrame(rows)


def _probs(rng, df, lab):
    on = np.array([lab in BLOCKS[b][2] for b in df.block], float)
    noise = np.zeros(len(df))
    for i in range(1, len(df)):
        noise[i] = 0.82 * noise[i - 1] + rng.normal(0, 0.07)
    base = np.where(on > 0, 0.74, 0.16)
    if lab == "behaviourism":                       # organising groups only at the start of group work
        base = np.where((df.block == 2) & (df.start > 900), 0.3, base)
    return np.clip(base + noise, 0.01, 0.99), on


def _cues(text, lab):
    low = text.lower()
    return ", ".join(f"{rid}:{w}" for w, rid in CUES[lab].items() if w in low)


def _events(rng, duration, offset):
    out = []
    for blk_i, (a, b, labs, _, _) in enumerate(BLOCKS):
        names = (["writing", "facing_board", "pointing"] if "cognitivism" in labs else
                 ["teacher_circulating", "gesticulating"] if "constructivism" in labs else ["pointing", "gesticulating"])
        snames = (["group_cluster", "facing_each_other", "student_standing"] if "constructivism" in labs
                  else ["hand_raised"])
        for g, actor in [(n, "teacher") for n in names] + [(n, "students") for n in snames]:
            t = a + rng.uniform(0, 30)
            while t < b:
                d = rng.uniform(4, 40 if g in ("group_cluster", "teacher_circulating") else 14)
                out.append(dict(start=t + offset, end=min(t + d, b) + offset, gesture=g, actor=actor,
                                confidence=round(float(rng.uniform(0.5, 0.9)), 2)))
                t += d + rng.uniform(10, 70)
    return pd.DataFrame(out).sort_values("start").reset_index(drop=True)


def _gesture_text(df, ev, offset):
    out = []
    for a, b in zip(df.start, df.end):
        a, b = a + offset - 15, b + offset + 15
        hit = ev[(ev.start < b) & (ev.end > a)]
        share = {g: min(1.0, float(((sub.end.clip(upper=b) - sub.start.clip(lower=a)).sum()) / (b - a)))
                 for g, sub in hit.groupby("gesture")}
        items = sorted(share.items(), key=lambda kv: -kv[1])[:4]
        out.append(", ".join(f"{g} {v:.0%}" for g, v in items) or "no gesture active")
    return out


def lesson(seed, duration, offset, cv):
    rng = np.random.default_rng(seed)
    df = _lines(rng, duration)
    for lab in C.LABELS:
        p, on = _probs(rng, df, lab)
        thr = CONFIG_NEW[lab]["threshold"]
        df[f"p_{lab}"] = p
        df[f"thr_{lab}"] = thr
        df[f"pred_{lab}"] = (p >= thr).astype(int)
        df[f"cues_{lab}"] = [_cues(t, lab) for t in df.text]
        if cv:
            df[lab] = on.astype(int)                 # made-up "human codes" for the episode view
        else:
            df[f"p_text_{lab}"] = np.clip(p + rng.normal(0, 0.05, len(df)), 0, 1)
            df[f"p_video_{lab}"] = np.clip(p + rng.normal(0, 0.12, len(df)), 0, 1)
            df[f"p_fused_{lab}"] = p
    ev = _events(rng, duration, offset)
    df["gestures"] = _gesture_text(df, ev, offset)
    df["has_video"] = True
    df["target_text"] = df.speaker + ": " + df.text
    df["window_text"] = df.target_text
    secs = np.arange(int(duration + offset) + 1)
    Sec = pd.DataFrame(dict(sec=secs, n_people=30))
    if cv:
        info = dict(transcript_source=f"coding sheet, episode {EPISODE_ID} (cross-validated predictions)",
                    offset=offset)
        for lab in C.LABELS:
            info[f"{lab}_config"] = dict(text="fusion_hmm", video=True, threshold=CONFIG_NEW[lab]["threshold"])
    else:
        info = dict(cache="", video="", offset=offset, transcript_source="transcription + pyannote diarization",
                    teacher_speaker="Speaker1")
        for lab in C.LABELS:
            info[f"{lab}_config"] = dict(CONFIG_NEW[lab])
    return df.drop(columns=["block"]), Sec, ev, info


def _video(path, seconds, tint):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=640x360:rate=5:duration={seconds}", "-vf", f"hue=h={tint}:s=0.55",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "34", "-g", "25", "-pix_fmt", "yuv420p",
                    str(path)], check=True)


def _mining(d):
    rng = np.random.default_rng(3)
    d.mkdir(parents=True, exist_ok=True)
    for lab in C.LABELS:
        phrases = list(CUES[lab]) + ["in your notebooks", "the board", "everyone", "what do you", "with your partner",
                                     "look at", "same as", "how many", "listen", "your answer"]
        z = np.sort(rng.uniform(1.2, 7.5, len(phrases)))[::-1]
        pd.DataFrame(dict(ngram=phrases, role="all", z=z)).to_csv(d / f"text_{lab}.csv", index=False)
        if lab == "cognitivism":
            continue                                 # leaves one "not run" empty state visible in the demo
        feats = TEACHER_G + STUDENT_G + ["heads_down", "mass_movement", "whole_class_facing_front"]
        OR = np.exp(rng.normal(0, 0.8, len(feats)))
        pd.DataFrame(dict(feature=feats, window="act", n_x=rng.integers(15, 400, len(feats)), OR=OR,
                          OR_lo=OR * np.exp(-rng.uniform(0.2, 0.7, len(feats))),
                          OR_hi=OR * np.exp(rng.uniform(0.2, 0.7, len(feats))))).to_csv(d / f"video_{lab}.csv",
                                                                                         index=False)


def install(state):
    """Point the dashboard at work/demo/ and replace the model calls with the synthetic lessons."""
    C.VIDEO_DIR = BASE / "videos"
    C.INFER_DIR = BASE / "infer"
    C.FINAL_DIR = BASE / "final"
    XT.EXTRA_DIR = BASE / "extra"
    state.mining_dir = BASE / "mining"
    state.demo = True
    _video(C.VIDEO_DIR / NEW, 1810, 200)
    _video(C.VIDEO_DIR / EPI, 1810, 320)
    _mining(state.mining_dir)
    new = lesson(11, 1800, 0.0, cv=False)
    epi = lesson(29, 1800, 2.5, cv=True)

    # overlay + features for the new lesson, as Run would leave them in its cache folder
    d = infer.cache_dir(C.VIDEO_DIR / NEW)
    if not (d / "overlay.mp4").exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(C.VIDEO_DIR / NEW), "-vf", "negate",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "34", "-g", "25", str(d / "overlay.mp4")],
                       check=True)
    pd.DataFrame(dict(line_id=new[0].line_id, has_video=True)).to_parquet(d / "features.parquet", index=False)
    new[0].to_parquet(d / "results.parquet", index=False)        # what Run leaves in the cache
    import saved                                                 # and what the dashboard saves after a run
    saved.save(C.VIDEO_DIR / NEW, new, dict(offset=0.0, teacher=None, device="cuda:0", sheet=None))
    (BASE / "README.txt").write_text("Synthetic demo data made by dashboard/demo.py. Not real results.\n")

    def run(video, sheet=None, offset=0.0, teacher=None, device="cuda:0", progress=lambda *a: None, log=print, **_):
        for i, (step, msg) in enumerate([("transcript", "transcript"), ("pose", "pose + tracking (synthetic)"),
                                         ("gestures", "gestures"), ("features", "per-line video features"),
                                         ("text", "text model behaviourism (lora_rules)"),
                                         ("text", "text model cognitivism (fewshot_rag_rules)"),
                                         ("text", "text model constructivism (lora_rules)")]):
            progress(step, i / 7, msg)
            log(f"[demo] {msg}")
            time.sleep(0.35)
        df, Sec, ev, info = new if Path(video).name == NEW else lesson(5, 1500, float(offset), cv=False)
        info = dict(info, video=str(video), offset=float(offset), teacher_speaker=teacher or "Speaker1")
        if sheet is not None:
            info["transcript_source"] = "uploaded coding sheet"
        return df.copy(), Sec, ev, info

    infer.run = run
    infer.cv_results = lambda episode_id, **_: tuple(x.copy() if hasattr(x, "copy") else x for x in epi)
    infer.episode_for_video = lambda video: EPISODE_ID if Path(video).name == EPI else None
    return json.dumps(dict(base=str(BASE)))


def clean():
    shutil.rmtree(BASE, ignore_errors=True)
