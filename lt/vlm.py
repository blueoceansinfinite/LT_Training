"""Zero-shot activity-type labels from a multimodal LLM (Qwen2.5-VL), sampled sparsely along each lesson.

The model sees a few frames around time t and is scored on ONE next token after the prefix '{"activity": "':
the first tokens of the four options are compared, giving a probability per activity type (one forward pass,
no generation). Labels are scene-level and never use the human codes, so there is no leakage path.
Activity types follow the classroom-activity labels of Foster et al. (2024) / Bueno et al. (2025).
"""
import numpy as np
import pandas as pd

ACTIVITIES = ["whole_class", "small_group", "individual", "transition"]
ANSWER_WORD = {"whole_class": "whole", "small_group": "small", "individual": "individual", "transition": "transition"}

PROMPT = (
    "You are an expert classroom observer. The images are consecutive frames, a few seconds apart, from a "
    "camera recording a school lesson. Decide which ONE activity type the class is in at this moment.\n"
    "- whole: whole-class activity. All students take part in one activity led by the teacher "
    "(lecture, explanation at the board, demonstration, question and answer with the class).\n"
    "- small: small-group activity. Students work together with peers in pairs or groups, talking or "
    "working on a shared task; the teacher may move between groups.\n"
    "- individual: individual activity. Students work on their own at their seats (writing, copying, "
    "reading, solving), without working with peers.\n"
    "- transition: the class is moving between activities or places, settling down or getting materials; "
    "no instruction is happening.\n"
    'Answer with JSON only, for example {"activity": "whole"}.'
)
PREFIX = '{"activity": "'


def sample_times(duration, every, margin=2.0):
    """Clip centres every `every` seconds, keeping `margin` seconds from both ends."""
    if duration <= 2 * margin:
        return np.array([duration / 2.0])
    return np.arange(margin, duration - margin + 1e-9, float(every))


def option_token_ids(tokenizer):
    """First token id of each answer word as it follows the opening quote. Raises if two options collide."""
    ids = {}
    for a in ACTIVITIES:
        full = tokenizer(PREFIX + ANSWER_WORD[a], add_special_tokens=False).input_ids
        base = tokenizer(PREFIX, add_special_tokens=False).input_ids
        if full[:len(base)] != base or len(full) == len(base):
            raise ValueError(f"tokenisation of the answer '{ANSWER_WORD[a]}' does not extend the prefix")
        ids[a] = full[len(base)]
    if len(set(ids.values())) != len(ids):
        raise ValueError(f"answer options share a first token: {ids}")
    return ids


def softmax_options(logits, ids):
    """logits: 1-D next-token logits (numpy). Returns {activity: probability} over the four options only."""
    z = np.array([float(logits[ids[a]]) for a in ACTIVITIES])
    z = np.exp(z - z.max())
    return dict(zip(ACTIVITIES, z / z.sum()))


def resize_long_side(img, long_side):
    """Resize an RGB array so its long side is `long_side`, both sides rounded to multiples of 28 (Qwen patches)."""
    import cv2
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    nh, nw = max(28, int(round(h * s / 28)) * 28), max(28, int(round(w * s / 28)) * 28)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def read_clip(cap, fps, t, span, n_frames, long_side):
    """n_frames RGB frames spread over [t - span/2, t + span/2] (one seek, then sequential grabs)."""
    import cv2
    t0 = max(t - span / 2.0, 0.0)
    want = [t0 + i * span / max(n_frames - 1, 1) for i in range(n_frames)]
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
    frames, k, cur = [], 0, t0
    step = 1.0 / fps
    guard = int(span * fps) + 5 * n_frames + 10
    while k < n_frames and guard > 0:
        ok = cap.grab()
        guard -= 1
        if not ok:
            break
        if cur + 1e-6 >= want[k]:
            ok, img = cap.retrieve()
            if not ok:
                break
            frames.append(resize_long_side(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), long_side))
            k += 1
        cur += step
    return frames


def line_features(lines, V, offset, act_win=30.0):
    """lines: line_id, start, end (transcript time) of ONE episode; V: t (video time) + p_<activity> columns.
    Per line: mean probability of each activity type over the samples within +-act_win s of the line's midpoint
    (video time = transcript time + offset), the share of samples whose top activity it is, and the count.
    Lines without a sample in the window get NaN (the caller decides how to fill)."""
    t = V.t.to_numpy(float)
    P = V[[f"p_{a}" for a in ACTIVITIES]].to_numpy(float)
    top = P.argmax(1) if len(P) else np.array([], int)
    out = []
    for r in lines.itertuples():
        en = r.end if r.end == r.end else r.start + 5
        mid = (r.start + en) / 2 + offset
        m = (t >= mid - act_win) & (t <= mid + act_win)
        d = dict(line_id=r.line_id, vlm_n=int(m.sum()))
        for j, a in enumerate(ACTIVITIES):
            d[f"vlm_p_{a}"] = float(P[m, j].mean()) if m.any() else np.nan
            d[f"vlm_top_{a}"] = float((top[m] == j).mean()) if m.any() else np.nan
        out.append(d)
    return pd.DataFrame(out)
