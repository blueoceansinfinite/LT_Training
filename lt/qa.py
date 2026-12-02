"""Drawing for visual QA: skeletons, track ids, teacher marker, active gesture labels."""
import numpy as np
import pandas as pd

from lt.video_pose import SKELETON

TEACHER_BGR = (0, 140, 255)       # orange
STUDENT_BGR = (230, 160, 30)      # blue
STATE_BGR = (60, 200, 60)         # green labels for per-person states


def person_overlay_table(pose, persons):
    """persons (gesture stage) + keypoints (pose cache), joined on the pose row index."""
    k = pose[[c for c in pose.columns if c.startswith("k")]]
    return persons.join(k, on="row")


def active_labels(S, sec):
    """Names of states active in second `sec` of the per-second gesture table."""
    if S is None or sec not in S.index:
        return []
    r = S.loc[sec]
    out = []
    for c in ["facing_board", "pointing", "teacher_arm_extended_to_class", "gesticulating", "teacher_moving",
              "teacher_circulating", "hand_raised", "student_standing", "student_at_front", "heads_down",
              "whole_class_facing_front", "facing_each_other", "group_cluster", "mass_movement"]:
        if c in r and r[c] == r[c] and r[c] > 0:
            out.append(c if r[c] in (1, True) or c not in ("hand_raised", "student_standing") else f"{c} x{int(r[c])}")
    if "n_groups" in r and r["n_groups"] > 0:
        out.append(f"groups={int(r['n_groups'])}")
    return out


def draw(img, rows, labels=(), header=""):
    import cv2

    from lt.video_io import put_text_block
    h, w = img.shape[:2]
    for r in rows.itertuples():
        teacher = r.role == "teacher"
        col = TEACHER_BGR if teacher else STUDENT_BGR
        x1, y1, x2, y2 = int(r.x1 * w), int(r.y1 * h), int(r.x2 * w), int(r.y2 * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if teacher else 1)
        pts = [(getattr(r, f"k{i}_x") * w, getattr(r, f"k{i}_y") * h, getattr(r, f"k{i}_c")) for i in range(17)]
        for a, b in SKELETON:
            if pts[a][2] >= 0.3 and pts[b][2] >= 0.3:
                cv2.line(img, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), col, 2, cv2.LINE_AA)
        tag = ("TEACHER " if teacher else "") + f"#{r.track_id % 1_000_000 if r.track_id >= 0 else '-'}"
        st = [s for s, on in (("stand", r.standing), ("hand", r.hand_raised_f), ("point", r.pointing_f),
                              ("down", r.head_down)) if bool(on)]
        cv2.putText(img, tag, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        if st:
            cv2.putText(img, " ".join(st), (x1, min(y2 + 16, h - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, STATE_BGR, 1,
                        cv2.LINE_AA)
    lines = [header] if header else []
    if labels:
        lines.append("active: " + ", ".join(labels))
    if lines:
        put_text_block(img, lines, org=(10, 26), scale=0.55, max_chars=110)
    return img


def render_clip(video, P, S, start, end, out, fps, max_w=960, header=""):
    """Overlay video [start, end) at the pose fps. P = person_overlay_table(...); S = per-second table indexed by sec."""
    from lt.video_io import VideoWriter, frames
    by_frame = dict(tuple(P.groupby("frame"))) if len(P) else {}
    w = None
    for t, img in frames(video, fps, start=start, end=end, max_w=max_w):
        img = img.copy()
        f = int(round(t * fps))
        draw(img, by_frame.get(f, P.iloc[:0]), active_labels(S, int(np.floor(t))), f"{header}  t={t:7.1f}s")
        if w is None:
            w = VideoWriter(out, img.shape[1], img.shape[0], fps)
        w.write(img)
    return w.close() if w else None


def tile(img, size=(384, 216), text=""):
    import cv2

    from lt.video_io import put_text_block
    tw, th = size
    h, w = img.shape[:2]
    s = min(tw / w, th / h)
    r = cv2.resize(img, (max(int(w * s), 1), max(int(h * s), 1)))
    canvas = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - r.shape[0]) // 2, (tw - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    if text:
        put_text_block(canvas, [text], org=(6, 18), scale=0.42, max_chars=60)
    return canvas


def contact_sheet(tiles, cols=5):
    if not tiles:
        return None
    th, tw = tiles[0].shape[:2]
    rows = int(np.ceil(len(tiles) / cols))
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    return sheet


def crop_box(img, row, pad=0.6):
    h, w = img.shape[:2]
    bw, bh = (row.x2 - row.x1) * w, (row.y2 - row.y1) * h
    x1, y1 = int(max(row.x1 * w - pad * bw, 0)), int(max(row.y1 * h - pad * bh * 0.5, 0))
    x2, y2 = int(min(row.x2 * w + pad * bw, w)), int(min(row.y2 * h + pad * bh * 0.5, h))
    return img[y1:y2, x1:x2]


def empty_rows():
    return pd.DataFrame(columns=["role", "x1", "y1", "x2", "y2", "track_id", "standing", "hand_raised_f", "pointing_f",
                                 "head_down"] + [f"k{i}_{a}" for i in range(17) for a in "xyc"])
