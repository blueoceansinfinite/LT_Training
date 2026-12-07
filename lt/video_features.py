"""Per-line video features from the per-second gesture tables.

Windows (VIDEO seconds; video_time = transcript_time + offset_sec):
  line      [start - LINE_PAD_SEC, end + LINE_PAD_SEC]
  activity  line midpoint +- ACTIVITY_WIN_SEC (group work spans minutes)
Every numeric per-second column gets <win>_<col>_mean (for 0/1 states: fraction of time active); count-like
columns also get <win>_<col>_max. cue_* columns give rule-hit fractions; <win>_cue_<ID>_hit = fraction >= CUE_HIT_FRAC.
"""
import numpy as np
import pandas as pd

MAX_COLS = ["n_people", "n_students", "n_groups", "student_standing", "hand_raised", "student_at_front",
            "student_standing_in_group", "n_facing_pairs", "teacher_speed", "group_rise"]
SKIP = {"sec", "t_video", "teacher_conf", "students_conf"}
CUE_HIT_FRAC = 0.25            # GUESS - tune

# Lesson-relative grouping. A room where students always sit face to face (e.g. episodes 14, 24: lab tables, 0
# CON lines, group_cluster on 80-88% of seconds) must not look like group work all lesson. rel_<c> = value minus
# the lesson's own mean (video only, no labels: the same at inference on a new video).
REL_COLS = ["group_cluster", "n_groups", "facing_each_other", "n_facing_pairs", "student_standing_in_group",
            "teacher_circulating", "whole_class_facing_front", "facing_front_share", "moving_share",
            "circulating_among_groups"]


def add_lesson_relative(S, onset_sec=120.0, change_sec=60.0):
    """S: per-second table indexed by sec (0..N-1, gaps NaN). Adds
      circulating_among_groups  teacher circulating while >= 1 group cluster is present
      group_after_move          group clusters now AND mass movement in the last onset_sec (students moved to form groups)
      group_rise                group_cluster share in the next change_sec minus the previous change_sec (groups forming)
      rel_<c>                   value minus the lesson mean, for c in REL_COLS
    """
    S = S.copy()
    def has(c):
        return c in S.columns
    g = S["group_cluster"].fillna(0) if has("group_cluster") else None
    if g is not None and has("teacher_circulating"):
        S["circulating_among_groups"] = ((S.teacher_circulating.fillna(0) > 0) & (g > 0)).astype(float)
        S.loc[S.group_cluster.isna() | S.teacher_circulating.isna(), "circulating_among_groups"] = np.nan
    if g is not None and has("mass_movement"):
        moved = S.mass_movement.fillna(0).rolling(max(int(onset_sec), 1), min_periods=1).max()
        S["group_after_move"] = ((moved > 0) & (g > 0)).astype(float)
        S.loc[S.group_cluster.isna(), "group_after_move"] = np.nan
    if g is not None:
        w = max(int(change_sec), 1)
        prev = g.rolling(w, min_periods=1).mean().shift(1)
        nxt = g[::-1].rolling(w, min_periods=1).mean()[::-1]
        S["group_rise"] = (nxt - prev).fillna(0.0)
        S.loc[S.group_cluster.isna(), "group_rise"] = np.nan
    for c in REL_COLS:
        if has(c):
            S[f"rel_{c}"] = S[c] - S[c].mean()          # pandas mean skips NaN seconds
    return S


def value_columns(S):
    return [c for c in S.columns if c not in SKIP and pd.api.types.is_numeric_dtype(S[c])]


def line_features(lines, S, offset, line_pad=1.0, act_win=30.0, onset_sec=120.0, change_sec=60.0):
    """lines: DataFrame (line_id, start, end) of ONE episode; S: per-second table of its video (sec = 0..N-1)."""
    S = S.sort_values("sec").set_index("sec").reindex(range(int(S.sec.max()) + 1 if len(S) else 0))
    S = add_lesson_relative(S, onset_sec, change_sec)
    cols = value_columns(S.reset_index())
    M = S[cols].to_numpy(float)
    mx = [cols.index(c) for c in MAX_COLS if c in cols]
    N = len(S)
    out = []
    for r in lines.itertuples():
        st = r.start + offset
        en = (r.end if r.end == r.end else r.start + 5) + offset
        mid = (st + en) / 2
        d = dict(line_id=r.line_id)
        for win, (a, b) in (("line", (st - line_pad, en + line_pad)), ("act", (mid - act_win, mid + act_win))):
            lo, hi = max(int(np.floor(a)), 0), min(int(np.ceil(b)), N)
            span = max(int(np.ceil(b)) - int(np.floor(a)), 1)
            d[f"{win}_coverage"] = max(hi - lo, 0) / span
            if hi <= lo:
                continue
            blk = M[lo:hi]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean = np.nanmean(blk, 0)
                    mxv = np.nanmax(blk[:, mx], 0) if mx else []
            for j, c in enumerate(cols):
                d[f"{win}_{c}_mean"] = mean[j]
            for j, k in enumerate(mx):
                d[f"{win}_{cols[k]}_max"] = mxv[j]
            for j, c in enumerate(cols):
                if c.startswith("cue_"):
                    d[f"{win}_{c}_hit"] = float(mean[j] >= CUE_HIT_FRAC) if mean[j] == mean[j] else np.nan
        out.append(d)
    F = pd.DataFrame(out)
    F["has_video"] = F.get("line_coverage", pd.Series(0, index=F.index)).fillna(0) > 0
    return F


ID_COLUMNS = {"line_id"}       # identifiers that share the "line_" prefix: NEVER model inputs (row position = leakage)


def feature_columns(F):
    return [c for c in F.columns if (c.startswith("line_") or c.startswith("act_")) and not c.endswith("coverage")
            and c not in ID_COLUMNS]


def gesture_summary(row, top=6):
    """Short text for error sheets / dashboard: the activity-window states that were active most."""
    items = []
    for c, v in row.items():
        if c.startswith("act_") and c.endswith("_mean") and not c.startswith("act_cue_") and v == v and v > 0:
            name = c[4:-5]
            if name in ("n_people", "n_students", "teacher_speed", "teacher_energy", "facing_front_share",
                        "moving_share", "heads_down_share", "teacher_present") or name.startswith("obj_"):
                continue
            items.append((v, name))
    items.sort(reverse=True)
    cues = [c[4:-4].replace("cue_", "") for c, v in row.items() if c.startswith("act_cue_") and c.endswith("_hit") and v == 1]
    s = ", ".join(f"{n} {v:.0%}" for v, n in items[:top])
    return (s or "no gesture active") + (f" | cues: {' '.join(cues)}" if cues else "")
