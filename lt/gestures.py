"""Stage G: interpretable gesture detectors on cached pose, thresholds from rules/gestures.json.

Pipeline per video:  pose rows -> per-person geometry -> teacher identification -> per-frame states ->
duration filters -> per-second table (+ visual-cue rule hits) and an event list.

Outputs (written by scripts/11_gesture_events.py):
  work/gestures/<vid>.parquet          one row per video second: sec, t_video, every gesture state, cue_* hits
  work/gestures/<vid>.events.parquet   start, end, gesture, actor, confidence (video seconds)
  work/gestures/<vid>.persons.parquet  per person per frame: role, states (used by the QA overlays)
"""
import json
import operator

import numpy as np
import pandas as pd

NAN = np.nan

# per-second columns: how to aggregate frames within a second, who the actor is
SECOND_COLS = {
    "n_people": ("max", "class"), "n_students": ("max", "students"), "teacher_present": ("max", "teacher"),
    "teacher_speed": ("mean", "teacher"), "teacher_energy": ("mean", "teacher"),
    "standing_teacher": ("max", "teacher"), "pointing": ("max", "teacher"),
    "teacher_arm_extended_to_class": ("max", "teacher"), "writing": ("max", "teacher"), "gesticulating": ("max", "teacher"),
    "facing_board": ("max", "teacher"), "teacher_moving": ("max", "teacher"),
    "teacher_circulating": ("max", "teacher"), "hand_raised": ("max", "students"),
    "student_standing": ("max", "students"), "student_at_front": ("max", "students"),
    "student_standing_in_group": ("max", "students"), "heads_down_share": ("mean", "students"),
    "heads_down": ("max", "students"), "facing_front_share": ("mean", "students"),
    "whole_class_facing_front": ("max", "students"), "n_facing_pairs": ("max", "students"),
    "facing_each_other": ("max", "students"), "n_groups": ("max", "students"), "group_cluster": ("max", "students"),
    "moving_share": ("mean", "students"), "mass_movement": ("max", "students"),
    "teacher_conf": ("mean", "teacher"), "students_conf": ("mean", "students"),
}
# binary gestures that become events (column -> actor)
EVENT_GESTURES = ["standing_teacher", "writing", "pointing", "teacher_arm_extended_to_class", "gesticulating", "facing_board",
                  "teacher_moving", "teacher_circulating", "hand_raised", "student_standing", "student_at_front",
                  "student_standing_in_group", "heads_down", "whole_class_facing_front", "facing_each_other",
                  "group_cluster", "mass_movement"]
OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt, "==": operator.eq}


def load_config(path):
    return json.loads(open(path, encoding="utf-8").read())


# ------------------------------------------------------------------ geometry

def _kp(df, W, H, kc):
    x = np.stack([df[f"k{i}_x"].to_numpy(float) for i in range(17)], 1) * W
    y = np.stack([df[f"k{i}_y"].to_numpy(float) for i in range(17)], 1) * H
    c = np.stack([df[f"k{i}_c"].to_numpy(float) for i in range(17)], 1)
    vis = c >= kc
    return np.where(vis, x, NAN), np.where(vis, y, NAN), vis


def _mid(x, y, i, j):
    return (x[:, i] + x[:, j]) / 2, (y[:, i] + y[:, j]) / 2          # NaN unless both visible


def _angle(ax, ay, bx, by, cx, cy):
    """angle ABC in degrees (NaN if any point missing)."""
    v1 = np.stack([ax - bx, ay - by], 1)
    v2 = np.stack([cx - bx, cy - by], 1)
    den = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip((v1 * v2).sum(1) / den, -1, 1)
    return np.degrees(np.arccos(cos))


def _track_median(df, col):
    return df.groupby("track_id")[col].transform("median")


def geometry(df, W, H, G):
    """Adds per-person columns: scale, cx, cy, ph, standing_geom, seated_geom, facing, side_dir, head_gap,
    hand_raised_f, arm_ext_*, pointing_f, arm_to_class_f, wrist_x/y."""
    df = df.copy()
    x, y, vis = _kp(df, W, H, G["keypoint_conf"])
    shx, shy = _mid(x, y, 5, 6)
    hpx, hpy = _mid(x, y, 11, 12)
    sh_w = np.hypot(x[:, 5] - x[:, 6], y[:, 5] - y[:, 6])
    torso = np.hypot(shx - hpx, shy - hpy)
    box_h = (df.y2.to_numpy() - df.y1.to_numpy()) * H
    scale = np.where(np.isfinite(torso) & (torso > 1), torso,
                     np.where(np.isfinite(sh_w) & (sh_w > 1), 1.5 * sh_w, 0.3 * box_h))
    df["scale"], df["ph"] = scale, box_h
    df["cx"] = np.where(np.isfinite(hpx), hpx, (df.x1.to_numpy() + df.x2.to_numpy()) / 2 * W)
    df["cy"] = np.where(np.isfinite(hpy), hpy, (df.y1.to_numpy() + df.y2.to_numpy()) / 2 * H)
    df["top"] = df.y1.to_numpy() * H
    # standing: hip-knee geometry
    S = G["standing"]
    vert, seat, knee_seen = np.zeros(len(df), bool), np.ones(len(df), bool), np.zeros(len(df), bool)
    for hip, knee in ((11, 13), (12, 14)):
        dy, dx = y[:, knee] - y[:, hip], x[:, knee] - x[:, hip]
        ok = np.isfinite(dy) & np.isfinite(torso)
        knee_seen |= ok
        vert |= ok & (dy >= S["thigh_vertical_ratio"] * torso) & (np.abs(dy) > np.abs(dx))
        seat &= ~ok | (dy < S["seated_thigh_ratio"] * torso)
    df["standing_geom"] = vert
    df["seated_geom"] = knee_seen & seat & ~vert
    # face / facing
    # YOLO-pose guesses face points even from behind, so facing uses a stricter face confidence:
    # toward = nose + both eyes, side (profile) = exactly one eye, away = no eye and no nose with both shoulders seen
    fc = df[[f"k{i}_c" for i in range(3)]].to_numpy(float) >= G["facing"].get("face_conf", 0.5)
    n_eyes = fc[:, 1].astype(int) + fc[:, 2]
    both_sh = vis[:, 5] & vis[:, 6]
    df["facing"] = np.where(fc[:, 0] & (n_eyes == 2), "toward",
                            np.where((n_eyes == 0) & ~fc[:, 0] & both_sh, "away",
                                     np.where(n_eyes == 1, "side", "unknown")))
    df["side_dir"] = np.where((df.facing == "side") & np.isfinite(x[:, 0]) & np.isfinite(shx),
                              np.sign(np.nan_to_num(x[:, 0] - shx)), 0).astype(int)
    with np.errstate(all="ignore"):
        import warnings
        warnings.filterwarnings("ignore", "Mean of empty slice")
        hx = np.nanmean(np.where(vis[:, :5], y[:, :5], NAN), 1) if len(df) else np.array([])
    df["head_gap"] = shy - hx
    # hands / arms
    ref = np.where(np.isfinite(y[:, 0]), y[:, 0], np.where(np.isfinite(hx), hx, shy - 0.6 * scale))
    m = G["hand_raised"]["margin"]
    df["hand_raised_f"] = np.nan_to_num((y[:, 9] < ref - m * scale)) | np.nan_to_num((y[:, 10] < ref - m * scale))
    A = G["arm"]
    point = np.zeros(len(df), bool)
    to_class = np.zeros(len(df), bool)
    writing = np.zeros(len(df), bool)
    side = df.facing.to_numpy() == "side"
    for s, e, w in ((5, 7, 9), (6, 8, 10)):
        ang = _angle(x[:, s], y[:, s], x[:, e], y[:, e], x[:, w], y[:, w])
        ext = np.hypot(x[:, w] - x[:, s], y[:, w] - y[:, s]) / scale
        extended = np.nan_to_num(ang > A["elbow_deg"]) & np.nan_to_num(ext > A["extension_ratio"])
        dy = (y[:, w] - y[:, s]) / scale                     # + = hand below the shoulder
        dx = np.abs(x[:, w] - x[:, s]) / scale
        raised = np.nan_to_num(dy <= A["level_max_drop"]).astype(bool)   # a straight arm hanging down is NOT raised
        up = np.nan_to_num(dy <= 0.1).astype(bool)
        # writing on the board: profile (camera at the back sees the board side-on), hand raised to at most
        # wrist_below_shoulder_max under the shoulder and held out from the body; elbow may be bent
        W_ = G["writing"]
        wr = side & np.nan_to_num(dy <= W_["wrist_below_shoulder_max"]).astype(bool) & \
            np.nan_to_num(dx >= W_["min_horizontal"]).astype(bool)
        writing |= wr
        point |= extended & raised & ~wr
        to_class |= extended & up & (df.facing.to_numpy() == "toward")
    df["pointing_f"], df["arm_to_class_f"], df["writing_f"] = point, to_class, writing
    df["wrist_x"] = np.nanmean(np.stack([x[:, 9], x[:, 10]], 1), 1) if len(df) else []
    df["wrist_y"] = np.nanmean(np.stack([y[:, 9], y[:, 10]], 1), 1) if len(df) else []
    return df


def motion(df, fps):
    """Per-track speed (person heights / s) and wrist energy (body scales / s) between consecutive frames."""
    df = df.sort_values(["track_id", "frame"]).copy()
    g = df.groupby("track_id")
    dt = g.t.diff()
    ok = (df.track_id >= 0) & (dt > 0) & (dt <= 2.5 / fps)
    ph = _track_median(df, "ph").clip(lower=1)
    sc = _track_median(df, "scale").clip(lower=1)
    df["speed"] = np.where(ok, np.hypot(g.cx.diff(), g.cy.diff()) / dt / ph, NAN)
    df["energy"] = np.where(ok, np.hypot(g.wrist_x.diff(), g.wrist_y.diff()) / dt / sc, NAN)
    return df.sort_index()


# ------------------------------------------------------------------ teacher

def pick_teacher(df, n_frames, G, override=None):
    """Track ids of the teacher. Score = standing share x screen time x (1 + horizontal range); fragments of the
    same person are stitched greedily (tracks that barely overlap in time). override: (t, x, y) in 0-1 coords,
    the track whose box contains the point at the frame nearest t becomes the first pick."""
    d = df[df.track_id >= 0]
    if d.empty:
        return []
    st = d.groupby("track_id").agg(n=("frame", "size"), stand=("standing_geom", "mean"),
                                   xr=("cx", lambda v: float(np.ptp(v))), ph=("ph", "median"))
    st["xr"] = st.xr / max(float(d.W.iloc[0]) if "W" in d else 1.0, 1.0)
    st["score"] = st.stand * st.n / max(n_frames, 1) * (1 + st.xr)
    cand = st[(st.n >= G["min_track_frames"]) & (st.stand >= 0.3)].sort_values("score", ascending=False)
    order = list(cand.index)
    if override is not None:
        t, ox, oy = override
        f = d.loc[(d.t - t).abs().idxmin(), "frame"]
        fr = d[(d.frame == f) & (d.x1 <= ox) & (d.x2 >= ox) & (d.y1 <= oy) & (d.y2 >= oy)]
        if len(fr):
            seed = int(fr.sort_values("conf").track_id.iloc[-1])
            order = [seed] + [o for o in order if o != seed]
    if not order:
        return []
    best = cand.score.max() if len(cand) else 0
    frames = d.groupby("track_id").frame.apply(set)
    chosen, covered = [], set()
    for tid in order:
        if chosen and tid in cand.index and cand.loc[tid, "score"] < 0.2 * best:
            break
        fs = frames[tid]
        if len(fs & covered) / max(len(fs), 1) < 0.1:
            chosen.append(int(tid))
            covered |= fs
    return chosen


# ------------------------------------------------------------------ duration filters

def runs(b):
    """[(start, end_exclusive)] of True runs."""
    b = np.asarray(b, bool)
    if not b.size:
        return []
    d = np.diff(np.r_[0, b.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def min_duration(b, n):
    """Keep only True runs of length >= n."""
    out = np.zeros(len(b), bool)
    for s, e in runs(b):
        if e - s >= n:
            out[s:e] = True
    return out


def _per_track_duration(df, col, n):
    """Duration filter on each track's own consecutive frames (gaps break runs)."""
    out = pd.Series(False, index=df.index)
    for _, g in df[df.track_id >= 0].sort_values("frame").groupby("track_id"):
        fr = g.frame.to_numpy()
        v = g[col].to_numpy(bool)
        brk = np.r_[True, np.diff(fr) > 1]
        keep = np.zeros(len(g), bool)
        for seg in np.split(np.arange(len(g)), np.flatnonzero(brk)[1:]):
            keep[seg] = min_duration(v[seg], n)
        out.loc[g.index] = keep
    return out


def fill_gaps(b, n):
    """Close False gaps shorter than n frames between True runs (brief pauses while writing)."""
    b = np.asarray(b, bool).copy()
    r = runs(b)
    for (s0, e0), (s1, _) in zip(r, r[1:]):
        if s1 - e0 < n:
            b[e0:s1] = True
    return b


def _rolling(v, n):
    return pd.Series(v).rolling(max(int(n), 1), center=True, min_periods=1).mean().to_numpy()


# ------------------------------------------------------------------ main

def compute(pose, meta, G, objects=None, override=None):
    """-> (per_second DataFrame, events DataFrame, persons DataFrame). Times are VIDEO seconds."""
    fps, W, H = float(meta["fps"]), float(meta["W"]), float(meta["H"])
    # ffmpeg's fps filter can emit a frame or two past floor(duration * fps): size the grid from the data too
    n_frames = max(int(meta["n_frames"]), int(pose.frame.max()) + 1 if len(pose) else 0)
    nmin = lambda s: max(1, int(np.ceil(s * fps - 1e-9)))     # noqa: E731
    p = pose[pose.conf >= G["min_person_conf"]].copy()
    p["row"] = p.index
    p = p.reset_index(drop=True)
    p["W"], p["H"] = W, H
    p = geometry(p, W, H, G)
    p = motion(p, fps)
    # per-track baselines (own-median comparisons; camera-angle independent)
    long_tr = p.groupby("track_id").frame.transform("size") >= G["min_track_frames"]
    S = G["standing"]
    risen = long_tr & (p.track_id >= 0) & (p.top < _track_median(p, "top") - S["rise_ratio"] * _track_median(p, "scale"))
    p["standing"] = p.standing_geom | (risen & ~p.seated_geom)
    hg = _track_median(p, "head_gap")
    p["head_down"] = long_tr & (hg > 0) & (p.head_gap < G["heads_down"]["head_ratio"] * hg)
    head_known = long_tr & (hg > 0) & p.head_gap.notna()
    # teacher
    tids = pick_teacher(p, n_frames, G, override)
    p["role"] = np.where(p.track_id.isin(tids), "teacher", "student")
    if tids:                                                  # one teacher per frame: the most confident
        tt = p[p.role == "teacher"].sort_values("conf").drop_duplicates("frame", keep="last").index
        p.loc[(p.role == "teacher") & ~p.index.isin(tt), "role"] = "student"
        # frames where tracking lost the teacher: the tallest full-body standing person (not cut off at the bottom)
        have = set(p.loc[p.role == "teacher", "frame"])
        fb = p[~p.frame.isin(have) & p.standing_geom & (p.y2 < G.get("teacher_fallback_max_y2", 0.97))]
        if len(fb):
            p.loc[fb.sort_values("ph").drop_duplicates("frame", keep="last").index, "role"] = "teacher"
    T = p[p.role == "teacher"].set_index("frame")
    stu = p[p.role == "student"].copy()
    # student duration filters
    stu["hand_raised"] = _per_track_duration(stu, "hand_raised_f", nmin(G["hand_raised"]["min_sec"]))
    stu["standing_ok"] = _per_track_duration(stu, "standing", nmin(G["student_standing"]["min_sec"]))
    # front = teacher's median position
    if len(T):
        fx, fy, th = T.cx.median(), T.cy.median(), max(T.ph.median(), 1.0)
    else:
        fx = fy = NAN
        th = max(p.ph.median(), 1.0) if len(p) else 1.0
    # majority student appearance (defines 'front' facing)
    fa = stu.facing[stu.facing.isin(["toward", "away"])]
    front_face = fa.mode().iloc[0] if len(fa) else "away"
    back_face = "toward" if front_face == "away" else "away"
    stu["turned"] = stu.facing.isin(["side", back_face])          # 'unknown' is neither front nor turned

    F = pd.DataFrame(index=pd.RangeIndex(n_frames, name="frame"))
    F["t"] = F.index / fps
    F["n_people"] = p.groupby("frame").size().reindex(F.index, fill_value=0)
    F["n_students"] = stu.groupby("frame").size().reindex(F.index, fill_value=0)
    F["students_conf"] = stu.groupby("frame").conf.mean().reindex(F.index)
    # ---- teacher states
    F["teacher_present"] = F.index.isin(T.index).astype(int)
    tcol = lambda c, fill=False: T[c].reindex(F.index).fillna(fill).to_numpy()  # noqa: E731
    F["teacher_conf"] = T.conf.reindex(F.index)
    F["standing_teacher"] = tcol("standing").astype(bool)
    F["pointing"] = min_duration(tcol("pointing_f").astype(bool), nmin(G["pointing"]["min_sec"]))
    F["teacher_arm_extended_to_class"] = min_duration(tcol("arm_to_class_f").astype(bool),
                                                      nmin(G["teacher_arm_extended_to_class"]["min_sec"]))
    away = ((T.facing == "away") | T.writing_f).reindex(F.index).fillna(False).to_numpy(bool)
    FB = G["facing_board"]
    F["facing_board"] = min_duration(fill_gaps(away & F.standing_teacher.to_numpy(), nmin(FB.get("gap_fill_sec", 1.0))),
                                     nmin(FB["min_sec"]))
    F["writing"] = tcol("writing_f").astype(bool)
    spd = T.speed.reindex(F.index).to_numpy(float)
    F["teacher_speed"] = spd
    TM = G["teacher_moving"]
    F["teacher_moving"] = np.nan_to_num(_rolling(spd, TM["window_sec"] * fps)) > TM["speed"]
    en = T.energy.reindex(F.index).to_numpy(float)
    F["teacher_energy"] = en
    GE = G["gesticulating"]
    en_r = _rolling(en, GE["window_sec"] * fps)
    thr = max(GE["min_energy"], float(np.nanpercentile(en_r, GE["percentile"]))) if np.isfinite(en_r).any() else np.inf
    F["gesticulating"] = np.nan_to_num(en_r) > thr
    # circulating: away from the front and near a student
    TC = G["teacher_circulating"]
    if len(T) and len(stu):
        sxy = stu.groupby("frame")[["cx", "cy"]].apply(lambda g: g.to_numpy())
        far = np.hypot(T.cx - fx, T.cy - fy) / th > TC["away_from_front"]
        near = pd.Series([bool(len(sxy.get(f, [])) and
                               np.min(np.hypot(sxy[f][:, 0] - r.cx, sxy[f][:, 1] - r.cy)) / th <= TC["near_student"])
                          if f in sxy.index else False for f, r in T.iterrows()], index=T.index)
        circ = (far & near).reindex(F.index).fillna(False).to_numpy(bool)
    else:
        circ = np.zeros(n_frames, bool)
    F["teacher_circulating"] = min_duration(circ, nmin(TC["min_sec"]))
    # ---- student states
    F["hand_raised"] = stu[stu.hand_raised].groupby("frame").size().reindex(F.index, fill_value=0)
    F["student_standing"] = stu[stu.standing_ok].groupby("frame").size().reindex(F.index, fill_value=0)
    if np.isfinite(fx):
        atf = stu.standing_ok & (np.hypot(stu.cx - fx, stu.cy - fy) / th <= G["student_at_front"]["front_dist"])
        F["student_at_front"] = stu[atf].groupby("frame").size().reindex(F.index, fill_value=0)
    else:
        F["student_at_front"] = 0
    hk = stu[head_known.loc[stu.index]]
    F["heads_down_share"] = hk.groupby("frame").head_down.mean().reindex(F.index)
    F["heads_down"] = (F.heads_down_share.fillna(0) >= G["heads_down"]["share"]) & (F.n_students >= 2)
    FC = G["facing"]
    kf = stu[stu.facing != "unknown"]
    F["facing_front_share"] = (~kf.turned).groupby(kf.frame).mean().reindex(F.index)
    F["whole_class_facing_front"] = (F.facing_front_share.fillna(0) >= FC["front_share"]) & \
                                    (F.n_students >= FC["min_students"])
    # pairs facing each other, groups, standing inside a group, mass movement
    GC, FE, MM = G["group_cluster"], G["facing_each_other"], G["mass_movement"]
    n_pairs = np.zeros(n_frames, int)
    n_groups = np.zeros(n_frames, int)
    stand_in_group = np.zeros(n_frames, int)
    from sklearn.cluster import DBSCAN
    for f, g in stu.groupby("frame"):
        if len(g) < 2:
            continue
        xy = g[["cx", "cy"]].to_numpy()
        hgt = np.clip(g.ph.to_numpy(), 1, None)
        sd = g.side_dir.to_numpy()
        if (sd != 0).sum() >= 2:
            D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
            lim = FE["neighbour_dist"] * (hgt[:, None] + hgt[None, :]) / 2
            right_of = xy[None, :, 0] > xy[:, None, 0]
            n_pairs[f] = int(((D < lim) & right_of & (sd[:, None] > 0) & (sd[None, :] < 0)).sum())
        if len(g) >= GC["min_size"]:
            lab = DBSCAN(eps=GC["eps_ratio"] * float(np.median(hgt)), min_samples=2).fit(xy).labels_
            turned = g.turned.to_numpy()
            standing = g.standing_ok.to_numpy()
            for c in set(lab) - {-1}:
                mem = lab == c
                if mem.sum() >= GC["min_size"] and turned[mem].mean() >= GC["min_turned"]:
                    n_groups[f] += 1
                    stand_in_group[f] += int(standing[mem].sum())
    F["n_facing_pairs"] = n_pairs
    F["facing_each_other"] = n_pairs >= 1
    F["n_groups"] = n_groups
    F["group_cluster"] = min_duration(n_groups >= 1, nmin(GC["min_sec"]))
    F["student_standing_in_group"] = stand_in_group
    mv = stu.dropna(subset=["speed"])
    F["moving_share"] = (mv.speed > MM["speed"]).groupby(mv.frame).mean().reindex(F.index)
    n_mov = (mv.speed > MM["speed"]).groupby(mv.frame).sum().reindex(F.index, fill_value=0)
    F["mass_movement"] = min_duration((F.moving_share.fillna(0) >= MM["share"]).to_numpy() &
                                      (n_mov.to_numpy() >= MM["min_students"]), nmin(MM["min_sec"]))

    # ---- per second
    F["sec"] = np.floor(F.t).astype(int)
    agg = {c: how for c, (how, _) in SECOND_COLS.items() if c in F}
    for c in agg:
        if F[c].dtype == bool:
            F[c] = F[c].astype(int)
    Sdf = F.groupby("sec").agg(agg).reset_index()
    Sdf["t_video"] = Sdf.sec.astype(float)
    if objects is not None and len(objects):
        o = objects.assign(sec=np.floor(objects.t).astype(int))
        cnt = o.groupby(["sec", "cls"]).size().unstack(fill_value=0)
        osec = sorted(set(np.floor(objects.t).astype(int)))
        for c in cnt.columns:
            Sdf[f"obj_{c}"] = Sdf.sec.map(cnt[c]).where(Sdf.sec.isin(osec))
    Sdf = apply_cue_rules(Sdf, G.get("visual_cue_rules", {}))
    ev = events(Sdf)
    keep = ["row", "t", "frame", "track_id", "conf", "x1", "y1", "x2", "y2", "role", "standing", "facing",
            "head_down", "hand_raised_f", "pointing_f", "arm_to_class_f", "writing_f", "speed"]
    persons = p[keep].copy()
    persons.loc[stu.index, "hand_raised_f"] = stu.hand_raised
    return Sdf, ev, persons


def apply_cue_rules(S, rules):
    """cue_<ID> = 1 in seconds where the rule holds (all of 'all' and, if given, any of 'any')."""
    S = S.copy()
    for cid, r in rules.items():
        if cid.startswith("_"):
            continue

        def cond(c):
            col, op, val = c
            return OPS[op](S[col].fillna(0), val) if col in S else pd.Series(False, index=S.index)
        hit = pd.Series(True, index=S.index)
        for c in r.get("all", []):
            hit &= cond(c)
        if r.get("any"):
            a = pd.Series(False, index=S.index)
            for c in r["any"]:
                a |= cond(c)
            hit &= a
        S[f"cue_{cid}"] = hit.astype(int)
    return S


def events(S):
    out = []
    for gname in EVENT_GESTURES:
        if gname not in S:
            continue
        actor = SECOND_COLS[gname][1]
        conf_col = "teacher_conf" if actor == "teacher" else "students_conf"
        v = S[gname].fillna(0).to_numpy() > 0
        for a, b in runs(v):
            out.append(dict(start=float(S.t_video.iloc[a]), end=float(S.t_video.iloc[b - 1] + 1), gesture=gname,
                            actor=actor, confidence=float(np.nanmean(S[conf_col].iloc[a:b])) if
                            S[conf_col].iloc[a:b].notna().any() else NAN))
    return pd.DataFrame(out, columns=["start", "end", "gesture", "actor", "confidence"])


def load_overrides(path):
    """data/teacher_roi.csv: video_id,t,x,y -> {video_id: (t, x, y)}"""
    try:
        d = pd.read_csv(path)
    except FileNotFoundError:
        return {}
    return {str(r.video_id): (float(r.t), float(r.x), float(r.y)) for r in d.itertuples()}
