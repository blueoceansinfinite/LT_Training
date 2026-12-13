"""Video side: alignment math, gesture detectors on synthetic pose, per-line features, mining statistics,
video models, fusion (incl. leakage), ffmpeg I/O."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import config as C
from lt import align as A
from lt import fusion as FU
from lt import gestures as GS
from lt.mining_video import gesture_stats
from lt.video_features import line_features

G = GS.load_config(C.GESTURES_JSON)


# ------------------------------------------------------------------ alignment

def test_windows():
    assert A.windows(600, 300) == [(0.0, 600.0)]
    w = A.windows(3600, 300)
    assert w[0] == (0.0, 300.0) and w[-1] == (3300.0, 300.0) and abs(w[1][0] - 1650) < 1e-9


def test_asr_units_split_at_pauses():
    seg = dict(start=0, end=6, text="a b c d", words=[dict(start=0, end=0.5, word="a"), dict(start=0.6, end=1, word="b"),
                                                     dict(start=3, end=3.5, word="c"), dict(start=3.6, end=4, word="d")])
    u = A.asr_units([seg])
    assert [x["text"] for x in u] == ["a b", "c d"] and u[1]["start"] == 3


def _fake(offset, drift_per_10min=0.0, n=40, outliers=3, seed=0):
    rng = np.random.default_rng(seed)
    vocab = "alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega river mountain cloud".split()
    lines, units = [], []
    for i in range(n):
        t = 10 + i * 20.0
        words = list(rng.choice(vocab, 6, replace=False)) + [f"w{i}"]
        text = " ".join(words)
        lines.append(dict(line_id=i, start=t, text=text))
        at = t + offset + drift_per_10min * t / 600 + rng.normal(0, 0.2)
        units.append(dict(start=at, end=at + 3, text=text, words=[dict(start=at + 0.1 * k, end=at + 0.1 * k + 0.08, word=w)
                                                                   for k, w in enumerate(words)]))
    for j in range(outliers):                      # a repeated phrase matched at the wrong place
        units[j]["start"] += 120
        for w in units[j]["words"]:
            w["start"] += 120
    return pd.DataFrame(lines), units


def test_offset_recovered_despite_outliers():
    L, U = _fake(offset=3.0)
    m = A.match_lines(L, U, 80, 4)
    assert len(m) == 40
    r = A.fit_offset(m)
    assert abs(r["offset_sec"] - 3.0) < 0.2 and r["n_inliers"] == 37
    assert A.flags(r, 2.0, 1.0, 10).startswith("|offset|")


def test_drift_recovered():
    L, U = _fake(offset=0.5, drift_per_10min=2.0, outliers=0)
    r = A.fit_offset(A.match_lines(L, U, 80, 4))
    assert abs(r["drift_sec_per_10min"] - 2.0) < 0.3
    assert "drift" in A.flags(r, 2.0, 1.0, 10)


def test_short_lines_not_matched():
    L = pd.DataFrame([dict(line_id=0, start=1.0, text="yes sir")])
    U = [dict(start=1, end=2, text="yes sir", words=[])]
    assert len(A.match_lines(L, U, 80, 4)) == 0


# ------------------------------------------------------------------ synthetic pose

KX = {i: 0.0 for i in range(17)}


def person(t, fps, tid, cx, top, h, standing=True, face=True, hand_up=False, arm_side=False, writing=False,
           full_body=True, conf=0.9):
    """A crude COCO-17 skeleton in normalised coords: head at top, shoulders 0.18h below, hips 0.5h, knees 0.75h."""
    W, H = 1280, 720
    d = dict(t=t, frame=int(round(t * fps)), track_id=tid, conf=conf, x1=cx - 0.03, y1=top, x2=cx + 0.03, y2=top + h)
    sh_y, hip_y = top + 0.18 * h, top + 0.5 * h
    pts = {0: (cx, top + 0.06 * h), 1: (cx - 0.005, top + 0.05 * h), 2: (cx + 0.005, top + 0.05 * h),
           3: (cx - 0.01, top + 0.06 * h), 4: (cx + 0.01, top + 0.06 * h),
           5: (cx - 0.02, sh_y), 6: (cx + 0.02, sh_y), 7: (cx - 0.025, sh_y + 0.15 * h), 8: (cx + 0.025, sh_y + 0.15 * h),
           9: (cx - 0.025, sh_y + 0.3 * h), 10: (cx + 0.025, sh_y + 0.3 * h),
           11: (cx - 0.015, hip_y), 12: (cx + 0.015, hip_y)}
    if standing:
        pts.update({13: (cx - 0.015, hip_y + 0.25 * h), 14: (cx + 0.015, hip_y + 0.25 * h),
                    15: (cx - 0.015, hip_y + 0.48 * h), 16: (cx + 0.015, hip_y + 0.48 * h)})
    if hand_up:
        pts[10] = (cx + 0.02, top - 0.05 * h)
        pts[8] = (cx + 0.022, top + 0.05 * h)
    if arm_side or writing:                         # right arm straight out, level with the shoulder
        pts[8] = (cx + 0.02 + 0.06 * h * H / W, sh_y)
        pts[10] = (cx + 0.02 + 0.13 * h * H / W, sh_y)
    for i in range(17):
        x, y = pts.get(i, (0.0, 0.0))
        c = 0.9 if i in pts else 0.0
        if not face and i <= 2:
            c = 0.05
        if writing and i == 1:                      # profile: one eye only
            c = 0.05
        if not full_body and i >= 11:
            c = 0.0
        d[f"k{i}_x"], d[f"k{i}_y"], d[f"k{i}_c"] = x, y, c
    return d


def synthetic_pose(sec=60, fps=2):
    rows = []
    for f in range(sec * fps):
        t = f / fps
        cx = 0.3 + 0.2 * np.sin(t / 10)                       # teacher walks along the front
        face = not (20 <= t < 30)                             # back to the class 20-30 s
        rows.append(person(t, fps, 1, cx, 0.25, 0.45, face=face, writing=40 <= t < 50))
        for k in range(6):                                    # seated students, cut off at the waist
            hand = (k == 2) and (5 <= t < 9)
            rows.append(person(t, fps, 10 + k, 0.1 + 0.15 * k, 0.75, 0.3, standing=False, face=False,
                               hand_up=hand, full_body=False))
    df = pd.DataFrame(rows)
    meta = dict(fps=fps, W=1280, H=720, n_frames=sec * fps, duration=float(sec))
    return df, meta


def test_gestures_on_synthetic_pose():
    pose, meta = synthetic_pose()
    S, ev, persons = GS.compute(pose, meta, G)
    assert len(S) == 60
    assert set(persons[persons.role == "teacher"].track_id) == {1}
    assert S.teacher_present.mean() == 1.0
    assert S.loc[S.sec.between(6, 7), "hand_raised"].min() >= 1 and S.loc[S.sec > 15, "hand_raised"].max() == 0
    fb = S.set_index("sec").facing_board
    assert fb.loc[21:28].min() == 1 and fb.loc[0:15].max() == 0          # back to class -> facing_board
    assert S.set_index("sec").writing.loc[41:48].min() == 1               # profile + raised arm -> writing
    assert fb.loc[41:48].min() == 1
    assert S.whole_class_facing_front.mean() > 0.9
    assert {"gesture", "actor", "start", "end"} <= set(ev.columns) and (ev.gesture == "hand_raised").any()
    assert any(c.startswith("cue_") for c in S.columns)


def test_teacher_override_seeds_the_pick():
    pose, meta = synthetic_pose(sec=20)
    st = pose[pose.track_id == 12].iloc[0]
    S, ev, persons = GS.compute(pose, meta, G, override=(float(st.t), float(st.x1 + 0.01), float(st.y1 + 0.05)))
    # student 12 is seated and never standing, so it cannot be stitched as teacher, but it is the first pick
    assert 12 in set(persons[persons.role == "teacher"].track_id)


def test_duration_and_gap_helpers():
    b = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], bool)
    assert GS.runs(b) == [(0, 2), (3, 6), (8, 9)]
    assert GS.min_duration(b, 3).tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert GS.fill_gaps(b, 2).tolist() == [1, 1, 1, 1, 1, 1, 0, 0, 1]


def test_cue_rules():
    S = pd.DataFrame(dict(sec=[0, 1, 2], n_groups=[0, 2, 3], group_cluster=[0, 1, 0], facing_each_other=[0, 0, 1]))
    out = GS.apply_cue_rules(S, {"X": {"all": [["n_groups", ">=", 2]], "any": [["group_cluster", ">=", 1],
                                                                                ["facing_each_other", ">=", 1]]}})
    assert out.cue_X.tolist() == [0, 1, 1]


# ------------------------------------------------------------------ per-line features

def test_line_features_windows_and_offset():
    S = pd.DataFrame(dict(sec=range(100), t_video=np.arange(100.0), pointing=[1 if 45 <= s < 65 else 0 for s in range(100)],
                          n_groups=[3 if s == 80 else 0 for s in range(100)], cue_A=[1] * 100))
    L = pd.DataFrame(dict(line_id=[1, 2, 3], start=[40.0, 75.0, 500.0], end=[45.0, 76.0, 505.0]))
    F = line_features(L, S, offset=10.0, line_pad=1.0, act_win=30.0).set_index("line_id")
    assert F.loc[1, "line_pointing_mean"] == 1.0              # 40 s transcript = 50 s video
    assert F.loc[2, "act_n_groups_max"] == 3
    assert not F.loc[3, "has_video"] and F.loc[3, "line_coverage"] == 0
    assert F.loc[1, "act_cue_A_hit"] == 1.0


def test_lesson_relative_group_features():
    from lt.video_features import add_lesson_relative
    n = 600
    # lab-table room: clusters all lesson -> nothing relative to the lesson
    seat = pd.DataFrame(dict(group_cluster=[1.0] * n, mass_movement=[0.0] * n, teacher_circulating=[0.0] * n))
    a = add_lesson_relative(seat, onset_sec=120, change_sec=60)
    assert (a.rel_group_cluster == 0).all() and (a.group_rise.abs() < 1e-9).all() and a.group_after_move.sum() == 0
    # rows lesson: students move at 300 s, groups form 310-600 s, teacher circulates among them from 400 s
    g = [0.0] * 310 + [1.0] * 290
    mv = [0.0] * n
    mv[300] = 1.0
    circ = [0.0] * 400 + [1.0] * 200
    b = add_lesson_relative(pd.DataFrame(dict(group_cluster=g, mass_movement=mv, teacher_circulating=circ)), 120, 60)
    assert b.rel_group_cluster[100] < 0 < b.rel_group_cluster[500]
    assert b.group_after_move[[310, 419]].tolist() == [1.0, 1.0] and b.group_after_move[[200, 421]].tolist() == [0, 0]
    assert b.group_rise[309] > 0.9 and abs(b.group_rise[100]) < 1e-9
    assert b.circulating_among_groups[[350, 450]].tolist() == [0.0, 1.0]
    # NaN seconds (no pose) stay NaN, not 0
    c = add_lesson_relative(pd.DataFrame(dict(group_cluster=[1.0, np.nan, 0.0], mass_movement=[0.0, 0.0, 0.0],
                                              teacher_circulating=[1.0, 1.0, 1.0])))
    assert "rel_circulating_among_groups" in c
    assert np.isnan(c.group_after_move[1]) and np.isnan(c.rel_group_cluster[1]) and c.rel_group_cluster[0] == 0.5


# ------------------------------------------------------------------ mining statistics

def test_gesture_stats_or_and_mh():
    # two episodes; within each, x is twice as common in y=1 lines
    x = np.r_[[1] * 20 + [0] * 80, [1] * 40 + [0] * 60, [1] * 10 + [0] * 90, [1] * 20 + [0] * 80]
    y = np.r_[[1] * 100, [0] * 100, [1] * 100, [0] * 100]
    ep = np.r_[[1] * 200, [2] * 200]
    s = gesture_stats(x, 1 - y, ep, B=200)
    assert s["n"] == 400 and s["n_x"] == 90
    assert 1.5 < s["MH_OR"] < 3.5 and s["OR_lo"] <= s["OR"] <= s["OR_hi"]
    assert abs(s["base_rate"] - 0.5) < 1e-9


# ------------------------------------------------------------------ fusion

def _fusion_frame(seed=0, n_ep=12, per=50):
    rng = np.random.default_rng(seed)
    rows = []
    lid = 0
    for e in range(n_ep):
        state = 0
        for _ in range(per):
            if rng.random() < 0.1:
                state = 1 - state
            rows.append(dict(line_id=lid, episode_id=e, fold=e % 6, y=state,
                             p_text=np.clip(0.3 + 0.4 * state + rng.normal(0, 0.2), 0.01, 0.99),
                             p_video=np.clip(0.4 + 0.2 * state + rng.normal(0, 0.2), 0.01, 0.99) if rng.random() < 0.7 else np.nan,
                             global_encoding=["teaching", "assessment"][lid % 2], is_teacher=bool(lid % 3)))
            lid += 1
    return pd.DataFrame(rows)


def test_stacker_and_hmm_never_see_test_fold_labels():
    D = _fusion_frame()
    out1, _ = FU.stack_cv(D, ["teaching", "assessment"], [])
    D2 = D.copy()
    m = D2.fold == 2
    D2.loc[m, "y"] = 1 - D2.loc[m, "y"]                      # scramble fold 2's labels
    out2, _ = FU.stack_cv(D2, ["teaching", "assessment"], [])
    f2 = out1.fold == 2
    np.testing.assert_allclose(out1.loc[f2, "p_fusion"], out2.loc[f2, "p_fusion"])
    np.testing.assert_allclose(out1.loc[f2, "p_fusion_hmm"], out2.loc[f2, "p_fusion_hmm"])
    assert not np.allclose(out1.loc[~f2, "p_fusion"], out2.loc[~f2, "p_fusion"])   # other folds did use them


def test_fusion_helps_and_hmm_smooths():
    from lt.evaluate import fast_average_precision as ap
    D = _fusion_frame(seed=1)
    out, coefs = FU.stack_cv(D, ["teaching", "assessment"], [])
    assert ap(out.y, out.p_fusion) >= ap(out.y, out.p_text) - 0.01
    assert ap(out.y, out.p_fusion_hmm) > ap(out.y, out.p_fusion)       # labels come in runs
    assert len(coefs) == 6 and "logit_p_video" in coefs


def test_hmm_removes_isolated_spike():
    A2 = np.array([[0.95, 0.05], [0.05, 0.95]])
    p = np.full(30, 0.1)
    p[15] = 0.8
    s = FU.hmm_smooth(p, A2, 0.3)
    assert s[15] < 0.5 and s.max() < 0.5


# ------------------------------------------------------------------ video models

def test_lgbm_cv_no_leakage():
    pytest.importorskip("lightgbm")
    from lt.video_models import lgbm_cv
    rng = np.random.default_rng(0)
    n = 600
    F = pd.DataFrame(dict(a=rng.normal(size=n), b=rng.normal(size=n)))
    y = (F.a + rng.normal(0, 1, n) > 0).astype(int).to_numpy()
    folds = np.arange(n) % 6
    p1, shap = lgbm_cv(F, y, folds, ["a", "b"])
    y2 = y.copy()
    y2[folds == 1] = 1 - y2[folds == 1]
    p2, _ = lgbm_cv(F, y2, folds, ["a", "b"])
    np.testing.assert_allclose(p1[folds == 1], p2[folds == 1])
    assert shap.index[0] == "a"
    p3, shap3, contrib = lgbm_cv(F, y, folds, ["a", "b"], return_contrib=True)
    np.testing.assert_allclose(p3, p1)
    assert contrib.shape == (n, 2) and np.isfinite(contrib).all()
    assert np.corrcoef(F.a, contrib[:, 0])[0, 1] > 0.5          # signed SHAP follows the feature's direction


def test_feature_columns_exclude_identifiers():
    """line_id starts with 'line_' like the line-window features; it must never be a model input
    (it encodes episode and position, and was the top SHAP feature before this fix)."""
    from lt.video_features import feature_columns
    F = pd.DataFrame(columns=["line_id", "episode_id", "fold", "has_video", "line_coverage", "act_coverage",
                              "line_writing_mean", "act_writing_mean", "act_cue_BEH-V1_hit"])
    assert feature_columns(F) == ["line_writing_mean", "act_writing_mean", "act_cue_BEH-V1_hit"]


def test_video_rules_direction():
    from lt.video_models import rule_weights, video_rules_p
    rules = {"visual_cues": [dict(id="CON-V1", direction="supports", strength="strong"),
                             dict(id="CON-V7", direction="argues_against", strength="moderate")]}
    w = rule_weights(rules, G["strength_weight"])
    assert w == {"CON-V1": 3, "CON-V7": -2}
    F = pd.DataFrame({"act_cue_CON-V1_mean": [1.0, 0.0], "act_cue_CON-V7_mean": [0.0, 1.0]})
    p, used = video_rules_p(F, w)
    assert p[0] > 0.5 > p[1] and used == ["CON-V1", "CON-V7"]


# ------------------------------------------------------------------ ffmpeg I/O

ff = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def tiny_video(tmp_path):
    import subprocess
    v = tmp_path / "7.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=6",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(v)], check=True)
    return v


@ff
def test_frames_and_writer(tiny_video, tmp_path):
    from lt.video_io import VideoWriter, frames, probe
    info = probe(tiny_video)
    assert info["width"] == 320 and abs(info["duration"] - 6) < 0.3
    fr = list(frames(tiny_video, 2, max_w=160))
    assert len(fr) in (12, 13) and fr[0][1].shape == (120, 160, 3) and fr[3][0] == 1.5
    part = list(frames(tiny_video, 2, start=2.0, end=4.0))
    assert len(part) == 4 and part[0][0] == 2.0
    w = VideoWriter(tmp_path / "o.mp4", 160, 120, 2, audio_from=(tiny_video, 1.0, 2.0))
    for _, f in fr[:4]:
        w.write(f)
    assert w.close().stat().st_size > 0


@ff
def test_align_script_with_precomputed_asr(tiny_video, tmp_path):
    """01b end to end (ASR replaced by a JSON): offset written, clips rendered, episode map untouched."""
    import os
    import subprocess
    import sys
    work = tmp_path / "work"
    work.mkdir()
    texts = ["the derivative of x squared is two x", "now take the tangent at this point here",
             "so the slope of the tangent is positive", "this function is strictly increasing on the interval"]
    lines = pd.DataFrame(dict(line_id=range(4), episode_id=7, start=[0.5, 1.5, 2.5, 3.5], end=[1.5, 2.5, 3.5, 4.5],
                              text=texts, speaker="Speaker1", is_annotation=False))
    lines.to_parquet(work / "lines.parquet")
    emap = pd.DataFrame(dict(episode_id=[7], episode_name=["e7"], video_file=["7.mp4"], offset_sec=[0.0],
                             teacher_speaker=["Speaker1"], is_hidesign=[0], notes=[""]))
    emap.to_csv(tmp_path / "map.csv", index=False)
    asr = tmp_path / "asr"
    asr.mkdir()
    segs = [dict(start=s + 1.0, end=s + 2.0, text=t, words=[dict(start=s + 1.0 + 0.1 * k, end=s + 1.05 + 0.1 * k, word=w)
                                                            for k, w in enumerate(t.split())])
            for s, t in zip(lines.start, texts)]
    (asr / "7.json").write_text(json.dumps(segs))
    env = dict(os.environ, LT_WORK=str(work), LT_EPISODE_MAP=str(tmp_path / "map.csv"), LT_VIDEO_DIR=str(tiny_video.parent))
    r = subprocess.run([sys.executable, str(C.ROOT / "scripts" / "01b_align_check.py"), "--asr_json", str(asr)],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    o = pd.read_csv(work / "align" / "suggested_offsets.csv")
    assert abs(o.offset_sec.iloc[0] - 1.0) < 0.05 and "few matches" in o["flags"].iloc[0]
    assert len(list((work / "align" / "clips").glob("*.mp4"))) >= 1
    assert pd.read_csv(tmp_path / "map.csv").offset_sec.iloc[0] == 0.0
    assert (work / "reports" / "align.md").exists()


# ------------------------------------------------------------------ dashboard helpers

def test_prepare_and_export(tmp_path):
    from lt import infer
    t = pd.DataFrame({"Global encoding": ["Teaching", "", ""], "Speaker": ["Speaker1", "Speaker2", "Speaker1"],
                      "Transcript": ["write down the formula", "yes", "why is it so?"],
                      "Time stamp": ["0:00:01", "0:00:05", "0:00:09"]})
    lines = infer._table_to_lines(t)
    df, teacher = infer.prepare(lines)
    assert teacher == "Speaker1" and df.is_teacher.tolist() == [True, False, True]
    assert df.window_text.iloc[1].startswith("PREV Speaker1: write down the formula TARGET Speaker2: yes")
    for lab in C.LABELS:
        df[f"pred_{lab}"] = [1, 0, 1]
        df[f"p_{lab}"] = [0.9, 0.1, 0.7]
    x = pd.read_excel(infer.export_xlsx(df, tmp_path / "o.xlsx"))
    assert list(x.columns[:7]) == ["Global encoding", "Speaker", "Transcript", "Time stamp", "Behaviourism",
                                   "Cognitivism", "Constructivism"]
    assert x["Time stamp"].tolist() == ["0:00:01", "0:00:05", "0:00:09"]


def test_frames_past_declared_count_do_not_crash():
    """ffmpeg's fps filter may emit a frame past floor(duration * fps); the frame grid must grow with the data."""
    pose, meta = synthetic_pose(sec=20)
    meta = dict(meta, n_frames=30)                          # data has 40 frames
    S, ev, persons = GS.compute(pose, meta, G)
    assert len(S) == 20


def test_frames_reader_survives_noisy_stderr(tmp_path):
    """A decode that writes lots to stderr must not hang (stderr is a file, not an unread pipe)."""
    import inspect

    from lt import video_io
    src = inspect.getsource(video_io.frames) + inspect.getsource(video_io.VideoWriter)
    assert "stderr=subprocess.PIPE" not in src


def test_read_wav_gives_float_array(tmp_path):
    """faster-whisper gets an array, never a path (its PyAV decoder breaks with PyAV 19)."""
    import wave
    import numpy as np
    from lt.video_io import read_wav
    x = (np.sin(np.linspace(0, 100, 16000)) * 20000).astype("<i2")
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(x.tobytes())
    y = read_wav(tmp_path / "a.wav")
    assert y.dtype == np.float32 and len(y) == 16000 and np.abs(y).max() <= 1.0
    assert np.allclose(y * 32768.0, x)


def test_windows_spread_evenly():
    w = A.windows(1800, 45, 10)
    assert len(w) == 10 and w[0] == (0.0, 45.0) and abs(w[-1][0] + 45 - 1800) < 1e-9
    gaps = {round(b[0] - a[0], 6) for a, b in zip(w, w[1:])}
    assert len(gaps) == 1


def test_match_windowed_never_crosses_windows():
    """Lesson-46 bug: the same phrase said in window 1 must not match a line from window 2."""
    seg = lambda t, txt: dict(start=t, end=t + 3, text=txt,
                              words=[dict(start=t + 0.3 * k, end=t + 0.3 * k + 0.2, word=w)
                                     for k, w in enumerate(txt.split())])
    segs = [seg(101.0, "write all the subsets of a set"), seg(1001.0, "now find the union of two sets")]
    L = pd.DataFrame(dict(line_id=[1, 2, 3], start=[100.0, 700.0, 1000.0],
                          text=["write all the subsets of a set", "write all the subsets of a set",
                                "now find the union of two sets"]))
    wins = [(90.0, 45.0), (990.0, 45.0)]
    m = A.match_windowed(L, segs, wins, margin=60)
    assert sorted(m.line_id) == [1, 3]                 # line 2 (700 s) is in no window: never matched to 101 s
    assert (m["diff"].abs() < 2).all()
    old = A.match_lines(L, A.asr_units(segs), 80, 4)   # the unwindowed matcher does pair it (the bug)
    assert 2 in set(old.line_id)


def test_match_windowed_window_without_matches_keeps_numeric_dtype():
    seg = lambda t, txt: dict(start=t, end=t + 3, text=txt,
                              words=[dict(start=t + 0.3 * k, end=t + 0.3 * k + 0.2, word=w)
                                     for k, w in enumerate(txt.split())])
    segs = [seg(100.0 + 20 * k, f"line number {k} about the subsets of sets") for k in range(6)]
    segs.append(seg(1000.0, "thank you very much"))   # window 2 has ASR but nothing matches
    L = pd.DataFrame(dict(line_id=range(7), start=[100.0 + 20 * k for k in range(6)] + [1000.0],
                          text=[f"line number {k} about the subsets of sets" for k in range(6)] + ["completely different words here"]))
    m = A.match_windowed(L, segs, [(90.0, 150.0), (990.0, 45.0)], margin=60)
    assert m["diff"].dtype == float
    r = A.fit_offset(m)
    assert abs(r["offset_sec"]) < 1 and r["drift_sec_per_10min"] == r["drift_sec_per_10min"]
