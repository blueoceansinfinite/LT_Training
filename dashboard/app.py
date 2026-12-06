"""LT detection dashboard (Streamlit, runs locally on the GPU machine).

    streamlit run dashboard/app.py

Pick or upload a lesson video (optionally its coding sheet), press Run. Everything is cached per video file,
so re-opening a processed lesson is instant. For one of the 48 coded episodes the dashboard can show the honest
cross-validated predictions instead of the final models (which were trained on that episode).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import config as C  # noqa: E402
from lt import infer  # noqa: E402

LT_COLOR = {"behaviourism": "#F2542D", "cognitivism": "#2D7DD2", "constructivism": "#18A558"}
LT_NAME = {"behaviourism": "Behaviourism", "cognitivism": "Cognitivism", "constructivism": "Constructivism"}
TEACHER_EV, STUDENT_EV = "#8E44EC", "#F5A623"
VIDEO_EXT = (".mp4", ".m4v", ".mov", ".mkv", ".avi")

st.set_page_config(page_title="Learning-theory detection", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.6rem;}
h1 {font-weight: 700; letter-spacing: -0.01em;}
</style>""", unsafe_allow_html=True)


def mmss(s):
    s = int(max(s, 0))
    return f"{s // 60}:{s % 60:02d}"


# ------------------------------------------------------------------ sidebar: inputs
st.sidebar.header("Lesson")
src = st.sidebar.radio("Video", ["From the video folder", "Upload a file"], label_visibility="collapsed")
video = None
if src == "From the video folder":
    vids = sorted([p for p in C.VIDEO_DIR.glob("*") if p.suffix.lower() in VIDEO_EXT],
                  key=lambda p: (len(p.stem), p.stem)) if C.VIDEO_DIR.exists() else []
    if vids:
        video = st.sidebar.selectbox("Video file", vids, format_func=lambda p: p.name)
    else:
        st.sidebar.info(f"No videos in {C.VIDEO_DIR} (set LT_VIDEO_DIR in local.env).")
else:
    up = st.sidebar.file_uploader("Video", type=[e[1:] for e in VIDEO_EXT])
    if up is not None:
        dest = C.INFER_DIR / "uploads" / up.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != up.size:
            with open(dest, "wb") as f:
                f.write(up.getbuffer())
        video = dest
sheet_up = st.sidebar.file_uploader("Coding sheet (optional, shows ground truth)", type=["xlsx"])
episode = infer.episode_for_video(video) if video else None
use_cv = False
if episode is not None:
    use_cv = st.sidebar.toggle(f"Episode {episode} is a training episode: show cross-validated predictions",
                               value=True, help="The final models were trained on this episode, so their output "
                               "here would look better than it really is. Cross-validated predictions come from "
                               "models that never saw it.")
with st.sidebar.expander("Settings"):
    offset = st.number_input("A/V offset (s): video time = transcript time + offset", value=0.0, step=0.5)
    st.markdown(
        "**Who is who**\n\n"
        "*Coding sheet uploaded:*\n"
        "- `Speaker1` = Teacher\n"
        "- `Speaker2` = Student\n"
        "- `Speaker1&2` = Teacher and Student together\n\n"
        "*No coding sheet:* speakers come from pyannote diarization, numbered by talk time, so `Speaker1` is "
        "whoever talks most (usually the teacher).\n\n"
        "Type the teacher's label exactly as in the Speaker column, e.g. `Speaker1` "
        "(case and spaces matter). Leave blank for `Speaker1`.")
    teacher = st.text_input("Teacher speaker label", value="", placeholder="Speaker1")
    device = st.selectbox("Device", ["cuda:0", "cpu"])
run = st.sidebar.button("Run", type="primary", disabled=video is None, width="stretch")

st.title("Learning-theory detection")
st.caption("Behaviourism, cognitivism and constructivism are three independent labels, each predicted for every "
           "transcript line from the text, the gestures and the activity around it.")

# ------------------------------------------------------------------ run
if run and video is not None:
    bar = st.progress(0.0, text="starting")
    logbox = st.empty()

    def prog(step, frac, msg):
        bar.progress(min(max(frac, 0.0), 1.0), text=msg)

    try:
        if use_cv:
            res = infer.cv_results(episode)
        else:
            sheet_path = None
            if sheet_up is not None:
                sheet_path = C.INFER_DIR / "uploads" / sheet_up.name
                sheet_path.parent.mkdir(parents=True, exist_ok=True)
                sheet_path.write_bytes(sheet_up.getbuffer())
            res = infer.run(video, sheet_path, offset, teacher or None, device, prog,
                            log=lambda m: logbox.caption(m))
        st.session_state["res"] = res
        st.session_state["video"] = str(video)
        st.session_state["offset"] = offset
        st.session_state["t"] = 0.0
        bar.progress(1.0, text="done")
    except FileNotFoundError as e:
        st.error(f"{e}")
    except Exception as e:  # noqa: BLE001
        st.exception(e)

if "res" not in st.session_state:
    st.info("Choose a lesson in the sidebar and press Run. The first run of a new video extracts pose and "
            "gestures (several minutes on the GPU); after that it is cached.")
    st.stop()

df, S, ev, info = st.session_state["res"]
video = Path(st.session_state["video"])
off = float(info.get("offset", st.session_state.get("offset", 0.0)))   # CV view: offset from episode_map
df = df.copy()
df["start"] = df.start.astype(float)
df["end"] = df.end.fillna(df.start + 5).astype(float)
has_truth = all(lab in df and df[lab].notna().any() for lab in C.LABELS)
st.caption(f"{video.name}  |  transcript: {info.get('transcript_source', '')}  |  "
           + (f"teacher: {info['teacher_speaker']}  |  " if info.get("teacher_speaker") else "")
           + "  ".join(f"{LT_NAME[l]}: {info.get(f'{l}_config', {}).get('text', '-')}" for l in C.LABELS))

warn = sorted({f"{LT_NAME[l]}: rule file is a DRAFT" for l in C.LABELS
               if info.get(f"{l}_config", {}).get("rules_status") == "draft"} |
              {f"{LT_NAME[l]}: threshold {info[f'{l}_config']['threshold_source']}" for l in C.LABELS
               if "optimistic" in str(info.get(f"{l}_config", {}).get("threshold_source", ""))})
if warn:
    st.warning("  |  ".join(warn))


def _sel_time(key, kind):
    """Time selected in a widget during the PREVIOUS interaction (read before anything is drawn, so the video
    player below already starts there). Only a changed selection moves the time."""
    state = st.session_state.get(key)
    if not state:
        return None
    sel = state.get("selection", {}) if isinstance(state, dict) else getattr(state, "selection", {})
    sig = str(sel)
    if st.session_state.get(f"_last_{key}") == sig:
        return None
    st.session_state[f"_last_{key}"] = sig
    if kind == "points":
        pts = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
        return float(pts[0]["x"]) if pts and pts[0].get("x") is not None else None
    rows = sel.get("rows", []) if isinstance(sel, dict) else getattr(sel, "rows", [])
    return float(df.start.iloc[rows[0]]) if rows and rows[0] < len(df) else None


for _k, _kind in (("timeline", "points"), ("lines", "rows")):
    _t = _sel_time(_k, _kind)
    if _t is not None:
        st.session_state["t"] = _t

tab_lesson, tab_lines, tab_sum, tab_ins, tab_teach = st.tabs(["Lesson", "Transcript", "Summary", "Insights",
                                                              "Teach the model"])


# ------------------------------------------------------------------ timeline
def timeline(df, ev):
    n = len(C.LABELS) + 1
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[1] * len(C.LABELS) + [1.3],
                        subplot_titles=[LT_NAME[l] for l in C.LABELS] + ["Gestures"])
    for i, lab in enumerate(C.LABELS, start=1):
        col = LT_COLOR[lab]
        x = df.start.to_numpy()
        p = df[f"p_{lab}"].to_numpy()
        fig.add_trace(go.Scatter(x=x, y=p, mode="lines", line=dict(color=col, width=1.6), fill="tozeroy",
                                 fillcolor=col + "33", name=LT_NAME[lab], customdata=np.c_[df.speaker, df.text.str[:90]],
                                 hovertemplate="%{x:.0f}s  p=%{y:.2f}<br>%{customdata[0]}: %{customdata[1]}<extra></extra>"),
                      row=i, col=1)
        thr = float(df[f"thr_{lab}"].median())
        fig.add_hline(y=thr, line=dict(color=col, width=1, dash="dot"), row=i, col=1)
        for a, b in _segments(df, f"pred_{lab}"):
            fig.add_vrect(x0=a, x1=b, fillcolor=col, opacity=0.18, line_width=0, row=i, col=1)
        if has_truth:
            for a, b in _segments(df, lab):
                fig.add_shape(type="rect", x0=a, x1=b, y0=1.02, y1=1.12, fillcolor="#14213D", line_width=0,
                              row=i, col=1)
        fig.update_yaxes(range=[0, 1.15], tickvals=[0, 0.5, 1], row=i, col=1)
    if ev is not None and len(ev):
        e = ev.copy()
        e["start"] = e.start - off                      # video -> transcript time
        e["end"] = e.end - off
        names = list(dict.fromkeys(e.gesture))
        for g in names:
            sub = e[e.gesture == g]
            c = TEACHER_EV if sub.actor.iloc[0] == "teacher" else STUDENT_EV
            xs, ys = [], []
            for a, b in zip(sub.start, sub.end):
                xs += [a, b, None]
                ys += [g, g, None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color=c, width=9),
                                     marker=dict(size=4, color=c), name=g, showlegend=False,
                                     hovertemplate=f"{g}<br>%{{x:.0f}}s<extra></extra>"), row=n, col=1)
    fig.update_layout(height=170 * len(C.LABELS) + 260, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", bargap=0.25, clickmode="event+select")
    fig.update_xaxes(showgrid=True, gridcolor="#E6ECF5", tickformat=None)
    fig.update_xaxes(title_text="transcript time (s)", row=n, col=1)
    return fig


def _segments(df, col):
    v = df[col].fillna(0).to_numpy() > 0
    out, s = [], None
    for i, on in enumerate(np.r_[v, False]):
        if on and s is None:
            s = i
        elif not on and s is not None:
            out.append((df.start.iloc[s], df.end.iloc[i - 1]))
            s = None
    return out


with tab_lesson:
    left, right = st.columns([5, 7])
    with right:
        st.plotly_chart(timeline(df, ev), width="stretch", on_select="rerun", selection_mode="points",
                        key="timeline")
        st.caption("Click a point on any track to jump the video there. Shaded = predicted segments; dark bar = "
                   "human code (when available); dotted line = threshold.")
    with left:
        t = st.session_state.get("t", 0.0)
        overlay = st.toggle("Skeleton overlay", value=False,
                            help="Pose skeletons, teacher marker and active gestures (2 frames/s render).")
        play = video
        if overlay:
            d = infer.cache_dir(video)
            ov = d / "overlay.mp4"
            if not ov.exists():
                if (d / "persons.parquet").exists():
                    with st.spinner("rendering the overlay video (once per lesson)"):
                        from lt import qa
                        from lt.video_pose import load
                        pose, meta, _ = load(d / "pose", video.stem)
                        P = qa.person_overlay_table(pose, pd.read_parquet(d / "persons.parquet"))
                        qa.render_clip(video, P, S.set_index("sec"), 0, meta["duration"], ov, meta["fps"],
                                       header=video.stem)
                else:
                    st.caption("Overlay needs this lesson processed with Run (not available in cross-validation view).")
            if ov.exists():
                play = ov
        st.video(str(play), start_time=int(max(t + off, 0)))
        cur = df[(df.start <= t)].tail(1)
        if len(cur):
            r = cur.iloc[0]
            st.markdown(f"**{mmss(r.start)}  {r.speaker}:** {r.text}")
            st.markdown("  ".join(f"<span style='color:{LT_COLOR[l]};font-weight:600'>{LT_NAME[l]} "
                                  f"{r[f'p_{l}']:.2f}</span>" for l in C.LABELS), unsafe_allow_html=True)
            if isinstance(r.get("gestures"), str) and r.get("gestures"):
                st.caption(f"Gestures around this line: {r['gestures']}")


# ------------------------------------------------------------------ transcript
def highlight(text, cues):
    out = text
    for c in [c.split(":", 1)[1] for c in cues.split(", ") if ":" in c]:
        out = re.sub(rf"(?i)\b({re.escape(c)})\b", r"**:orange-background[\1]**", out)
    return out


with tab_lines:
    show = pd.DataFrame({"time": df.start.map(mmss), "speaker": df.speaker, "text": df.text})
    for lab in C.LABELS:
        show[C.SHORT[lab]] = df[f"p_{lab}"].round(3)
    for lab in C.LABELS:
        if has_truth:
            show[f"{C.SHORT[lab]} human"] = df[lab]
    show["rules fired"] = [" ".join(sorted({c.split(":")[0] for l in C.LABELS for c in str(r[f"cues_{l}"]).split(", ")
                                            if ":" in c})) for _, r in df.iterrows()]
    if "gestures" in df:
        show["gestures"] = df.gestures
    cfg = {C.SHORT[l]: st.column_config.ProgressColumn(C.SHORT[l], min_value=0.0, max_value=1.0, format="%.2f")
           for l in C.LABELS}
    cfg["text"] = st.column_config.TextColumn("text", width="large")
    st.dataframe(show, width="stretch", height=520, hide_index=True, column_config=cfg,
                        on_select="rerun", selection_mode="single-row", key="lines")
    _st = st.session_state.get("lines")
    _sel = (_st.get("selection", {}) if isinstance(_st, dict) else getattr(_st, "selection", {})) if _st else {}
    rows = _sel.get("rows", []) if isinstance(_sel, dict) else getattr(_sel, "rows", [])
    if rows and rows[0] < len(df):
        r = df.iloc[rows[0]]
        st.markdown(f"**{mmss(r.start)}  {r.speaker}:** " + highlight(str(r.text), ", ".join(
            str(r[f"cues_{l}"]) for l in C.LABELS if r[f"cues_{l}"])))
        for l in C.LABELS:
            if r[f"cues_{l}"]:
                st.caption(f"{LT_NAME[l]} rules: {r[f'cues_{l}']}")
        st.caption("The Lesson tab's video starts at this line.")

# ------------------------------------------------------------------ summary
with tab_sum:
    dur = (df.end - df.start).clip(lower=0)
    rows = []
    for lab in C.LABELS:
        pr = df[f"pred_{lab}"].fillna(0).to_numpy() > 0
        segs = _segments(df, f"pred_{lab}")
        r = dict(theory=LT_NAME[lab], **{"% of lesson time": 100 * dur[pr].sum() / max(dur.sum(), 1e-9),
                                          "segments": len(segs), "transitions (on/off)": int(np.abs(np.diff(pr.astype(int))).sum()),
                                          "longest stretch": mmss(max([b - a for a, b in segs], default=0))})
        if has_truth:
            r["% of time (human codes)"] = 100 * dur[df[lab].fillna(0).to_numpy() > 0].sum() / max(dur.sum(), 1e-9)
        rows.append(r)
    st.subheader("Episode summary")
    st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")
    fig = go.Figure(go.Bar(x=[r["theory"] for r in rows], y=[r["% of lesson time"] for r in rows],
                           marker_color=[LT_COLOR[l] for l in C.LABELS], text=[f"{r['% of lesson time']:.0f}%" for r in rows],
                           textposition="outside"))
    fig.update_layout(height=320, yaxis_title="% of lesson time (predicted)", margin=dict(l=10, r=10, t=20, b=10),
                      plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Longest constructivist (group-work) stretches")
    con = sorted(_segments(df, "pred_constructivism"), key=lambda ab: ab[0] - ab[1])[:5]
    if con:
        st.dataframe(pd.DataFrame([dict(start=mmss(a), end=mmss(b), minutes=round((b - a) / 60, 1)) for a, b in con]),
                     hide_index=True)
    else:
        st.write("No constructivist stretch predicted in this lesson.")

# ------------------------------------------------------------------ insights
with tab_ins:
    st.caption("From the 48 coded training episodes: which words and which gestures go with each theory.")
    cols = st.columns(len(C.LABELS))
    for col, lab in zip(cols, C.LABELS):
        with col:
            st.markdown(f"<h4 style='color:{LT_COLOR[lab]}'>{LT_NAME[lab]}</h4>", unsafe_allow_html=True)
            f = C.WORK / "mining" / f"text_{lab}.csv"
            if f.exists():
                m = pd.read_csv(f)
                m = m[(m.role == "all") & (m.z > 1.96)].head(15)[::-1]
                fig = go.Figure(go.Bar(x=m.z, y=m.ngram, orientation="h", marker_color=LT_COLOR[lab]))
                fig.update_layout(height=420, title="trigger phrases (log-odds z)", margin=dict(l=10, r=10, t=40, b=10),
                                  plot_bgcolor="#FFFFFF")
                st.plotly_chart(fig, width="stretch", key=f"txt_{lab}")
            else:
                st.caption("text mining not run (scripts/02_mine_text.py)")
            f = C.WORK / "mining" / f"video_{lab}.csv"
            if f.exists():
                v = pd.read_csv(f)
                v = v[(v.window == "act") & (v.n_x >= 20)].dropna(subset=["OR"]).sort_values("OR").tail(12)
                fig = go.Figure(go.Bar(x=np.log2(v.OR), y=v.feature, orientation="h",
                                       marker_color=np.where(v.OR >= 1, LT_COLOR[lab], "#9AA5B8"),
                                       customdata=np.c_[v.OR_lo, v.OR_hi],
                                       hovertemplate="OR %{x:.2f} (log2)<br>CI %{customdata[0]:.2f}-%{customdata[1]:.2f}"
                                                     "<extra></extra>"))
                fig.update_layout(height=420, title="gestures (log2 odds ratio, +-30 s)",
                                  margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#FFFFFF")
                st.plotly_chart(fig, width="stretch", key=f"vid_{lab}")
            else:
                st.caption("video mining not run (scripts/13_mine_video.py)")

# ------------------------------------------------------------------ teach the model
THEORY_OPTS = [LT_NAME[l] for l in C.LABELS]


def _agreement_table(before):
    return pd.DataFrame([dict(theory=LT_NAME[l], **{"lines coded": v["positives"], "lines predicted": v["predicted"],
                                                     "F1": round(v["F1"], 2),
                                                     "kappa": None if v["kappa"] != v["kappa"] else round(v["kappa"], 2)})
                         for l, v in before.items()])


with tab_teach:
    from lt import extra as XT
    st.markdown(
        "Give the correct codes for this lesson and add it to the training data. **Retrain** then refits the "
        "video model, the text+video fusion and the smoothing on the 48 coded episodes **plus every lesson you "
        "added** (CPU, about a minute). The text model (LoRA) is not retrained here: that is a multi-day GPU job. "
        "Added lessons are never used in the cross-validated evaluation of the 48 episodes.")
    can_teach = all(f"p_text_{l}" in df for l in C.LABELS) and infer.episode_for_video(video) is None
    if not can_teach:
        st.info("Available for new lessons processed with **Run** (not for the 48 coded episodes, which are "
                "already in the training data, and not in the cross-validated view).")
    else:
        modes = ["Time spans"] + (["Codes in the uploaded coding sheet"] if has_truth else [])
        mode = st.radio("Where do the correct codes come from?", modes, horizontal=True)
        labels, source = None, None
        if mode == "Time spans":
            st.markdown(
                "Enter every stretch of the lesson where a theory occurs, in **video time as shown in the player** "
                "(`mm:ss` or `h:mm:ss`). One row per stretch. A stretch with two theories at once can be written as "
                "`Behaviourism + Constructivism` or as two rows. **Any time not inside a stretch counts as that "
                "theory being absent**, so cover the whole lesson. Every transcript line whose midpoint falls in a "
                "stretch gets that code, including students' short answers (the activity is the unit).")
            st.caption("Example:")
            st.dataframe(pd.DataFrame(dict(Start=["0:00", "6:30", "21:00", "21:00"], End=["6:30", "21:00", "34:15", "28:00"],
                                           Theory=["Behaviourism", "Cognitivism", "Constructivism", "Behaviourism"])),
                         hide_index=True)
            st.caption("…means 0:00–6:30 behaviourism, 6:30–21:00 cognitivism, 21:00–34:15 group work "
                       "(constructivism), with the teacher also organising groups (behaviourism) until 28:00. "
                       "A CSV/XLSX file with the same columns works too, or with Start | End | Behaviourism | "
                       "Cognitivism | Constructivism as 0/1 columns.")
            key = f"spans_{infer.video_hash(video)}"
            c1, c2 = st.columns([1, 1])
            with c1:
                upl = st.file_uploader("Upload spans (.csv / .xlsx)", type=["csv", "xlsx"], key=f"{key}_up")
            with c2:
                st.write("")
                if st.button("Start from the model's predictions", help="Fill the table with the predicted "
                             "segments, then correct them."):
                    rows = [dict(Start=mmss(a + off), End=mmss(b + off), Theory=LT_NAME[l])
                            for l in C.LABELS for a, b in _segments(df, f"pred_{l}")]
                    st.session_state[key] = pd.DataFrame(rows or [dict(Start="", End="", Theory=None)])
                    st.session_state[f"{key}_v"] = st.session_state.get(f"{key}_v", 0) + 1
            if upl is not None:
                T0 = pd.read_excel(upl) if upl.name.lower().endswith("xlsx") else pd.read_csv(upl)
            else:
                T0 = st.session_state.get(key, pd.DataFrame(dict(Start=pd.Series(dtype=str), End=pd.Series(dtype=str),
                                                                  Theory=pd.Series(dtype=str))))
            T = st.data_editor(T0, num_rows="dynamic", hide_index=True, width="stretch",
                               key=f"{key}_ed{st.session_state.get(f'{key}_v', 0)}{'_u' if upl else ''}",
                               column_config={"Theory": st.column_config.SelectboxColumn("Theory", options=THEORY_OPTS +
                                              [f"{a} + {b}" for i, a in enumerate(THEORY_OPTS) for b in THEORY_OPTS[i + 1:]])}
                               if "Theory" in T0 and upl is None else None)   # uploaded files keep free text
            try:
                spans = XT.normalise_spans(T)
                if len(spans):
                    labels = XT.spans_to_labels(df, spans, off)
                    source = f"time spans ({len(spans)} rows)" + (f", file {upl.name}" if upl else "")
                else:
                    st.caption("Add at least one stretch.")
            except ValueError as e:
                st.error(str(e))
        else:
            labels = df[C.LABELS].fillna(0).astype(int)
            source = "uploaded coding sheet"
        if labels is not None:
            dur = (df.end - df.start).clip(lower=0)
            st.markdown("**Codes this gives**")
            st.dataframe(pd.DataFrame([dict(theory=LT_NAME[l], lines=int(labels[l].sum()),
                                            **{"% of lesson time": round(100 * dur[labels[l].to_numpy() > 0].sum()
                                                                         / max(dur.sum(), 1e-9), 1)})
                                       for l in C.LABELS]), hide_index=True)
            ok = st.checkbox("These codes cover the whole lesson (everything else means the theory is absent).")
            if st.button("Add this lesson to the training data", type="primary", disabled=not ok):
                try:
                    meta = XT.save_lesson(video, st.session_state["res"][0], info, labels.reset_index(drop=True),
                                          source)
                    st.success(f"Added {video.name} ({meta['lines']} lines). Press **Retrain** below to learn from it.")
                    st.markdown("How the current model did on this lesson **before** learning it:")
                    st.dataframe(_agreement_table(meta["before_learning"]), hide_index=True)
                except ValueError as e:
                    st.error(str(e))

    st.divider()
    st.subheader("Added lessons")
    lessons = XT.list_lessons()
    used = {l: infer.load_bundle(l).get("extra_lesson_keys", []) for l in C.LABELS} if (C.FINAL_DIR / C.LABELS[0] /
                                                                                       "bundle.json").exists() else {}
    if not lessons:
        st.caption("None yet.")
    else:
        rows = []
        for m in lessons:
            r = dict(video=m["video_name"], added=m["added"].replace("T", " "), lines=m["lines"],
                     codes=m["label_source"], **{"in current models": "yes" if m["key"] in used.get(C.LABELS[0], [])
                                                  else "no (Retrain)"})
            for l in C.LABELS:
                b = m["before_learning"][l]
                r[f"{C.SHORT[l]} lines"] = b["positives"]
                r[f"{C.SHORT[l]} kappa before"] = None if b["kappa"] != b["kappa"] else round(b["kappa"], 2)
            rows.append(r)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("'kappa before' = agreement of the model with your codes before it learned this lesson: an honest "
                   "check on lessons it had never seen.")
        rm = st.selectbox("Remove a lesson", ["-"] + [m["video_name"] + "  |  " + m["key"] for m in lessons])
        if rm != "-" and st.button("Remove it"):
            XT.remove_lesson(rm.rsplit("|", 1)[1].strip())
            st.rerun()
    if st.button("Retrain the dashboard models", type="primary",
                 help="scripts/17_train_final.py: video model, fusion and smoothing on the 48 episodes + added lessons"):
        import subprocess
        draft = any(infer.load_bundle(l).get("rules_status") == "draft" for l in C.LABELS)
        cmd = [sys.executable, str(ROOT / "scripts" / "17_train_final.py")] + (["--allow-draft"] if draft else [])
        with st.spinner("retraining (CPU)…"):
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            st.success("Retrained. Press **Run** again to see this lesson with the new models.")
        else:
            st.error(f"Retraining failed (exit {r.returncode}).")
        st.code((r.stdout + r.stderr)[-4000:])

# ------------------------------------------------------------------ export
st.sidebar.divider()
if st.session_state.get("_xl_for") is not st.session_state["res"]:      # build once per result, not every rerun
    import io
    buf = io.BytesIO()
    infer.export_xlsx(df, buf)
    st.session_state["_xl"], st.session_state["_xl_for"] = buf.getvalue(), st.session_state["res"]
st.sidebar.download_button("Download predictions (.xlsx, coding-sheet layout)", st.session_state["_xl"],
                           file_name=f"{video.stem}_LT_predictions.xlsx", width="stretch")
