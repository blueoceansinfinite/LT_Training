"""Dashboard backend (dashboard/server.py, dashboard/views.py): the numbers the page shows and the API around them.
Uses the synthetic lesson generator (dashboard/demo.py) in memory; no video decoding, no models."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

import config as C  # noqa: E402
import views as V  # noqa: E402


def _df():
    return pd.DataFrame(dict(
        start=[0.0, 10, 20, 30, 70, 80], end=[10.0, 20, 30, 40, 80, None],
        speaker=["Speaker1"] * 6, text=["Repeat after me", "why", "x", "y", "groups", "z"],
        **{f"p_{l}": [0.9, 0.8, 0.1, 0.7, 0.2, 0.9] for l in C.LABELS},
        **{f"thr_{l}": [0.5] * 6 for l in C.LABELS},
        **{f"pred_{l}": [1, 1, 0, 1, 0, 1] for l in C.LABELS},
        **{f"cues_{l}": ["BEH-2:repeat after me", "", "", "", "", ""] for l in C.LABELS}))


def test_segments_summary_match_streamlit_rules():
    df = V.prepared(_df())
    assert df.end.iloc[-1] == 85                                  # missing end = start + 5
    assert V.segments(df, "pred_behaviourism") == [(0.0, 20.0), (30.0, 40.0), (80.0, 85.0)]
    s = V.summary(df)["behaviourism"]
    assert s["segments"] == 3 and s["transitions"] == 4 and s["longest_sec"] == 20.0
    assert s["pct_time"] == pytest.approx(100 * 35 / 55)          # predicted duration / total duration
    assert s["pct_time_human"] is None                            # no human codes in this frame
    assert V.longest_stretches(df, "constructivism", 2) == [dict(start=0.0, end=20.0, minutes=0.3),
                                                            dict(start=30.0, end=40.0, minutes=0.2)]


def test_minute_strip_dominant_needs_threshold():
    df = V.prepared(_df())
    df["p_cognitivism"] = [0.6, 0.6, 0.6, 0.95, 0.1, 0.1]
    m = V.minute_strip(df)
    assert [x["lines"] for x in m] == [4, 2]
    assert m[0]["dominant"] == "cognitivism"                       # highest mean (0.6875) above its threshold
    df[[f"p_{l}" for l in C.LABELS]] = 0.1
    assert all(x["dominant"] is None for x in V.minute_strip(df))  # nothing clears a threshold -> grey


def test_cue_highlight_and_rules_fired():
    assert V.highlight_spans("Repeat after me, repeat after ME", ["repeat after me"]) == [[0, 15], [17, 32]]
    assert V.highlight_spans("whyever why", ["why"]) == [[8, 11]]   # whole words only
    row = _df().iloc[0]
    assert V.rules_fired(row) == "BEH-2"


def test_events_in_transcript_time_and_warnings():
    ev = pd.DataFrame(dict(start=[12.5, 30], end=[14.5, 40], gesture=["pointing", "pointing"], actor="teacher"))
    out = V.events_payload(ev, 2.5)
    assert out == [dict(gesture="pointing", actor="teacher", spans=[[10.0, 12.0], [27.5, 37.5]])]
    info = {"behaviourism_config": dict(rules_status="draft"),
            "cognitivism_config": dict(threshold_source="in-sample stacker + HMM (optimistic)"),
            "constructivism_config": dict(rules_status="approved", threshold_source="oof")}
    w = V.warnings(info)
    assert [(x["label"], x["kind"]) for x in w] == [("behaviourism", "draft"), ("cognitivism", "threshold")]


def test_insights_filters(tmp_path):
    pd.DataFrame(dict(ngram=["a", "b", "c"], role=["all", "teacher", "all"], z=[3.0, 5.0, 1.0])).to_csv(
        tmp_path / "text_behaviourism.csv", index=False)
    pd.DataFrame(dict(feature=["f1", "f2", "f3"], window=["act", "act", "line"], n_x=[25, 10, 50],
                      OR=[2.0, 3.0, 4.0], OR_lo=[1.0, 1, 1], OR_hi=[4.0, 4, 4])).to_csv(
        tmp_path / "video_behaviourism.csv", index=False)
    ins = V.insights(tmp_path)
    assert [r["ngram"] for r in ins["behaviourism"]["text"]] == ["a"]
    assert [r["feature"] for r in ins["behaviourism"]["video"]] == ["f1"]
    assert ins["behaviourism"]["video"][0]["log2_OR"] == pytest.approx(1.0)
    assert ins["cognitivism"] == dict(text=None, video=None)        # "not run" empty state


@pytest.fixture
def client(tmp_path, monkeypatch):
    import demo
    import server
    from fastapi.testclient import TestClient
    from lt import infer
    vdir = tmp_path / "videos"
    vdir.mkdir()
    (vdir / "new.mp4").write_bytes(b"\0" * 2048)
    (vdir / "ep.mp4").write_bytes(b"\1" * 2048)
    monkeypatch.setattr(C, "VIDEO_DIR", vdir)
    monkeypatch.setattr(C, "INFER_DIR", tmp_path / "infer")
    monkeypatch.setattr(C, "FINAL_DIR", tmp_path / "final")
    monkeypatch.setattr(server.XT, "EXTRA_DIR", tmp_path / "extra")
    monkeypatch.setattr(server, "S", server.State())
    new = demo.lesson(1, 600, 0.0, cv=False)
    epi = demo.lesson(2, 600, 2.5, cv=True)

    def fake_run(video, sheet=None, offset=0.0, teacher=None, device="cuda:0", progress=lambda *a: None, log=print):
        progress("text", 0.5, "text model")
        log("hello")
        pd.DataFrame(dict(line_id=new[0].line_id, has_video=True)).to_parquet(
            infer.cache_dir(video) / "features.parquet", index=False)
        return new[0].copy(), new[1], new[2], dict(new[3], offset=float(offset))

    monkeypatch.setattr(infer, "run", fake_run)
    monkeypatch.setattr(infer, "cv_results", lambda e, **_: epi)
    monkeypatch.setattr(infer, "episode_for_video", lambda v: 7 if Path(v).name == "ep.mp4" else None)
    return TestClient(server.app), vdir


def new_lines(p):
    return [l for l in p["lines"] if l["text"]]


def _run(c, **body):
    job = c.post("/api/run", json=body).json()["job"]
    with c.stream("GET", f"/api/jobs/{job}/stream") as s:
        evs = [json.loads(line[6:]) for line in s.iter_lines() if line.startswith("data:")]
    return evs


def test_api_run_stream_result_and_teach(client):
    c, vdir = client
    vids = c.get("/api/videos").json()
    assert [(v["name"], v["episode"]) for v in vids] == [("ep.mp4", 7), ("new.mp4", None)]
    evs = _run(c, video=str(vdir / "new.mp4"), offset=1.5, device="cpu")
    assert [e["type"] for e in evs][:2] == ["progress", "log"] and evs[-1]["type"] == "done"
    p = c.get(f"/api/results/{evs[-1]['result']}").json()
    assert p["offset"] == 1.5 and p["can_teach"] and not p["has_truth"] and p["cv_episode"] is None
    assert p["summary"]["behaviourism"]["lines"] == len(p["lines"]) == len(new_lines(p))
    rid = p["id"]

    spans = c.get(f"/api/results/{rid}/teach/predicted-spans").json()
    assert spans and set(spans[0]) == {"Start", "End", "Theory"}
    body = dict(columns=["Start", "End", "Theory"], rows=spans)
    pv = c.post(f"/api/results/{rid}/teach/preview", json=body).json()
    # spans built from the predictions (video time) map back onto the predicted lines
    for lab in C.LABELS:
        assert pv["codes"][lab]["lines"] == sum(1 for l in p["lines"] if l["pred"][lab])
    bad = c.post(f"/api/results/{rid}/teach/preview", json=dict(columns=["Start", "End", "Theory"],
                                                               rows=[dict(Start="5:00", End="4:00", Theory="Beh")]))
    assert bad.status_code == 422 and "End must be after Start" in bad.json()["detail"]
    added = c.post(f"/api/results/{rid}/teach/add", json=body).json()
    assert added["lines"] == len(p["lines"])
    les = c.get("/api/lessons").json()
    assert len(les) == 1 and les[0]["in_model"] is False
    assert c.delete(f"/api/lessons/{les[0]['key']}").json() == {"ok": True}
    assert c.get("/api/lessons").json() == []

    x = c.get(f"/api/results/{rid}/export")
    assert x.status_code == 200 and x.content[:2] == b"PK"           # an xlsx (zip) file


def test_api_cv_view_and_guards(client):
    c, vdir = client
    evs = _run(c, video=str(vdir / "ep.mp4"), use_cv=True)
    p = c.get(f"/api/results/{evs[-1]['result']}").json()
    assert p["cv_episode"] == 7 and p["has_truth"] and not p["can_teach"] and not p["can_overlay"]
    assert p["offset"] == 2.5                                       # offset from the episode, not the request
    assert p["human_segments"] is not None
    assert c.post(f"/api/results/{p['id']}/overlay").status_code == 409
    # use_cv is ignored for a video that is not a training episode
    evs = _run(c, video=str(vdir / "new.mp4"), use_cv=True)
    assert c.get(f"/api/results/{evs[-1]['result']}").json()["cv_episode"] is None
    # only files under the video folder / uploads can be run or served
    r = c.post("/api/run", json=dict(video=str(ROOT / "config.py")))
    assert r.status_code == 404
    assert c.get("/api/results/nope").status_code == 404
    assert c.delete("/api/lessons/..%2F..").status_code in (404, 422)


def test_retrain_refused_in_demo(client, monkeypatch):
    import server
    c, _ = client
    monkeypatch.setattr(server.S, "demo", True)
    r = c.post("/api/retrain")
    assert r.status_code == 403 and "synthetic demo" in r.json()["detail"]


def test_demo_lesson_is_deterministic():
    import demo
    a, b = demo.lesson(3, 300, 0.0, cv=True), demo.lesson(3, 300, 0.0, cv=True)
    pd.testing.assert_frame_equal(a[0], b[0])
    assert set(C.LABELS) <= set(a[0].columns) and np.isfinite(a[0].p_behaviourism).all()


def test_summary_agreement_and_video_status(client):
    import server
    c, vdir = client
    evs = _run(c, video=str(vdir / "ep.mp4"), use_cv=True)
    p = c.get(f"/api/results/{evs[-1]['result']}").json()
    from lt.extra import agreement
    df = server.S.results[p["id"]]["res"][0]
    for lab in C.LABELS:                               # same kappa as "teach the model" computes
        a = agreement(df[lab].fillna(0).astype(int), (df[f"pred_{lab}"] > 0).astype(int))
        assert p["summary"][lab]["kappa"] == pytest.approx(a["kappa"], abs=1e-3)
    assert p["speakers"][0] in {"Speaker1", "Speaker2"}
    st = c.get("/api/videos/status").json()
    assert st[str(vdir / "new.mp4")] == dict(processed=False, last_run=None)
    _run(c, video=str(vdir / "new.mp4"))
    from lt import infer
    (infer.cache_dir(vdir / "new.mp4") / "results.parquet").write_bytes(b"x")   # what a finished Run leaves
    st = c.get("/api/videos/status").json()
    assert st[str(vdir / "new.mp4")]["processed"] is True


def test_activities_fold_brief_runs_and_flag_review():
    starts = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    df = pd.DataFrame(dict(start=[float(s) for s in starts], end=[s + 10.0 for s in starts], speaker="Speaker1",
                           text="x", **{f"thr_{l}": 0.5 for l in C.LABELS},
                           **{f"cues_{l}": "" for l in C.LABELS}))
    beh = [1, 1, 1, 1, 0, 1, 1, 1, 0, 0]          # 40 s, 10 s gap (brief), 30 s, then 20 s of nothing (brief)
    df["pred_behaviourism"] = beh
    df["p_behaviourism"] = [0.9 if b else 0.1 for b in beh]
    for l in ("cognitivism", "constructivism"):
        df[f"pred_{l}"] = 0
        df[f"p_{l}"] = 0.1
    ch = V.activities(df)
    assert len(ch) == 1                            # gap shorter than MIN_ACTIVITY_SEC folded, same set merged
    assert ch[0]["labs"] == ["behaviourism"] and (ch[0]["start"], ch[0]["end"]) == (0.0, 100.0)
    assert [(b["start"], b["labs"]) for b in ch[0]["brief"]] == [(40.0, []), (80.0, [])]
    df["p_behaviourism"] = [0.55] * 10             # every line within BORDER of the threshold
    items = V.review_items(V.activities(df))
    assert {i["kind"] for i in items} == {"borderline", "brief"}
    assert any(i["kind"] == "borderline" and i["lab"] == "behaviourism" for i in items)


def test_open_saved_result_and_review_codes(client):
    import server
    c, vdir = client
    assert c.post("/api/open", json=dict(video=str(vdir / "new.mp4"), use_cv=False)).status_code == 404
    _run(c, video=str(vdir / "new.mp4"), offset=1.5)          # Run saves the result next to the cache
    assert c.get("/api/videos/status").json()[str(vdir / "new.mp4")]["processed"] is True
    server.S.results.clear()                                   # as after a server restart
    rid = c.post("/api/open", json=dict(video=str(vdir / "new.mp4"), use_cv=False)).json()["result"]
    p = c.get(f"/api/results/{rid}").json()
    assert p["offset"] == 1.5 and p["can_teach"] and p["activities"] and "review" in p
    n = len(p["lines"])
    labels = {lab: [l["pred"][lab] for l in p["lines"]] for lab in C.LABELS}
    labels["cognitivism"] = [1] * n                            # a reviewer marks the whole lesson cognitivist
    body = dict(mode="lines", labels=labels, source="review in the dashboard (1 change)")
    pv = c.post(f"/api/results/{rid}/teach/preview", json=body).json()
    assert pv["codes"]["cognitivism"]["lines"] == n and pv["source"].startswith("review")
    bad = c.post(f"/api/results/{rid}/teach/preview", json=dict(mode="lines", labels={"behaviourism": [1]}))
    assert bad.status_code == 422
    assert c.post(f"/api/results/{rid}/teach/add", json=body).json()["lines"] == n
    # a coded episode opens its cross-validated view in one call
    rid = c.post("/api/open", json=dict(video=str(vdir / "ep.mp4"))).json()["result"]
    assert c.get(f"/api/results/{rid}").json()["cv_episode"] == 7


def test_view_only_refuses_every_change(client, monkeypatch):
    """--view-only (the public site): lessons open and read as before; uploads, runs, overlay renders, saves, deletes
    and retraining are refused by the server, and the result says that nothing can be added or rendered."""
    import server
    c, vdir = client
    evs = _run(c, video=str(vdir / "new.mp4"), offset=1.5, device="cpu")       # processed before going public
    rid = evs[-1]["result"]
    monkeypatch.setattr(server.S, "view_only", True)
    assert c.get("/api/config").json()["view_only"] is True
    assert len(c.get("/api/videos").json()) == 2
    p = c.get(f"/api/results/{rid}").json()
    assert not p["can_teach"] and not p["can_overlay"]                       # no overlay.mp4 rendered yet
    opened = c.post("/api/open", json=dict(video=str(vdir / "ep.mp4"), use_cv=True))
    assert opened.status_code == 200
    spans = c.get(f"/api/results/{rid}/teach/predicted-spans").json()
    assert c.post(f"/api/results/{rid}/teach/preview",
                  json=dict(columns=["Start", "End", "Theory"], rows=spans)).status_code == 200
    refused = [c.post("/api/run", json=dict(video=str(vdir / "new.mp4"))),
               c.post("/api/upload/video", files=dict(file=("x.mp4", b"0", "video/mp4"))),
               c.post("/api/upload/sheet", files=dict(file=("x.xlsx", b"0", "application/octet-stream"))),
               c.post("/api/teach/parse", files=dict(file=("x.csv", b"a\n1", "text/csv"))),
               c.post(f"/api/results/{rid}/overlay"),
               c.post(f"/api/results/{rid}/teach/add", json=dict(columns=["Start", "End", "Theory"], rows=spans)),
               c.delete("/api/lessons/abc"),
               c.post("/api/retrain"),
               c.post("/api/open/../run", json=dict(video=str(vdir / "new.mp4")))]
    assert [r.status_code for r in refused] == [403] * len(refused)
    assert "view-only" in refused[0].json()["detail"]
    assert c.get("/api/lessons").json() == []                               # nothing was saved
    assert not (server.C.INFER_DIR / "uploads" / "x.mp4").exists()
