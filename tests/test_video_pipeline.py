"""End-to-end CPU chain for the video side on a synthetic sheet + synthetic pose caches (no YOLO):
00 -> 01 -> 04 (tfidf) -> [pose caches] -> 11 -> 12 (sheets) -> 15 -> 13 -> 14 -> 16 -> 20 -> 17 -> 21, then the
dashboard's data path (cv_results + final-bundle fusion)."""
import json
import os
import shutil

import pandas as pd
import pytest

from tests.test_pipeline_cpu import run, synthetic_sheet
from tests.test_video import synthetic_pose

pytest.importorskip("lightgbm")


def test_video_fusion_chain(tmp_path):
    x = tmp_path / "sheet.xlsx"
    synthetic_sheet(x)
    work = tmp_path / "work"
    env = dict(os.environ, LT_WORK=str(work), LT_EXCEL=str(x), LT_EPISODE_MAP=str(tmp_path / "map.csv"),
               LT_VIDEO_DIR=str(tmp_path / "videos"), LT_RULES_DIR=str(tmp_path / "rules"))
    run("00_ingest.py", env, ok=(2,))
    m = pd.read_csv(tmp_path / "map.csv")
    m["episode_name"] = [f"rec_{e}" for e in m.episode_id]
    m.to_csv(tmp_path / "map.csv", index=False)
    run("00_ingest.py", env)
    run("01_build_dataset.py", env)
    run("04_run_baselines.py", env, "--config", "tfidf_lr")
    r = run("estimate_runtime.py", env)
    assert "tfidf_lr" in r.stdout and "hours still needed" in r.stdout
    # synthetic pose caches, one per episode video (video_file = <id>.mp4)
    (work / "pose").mkdir(parents=True)
    for e in m.episode_id:
        pose, meta = synthetic_pose(sec=320)
        pose["W"], pose["H"] = 1280, 720
        pose.to_parquet(work / "pose" / f"{e}.parquet", index=False)
        (work / "pose" / f"{e}.meta.json").write_text(json.dumps(dict(meta, video=str(tmp_path / "videos" / f"{e}.mp4"))))
    r = run("11_gesture_events.py", env)
    assert (work / "gestures" / "1.parquet").exists() and "facing_board" in r.stdout
    r = run("15_video_features.py", env)
    F = pd.read_parquet(work / "video_features.parquet")
    assert len(F) == 480 and F.has_video.all()
    run("13_mine_video.py", env, "--B", "20")
    assert (work / "mining" / "video_constructivism.csv").exists()
    assert "P(CON=1 | group_cluster)" in (work / "reports" / "video_mining.md").read_text()
    run("14_visual_evidence.py", env, "--B", "20")
    ev = pd.read_excel(tmp_path / "rules" / "review" / "constructivism_visual_evidence.xlsx")
    assert "CON-V1" in set(ev.id) and "reviewer_decision" in ev
    r = run("16_train_video.py", env, ok=(1,))                # rule JSONs are drafts: refused without the flag
    assert "draft" in (r.stderr + r.stdout).lower()
    run("16_train_video.py", env, "--allow-draft")
    for cfg in ("video_rules", "video_lgbm"):
        p = pd.read_csv(work / "preds" / f"cognitivism__{cfg}.csv")
        assert len(p) == 480 and p.p.between(0, 1).all()
    r = run("20_fusion.py", env)
    assert "text=tfidf_lr" in r.stdout
    # a second all-fold text config (stand-in for fewshot_rag_rules) as an extra stacker input
    import numpy as np
    for lab in ("behaviourism", "cognitivism", "constructivism"):
        t = pd.read_csv(work / "preds" / f"{lab}__tfidf_lr.csv")
        t["p"] = (t.p * 0.7 + 0.3 * np.random.default_rng(0).random(len(t))).clip(0, 1)
        t.to_csv(work / "preds" / f"{lab}__fewshot_rag_rules.csv", index=False)
    r = run("20_fusion.py", env, "--text_config", "tfidf_lr", "--extra_text", "fewshot_rag_rules", "video_rules")
    assert "skipped" in r.stdout and "fusion_multi" in r.stdout   # video_rules is not a text config
    assert len(pd.read_csv(work / "preds" / "cognitivism__fusion_multi_hmm.csv")) == 480
    assert json.loads((work / "fusion_choice.json").read_text())["cognitivism"]["text_config"] == "tfidf_lr"
    for lab in ("behaviourism", "cognitivism", "constructivism"):     # keep auto-pick below on tfidf_lr
        (work / "preds" / f"{lab}__fewshot_rag_rules.csv").unlink()
    for cfg in ("fusion", "fusion_roll", "fusion_hmm"):
        p = pd.read_csv(work / "preds" / f"behaviourism__{cfg}.csv")
        assert len(p) == 480 and p.fold.nunique() == 6
    run("17_train_final.py", env, ok=(1,))
    run("17_train_final.py", env, "--allow-draft")
    b = json.loads((work / "final" / "cognitivism" / "bundle.json").read_text())
    assert b["text_config"] == "tfidf_lr" and b["use_video"] and b["threshold_source"].startswith("out-of-fold")
    assert b["rules_status"] == "draft"
    choice = json.loads((work / "fusion_choice.json").read_text())
    for lab in ("behaviourism", "cognitivism", "constructivism"):    # final video model == the one fusion used
        bl = json.loads((work / "final" / lab / "bundle.json").read_text())
        assert bl["video_config"] == (choice[lab]["video_config"] or None)
    # fusion on video_rules (as chosen for CON on the real data): the final model must use video_rules too and may
    # borrow the out-of-fold threshold; forcing a different video model must NOT borrow it
    run("20_fusion.py", env, "--label", "constructivism", "--video_config", "video_rules")
    run("17_train_final.py", env, "--allow-draft", "--label", "constructivism", "--video_config", "video_lgbm")
    b = json.loads((work / "final" / "constructivism" / "bundle.json").read_text())
    assert b["video_config"] == "video_lgbm" and b["threshold_source"].startswith("in-sample")
    run("17_train_final.py", env, "--allow-draft", "--label", "constructivism")
    b = json.loads((work / "final" / "constructivism" / "bundle.json").read_text())
    assert b["video_config"] == "video_rules" and b["video_rule_weights"] and "video_cols" not in b
    assert b["threshold_source"].startswith("out-of-fold")
    run("21_evaluate.py", env, "--B", "20")
    res = pd.read_csv(work / "results.csv")
    assert {"video_lgbm", "fusion", "fusion_hmm"} <= set(res.config)
    # a stale .oof.csv must never be read back as a config
    assert not any("." in c for c in res.config)
    run("21_evaluate.py", env, "--B", "20")
    assert set(pd.read_csv(work / "results.csv").config) == set(res.config)
    # results.csv locked (open in Excel on Windows; read-only here): warn, keep going, still write results.md
    import stat
    rc = work / "results.csv"
    md = work / "reports" / "results.md"
    md.unlink()
    os.chmod(rc, stat.S_IREAD)
    try:
        r = run("21_evaluate.py", env, "--B", "20")
    finally:
        os.chmod(rc, stat.S_IREAD | stat.S_IWRITE)
    assert "results.csv is open" in r.stdout and "NOT updated" in r.stdout and md.exists()

    # dashboard data path, in-process with this work dir
    import importlib
    import sys
    old = {k: os.environ.get(k) for k in ("LT_WORK", "LT_EPISODE_MAP", "LT_VIDEO_DIR")}
    os.environ.update(LT_WORK=str(work), LT_EPISODE_MAP=str(tmp_path / "map.csv"), LT_VIDEO_DIR=str(tmp_path / "videos"))
    try:
        import config
        importlib.reload(config)
        for mod in [k for k in sys.modules if k.startswith("lt.")]:
            importlib.reload(sys.modules[mod])
        from lt import infer
        df, S, evs, info = infer.cv_results(3)
        assert len(df) == 40 and df.p_cognitivism.between(0, 1).all() and "fusion_hmm" in info["cognitivism_config"]["text"]
        assert S is not None and len(evs)
        # final-bundle path on a 'new' lesson (pose already cached -> run() skips YOLO)
        (tmp_path / "videos").mkdir()
        vid = tmp_path / "videos" / "new_lesson.mp4"
        vid.write_bytes(b"not really a video, only hashed")
        d = infer.cache_dir(vid)
        (d / "pose").mkdir()
        shutil.copy(work / "pose" / "3.parquet", d / "pose" / "new_lesson.parquet")
        meta = json.loads((work / "pose" / "3.meta.json").read_text())
        (d / "pose" / "new_lesson.meta.json").write_text(json.dumps(meta))
        lines = pd.read_parquet(work / "lines.parquet")
        lines = lines[lines.episode_id == 3].drop(columns=["behaviourism", "cognitivism", "constructivism"])
        # cached faster-whisper segments + pyannote turns (raw labels), as transcribe() would have written them
        pd.DataFrame({"start": lines.start, "end": lines.end, "text": lines.text}).to_csv(
            d / "asr_segments.csv", index=False)
        pd.DataFrame({"start": lines.start, "end": lines.end,
                      "label": lines.speaker.map(lambda s: "SPK_" + s)}).to_csv(d / "diarization.csv", index=False)
        out, S2, ev2, info2 = infer.run(vid, None, 0.0, None, "cpu")
        assert len(out) == len(lines) and out.p_constructivism.between(0, 1).all()
        assert info2["transcript_source"] == "transcription + pyannote diarization"
        assert out.speaker.str.fullmatch(r"Speaker\d+").all() and info2["teacher_speaker"] == "Speaker1"
        assert {"pred_behaviourism", "cues_cognitivism", "gestures"} <= set(out.columns)
        xl = infer.export_xlsx(out, tmp_path / "pred.xlsx")
        assert pd.read_excel(xl).shape[0] == len(lines)
        # 'teach the model': codes for the new lesson -> added -> 17 refits on 48 episodes + it
        from lt import extra
        rows_before = json.loads((work / "final" / "cognitivism" / "bundle.json").read_text())["stacker_rows"]
        spans = extra.normalise_spans(pd.DataFrame(dict(Start=["0:00", "1:00"], End=["1:00", "9:00"],
                                                        Theory=["Behaviourism + Constructivism", "COG"])))
        y = extra.spans_to_labels(out, spans, 0.0)
        assert y.cognitivism.sum() > 0 and y.constructivism.sum() > 0
        with pytest.raises(ValueError, match="48 coded episodes"):        # a training episode cannot be re-added
            extra.save_lesson(tmp_path / "videos" / "3.mp4", out, info2, y, "test")
        meta = extra.save_lesson(vid, out, info2, y, "test spans")
        assert meta["lines"] == len(out) and meta["episode_id"] < 0
        assert meta["before_learning"]["cognitivism"]["positives"] == int(y.cognitivism.sum())
        L, XF, metas = extra.load_extra()
        assert L.line_id.min() >= extra.LINE_ID_BASE and len(XF) == len(out) and len(metas) == 1
        r = run("17_train_final.py", env, "--allow-draft")
        assert "including 1 added lesson" in r.stdout
        for lab in ("behaviourism", "cognitivism", "constructivism"):
            b = json.loads((work / "final" / lab / "bundle.json").read_text())
            assert b["extra_lessons"] == 1 and b["extra_lines"] == len(out)
        b = json.loads((work / "final" / "cognitivism" / "bundle.json").read_text())
        assert b["stacker_rows"] == rows_before + len(out)
        out2, *_ = infer.run(vid, None, 0.0, None, "cpu")                 # retrained bundles still score
        assert out2.p_cognitivism.between(0, 1).all()
        run("21_evaluate.py", env, "--B", "20")                           # never part of the CV evaluation
        assert pd.read_csv(work / "results.csv").n.max() == 480
        run("17_train_final.py", env, "--allow-draft", "--no_extra")
        assert json.loads((work / "final" / "cognitivism" / "bundle.json").read_text())["extra_lessons"] == 0
        extra.remove_lesson(meta["key"])
        assert extra.list_lessons() == []
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(config)
        for mod in [k for k in sys.modules if k.startswith("lt.")]:
            importlib.reload(sys.modules[mod])
