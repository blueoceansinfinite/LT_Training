"""End-to-end inference on one video for the dashboard:
transcript (uploaded sheet | existing transcribe.py | faster-whisper) -> pose -> gestures -> per-line features ->
text model per LT -> video model -> stacker -> HMM smoothing. Every step is cached in work/infer/<video hash>/.
"""
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from lt.dataset import context_lists, fmt_line

STEPS = ["transcript", "pose", "gestures", "features", "text", "video", "fusion"]


def video_hash(path, chunk=8 << 20):
    p = Path(path)
    h = hashlib.sha1(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(chunk))
        f.seek(max(p.stat().st_size - chunk, 0))
        h.update(f.read(chunk))
    return h.hexdigest()[:16]


def cache_dir(path):
    d = C.INFER_DIR / video_hash(path)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ transcript

def lines_from_sheet(xlsx):
    """A coding sheet in the usual layout (one or more episodes; the first episode is used). Keeps ground truth."""
    from lt import ingest as I
    rows, _, _ = I.read_rows(xlsx)
    df, _ = I.parse_rows(rows)
    df = df[df.episode_id == df.episode_id.min()].reset_index(drop=True)
    return df


def _fmt_ts(s):
    s = int(round(float(s)))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _table_to_lines(t):
    """Global encoding | Speaker | Transcript | Time stamp table (from transcribe.py) -> parsed lines."""
    from lt import ingest as I
    head = ("Global encoding", "Speaker", "Transcript", "Time stamp")
    cols = {c.lower().strip(): c for c in t.columns}
    get = [cols.get(h.lower()) for h in head]
    lt_head = ("Behaviourism", "Cognitivism", "Constructivism")      # the parser expects LT columns; left empty
    rows = [head + lt_head] + [tuple(r[c] if c else None for c in get) + (None,) * 3 for _, r in t.iterrows()]
    df, _ = I.parse_rows(rows)
    for lab in C.LABELS:                                              # no ground truth for a fresh transcript
        df[lab] = np.nan
    return df


def diarize(wav, dev, log=print):
    """pyannote speaker diarization of a 16 kHz mono WAV -> DataFrame start, end, label (one speaker per moment).
    None when pyannote.audio or the gated model is unavailable (the caller then labels every line Speaker1)."""
    import os
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError:
        log("pyannote.audio is not installed (pip install pyannote.audio==4.0.4): no diarization, "
            "every line is Speaker1")
        return None
    from lt.video_io import read_wav
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or True
    try:
        try:
            pipe = Pipeline.from_pretrained(C.DIARIZATION_MODEL, token=tok)              # pyannote >= 4
        except TypeError:
            pipe = Pipeline.from_pretrained(C.DIARIZATION_MODEL, use_auth_token=tok)     # pyannote 3.x
    except Exception as e:                                                               # network / auth
        log(f"pyannote could not load {C.DIARIZATION_MODEL} ({e}): no diarization, every line is Speaker1")
        return None
    if pipe is None:                                  # gated model, licence not accepted for this token
        log(f"pyannote: accept the licence at https://hf.co/{C.DIARIZATION_MODEL} and set HF_TOKEN "
            "(or `huggingface-cli login`): no diarization, every line is Speaker1")
        return None
    pipe.to(torch.device(dev))
    log(f"diarizing with {C.DIARIZATION_MODEL} on {dev}")
    x = torch.from_numpy(read_wav(wav)).unsqueeze(0)  # preloaded waveform: avoids pyannote's torchcodec decoder
    out = pipe({"waveform": x, "sample_rate": 16000})
    ann = getattr(out, "exclusive_speaker_diarization", out)   # 4.x DiarizeOutput | 3.x Annotation
    return pd.DataFrame([(t.start, t.end, str(lab)) for t, _, lab in ann.itertracks(yield_label=True)],
                        columns=["start", "end", "label"])


def assign_speakers(segs, turns):
    """segs: DataFrame start, end (ASR segments). turns: DataFrame start, end, label (diarization).
    Each segment gets the speaker with the most overlap (nearest turn if none overlaps). Raw labels are renamed
    Speaker1, Speaker2, ... by total talk time, so Speaker1 = the person who talks most (usually the teacher),
    matching the coding sheet's convention."""
    if turns is None or not len(turns):
        return ["Speaker1"] * len(segs)
    talk = (turns.end - turns.start).groupby(turns.label).sum().sort_values(ascending=False, kind="stable")
    name = {lab: f"Speaker{i + 1}" for i, lab in enumerate(talk.index)}
    ts, te, tl = turns.start.to_numpy(float), turns.end.to_numpy(float), turns.label.to_numpy()
    out = []
    for s, e in zip(segs.start.astype(float), segs.end.astype(float)):
        ov = np.clip(np.minimum(te, e) - np.maximum(ts, s), 0, None)
        if ov.max() > 0:
            per = pd.Series(ov).groupby(tl).sum()
            out.append(name[per.idxmax()])
        else:
            mid = (s + e) / 2
            out.append(name[tl[np.argmin(np.minimum(abs(ts - mid), abs(te - mid)))]])
    return out


def transcribe(video, d, log=print):
    """1) the user's existing transcribe.py (LT_TRANSCRIBE_PY), if it exposes transcribe()/transcribe_video()/run()
    returning a DataFrame (or a path to an xlsx/csv) with Global encoding | Speaker | Transcript | Time stamp;
    2) fallback: faster-whisper segments, one line each, speakers from pyannote diarization (Speaker1 = most talk);
    without pyannote every line is Speaker1. ASR segments and diarization are cached separately, so installing
    pyannote later only reruns diarization."""
    out = d / "transcript_module.csv"
    if C.TRANSCRIBE_MODULE and out.exists():
        return pd.read_csv(out, keep_default_na=False)
    t = None
    if C.TRANSCRIBE_MODULE and Path(C.TRANSCRIBE_MODULE).exists():
        spec = importlib.util.spec_from_file_location("user_transcribe", C.TRANSCRIBE_MODULE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn in ("transcribe_video", "transcribe", "run"):
            if callable(getattr(mod, fn, None)):
                log(f"transcribing with {C.TRANSCRIBE_MODULE}:{fn}()")
                r = getattr(mod, fn)(str(video))
                if isinstance(r, (str, Path)):
                    r = pd.read_excel(r) if str(r).endswith("xlsx") else pd.read_csv(r)
                if isinstance(r, pd.DataFrame):
                    t = r
                break
    if t is not None:
        t.to_csv(out, index=False)
        return t

    from lt.video_io import extract_audio, read_wav, whisper_cuda_dlls
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seg_csv, dia_csv, wav = d / "asr_segments.csv", d / "diarization.csv", d / "audio.wav"
    if seg_csv.exists():
        segs = pd.read_csv(seg_csv, keep_default_na=False)
    else:
        from faster_whisper import WhisperModel
        log(f"transcribing with faster-whisper {C.ASR_MODEL} on {dev}")
        extract_audio(video, wav)
        whisper_cuda_dlls()
        m = WhisperModel(C.ASR_MODEL, device=dev, compute_type="float16" if dev == "cuda" else "int8")
        it, _ = m.transcribe(read_wav(wav), language="en", vad_filter=True)
        segs = pd.DataFrame([(s.start, s.end, s.text.strip()) for s in it], columns=["start", "end", "text"])
        segs.to_csv(seg_csv, index=False)
    if dia_csv.exists():
        turns = pd.read_csv(dia_csv, keep_default_na=False, dtype={"label": str})
    else:
        if not wav.exists():
            extract_audio(video, wav)
        turns = diarize(wav, dev, log)
        if turns is not None:
            turns.to_csv(dia_csv, index=False)
    wav.unlink(missing_ok=True)
    spk = assign_speakers(segs, turns)
    if turns is not None:
        log(f"diarization: {len(set(spk))} speakers; Speaker1 (most talk) = teacher by default")
    return pd.DataFrame({"Global encoding": "", "Speaker": spk, "Transcript": segs.text,
                         "Time stamp": [_fmt_ts(s) for s in segs.start]})


def prepare(lines, teacher=None):
    """Parsed lines -> the columns the models use (same construction as lt.dataset.build)."""
    df = lines.sort_values("line_id").reset_index(drop=True).copy()
    for c, v in (("annotation", ""), ("is_annotation", False), ("global_encoding", "")):
        if c not in df:
            df[c] = v
    if "is_teacher" not in df or teacher:
        sp = df.loc[~df.is_annotation, "speaker"]
        if not teacher:          # sheet convention Speaker1 = teacher (as in training); else the most frequent speaker
            teacher = C.DEFAULT_TEACHER_SPEAKER if (sp == C.DEFAULT_TEACHER_SPEAKER).any() or not len(sp) \
                else sp.mode().iloc[0]
        df["is_teacher"] = (df.speaker == teacher) & ~df.is_annotation
    df["ctx_before"], df["ctx_after"] = context_lists(df, C.CONTEXT)
    df["target_text"] = [fmt_line(s, t, n) for s, t, n in zip(df.speaker, df.text, df.annotation)]
    prev = df.target_text.shift(1).fillna("")
    nxt = df.target_text.shift(-1).fillna("")
    df["window_text"] = "PREV " + prev + " TARGET " + df.target_text + " NEXT " + nxt
    return df[~df.is_annotation].reset_index(drop=True), teacher


# ------------------------------------------------------------------ models

def load_bundle(label):
    p = C.FINAL_DIR / label / "bundle.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/17_train_final.py")
    return json.loads(p.read_text())


_LLM = {}


def _llm(name, device, log=print):
    """Load the base LLM once per dashboard process (all three LTs share it; LoRA adapters are switched)."""
    key = (name, device)
    if key not in _LLM:
        from lt.llm import load_llm
        log(f"loading {name} (once)")
        _LLM[key] = load_llm(name, device, C.MAX_GPU_MEM)
    return _LLM[key]


def _with_adapter(name, device, label, adapter, log=print):
    from peft import PeftModel
    tok, model, ids = _llm(name, device, log)
    if not isinstance(model, PeftModel):
        model = PeftModel.from_pretrained(model, adapter, adapter_name=label)
        _LLM[(name, device)] = (tok, model, ids)
    elif label not in model.peft_config:
        model.load_adapter(adapter, adapter_name=label)
    model.set_adapter(label)
    model.eval()
    return tok, model, ids


def _prompt_pool(df, label):
    """Training pool for few-shot/RAG on a NEW lesson: every coded line of the 48 episodes (none is the new
    lesson, so nothing is filtered), with its bge embedding; plus the new lesson's lines embedded now."""
    from sentence_transformers import SentenceTransformer

    from lt.embed import load_or_build
    pool = pd.read_parquet(C.DATASET_PARQUET)
    Ep, _ = load_or_build(pool, C.WORK, C.EMB)
    keep = (pool.fold >= 0).to_numpy() & pool[label].notna().to_numpy()
    pool, Ep = pool[keep].reset_index(drop=True), Ep[keep]
    new = df.copy()
    new["episode_id"] = -999_999                                   # not one of the coded episodes
    new[label] = np.nan
    En = SentenceTransformer(C.EMB).encode(new.target_text.tolist(), normalize_embeddings=True,
                                           batch_size=128).astype("float32")
    cols = sorted(set(pool.columns) & set(new.columns))
    both = pd.concat([pool[cols], new[cols]], ignore_index=True)
    return both, np.vstack([Ep, En]), np.arange(len(pool)), np.arange(len(pool), len(both))


def text_scores(df, label, b, d, device="cuda:0", log=print):
    cfg = b["text_config"]
    if cfg == "tfidf_lr":
        m = pickle.load(open(C.FINAL_DIR / label / "text_tfidf_lr.pkl", "rb"))
        return m["lr"].predict_proba(m["vec"].transform(df.window_text))[:, 1]
    if cfg == "emb_lr":
        from sentence_transformers import SentenceTransformer

        from lt.embed import window_strings
        m = pickle.load(open(C.FINAL_DIR / label / "text_emb_lr.pkl", "rb"))
        E = SentenceTransformer(m["emb"]).encode(window_strings(df), normalize_embeddings=True, batch_size=128)
        return m["lr"].predict_proba(E)[:, 1]
    from lt.llm import counter, renderer
    from lt.prompting import chunked_score
    from lt.prompts import PromptBuilder
    from lt.rules import load_rules
    rules = load_rules(label, allow_draft=b.get("rules_status") == "draft")   # 17 recorded --allow-draft
    if cfg.startswith("lora_rules"):
        tok, model, ids = _with_adapter(b["llm"], device, label, b["adapter"], log)
        builder = PromptBuilder(rules, renderer(tok), counter(tok), C.MAX_PROMPT_TOKENS,
                                force_drop=("method_table", "subject_patterns") if b.get("compact_rules") else ())
        ps, pre = [], []
        for r in df.itertuples(index=False):
            p, info = builder.build(r)
            ps.append(p)
            pre.append(info["prefix_chars"])
        p, _ = chunked_score(model, tok, ps, ids, C.MAX_PROMPT_TOKENS, 8, df.line_id.to_numpy(), prefix_chars=pre,
                             cache_dir=d / f"lora_{label}", log=log)
        return p
    if cfg in ("zeroshot_rules", "fewshot_rules", "rag_rules", "fewshot_rag_rules"):
        import contextlib

        from lt.ingest import load_episode_map, name_to_episode
        from lt.prompting import build_fold_prompts
        tok, model, ids = _llm(b["llm"], device, log)
        ctx = model.disable_adapter() if hasattr(model, "disable_adapter") and hasattr(model, "peft_config") \
            else contextlib.nullcontext()
        both, E, tr, te = _prompt_pool(df, label)
        builder = PromptBuilder(rules, renderer(tok), counter(tok), C.MAX_PROMPT_TOKENS_INFER,
                                min_per_class=C.MIN_FEWSHOT_PER_CLASS)
        ps, infos, _ = build_fold_prompts(both, label, cfg, rules, builder, te, tr,
                                          name_to_episode(load_episode_map(C.EPISODE_MAP)), E, C.K_PER_CLASS, None,
                                          C.RAG_MAX_PER_EPISODE)
        with ctx:
            p, _ = chunked_score(model, tok, ps, ids, C.MAX_PROMPT_TOKENS_INFER, 8, df.line_id.to_numpy(),
                                 prefix_chars=[i["prefix_chars"] for i in infos], cache_dir=d / f"{cfg}_{label}",
                                 log=log)
        return p
    raise ValueError(f"unsupported text config {cfg}")


def video_scores(F, label, b):
    if not b.get("use_video"):
        return np.full(len(F), np.nan)
    if b.get("video_config") == "video_rules":                   # no model file: weights live in the bundle
        from lt.video_models import video_rules_p
        p, _ = video_rules_p(F, b["video_rule_weights"])
        return np.where(F.has_video.to_numpy(), p, np.nan)
    import lightgbm as lgb                                        # video_lgbm (also bundles written before video_config)
    bst = lgb.Booster(model_file=str(C.FINAL_DIR / label / "video_lgbm.txt"))
    X = F.reindex(columns=b["video_cols"]).to_numpy(float)
    p = bst.predict(X, num_threads=1)
    return np.where(F.has_video.to_numpy(), p, np.nan)


def fuse(df, F, label, b):
    from lt.fusion import design, hmm_smooth
    D = df[["line_id", "global_encoding", "is_teacher"]].copy()
    D["p_text"] = df[f"p_text_{label}"].to_numpy()
    if b.get("use_video"):
        D["p_video"] = df[f"p_video_{label}"].to_numpy()
    for c in b["cue_cols"]:
        D[c] = F[c].to_numpy() if c in F else 0.0
    X, names = design(D, b["sections"], b["cue_cols"])
    assert names == b["stacker_inputs"], f"stacker inputs changed: {names} vs {b['stacker_inputs']}"
    st = pickle.load(open(C.FINAL_DIR / label / "stacker.pkl", "rb"))
    p = st.predict_proba(X)[:, 1] if st is not None else D.p_text.to_numpy()
    return p, hmm_smooth(p, np.array(b["hmm_A"]), b["prior"])


# ------------------------------------------------------------------ pipeline

def run(video, sheet=None, offset=0.0, teacher=None, device="cuda:0", progress=lambda step, frac, msg: None,
        log=print, pose_weights=None):
    """Returns (results DataFrame, gesture per-second table, events, info dict)."""
    from lt import gestures as GS
    from lt.rules import cue_hits, load_rules
    from lt.video_features import gesture_summary, line_features
    from lt.video_pose import extract, load
    video = Path(video)
    d = cache_dir(video)
    info = dict(cache=str(d), video=str(video), offset=float(offset))
    progress("transcript", 0.0, "transcript")
    if sheet is not None:
        lines = lines_from_sheet(sheet)
        info["transcript_source"] = "uploaded coding sheet"
    else:
        lines = _table_to_lines(transcribe(video, d, log))
        info["transcript_source"] = ("transcription + pyannote diarization" if (d / "diarization.csv").exists()
                                     else "transcription")
    df, info["teacher_speaker"] = prepare(lines, teacher)
    progress("pose", 0.1, f"pose + tracking ({len(df)} lines)")
    if device.startswith("cuda"):
        from lt.llm import limit_gpu_memory
        limit_gpu_memory(device, "6GiB")
    # same settings as the training videos (incl. the object pass: video_lgbm was trained with obj_* features)
    extract(video, d / "pose", pose_weights or C.POSE_WEIGHTS, fps=C.VIDEO_FPS, imgsz=C.POSE_IMGSZ, device=device,
            conf=C.POSE_CONF, tracker=C.POSE_TRACKER, part_sec=C.POSE_PART_SEC, max_w=C.POSE_MAX_W,
            obj_weights=C.OBJ_WEIGHTS, obj_fps=C.OBJ_FPS, obj_classes=C.OBJECT_CLASSES, log=log)
    progress("gestures", 0.55, "gestures")
    gsha = hashlib.sha256(C.GESTURES_JSON.read_bytes()).hexdigest()[:12]
    gf = d / f"gestures_{gsha}.parquet"                       # recomputed after gestures.json is tuned
    pose, meta, objs = load(d / "pose", video.stem)
    if gf.exists():
        S = pd.read_parquet(gf)
        ev = pd.read_parquet(d / f"events_{gsha}.parquet")
    else:
        S, ev, persons = GS.compute(pose, meta, GS.load_config(C.GESTURES_JSON), objs)
        S.to_parquet(gf, index=False)
        ev.to_parquet(d / f"events_{gsha}.parquet", index=False)
        persons.to_parquet(d / "persons.parquet", index=False)
        (d / "overlay.mp4").unlink(missing_ok=True)        # overlay shows the old gesture labels
    progress("features", 0.6, "per-line video features")
    F = line_features(df[["line_id", "start", "end"]], S, offset, C.LINE_PAD_SEC, C.ACTIVITY_WIN_SEC,
                      C.GROUP_ONSET_SEC, C.GROUP_CHANGE_SEC)
    F = df[["line_id"]].merge(F, on="line_id", how="left")
    F["has_video"] = F.has_video.fillna(False).astype(bool)
    F.to_parquet(d / "features.parquet", index=False)          # kept for "teach the model" (lt/extra.py)
    for i, lab in enumerate(C.LABELS):
        b = load_bundle(lab)
        progress("text", 0.65 + 0.1 * i, f"text model {lab} ({b['text_config']})")
        df[f"p_text_{lab}"] = text_scores(df, lab, b, d, device, log)
        df[f"p_video_{lab}"] = video_scores(F, lab, b)
        p, ph = fuse(df, F, lab, b)
        df[f"p_fused_{lab}"] = p
        df[f"p_{lab}"] = ph
        df[f"thr_{lab}"] = b["threshold"]
        df[f"pred_{lab}"] = (ph >= b["threshold"]).astype(int)
        rules = load_rules(lab, allow_draft=True)
        df[f"cues_{lab}"] = [", ".join(cue_hits(rules, t)) for t in df.text]
        info[f"{lab}_config"] = dict(text=b["text_config"], video=bool(b.get("use_video")), threshold=b["threshold"],
                                     threshold_source=b.get("threshold_source"), rules_status=b.get("rules_status"),
                                     video_config=b.get("video_config") if b.get("use_video") else None,
                                     extra_lessons=b.get("extra_lessons", 0))
    df["gestures"] = [gesture_summary(r) for _, r in F.iterrows()]
    df["has_video"] = F.has_video.to_numpy()
    progress("fusion", 1.0, "done")
    df.drop(columns=["ctx_before", "ctx_after"]).to_parquet(d / "results.parquet", index=False)
    return df, S, ev, info


def export_xlsx(df, path):
    """Same core layout as the coding sheet: Global encoding | Speaker | Transcript | Time stamp | three LT columns
    (predictions, 0/1) | probabilities."""
    out = pd.DataFrame({"Global encoding": df.global_encoding, "Speaker": df.speaker, "Transcript": df.text,
                        "Time stamp": [_fmt_ts(s) if s == s else "" for s in df.start]})
    for lab in C.LABELS:
        out[lab.capitalize()] = df[f"pred_{lab}"]
    for lab in C.LABELS:
        out[f"p_{lab}"] = df[f"p_{lab}"].round(3)
    out.to_excel(path, index=False)
    return path


def cv_predictions(episode_id, configs=("fusion_hmm", "fusion", "lora_rules", "tfidf_lr")):
    """For one of the 48 training episodes: honest out-of-fold predictions from work/preds (first config found)."""
    out = {}
    for lab in C.LABELS:
        for cfg in configs:
            f = C.PREDS / f"{lab}__{cfg}.csv"
            if f.exists():
                out[lab] = (cfg, pd.read_csv(f))
                break
    return out


def episode_for_video(video):
    """episode_id when the file is one of the coded episodes (by video_file name in the episode map), else None."""
    from lt.ingest import load_episode_map
    if not C.EPISODE_MAP.exists():
        return None
    m = load_episode_map(C.EPISODE_MAP)
    hit = m[m.video_file.astype(str).str.lower() == Path(video).name.lower()]
    return int(hit.episode_id.iloc[0]) if len(hit) else None


def _map_offset(episode_id):
    """Current offset from data/episode_map.csv (not the copy frozen into the dataset at ingest time)."""
    from lt.ingest import load_episode_map
    m = load_episode_map(C.EPISODE_MAP).set_index("episode_id")
    return float(m.loc[episode_id, "offset_sec"]) if episode_id in m.index else 0.0


def cv_results(episode_id, configs=("fusion_hmm", "fusion", "lora_rules", "fewshot_rag_rules", "tfidf_lr")):
    """Out-of-fold predictions for a coded training episode (honest: no model saw this episode while training).
    Reads work/ only; returns the same columns as run()."""
    from lt.evaluate import oof_predictions
    from lt.rules import cue_hits, load_rules
    from lt.video_features import gesture_summary
    df = pd.read_parquet(C.DATASET_PARQUET)
    df = df[df.episode_id == episode_id].reset_index(drop=True)
    info = dict(transcript_source=f"coding sheet, episode {episode_id} (cross-validated predictions)",
                offset=_map_offset(episode_id))
    for lab in C.LABELS:
        for cfg in configs:
            f = C.PREDS / f"{lab}__{cfg}.csv"
            if not f.exists():
                continue
            P = pd.read_csv(f)
            if not P.line_id.isin(df.line_id).any():
                continue
            o = oof_predictions(P).set_index("line_id")
            df[f"p_{lab}"] = df.line_id.map(o.p)
            df[f"thr_{lab}"] = df.line_id.map(o.thr)
            df[f"pred_{lab}"] = (df[f"p_{lab}"] >= df[f"thr_{lab}"]).astype(int)
            info[f"{lab}_config"] = dict(text=cfg, video=cfg.startswith("fusion"), threshold=float(o.thr.median()))
            break
        else:
            df[f"p_{lab}"], df[f"thr_{lab}"], df[f"pred_{lab}"] = np.nan, 0.5, 0
        rules = load_rules(lab, allow_draft=True)
        df[f"cues_{lab}"] = [", ".join(cue_hits(rules, t)) for t in df.text]
    S = ev = None
    if C.VIDEO_FEATURES.exists():
        F = pd.read_parquet(C.VIDEO_FEATURES).set_index("line_id")
        df["gestures"] = [gesture_summary(F.loc[i]) if i in F.index else "" for i in df.line_id]
        df["has_video"] = df.line_id.map(F.has_video).fillna(False)
    vid = str(df.video_id.iloc[0]) if "video_id" in df and len(df) else ""
    if vid and (C.GESTURE_DIR / f"{vid}.parquet").exists():
        S = pd.read_parquet(C.GESTURE_DIR / f"{vid}.parquet")
        ev = pd.read_parquet(C.GESTURE_DIR / f"{vid}.events.parquet")
    return df, S, ev, info
