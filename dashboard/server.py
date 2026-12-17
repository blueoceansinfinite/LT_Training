"""LT detection dashboard: FastAPI backend + the built web page (dashboard/web/dist). Runs locally on the GPU machine.

    python dashboard/server.py                 # http://127.0.0.1:8501
    python dashboard/server.py --demo          # synthetic lesson only (for UI work on a machine without data)
    python dashboard/server.py --view-only     # public site: open and browse lessons; nothing is uploaded, run or saved

The backend calls exactly what the Streamlit app called (infer.run, infer.cv_results, infer.episode_for_video,
infer.cache_dir, infer.video_hash, infer.load_bundle, infer.export_xlsx, lt.extra.*, scripts/17_train_final.py).
Long jobs (Run, overlay rendering, Retrain) run in a worker thread; progress and log lines stream to the page over
Server-Sent Events. Results stay in memory for this server process; per-video caching is infer's (work/infer/).
"""
import argparse
import asyncio
import io
import json
import re
import subprocess
import sys
import threading
import traceback
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import config as C  # noqa: E402
import saved  # noqa: E402
import views as V  # noqa: E402
from lt import extra as XT  # noqa: E402
from lt import infer  # noqa: E402

VIDEO_EXT = (".mp4", ".m4v", ".mov", ".mkv", ".avi")
WEB_DIST = HERE / "web" / "dist"


# ------------------------------------------------------------------ jobs

class Job:
    """A background task whose events (progress / log / done / error) the page reads over SSE."""

    def __init__(self, kind):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.events = []
        self.done = False
        self._lock = threading.Lock()

    def emit(self, type_, **data):
        with self._lock:
            self.events.append(dict(type=type_, **data))
            if type_ in ("done", "error"):
                self.done = True

    def snapshot(self, start=0):
        with self._lock:
            return self.events[start:], self.done


class State:
    def __init__(self):
        self.results = {}           # rid -> dict(res, video, offset, cv_episode)
        self.jobs = {}
        self.gpu_lock = threading.Lock()      # one Run / Retrain at a time: the GPU is shared
        self.mining_dir = C.WORK / "mining"
        self.demo = False
        self.view_only = False      # --view-only: refuse every upload, run, overlay render, save and retrain

    def video_roots(self):
        return [C.VIDEO_DIR, C.INFER_DIR / "uploads"]


S = State()


def _start(kind, fn, lock=True):
    if lock and not S.gpu_lock.acquire(blocking=False):
        raise HTTPException(409, "Another run or retrain is still going. Wait for it to finish.")
    job = Job(kind)
    S.jobs[job.id] = job

    def target():
        try:
            fn(job)
        except FileNotFoundError as e:
            job.emit("error", message=str(e), trace=None)
        except Exception as e:  # noqa: BLE001
            job.emit("error", message=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        finally:
            if not job.done:
                job.emit("error", message="the job stopped without a result", trace=None)
            if lock:
                S.gpu_lock.release()

    threading.Thread(target=target, daemon=True, name=f"job-{kind}").start()
    return job


# ------------------------------------------------------------------ helpers

def _inside(path, roots):
    p = Path(path).resolve()
    return any(p == r.resolve() or r.resolve() in p.parents for r in roots if r is not None)


def _video_path(path):
    p = Path(path)
    if not _inside(p, S.video_roots()) or not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
        raise HTTPException(404, f"no video at {path} (pick one from the video folder or upload it)")
    return p


def _result(rid):
    r = S.results.get(rid)
    if r is None:
        raise HTTPException(404, "this result is no longer in memory (the server restarted). Press Run again; "
                                 "processed lessons load from the cache in seconds.")
    return r


def _episode(path):
    try:
        return infer.episode_for_video(path)
    except Exception:  # noqa: BLE001 - a broken episode map must not break the video list
        return None


def _payload(rid):
    r = _result(rid)
    video, cv = r["video"], r["cv_episode"]
    can_overlay = False
    if cv is None:
        d = infer.cache_dir(video)
        can_overlay = (d / "overlay.mp4").exists() or (d / "persons.parquet").exists()
    p = V.result_payload(r["res"], video, r["offset"], cv_episode=cv, can_overlay=can_overlay)
    p["id"] = rid
    p["overlay_ready"] = cv is None and (infer.cache_dir(video) / "overlay.mp4").exists()
    if S.view_only:                 # nothing new is rendered or saved: only what already exists can be shown
        p["can_overlay"] = p["overlay_ready"]
        p["can_teach"] = False
    return p


def _save_upload(up, sub="uploads"):
    dest = C.INFER_DIR / sub / Path(up.filename or "upload").name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        while chunk := up.file.read(8 << 20):
            f.write(chunk)
    if dest.exists() and dest.stat().st_size == tmp.stat().st_size:
        tmp.unlink()                     # same file already there: keep it, so its cache hash stays valid
    else:
        tmp.replace(dest)
    return dest


# ------------------------------------------------------------------ app

app = FastAPI(title="LT detection dashboard")

# In view-only mode every request that is not a GET is refused, except these, which only read what is already on disk.
# Deny by default, so an endpoint added later is refused too until it is listed here.
VIEW_ONLY_ALLOWED = [("POST", re.compile(r"/api/open")),
                     ("POST", re.compile(r"/api/results/[^/]+/teach/preview"))]
VIEW_ONLY_MSG = ("This is a view-only copy of the dashboard: you can open and browse the lessons, but uploading, "
                 "running, saving and retraining are switched off.")


@app.middleware("http")
async def view_only_guard(request: Request, call_next):
    if S.view_only and request.method not in ("GET", "HEAD", "OPTIONS"):
        path = request.url.path
        if not any(request.method == m and rx.fullmatch(path) for m, rx in VIEW_ONLY_ALLOWED):
            return JSONResponse({"detail": VIEW_ONLY_MSG}, status_code=403)
    return await call_next(request)


@app.get("/api/config")
def get_config():
    return dict(demo=S.demo, view_only=S.view_only, video_dir=str(C.VIDEO_DIR), video_dir_exists=C.VIDEO_DIR.exists(),
                labels=C.LABELS, short=C.SHORT, devices=["cuda:0", "cpu"],
                default_teacher=getattr(C, "DEFAULT_TEACHER_SPEAKER", "Speaker1"))


_HASHES = {}


def _cache_status(p):
    """(processed, last run iso) from infer's cache, without creating the cache folder. Hashes are memoised by
    (path, size, mtime) because hashing reads 16 MB of each video."""
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime)
    if key not in _HASHES:
        _HASHES[key] = infer.video_hash(p)
    r = C.INFER_DIR / _HASHES[key] / saved.DIRNAME / "info.json"
    if not r.exists():
        return False, None
    import datetime as dt
    return True, dt.datetime.fromtimestamp(r.stat().st_mtime).isoformat(timespec="minutes")


def _videos():
    vids = [p for p in C.VIDEO_DIR.glob("*") if p.suffix.lower() in VIDEO_EXT] if C.VIDEO_DIR.exists() else []
    up = C.INFER_DIR / "uploads"
    vids += [p for p in up.glob("*") if p.suffix.lower() in VIDEO_EXT] if up.exists() else []
    return sorted(vids, key=lambda p: (p.parent != C.VIDEO_DIR, len(p.stem), p.stem))


@app.get("/api/videos")
def list_videos():
    return [dict(path=str(p), name=p.name, episode=_episode(p), uploaded=p.parent != C.VIDEO_DIR) for p in _videos()]


@app.get("/api/videos/status")
def videos_status():
    """Slower than /api/videos (hashes each video once): which videos already have a cached result."""
    out = {}
    for p in _videos():
        try:
            done, last = _cache_status(p)
        except OSError:
            done, last = False, None
        out[str(p)] = dict(processed=done, last_run=last)
    return out


@app.post("/api/upload/video")
def upload_video(file: UploadFile = File(...)):
    if Path(file.filename or "").suffix.lower() not in VIDEO_EXT:
        raise HTTPException(422, f"not a video file ({', '.join(VIDEO_EXT)})")
    p = _save_upload(file)
    return dict(path=str(p), name=p.name, episode=_episode(p), uploaded=True)


@app.post("/api/upload/sheet")
def upload_sheet(file: UploadFile = File(...)):
    if Path(file.filename or "").suffix.lower() != ".xlsx":
        raise HTTPException(422, "the coding sheet must be an .xlsx file")
    p = _save_upload(file)
    return dict(path=str(p), name=p.name)


class RunReq(BaseModel):
    video: str
    sheet: str | None = None
    offset: float = 0.0
    teacher: str | None = None
    device: str = "cuda:0"
    use_cv: bool = False


@app.post("/api/run")
def run(req: RunReq):
    video = _video_path(req.video)
    episode = _episode(video)
    use_cv = bool(req.use_cv and episode is not None)
    sheet = None
    if req.sheet and not use_cv:
        sheet = Path(req.sheet)
        if not _inside(sheet, [C.INFER_DIR / "uploads"]) or not sheet.is_file():
            raise HTTPException(404, "the coding sheet upload is missing; upload it again")

    def work(job):
        if use_cv:
            job.emit("progress", step="cv", frac=0.2, msg=f"loading cross-validated predictions, episode {episode}")
            res = infer.cv_results(episode)
        else:
            res = infer.run(video, sheet, req.offset, req.teacher or None, req.device,
                            lambda step, frac, msg: job.emit("progress", step=step, frac=float(frac), msg=msg),
                            log=lambda m: job.emit("log", msg=str(m)))
            saved.save(video, res, dict(offset=req.offset, teacher=req.teacher, device=req.device,
                                        sheet=Path(req.sheet).name if req.sheet else None))
        rid = uuid.uuid4().hex[:12]
        S.results[rid] = dict(res=res, video=video, offset=float(req.offset), cv_episode=episode if use_cv else None)
        job.emit("progress", step="done", frac=1.0, msg="done")
        job.emit("done", result=rid)

    return dict(job=_start("run", work).id)


class OpenReq(BaseModel):
    video: str
    use_cv: bool = True


@app.post("/api/open")
def open_lesson(req: OpenReq):
    """One click: a coded episode opens its cross-validated predictions (default); any other processed video opens its
    saved result. Nothing is re-run."""
    video = _video_path(req.video)
    episode = _episode(video)
    if req.use_cv and episode is not None:
        res, offset, cv = infer.cv_results(episode), 0.0, episode
    else:
        got = saved.load(video)
        if got is None:
            raise HTTPException(404, "This lesson has not been processed yet. Run it first; after that it opens in "
                                     "seconds.")
        res, settings = got
        offset, cv = float(settings.get("offset") or res[3].get("offset", 0.0)), None
    rid = uuid.uuid4().hex[:12]
    S.results[rid] = dict(res=res, video=video, offset=offset, cv_episode=cv)
    return dict(result=rid)


@app.get("/api/jobs/{jid}/stream")
async def job_stream(jid: str):
    job = S.jobs.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")

    async def gen():
        i = 0
        while True:
            evs, done = job.snapshot(i)
            for e in evs:
                yield f"data: {json.dumps(e)}\n\n"
            i += len(evs)
            if done and not evs:
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/results/{rid}")
def get_result(rid: str):
    return JSONResponse(_payload(rid))


@app.get("/api/results/{rid}/video")
def result_video(rid: str, overlay: bool = Query(False)):
    r = _result(rid)
    p = r["video"]
    if overlay:
        p = infer.cache_dir(p) / "overlay.mp4"
        if not p.exists():
            raise HTTPException(404, "overlay not rendered yet")
    return FileResponse(p, media_type="video/mp4")


@app.post("/api/results/{rid}/overlay")
def render_overlay(rid: str):
    r = _result(rid)
    if r["cv_episode"] is not None:
        raise HTTPException(409, "Overlay needs this lesson processed with Run (not available in cross-validation view).")
    video = r["video"]
    _, Sec, _, _ = r["res"]

    def work(job):
        d = infer.cache_dir(video)
        ov = d / "overlay.mp4"
        if not ov.exists():
            if not (d / "persons.parquet").exists():
                raise FileNotFoundError("Overlay needs this lesson processed with Run (no pose tracks in the cache).")
            job.emit("progress", step="overlay", frac=0.1, msg="rendering the overlay video (once per lesson)")
            from lt import qa
            from lt.video_pose import load
            pose, meta, _ = load(d / "pose", video.stem)
            P = qa.person_overlay_table(pose, pd.read_parquet(d / "persons.parquet"))
            qa.render_clip(video, P, Sec.set_index("sec"), 0, meta["duration"], ov, meta["fps"], header=video.stem)
        job.emit("done", result=rid)

    return dict(job=_start("overlay", work, lock=False).id)


@app.get("/api/results/{rid}/export")
def export(rid: str):
    r = _result(rid)
    buf = io.BytesIO()
    infer.export_xlsx(V.prepared(r["res"][0]), buf)
    name = f"{Path(r['video']).stem}_LT_predictions.xlsx"
    return Response(buf.getvalue(), headers={"Content-Disposition": f'attachment; filename="{name}"'},
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.get("/api/insights")
def get_insights():
    return V.insights(S.mining_dir)


# ------------------------------------------------------------------ teach the model

class SpansReq(BaseModel):
    mode: str = "spans"                 # "spans" | "sheet" | "lines"
    columns: list[str] = []
    rows: list[dict] = []
    file_name: str | None = None
    labels: dict[str, list[int]] | None = None   # mode "lines": 0/1 per transcript line, per theory (review)
    source: str | None = None


def _labels(r, req):
    """Server-side codes for the lesson (never trusts codes computed in the browser)."""
    df = V.prepared(r["res"][0])
    if req.mode == "lines":
        lab = req.labels or {}
        if set(lab) != set(C.LABELS) or any(len(v) != len(df) for v in lab.values()):
            raise HTTPException(422, f"the review codes must give 0/1 for every one of the {len(df)} lines and "
                                     "all three theories")
        if any(x not in (0, 1) for v in lab.values() for x in v):
            raise HTTPException(422, "the review codes must be 0 or 1")
        return pd.DataFrame({k: lab[k] for k in C.LABELS}, index=df.index), req.source or "review in the dashboard", None
    if req.mode == "sheet":
        if not V.has_truth(df):
            raise HTTPException(422, "this result has no codes from a coding sheet")
        return df[C.LABELS].fillna(0).astype(int), "uploaded coding sheet", None
    T = pd.DataFrame(req.rows, columns=req.columns or None)
    try:
        spans = XT.normalise_spans(T)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if not len(spans):
        raise HTTPException(422, "Add at least one stretch.")
    off = float(r["res"][3].get("offset", r["offset"]))
    labels = XT.spans_to_labels(df, spans, off)
    src = f"time spans ({len(spans)} rows)" + (f", file {req.file_name}" if req.file_name else "")
    return labels, src, len(spans)


@app.post("/api/teach/parse")
def parse_spans(file: UploadFile = File(...)):
    """Uploaded spans file -> its columns and rows (cells as text/numbers), shown in the editor as they are."""
    name = file.filename or ""
    raw = file.file.read()
    try:
        T = pd.read_excel(io.BytesIO(raw)) if name.lower().endswith("xlsx") else pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"cannot read {name}: {e}") from e

    def cell(v):
        if v is None or (isinstance(v, float) and v != v):
            return ""
        if hasattr(v, "isoformat"):
            return v.isoformat()
        if hasattr(v, "item"):
            return v.item()
        return v

    return dict(file_name=name, columns=[str(c) for c in T.columns],
                rows=[{str(c): cell(v) for c, v in zip(T.columns, row)} for row in T.itertuples(index=False)])


@app.get("/api/results/{rid}/teach/predicted-spans")
def predicted_spans(rid: str):
    r = _result(rid)
    return V.prediction_spans(r["res"][0], float(r["res"][3].get("offset", r["offset"])))


@app.post("/api/results/{rid}/teach/preview")
def teach_preview(rid: str, req: SpansReq):
    r = _result(rid)
    labels, src, n = _labels(r, req)
    return dict(source=src, spans=n, codes=V.labels_summary(r["res"][0], labels))


@app.post("/api/results/{rid}/teach/add")
def teach_add(rid: str, req: SpansReq):
    r = _result(rid)
    if r["cv_episode"] is not None:
        raise HTTPException(409, "the 48 coded episodes are already in the training data")
    labels, src, _ = _labels(r, req)
    df, _, _, info = r["res"]
    try:
        meta = XT.save_lesson(r["video"], df, info, labels.reset_index(drop=True), src)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return dict(video_name=meta["video_name"], lines=meta["lines"],
                before_learning=V.agreement_rows(meta["before_learning"]))


@app.get("/api/lessons")
def lessons():
    used = {}
    if (C.FINAL_DIR / C.LABELS[0] / "bundle.json").exists():
        used = {lab: infer.load_bundle(lab).get("extra_lesson_keys", []) for lab in C.LABELS}
    out = []
    for m in XT.list_lessons():
        out.append(dict(key=m["key"], video_name=m["video_name"], added=m["added"].replace("T", " "),
                        lines=m["lines"], label_source=m["label_source"],
                        in_model=m["key"] in used.get(C.LABELS[0], []),
                        before_learning=V.agreement_rows(m["before_learning"])))
    return out


@app.delete("/api/lessons/{key}")
def remove_lesson(key: str):
    if not key.isalnum():
        raise HTTPException(422, "bad lesson key")
    XT.remove_lesson(key)
    return dict(ok=True)


@app.post("/api/retrain")
def retrain():
    if S.demo:
        raise HTTPException(403, "Retraining is switched off in the synthetic demo: it would refit the models on "
                                 "this machine's work/ folder.")

    def work(job):
        draft = False
        try:
            draft = any(infer.load_bundle(lab).get("rules_status") == "draft" for lab in C.LABELS)
        except Exception:  # noqa: BLE001 - no final models yet: 17 reports that itself
            pass
        cmd = [sys.executable, str(ROOT / "scripts" / "17_train_final.py")] + (["--allow-draft"] if draft else [])
        job.emit("log", msg="$ " + " ".join(cmd[1:]))
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            job.emit("log", msg=line.rstrip("\n"))
        code = p.wait()
        if code == 0:
            job.emit("done", result=None)
        else:
            job.emit("error", message=f"Retraining failed (exit {code}).", trace=None)

    return dict(job=_start("retrain", work).id)


def mount_web():
    if WEB_DIST.exists():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    else:
        @app.get("/")
        def no_build():
            return Response("The web page is not built: cd dashboard/web && npm install && npm run build",
                            media_type="text/plain")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--demo", action="store_true", help="synthetic lesson only; never reads or writes work/ data")
    ap.add_argument("--view-only", action="store_true",
                    help="public site: open and browse lessons only; uploads, runs, saves and retraining are refused")
    a = ap.parse_args(argv)
    S.view_only = a.view_only
    if a.demo:
        import demo
        demo.install(S)
    mount_web()
    import uvicorn
    print(f"LT dashboard: http://{a.host}:{a.port}" + ("   (SYNTHETIC DEMO)" if a.demo else "")
          + ("   (VIEW ONLY)" if a.view_only else ""))
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
