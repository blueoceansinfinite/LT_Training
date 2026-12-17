import { useEffect, useMemo, useState } from "react";
import { api, upload } from "../api";
import { useStore } from "../store";
import type { AppConfig, VideoItem, VideoStatus } from "../types";
import { useViewOnly } from "../viewOnly";
import { PageHead, RunProgress } from "./Frame";
import { ErrorBox, Icon } from "./ui";

const VIDEO_ACCEPT = ".mp4,.m4v,.mov,.mkv,.avi";

export function LessonsPage({ cfg }: { cfg: AppConfig | null }) {
  const { run, openLesson, loading, openError, current } = useStore();
  const viewOnly = useViewOnly();
  const [videos, setVideos] = useState<VideoItem[] | null>(null);
  const [status, setStatus] = useState<Record<string, VideoStatus>>({});
  const [listErr, setListErr] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState<VideoItem | null>(null);
  const [upFrac, setUpFrac] = useState<number | null>(null);
  const [upErr, setUpErr] = useState<string | null>(null);

  const load = () =>
    api.videos().then(
      (v) => {
        setVideos(v);
        api.videoStatus().then(setStatus, () => {});
      },
      (e) => setListErr(e.message),
    );
  useEffect(() => {
    load();
  }, []);
  useEffect(() => {
    if (!run.active) api.videoStatus().then(setStatus, () => {});
  }, [run.active]);

  const shown = useMemo(() => (videos ?? []).filter((v) => v.name.toLowerCase().includes(q.trim().toLowerCase())), [videos, q]);
  const processed = (v: VideoItem) => !!status[v.path]?.processed;

  async function onUpload(f: File | undefined) {
    if (!f) return;
    setUpErr(null);
    setUpFrac(0);
    try {
      const v = await upload<VideoItem>("/api/upload/video", f, setUpFrac);
      await load();
      setSel(v);
    } catch (e: any) {
      setUpErr(e.message);
    } finally {
      setUpFrac(null);
    }
  }

  return (
    <>
      <PageHead crumb={viewOnly ? "Open a lesson to browse its predictions" : "Open a lesson, or run a new one"} title="Lessons">
        <RunProgress />
        {!viewOnly && (
        <label className="btn primary">
          <Icon name="upload" size={16} />
          {upFrac != null ? `Uploading ${Math.round(upFrac * 100)}%` : "Upload a video"}
          <input type="file" accept={VIDEO_ACCEPT} hidden onChange={(e) => onUpload(e.target.files?.[0])} />
        </label>
        )}
      </PageHead>
      {openError && <ErrorBox title="The lesson could not be opened" message={openError} />}
      {upErr && <ErrorBox title="The video upload did not finish" message={upErr} />}
      <div className="lib">
        <section className="tile" aria-label="Videos">
          <div className="tile-head">
            <h2>Videos</h2>
            {(videos?.length ?? 0) > 8 && (
              <input className="input" style={{ width: 220, height: 32 }} placeholder="Filter by name" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter videos" />
            )}
          </div>
          <div className="panel">
            {listErr && <ErrorBox title="The video list could not be read" message={listErr} />}
            {!videos && !listErr && <div className="sk" style={{ height: 160 }} aria-label="Loading the video list" />}
            {videos && !videos.length && (
              <div className="stack" style={{ maxWidth: "56ch" }}>
                <h3 style={{ fontSize: 15, fontWeight: 600 }}>No videos found</h3>
                <p className="note">
                  The video folder <code>{cfg?.video_dir}</code> is empty or missing. Set <code>LT_VIDEO_DIR</code> in{" "}
                  <code>local.env</code>, or use Upload a video.
                </p>
              </div>
            )}
            {videos && videos.length > 0 && (
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Video</th>
                    <th>Kind</th>
                    <th>Status</th>
                    <th className="r" />
                  </tr>
                </thead>
                <tbody>
                  {shown.map((v) => {
                    const st = status[v.path];
                    const running = run.video === v.path && run.active;
                    const stopped = run.video === v.path && !run.active && !!run.error;
                    const isOpen = current?.video === v.path;
                    return (
                      <tr key={v.path} className={`pick${sel?.path === v.path ? " sel" : ""}`} onClick={() => setSel(v)}>
                        <td>
                          <span className="vname">{v.name}</span>
                          {v.uploaded && <span className="muted small"> uploaded</span>}
                        </td>
                        <td className="muted">{v.episode != null ? `Coded episode ${v.episode}` : "New lesson"}</td>
                        <td>
                          {running ? (
                            <span className="status run">Running {Math.round(run.frac * 100)}%</span>
                          ) : stopped ? (
                            <span className="status err">Run stopped</span>
                          ) : st == null ? (
                            <span className="muted small">checking</span>
                          ) : st.processed ? (
                            <span className="status ok">Processed {st.last_run?.slice(0, 10)}</span>
                          ) : v.episode != null ? (
                            <span className="status">Cross-validated view ready</span>
                          ) : (
                            <span className="status">Not run yet</span>
                          )}
                        </td>
                        <td className="r" onClick={(e) => e.stopPropagation()}>
                          {v.episode != null || processed(v) ? (
                            <button className="btn sm primary" disabled={loading} onClick={() => openLesson(v.path, v.episode != null)}>
                              {isOpen ? "Open again" : "Open"}
                            </button>
                          ) : viewOnly ? (
                            <span className="muted small">Not available</span>
                          ) : (
                            <button className="btn sm" disabled={run.active} onClick={() => setSel(v)}>
                              Set up a run
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
            {videos && videos.length > 0 && !shown.length && <p className="note">No video name matches the filter.</p>}
          </div>
          <div className="tile-foot">
            <span>Coded episodes open their cross-validated predictions. Other videos open once they have been run.</span>
            <b>{videos?.length ?? 0} videos</b>
          </div>
        </section>

        <aside className="lib-side">
          {sel ? (
            <RunSetup key={sel.path} v={sel} cfg={cfg} isProcessed={processed(sel)} />
          ) : (
            <section className="tile">
              <div className="tile-head">
                <h2>{viewOnly ? "View only" : "Run settings"}</h2>
              </div>
              <div className="panel note">
                {viewOnly
                  ? "This is a view-only copy of the dashboard. Open any coded episode or processed lesson to browse its predictions, transcript, timeline and review queue. Uploading and running new videos is switched off here."
                  : <>Select a video to see its settings. The first run of a new video extracts pose and gestures, which takes
                several minutes on the GPU. After that the result is saved, so the lesson opens in seconds.</>}
              </div>
            </section>
          )}
          {run.video && (run.active || run.error || run.log.length > 0) && <RunStatus />}
        </aside>
      </div>
    </>
  );
}

function RunSetup({ v, cfg, isProcessed }: { v: VideoItem; cfg: AppConfig | null; isProcessed: boolean }) {
  const { run, startRun, openLesson, loading, res } = useStore();
  const viewOnly = useViewOnly();
  const [sheet, setSheet] = useState<{ path: string; name: string } | null>(null);
  const [sheetErr, setSheetErr] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [offText, setOffText] = useState("0");
  const [teacher, setTeacher] = useState("");
  const [device, setDevice] = useState("cuda:0");
  const speakers = res?.video_name === v.name ? res.speakers : [];
  const suggestions = Array.from(new Set([...speakers, "Speaker1", "Speaker2", "Speaker1&2"]));
  const setOff = (x: number) => {
    const r = Math.round(x * 10) / 10;
    setOffset(r);
    setOffText(String(r));
  };
  async function onSheet(f: File | undefined) {
    if (!f) return;
    setSheetErr(null);
    try {
      setSheet(await upload<{ path: string; name: string }>("/api/upload/sheet", f, () => {}));
    } catch (e: any) {
      setSheetErr(e.message);
    }
  }
  const settings = (
    <div className="stack" style={{ gap: 16 }}>
      <div className="field">
        <span className="label">Coding sheet, if you have one</span>
        <div className="rowflex">
          <label className="btn sm">
            {sheet ? "Choose another sheet" : "Choose an .xlsx sheet"}
            <input type="file" accept=".xlsx" hidden onChange={(e) => onSheet(e.target.files?.[0])} />
          </label>
          {sheet && (
            <>
              <span className="small">{sheet.name}</span>
              <button className="btn ghost sm" onClick={() => setSheet(null)}>
                Remove
              </button>
            </>
          )}
        </div>
        <span className="note">Its transcript replaces automatic transcription, and its codes show as the coder's.</span>
        {sheetErr && <ErrorBox title="The coding sheet upload did not finish" message={sheetErr} />}
      </div>
      <div className="field">
        <label htmlFor="off">Audio/video offset, in seconds</label>
        <div className="stepper">
          <button className="btn" onClick={() => setOff(offset - 0.5)} aria-label="Half a second earlier">
            -
          </button>
          <input
            id="off"
            className="input"
            inputMode="decimal"
            value={offText}
            onChange={(e) => {
              setOffText(e.target.value);
              const x = Number(e.target.value);
              if (e.target.value.trim() !== "" && Number.isFinite(x)) setOffset(x);
            }}
          />
          <button className="btn" onClick={() => setOff(offset + 0.5)} aria-label="Half a second later">
            +
          </button>
        </div>
        <span className="note">A line at 60.0 s in the transcript plays at {(60 + offset).toFixed(1)} s in the video.</span>
      </div>
      <div className="field">
        <label htmlFor="teacher">Teacher's speaker label</label>
        <input id="teacher" className="input" list="speakers" placeholder={cfg?.default_teacher ?? "Speaker1"} value={teacher} onChange={(e) => setTeacher(e.target.value)} />
        <datalist id="speakers">
          {suggestions.map((s) => (
            <option key={s} value={s} />
          ))}
        </datalist>
        <details className="more">
          <summary>Which label is the teacher?</summary>
          <p className="note">
            With a coding sheet, <code>Speaker1</code> is the teacher, <code>Speaker2</code> a student and{" "}
            <code>Speaker1&amp;2</code> both together. Without one, speakers come from pyannote diarization, numbered by
            talk time, so <code>Speaker1</code> is whoever talks most (usually the teacher). Type the label exactly as in
            the Speaker column; case and spaces matter. Leave it empty for <code>Speaker1</code>.
          </p>
        </details>
      </div>
      <div className="field">
        <span className="label">Run on</span>
        <div className="seg" role="group" aria-label="Device">
          {(cfg?.devices ?? ["cuda:0", "cpu"]).map((d) => (
            <button key={d} aria-pressed={device === d} onClick={() => setDevice(d)}>
              {d === "cpu" ? "CPU" : `GPU (${d})`}
            </button>
          ))}
        </div>
      </div>
      <button
        className="btn primary wide"
        style={{ height: 40 }}
        disabled={run.active}
        onClick={() => startRun({ video: v.path, name: v.name, sheet: sheet?.path ?? null, offset, teacher: teacher.trim(), device, useCv: false })}
      >
        {run.active ? "Another run is going" : isProcessed ? "Run again with these settings" : "Run this lesson"}
      </button>
    </div>
  );
  return (
    <section className="tile" aria-label={v.name}>
      <div className="tile-head">
        <h2>{v.name}</h2>
      </div>
      <div className="panel stack" style={{ gap: 16 }}>
        {v.episode != null && (
          <div className="stack" style={{ gap: 10 }}>
            <p className="note">
              Coded training episode {v.episode}. The final models were trained on it, so their output here would look
              better than it is. The cross-validated predictions come from models that never saw it.
            </p>
            <button className="btn primary wide" disabled={loading} onClick={() => openLesson(v.path, true)}>
              Open the cross-validated predictions
            </button>
            {isProcessed && (
              <button className="btn wide" disabled={loading} onClick={() => openLesson(v.path, false)}>
                Open with the final models
              </button>
            )}
          </div>
        )}
        {v.episode == null && isProcessed && (
          <button className="btn primary wide" disabled={loading} onClick={() => openLesson(v.path, false)}>
            Open this lesson
          </button>
        )}
        {viewOnly ? (
          !(v.episode != null || isProcessed) && (
            <p className="note">This video has not been processed, and running new videos is switched off in this view-only copy.</p>
          )
        ) : v.episode != null || isProcessed ? (
          <details className="more">
            <summary>{v.episode != null ? "Run it with the final models instead" : "Run it again with different settings"}</summary>
            {settings}
          </details>
        ) : (
          settings
        )}
      </div>
    </section>
  );
}

function RunStatus() {
  const { run } = useStore();
  return (
    <section className="tile" aria-live="polite">
      <div className="tile-head">
        <h2>{run.error ? "The run stopped" : run.active ? "Running" : "Finished"}</h2>
        <span className="muted small">{Math.round(run.frac * 100)}%</span>
      </div>
      <div className="panel stack" style={{ gap: 12 }}>
        <div className="runbar" style={{ width: "100%", cursor: "default" }}>
          <span className="row">
            <span>{run.name}</span>
            <span className="muted">{run.msg}</span>
          </span>
          <span className="track">
            <i style={{ width: `${run.frac * 100}%`, background: run.error ? "var(--error)" : undefined }} />
          </span>
        </div>
        {run.error && <ErrorBox title="The run stopped before it finished" message={run.error.message} trace={run.error.trace} />}
        {run.log.length > 0 && (
          <details className="more" open={run.active}>
            <summary>Log, {run.log.length} lines</summary>
            <pre className="console">{run.log.slice(-200).join("\n")}</pre>
          </details>
        )}
      </div>
    </section>
  );
}
