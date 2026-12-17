import { useCallback, useEffect, useRef, useState } from "react";
import { api, follow, type SpansBody } from "../api";
import { pct } from "../fmt";
import { LABS, NAME, SHORT, type Agreement, type Lesson, type PerLab, type Result } from "../types";
import { useViewOnly } from "../viewOnly";
import { COLOR, CheckIcon, ErrorBox, Swatch } from "./ui";

const THEORY_OPTS = LABS.map((l) => NAME[l]);
const COMBOS = [...THEORY_OPTS, ...THEORY_OPTS.flatMap((a, i) => THEORY_OPTS.slice(i + 1).map((b) => `${a} + ${b}`))];
const STD_COLS = ["Start", "End", "Theory"];
type Cell = string | number;
const blank = (cols: string[]) => Object.fromEntries(cols.map((c) => [c, ""])) as Record<string, Cell>;
type Preview = Awaited<ReturnType<typeof api.preview>>;

export function AgreementTable({ before }: { before: PerLab<Agreement> }) {
  return (
    <table className="tbl">
      <thead>
        <tr>
          <th>Theory</th>
          <th className="r">Lines coded</th>
          <th className="r">Lines predicted</th>
          <th className="r">F1</th>
          <th className="r">Kappa</th>
        </tr>
      </thead>
      <tbody>
        {LABS.map((l) => (
          <tr key={l}>
            <td>
              <span className="theory" style={{ fontWeight: 450 }}>
                <Swatch c={COLOR[l]} /> {NAME[l]}
              </span>
            </td>
            <td className="r num">{before[l].positives}</td>
            <td className="r num">{before[l].predicted}</td>
            <td className="r num">{before[l].F1?.toFixed(2) ?? "n/a"}</td>
            <td className="r num">{before[l].kappa?.toFixed(2) ?? "n/a"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** preview of the codes a body gives, the coverage confirmation, and Add. Shared by Review and the span editor. */
export function CodesPanel({ res, body, emptyNote }: { res: Result; body: SpansBody | null; emptyNote: string }) {
  const [preview, setPreview] = useState<Preview | null>(null);
  const [pvErr, setPvErr] = useState<string | null>(null);
  const [ok, setOk] = useState(false);
  const [adding, setAdding] = useState(false);
  const [added, setAdded] = useState<Awaited<ReturnType<typeof api.addLesson>> | null>(null);
  const [addErr, setAddErr] = useState<string | null>(null);
  const key = JSON.stringify(body);
  useEffect(() => {
    setOk(false);
    setAdded(null);
    if (!body) {
      setPreview(null);
      setPvErr(null);
      return;
    }
    const h = setTimeout(() => {
      api.preview(res.id, body).then(
        (p) => {
          setPreview(p);
          setPvErr(null);
        },
        (e) => {
          setPreview(null);
          setPvErr(e.message);
        },
      );
    }, 300);
    return () => clearTimeout(h);
  }, [res.id, key]); // eslint-disable-line react-hooks/exhaustive-deps

  async function add() {
    if (!body) return;
    setAdding(true);
    setAddErr(null);
    try {
      setAdded(await api.addLesson(res.id, body));
      window.dispatchEvent(new Event("lessons-changed"));
    } catch (e: any) {
      setAddErr(e.message);
    } finally {
      setAdding(false);
    }
  }

  if (!body) return <p className="note">{emptyNote}</p>;
  return (
    <div className="stack" style={{ gap: 14 }}>
      {pvErr && <ErrorBox message={pvErr} title="These codes cannot be used yet" />}
      {!preview && !pvErr && <div className="sk" style={{ height: 120 }} aria-label="Working out the codes" />}
      {preview && (
        <>
          <span className="muted small">{preview.source}</span>
          <table className="tbl">
            <thead>
              <tr>
                <th>Theory</th>
                <th className="r">Lines</th>
                <th className="r">Share of time</th>
              </tr>
            </thead>
            <tbody>
              {LABS.map((l) => (
                <tr key={l}>
                  <td>
                    <span className="theory" style={{ fontWeight: 450 }}>
                      <Swatch c={COLOR[l]} /> {NAME[l]}
                    </span>
                  </td>
                  <td className="r num">{preview.codes[l].lines}</td>
                  <td className="r num">{pct(preview.codes[l].pct_time, 1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <label className="check">
            <input type="checkbox" checked={ok} onChange={(e) => setOk(e.target.checked)} />
            <span>These codes cover the whole lesson, and everything else means the theory is absent.</span>
          </label>
          <button className="btn primary wide" disabled={!ok || adding} onClick={add}>
            {adding ? "Adding the lesson" : "Add this lesson to the training data"}
          </button>
        </>
      )}
      {addErr && <ErrorBox message={addErr} title="The lesson was not added to the training data" />}
      {added && (
        <div className="stack" style={{ gap: 10 }}>
          <div className="ok-line">
            <CheckIcon /> Added {added.video_name} ({added.lines} lines). Retrain to learn from it.
          </div>
          <p className="note">How the current model did on this lesson before learning it:</p>
          <AgreementTable before={added.before_learning} />
        </div>
      )}
    </div>
  );
}

/** the original time-span editor (advanced): spans typed or uploaded, or the uploaded coding sheet */
export function SpanEditor({ res }: { res: Result }) {
  const [mode, setMode] = useState<"spans" | "sheet">("spans");
  const [ed, setEd] = useState<{ columns: string[]; rows: Record<string, Cell>[]; fileName: string | null }>({ columns: STD_COLS, rows: [blank(STD_COLS)], fileName: null });
  const [edErr, setEdErr] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const setCell = (r: number, c: string, v: Cell) => setEd((e) => ({ ...e, rows: e.rows.map((row, i) => (i === r ? { ...row, [c]: v } : row)) }));
  const empty = mode === "spans" && ed.rows.every((r) => Object.values(r).every((v) => String(v ?? "").trim() === ""));
  const body: SpansBody | null = empty ? null : { mode, columns: ed.columns, rows: ed.rows, file_name: ed.fileName };
  const theorySelect = ed.columns.includes("Theory") && !ed.fileName; // uploaded files keep free text

  async function fromPredictions() {
    setEdErr(null);
    try {
      const rows = await api.predictedSpans(res.id);
      setEd({ columns: STD_COLS, rows: rows.length ? rows : [blank(STD_COLS)], fileName: null });
    } catch (e: any) {
      setEdErr(e.message);
    }
  }
  async function onFile(f: File | undefined) {
    if (!f) return;
    setEdErr(null);
    try {
      const p = await api.parseSpans(f);
      setEd({ columns: p.columns, rows: p.rows as Record<string, Cell>[], fileName: p.file_name });
    } catch (e: any) {
      setEdErr(e.message);
    } finally {
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  return (
    <div className="grid-75">
      <div className="stack" style={{ gap: 14 }}>
        {res.has_truth && (
          <div className="seg" role="group" aria-label="Where the codes come from">
            <button aria-pressed={mode === "spans"} onClick={() => setMode("spans")}>
              Time spans
            </button>
            <button aria-pressed={mode === "sheet"} onClick={() => setMode("sheet")}>
              The uploaded coding sheet
            </button>
          </div>
        )}
        {mode === "sheet" ? (
          <p className="note">The codes come from the coding sheet uploaded with this lesson, one per transcript line.</p>
        ) : (
          <>
            <p className="note">
              Enter every stretch where a theory occurs, in video time as shown in the player (mm:ss or h:mm:ss), one row
              per stretch. A stretch with two theories at once can be one row such as "Behaviourism + Constructivism", or
              two rows. Time outside every stretch counts as the theory being absent, so cover the whole lesson. Every line
              whose midpoint falls in a stretch gets that code, students' short answers included, because the activity is
              the unit.
            </p>
            <details className="more">
              <summary>See an example</summary>
              <table className="ex">
                <tbody>
                  {[
                    ["0:00", "6:30", "Behaviourism"],
                    ["6:30", "21:00", "Cognitivism"],
                    ["21:00", "34:15", "Constructivism"],
                    ["21:00", "28:00", "Behaviourism"],
                  ].map((r) => (
                    <tr key={r.join()}>
                      {r.map((c, k) => (
                        <td key={k}>{c}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note" style={{ marginTop: 8 }}>
                These rows mean 0:00 to 6:30 behaviourism, 6:30 to 21:00 cognitivism, 21:00 to 34:15 group work
                (constructivism), with the teacher also organising groups (behaviourism) until 28:00. A CSV or XLSX file
                with the same columns works too, or one with Start, End, Behaviourism, Cognitivism and Constructivism as 0/1
                columns.
              </p>
            </details>
            <div className="rowflex">
              <button className="btn sm" onClick={fromPredictions}>
                Start from the model's predictions
              </button>
              <label className="btn sm">
                Upload spans (.csv or .xlsx)
                <input ref={fileRef} type="file" accept=".csv,.xlsx" hidden onChange={(e) => onFile(e.target.files?.[0])} />
              </label>
              {ed.fileName && <span className="muted small">from {ed.fileName}</span>}
            </div>
            {edErr && <ErrorBox message={edErr} title="The spans could not be loaded" />}
            <table className="ed">
              <thead>
                <tr>
                  {ed.columns.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                  <th />
                </tr>
              </thead>
              <tbody>
                {ed.rows.map((row, r) => (
                  <tr key={r}>
                    {ed.columns.map((c) => (
                      <td key={c}>
                        {c === "Theory" && theorySelect ? (
                          <select className="input" value={String(row[c] ?? "")} onChange={(e) => setCell(r, c, e.target.value)} aria-label={`row ${r + 1} theory`}>
                            <option value="">Choose a theory</option>
                            {COMBOS.map((o) => (
                              <option key={o}>{o}</option>
                            ))}
                          </select>
                        ) : (
                          <input className="input" value={String(row[c] ?? "")} placeholder={c === "Start" || c === "End" ? "mm:ss" : ""} onChange={(e) => setCell(r, c, e.target.value)} aria-label={`row ${r + 1} ${c}`} />
                        )}
                      </td>
                    ))}
                    <td>
                      <button className="btn ghost sm" onClick={() => setEd((e) => ({ ...e, rows: e.rows.filter((_, i) => i !== r) }))} aria-label={`delete row ${r + 1}`}>
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div>
              <button className="btn sm" onClick={() => setEd((e) => ({ ...e, rows: [...e.rows, blank(e.columns)] }))}>
                Add a row
              </button>
            </div>
          </>
        )}
      </div>
      <CodesPanel res={res} body={body} emptyNote="Add at least one stretch to see how many lines each theory gets." />
    </div>
  );
}

export function AddedLessons() {
  const viewOnly = useViewOnly();
  const [lessons, setLessons] = useState<Lesson[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const [state, setState] = useState<"idle" | "running" | "ok" | "fail">("idle");
  const [failMsg, setFailMsg] = useState<string | null>(null);
  const load = useCallback(() => api.lessons().then(setLessons, (e) => setErr(e.message)), []);
  useEffect(() => {
    load();
    const h = () => load();
    window.addEventListener("lessons-changed", h);
    return () => window.removeEventListener("lessons-changed", h);
  }, [load]);

  async function remove(l: Lesson) {
    if (!window.confirm(`Remove ${l.video_name} from the added lessons? The models keep it until the next retrain.`)) return;
    try {
      await api.removeLesson(l.key);
      load();
    } catch (e: any) {
      setErr(e.message);
    }
  }
  async function retrain() {
    setLog([]);
    setFailMsg(null);
    setState("running");
    try {
      const { job } = await api.retrain();
      follow(job, (e) => {
        if (e.type === "log") setLog((x) => [...x, e.msg]);
        if (e.type === "done") {
          setState("ok");
          load();
        }
        if (e.type === "error") {
          setState("fail");
          setFailMsg(e.message);
        }
      });
    } catch (e: any) {
      setState("fail");
      setFailMsg(e.message);
    }
  }
  const pending = lessons?.filter((l) => !l.in_model).length ?? 0;

  return (
    <section className="tile" aria-label="Added lessons">
      <div className="tile-head">
        <h2>Lessons added to the training data</h2>
        {!viewOnly && <button className="btn primary sm" disabled={state === "running"} onClick={retrain} title="Runs scripts/17_train_final.py: video model, fusion and smoothing on the 48 episodes plus the added lessons">
          {state === "running" ? "Retraining on the CPU" : "Retrain the dashboard models"}
        </button>}
      </div>
      <div className="panel stack" style={{ gap: 14 }}>
        {err && <ErrorBox message={err} title="The added lessons could not be listed" />}
        {lessons && !lessons.length && <p className="note">No lessons have been added yet. Lessons you add appear here.</p>}
        {lessons && lessons.length > 0 && (
          <div style={{ overflowX: "auto" }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Video</th>
                  <th>Added</th>
                  <th className="r">Lines</th>
                  <th>Codes from</th>
                  <th>Models</th>
                  {LABS.map((l) => (
                    <th key={l} className="r" title="Lines coded, and agreement (kappa) before the model learned this lesson">
                      {SHORT[l]} coded / kappa
                    </th>
                  ))}
                  <th />
                </tr>
              </thead>
              <tbody>
                {lessons.map((m) => (
                  <tr key={m.key}>
                    <td className="vname">{m.video_name}</td>
                    <td className="muted num small">{m.added}</td>
                    <td className="r num">{m.lines}</td>
                    <td>{m.label_source}</td>
                    <td>{m.in_model ? <span className="status ok">In the models</span> : <span className="status warn">Needs a retrain</span>}</td>
                    {LABS.map((l) => (
                      <td key={l} className="r num">
                        {m.before_learning[l].positives} / {m.before_learning[l].kappa?.toFixed(2) ?? "n/a"}
                      </td>
                    ))}
                    <td className="r">
                      {!viewOnly && <button className="btn ghost sm" onClick={() => remove(m)}>
                        Remove
                      </button>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {state === "ok" && (
          <div className="ok-line">
            <CheckIcon /> The dashboard models are retrained. Run the lesson again to see it with the new models.
          </div>
        )}
        {state === "fail" && failMsg && <ErrorBox message={failMsg} title="Retraining did not finish" />}
        {log.length > 0 && <pre className="console">{log.slice(-400).join("\n")}</pre>}
      </div>
      <div className="tile-foot">
        <span>
          Retrain refits the video model, the text+video fusion and the smoothing on the 48 coded episodes plus every added
          lesson (CPU, about a minute). The text model (LoRA) is not retrained here, because that is a multi-day GPU job.
          Added lessons never enter the cross-validated evaluation of the 48 episodes. Kappa is the agreement with your codes
          before the model learned the lesson.
        </span>
        <b>{pending > 0 ? `${pending} waiting` : ""}</b>
      </div>
    </section>
  );
}
