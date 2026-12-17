import { useCallback, useEffect, useMemo, useState } from "react";
import type { SpansBody } from "../api";
import { mmss, p2 } from "../fmt";
import { useStore, type Decision } from "../store";
import { LABS, NAME, type Lab, type Result, type ReviewItem } from "../types";
import { LessonActions, PageHead } from "./Frame";
import { TheoryLabels, VideoPlayer, useLessonKeys } from "./Lesson";
import { useViewOnly } from "../viewOnly";
import { AddedLessons, CodesPanel, SpanEditor } from "./Teach";
import { COLOR, CheckIcon, Icon, Swatch } from "./ui";

const KIND: Record<ReviewItem["kind"], string> = {
  borderline: "Borderline",
  brief: "Brief change",
  disagree: "Differs from the coder",
};

function labsText(labs: Lab[]) {
  return labs.length ? labs.map((l) => NAME[l].toLowerCase()).join(" and ") : "no theory";
}

interface Choice {
  label: string;
  d: Decision;
}

function choicesFor(res: Result, it: ReviewItem): { question: string; detail: string; choices: Choice[] } {
  const a = res.activities[it.activity];
  if (it.kind === "borderline") {
    const n = NAME[it.lab].toLowerCase();
    const without = a.labs.filter((l) => l !== it.lab);
    const withIt = LABS.filter((l) => a.labs.includes(l) || l === it.lab);
    return it.predicted
      ? {
          question: `Is this activity ${n}?`,
          detail: `The model says ${n}, but only just: ${Math.round(it.share * 100)}% of its lines are within ${res.rules.border} of the threshold.`,
          choices: [
            { label: `Yes, it is ${n}`, d: { kind: "keep" } },
            { label: `No, it is not ${n}`, d: { kind: "set", labs: without } },
          ],
        }
      : {
          question: `Is this activity ${n} after all?`,
          detail: `The model almost says ${n}: ${Math.round(it.share * 100)}% of its lines are within ${res.rules.border} of the threshold, but it stays below.`,
          choices: [
            { label: `No, it is not ${n}`, d: { kind: "keep" } },
            { label: `Yes, it is ${n}`, d: { kind: "set", labs: withIt } },
          ],
        };
  }
  if (it.kind === "brief") {
    return {
      question: `Does the lesson really switch to ${labsText(it.labs)} here?`,
      detail: `For ${mmss(it.end - it.start)} the model switches from ${labsText(a.labs)} to ${labsText(it.labs)}, then back.`,
      choices: [
        { label: "Yes, keep the switch", d: { kind: "keep" } },
        { label: "No, it is the same activity", d: { kind: "surround" } },
      ],
    };
  }
  return {
    question: `Who is right about ${labsText(it.labs)} in this activity?`,
    detail: "The model and the coder disagree on more than a fifth of its lines. Your note is saved with the review notes; coded episodes are not retrained.",
    choices: [
      { label: "The model", d: { kind: "note", value: "model" } },
      { label: "The coder", d: { kind: "note", value: "coder" } },
      { label: "Not sure", d: { kind: "note", value: "unsure" } },
    ],
  };
}

function describe(d: Decision | undefined) {
  if (!d) return "";
  if (d.kind === "keep") return "Model kept";
  if (d.kind === "surround") return "Same activity";
  if (d.kind === "set") return d.labs.length ? `Set to ${d.labs.map((l) => NAME[l]).join(" + ")}` : "Set to no theory";
  return d.value === "model" ? "Model is right" : d.value === "coder" ? "Coder is right" : "Not sure";
}

/** per-line codes: the predictions, changed where the reviewer said so */
export function reviewedLabels(res: Result, decisions: Record<string, Decision>) {
  const labels = Object.fromEntries(LABS.map((l) => [l, res.lines.map((x) => x.pred[l])])) as Record<Lab, number[]>;
  let changes = 0;
  for (const it of res.review) {
    const d = decisions[it.id];
    if (d?.kind !== "surround" || it.kind !== "brief") continue;
    const a = res.activities[it.activity];
    res.lines.forEach((x, i) => {
      if (x.start >= it.start && x.start <= it.end) LABS.forEach((l) => (labels[l][i] = a.labs.includes(l) ? 1 : 0));
    });
    changes++;
  }
  for (const it of res.review) {
    const d = decisions[it.id];
    if (d?.kind !== "set") continue;
    const a = res.activities[it.activity];
    for (let i = a.i0; i <= a.i1; i++) LABS.forEach((l) => (labels[l][i] = d.labs.includes(l) ? 1 : 0));
    changes++;
  }
  return { labels, changes };
}

function notesCsv(res: Result, decisions: Record<string, Decision>) {
  const rows = [["item", "kind", "start", "end", "theories", "decision"]];
  res.review.forEach((it, k) => {
    const labs = it.kind === "borderline" ? [it.lab] : it.labs;
    rows.push([String(k + 1), KIND[it.kind], mmss(it.start), mmss(it.end), labs.map((l) => NAME[l]).join(" + "), describe(decisions[it.id]) || "not checked"]);
  });
  return rows.map((r) => r.map((c) => `"${c.replace(/"/g, '""')}"`).join(",")).join("\n");
}

export function ReviewPage({ res }: { res: Result }) {
  const { seek, t, decisions, decide, clearDecisions, setPage, togglePlay } = useStore();
  const viewOnly = useViewOnly();
  const items = res.review;
  const firstOpen = items.findIndex((i) => !decisions[i.id]);
  const [cur, setCur] = useState(Math.max(firstOpen, 0));
  const [picking, setPicking] = useState<Lab[] | null>(null);
  const [useNow, setUseNow] = useState(false);
  const it = items[cur];
  const done = items.filter((i) => decisions[i.id]).length;
  const q = it ? choicesFor(res, it) : null;

  const go = useCallback(
    (k: number) => {
      const n = items[k];
      if (!n) return;
      setCur(k);
      setPicking(null);
      seek(n.start);
    },
    [items, seek],
  );
  useEffect(() => {
    if (it) seek(it.start);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const choose = useCallback(
    (d: Decision) => {
      if (!it) return;
      decide(it.id, d);
      setPicking(null);
      const next = items.findIndex((x, k) => k > cur && !decisions[x.id]);
      if (next >= 0) go(next);
    },
    [it, items, cur, decisions, decide, go],
  );

  const keys = useCallback(
    (e: KeyboardEvent) => {
      if (!q) return false;
      const n = Number(e.key);
      if (n >= 1 && n <= q.choices.length) {
        choose(q.choices[n - 1].d);
        return true;
      }
      if (e.key === "n") {
        go(Math.min(cur + 1, items.length - 1));
        return true;
      }
      if (e.key === "p") {
        go(Math.max(cur - 1, 0));
        return true;
      }
      if (e.key === "r" && it) {
        seek(it.start);
        return true;
      }
      return false;
    },
    [q, choose, go, cur, items.length, it, seek],
  );
  useLessonKeys(res, keys);

  const { labels, changes } = useMemo(() => reviewedLabels(res, decisions), [res, decisions]);
  const ready = res.can_teach && (useNow || (items.length > 0 && done === items.length) || items.length === 0);
  const body: SpansBody | null = ready
    ? { mode: "lines", columns: [], rows: [], file_name: null, labels, source: `review in the dashboard (${done} of ${items.length} checked, ${changes} changed)` }
    : null;

  function downloadNotes() {
    const blob = new Blob([notesCsv(res, decisions)], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${res.video_name.replace(/\.[^.]+$/, "")}_review_notes.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  const act = it ? res.activities[it.activity] : null;
  const clipLines = it ? res.lines.filter((l) => l.start >= it.start - 0.01 && l.start <= it.end) : [];

  return (
    <>
      <PageHead
        crumb={res.cv_episode != null ? `Coded episode ${res.cv_episode}: checking the model against the coder` : "Check the model, then teach it"}
        title={`Review: ${res.video_name}`}
        stats={
          <div className="stats">
            <span>
              <b>{done}</b> of {items.length} checked
            </span>
            {res.can_teach && (
              <span>
                <b>{changes}</b> {changes === 1 ? "change" : "changes"} to the model's codes
              </span>
            )}
          </div>
        }
      >
        <LessonActions
          res={res}
          extra={
            <button className="btn" onClick={downloadNotes} disabled={!items.length}>
              <Icon name="download" size={16} />
              Review notes (.csv)
            </button>
          }
        />
      </PageHead>

      {items.length === 0 ? (
        <section className="tile">
          <div className="panel stack" style={{ gap: 8 }}>
            <h3 style={{ fontSize: 15, fontWeight: 600 }}>Nothing needs a second look in this lesson</h3>
            <p className="note">
              No activity is borderline, no brief change was folded away{res.has_truth ? ", and the model matches the coder everywhere" : ""}.
              {res.can_teach ? " You can still add the lesson to the training data below." : ""}
            </p>
          </div>
        </section>
      ) : (
        <div className="rv">
          <section className="tile queue" aria-label="Items to check">
            <div className="tile-head">
              <h2>To check</h2>
              {done > 0 && (
                <button className="btn ghost sm" onClick={() => window.confirm("Clear every answer for this lesson?") && clearDecisions()}>
                  Start over
                </button>
              )}
            </div>
            <div className="progress-line" aria-hidden>
              <i style={{ width: `${(done / items.length) * 100}%` }} />
            </div>
            <div className="panel">
              {items.map((x, k) => {
                const d = decisions[x.id];
                return (
                  <button key={x.id} className="qitem" aria-current={k === cur ? "true" : undefined} onClick={() => go(k)}>
                    <span className={`qdot${d ? " done" : ""}`}>{d && <CheckIcon size={10} />}</span>
                    <span>
                      <span className="rowflex" style={{ gap: 6 }}>
                        <b style={{ fontWeight: 550 }}>{KIND[x.kind]}</b>
                        {x.kind === "borderline" && (
                          <span className="theory" style={{ fontWeight: 450 }}>
                            <Swatch c={COLOR[x.lab]} size={8} /> {NAME[x.lab]}
                          </span>
                        )}
                      </span>
                      <span className="muted small">{d ? describe(d) : x.kind === "borderline" ? (x.predicted ? "predicted, only just" : "almost predicted") : x.kind === "brief" ? `to ${labsText(x.labs)}` : labsText(x.labs)}</span>
                    </span>
                    <span className="when">{mmss(x.start)}</span>
                  </button>
                );
              })}
            </div>
          </section>

          <div className="stack" style={{ gap: 16 }}>
            <div className="grid-75" style={{ alignItems: "stretch" }}>
              <section className="tile" aria-label="Clip">
                <div className="tile-head">
                  <h2>
                    {mmss(it.start)} to {mmss(it.end)}
                  </h2>
                  <div className="rowflex" style={{ gap: 6 }}>
                    <button className="btn sm" onClick={() => seek(it.start)} title="R">
                      <Icon name="play" size={14} />
                      Play from the start <kbd>R</kbd>
                    </button>
                    <button className="btn sm" onClick={togglePlay} title="Space">
                      Play or pause <kbd>Space</kbd>
                    </button>
                  </div>
                </div>
                <div className="panel video-panel">
                  <VideoPlayer res={res} overlay={false} />
                </div>
                <div className="tile-foot">
                  <span>
                    Activity {it.activity + 1}: <TheoryLabels labs={act!.labs} />
                  </span>
                  <b>{mmss(Math.max(t, 0))}</b>
                </div>
              </section>

              <section className="tile dark" aria-label="Your answer">
                <div className="tile-head">
                  <h2>
                    Item {cur + 1} of {items.length}
                  </h2>
                  <span className="muted small">{KIND[it.kind]}</span>
                </div>
                <div className="panel decide">
                  <h3>{q!.question}</h3>
                  <p className="note">{q!.detail}</p>
                  <div className="choices">
                    {q!.choices.map((c, k) => (
                      <button key={c.label} className={`btn${k === 0 ? " primary" : ""}`} onClick={() => choose(c.d)}>
                        {c.label} <kbd>{k + 1}</kbd>
                      </button>
                    ))}
                    {it.kind !== "disagree" && res.can_teach && (
                      <button className="btn ghost" onClick={() => setPicking(picking ? null : [...act!.labs])}>
                        Choose the theories myself
                      </button>
                    )}
                  </div>
                  {picking && (
                    <div className="stack" style={{ gap: 10 }}>
                      <div className="toggle-labs">
                        {LABS.map((l) => (
                          <label key={l}>
                            <input type="checkbox" checked={picking.includes(l)} onChange={(e) => setPicking(e.target.checked ? [...picking, l] : picking.filter((x) => x !== l))} />
                            <Swatch c={COLOR[l]} /> {NAME[l]}
                          </label>
                        ))}
                      </div>
                      <div>
                        <button className="btn sm" onClick={() => choose({ kind: "set", labs: LABS.filter((l) => picking.includes(l)) })}>
                          Use these for the whole activity
                        </button>
                      </div>
                    </div>
                  )}
                  {decisions[it.id] && (
                    <p className="note">
                      Your answer: {describe(decisions[it.id])}.{" "}
                      <button className="btn ghost sm" onClick={() => decide(it.id, null)}>
                        Undo
                      </button>
                    </p>
                  )}
                </div>
                <div className="tile-foot">
                  <span>
                    <kbd>1</kbd> <kbd>2</kbd> answer, <kbd>N</kbd> <kbd>P</kbd> next or previous item
                  </span>
                </div>
              </section>
            </div>

            <section className="tile" aria-label="Evidence">
              <div className="tile-head">
                <h2>What the model saw in this stretch</h2>
                <button className="btn ghost sm" onClick={() => setPage("workspace")}>
                  Open in the lesson view
                </button>
              </div>
              <div className="panel grid-75" style={{ alignItems: "start" }}>
                <ul className="txlist" style={{ maxHeight: 280, overflowY: "auto" }}>
                  {clipLines.map((l) => (
                    <li key={l.i} onClick={() => seek(l.start)}>
                      <span className="t">{mmss(l.start)}</span>
                      <span>
                        <span className="who">{l.speaker}</span>
                        <br />
                        {l.text}
                      </span>
                      <span className="marks" title={LABS.map((x) => `${NAME[x]} ${p2(l.p[x])}`).join("\n")}>
                        {LABS.map((x) => (
                          <i key={x} style={l.pred[x] ? { background: COLOR[x] } : { boxShadow: "inset 0 0 0 1px var(--line-2)" }} />
                        ))}
                      </span>
                    </li>
                  ))}
                </ul>
                <div className="stack" style={{ gap: 12 }}>
                  <div className="sec">
                    <h3>Mean probability in the activity</h3>
                    {LABS.map((l) => (
                      <div key={l} className="rowflex" style={{ justifyContent: "space-between" }}>
                        <span className="theory" style={{ fontWeight: 450 }}>
                          <Swatch c={COLOR[l]} /> {NAME[l]}
                        </span>
                        <span className="num">
                          {p2(act!.theories[l].mean_p)} <span className="muted small">threshold {p2(res.thresholds[l])}</span>
                        </span>
                      </div>
                    ))}
                  </div>
                  {act!.cues.length > 0 && <p className="note">Rule cues: {act!.cues.map((c) => `"${c}"`).join(", ")}.</p>}
                  {act!.gestures.length > 0 && <p className="note">Gestures: {act!.gestures.map((g) => `${g.gesture.replace(/_/g, " ")} ${mmss(g.seconds)}`).join(", ")}.</p>}
                  {act!.human_labs && <p className="note">Coder: {labsText(act!.human_labs)}.</p>}
                </div>
              </div>
            </section>
          </div>
        </div>
      )}

      {res.can_teach ? (
        <section className="tile" aria-label="Codes for training">
          <div className="tile-head">
            <h2>Add this lesson to the training data</h2>
            {!ready && items.length > 0 && (
              <button className="btn sm" onClick={() => setUseNow(true)}>
                Use the codes as they are now
              </button>
            )}
          </div>
          <div className="panel grid-75">
            <div className="stack" style={{ gap: 10 }}>
              <p className="note">
                The codes are the model's predictions with your answers applied: "No" or your own theories change the whole
                activity, and "Same activity" removes a brief change. Every line of an activity gets its codes, students'
                short answers included, because the activity is the unit.
              </p>
              <details className="more">
                <summary>Advanced: type time spans or use the uploaded coding sheet instead</summary>
                <SpanEditor res={res} />
              </details>
            </div>
            <CodesPanel res={res} body={body} emptyNote={`Answer the ${items.length - done} remaining ${items.length - done === 1 ? "item" : "items"} first, or use the codes as they are now.`} />
          </div>
        </section>
      ) : (
        <section className="tile">
          <div className="panel note">
            {res.cv_episode != null
              ? "This is one of the 48 coded episodes, which are already in the training data, so your answers are kept as review notes only. Download them with Review notes (.csv)."
              : viewOnly
                ? "This is a view-only copy of the dashboard: your answers stay in this browser (download them with Review notes, .csv) and nothing is added to the training data."
                : "Adding to the training data needs a lesson processed with Run."}
          </div>
        </section>
      )}
      {!viewOnly && <AddedLessons />}
    </>
  );
}
