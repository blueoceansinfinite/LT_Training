import { useEffect, useMemo, useRef, useState } from "react";
import { api, follow } from "../api";
import { lineAt, mmss, p2, parseCues } from "../fmt";
import { useStore } from "../store";
import { LABS, NAME, type Activity, type Lab, type Result } from "../types";
import { LessonActions, LessonStats, PageHead, openCount } from "./Frame";
import { SummaryBlock } from "./Summary";
import { Timeline } from "./Timeline";
import { COLOR, ErrorBox, Highlighted, PBar, Swatch } from "./ui";

/** The one video element on screen. It reports its time to the store and starts at the store's time. */
export function VideoPlayer({ res, overlay }: { res: Result; overlay: boolean }) {
  const { t, attachVideo, onVideoTime } = useStore();
  const tRef = useRef(t);
  tRef.current = t;
  const src = api.videoUrl(res.id, overlay);
  return (
    <video
      key={src}
      src={src}
      controls
      preload="metadata"
      ref={(el) => {
        attachVideo(el);
      }}
      onLoadedMetadata={(e) => {
        e.currentTarget.currentTime = Math.max(tRef.current + res.offset, 0);
      }}
      onTimeUpdate={(e) => onVideoTime(e.currentTarget.currentTime)}
      onSeeked={(e) => onVideoTime(e.currentTarget.currentTime)}
    />
  );
}

export function OverlayToggle({ res, overlay, setOverlay }: { res: Result; overlay: boolean; setOverlay: (v: boolean) => void }) {
  const [ready, setReady] = useState(res.overlay_ready);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => setReady(res.overlay_ready), [res]);
  async function turnOn(v: boolean) {
    setErr(null);
    if (!v || ready) return setOverlay(v);
    try {
      const { job } = await api.overlay(res.id);
      setBusy("Rendering the skeletons, once per lesson");
      follow(job, (e) => {
        if (e.type === "progress") setBusy(e.msg);
        if (e.type === "done") {
          setBusy(null);
          setReady(true);
          setOverlay(true);
        }
        if (e.type === "error") {
          setBusy(null);
          setErr(e.message);
        }
      });
    } catch (e: any) {
      setErr(e.message);
    }
  }
  return (
    <>
      <label className="switch" title={res.can_overlay ? "Skeletons, the teacher marker and active gestures, drawn at 2 frames per second" : "Only for lessons processed with Run, not for the cross-validated view"}>
        <input type="checkbox" checked={overlay} disabled={!res.can_overlay || !!busy} onChange={(e) => turnOn(e.target.checked)} />
        <span>{busy ?? "Pose skeletons"}</span>
      </label>
      {err && <ErrorBox message={err} title="The skeletons could not be rendered" />}
    </>
  );
}

/** the line at the playhead with its evidence ("This moment") */
export function NowLine({ res }: { res: Result }) {
  const { t, seek } = useStore();
  const i = lineAt(res.lines, t);
  if (i < 0) return <p className="note">The first transcript line starts at {mmss(res.lines[0]?.start ?? 0)}. Play the video or click the timeline.</p>;
  const l = res.lines[i];
  const cues = LABS.flatMap((lab) => parseCues(l.cues[lab]).map(([rid, w]) => ({ lab, rid, w })));
  const ges = l.gestures && l.gestures !== "no gesture active" ? l.gestures.split(" | cues: ")[0] : "";
  return (
    <section className="nowline" aria-label="Line at the playhead">
      <div className="meta">
        <span>
          {mmss(l.start)}, {l.speaker}
        </span>
        <span className="rowflex" style={{ gap: 2 }}>
          <button className="btn ghost sm" disabled={i === 0} onClick={() => seek(res.lines[i - 1].start)} title="Previous line (J)">
            Previous line
          </button>
          <button className="btn ghost sm" disabled={i >= res.lines.length - 1} onClick={() => seek(res.lines[i + 1].start)} title="Next line (K)">
            Next line
          </button>
        </span>
      </div>
      <p className="quote">
        <Highlighted text={l.text} spans={l.highlight} />
      </p>
      <div className="pbars">
        {LABS.map((lab) => (
          <div key={lab} className={`pbar${l.pred[lab] ? " on" : ""}`}>
            <span className="lbl">
              <Swatch c={COLOR[lab]} /> {NAME[lab]}
            </span>
            <PBar lab={lab} p={l.p[lab]} thr={l.thr[lab]} />
            <span className="val">{p2(l.p[lab])}</span>
          </div>
        ))}
      </div>
      <p className="note">Bold means predicted: the probability is at or above the threshold tick.</p>
      {l.human && (
        <p className="note">
          Coder:{" "}
          {LABS.filter((lab) => l.human![lab] === 1)
            .map((lab) => NAME[lab])
            .join(", ") || "none of the three theories"}
          .
        </p>
      )}
      {cues.length > 0 && <p className="note">Rule cues: {cues.map((c) => `${c.rid} "${c.w}"`).join(", ")}.</p>}
      {ges && <p className="note">Gestures around this line: {ges.replace(/_/g, " ")}.</p>}
    </section>
  );
}

export function activityAt(res: Result, t: number) {
  return res.activities.findIndex((a) => t >= a.start && t <= a.end + 0.01);
}

export function TheoryLabels({ labs }: { labs: Lab[] }) {
  if (!labs.length) return <span className="muted">No theory predicted</span>;
  return (
    <>
      {labs.map((l) => (
        <span key={l} className="theory">
          <Swatch c={COLOR[l]} /> {NAME[l]}
        </span>
      ))}
    </>
  );
}

function ActivityCard({ a, cur, onPick, truth }: { a: Activity; cur: boolean; onPick: () => void; truth: boolean }) {
  const borderline = LABS.filter((l) => a.theories[l].confidence === "borderline");
  return (
    <li>
      <button className="act" aria-current={cur ? "true" : undefined} onClick={onPick}>
        <span className="top">
          <span className="labs">
            <TheoryLabels labs={a.labs} />
          </span>
          <span className="when">
            {mmss(a.start)} to {mmss(a.end)}
          </span>
        </span>
        {a.cues.length > 0 && <span className="meta">Cues: {a.cues.map((c) => `"${c}"`).join(", ")}</span>}
        {a.gestures.length > 0 && (
          <span className="meta">Gestures: {a.gestures.slice(0, 3).map((g) => `${g.gesture.replace(/_/g, " ")} ${mmss(g.seconds)}`).join(", ")}</span>
        )}
        <span className="flags">
          {borderline.length > 0 && <span className="status warn">Borderline: {borderline.map((l) => NAME[l]).join(", ")}</span>}
          {a.brief.length > 0 && <span className="status">{a.brief.length === 1 ? "1 brief change" : `${a.brief.length} brief changes`}</span>}
          {truth && (a.matches ? <span className="status ok">Matches the coder</span> : <span className="status err">Differs from the coder</span>)}
        </span>
      </button>
    </li>
  );
}

function Activities({ res }: { res: Result }) {
  const { t, seek } = useStore();
  const cur = activityAt(res, t);
  return (
    <ul className="acts">
      {res.activities.map((a) => (
        <ActivityCard key={a.index} a={a} cur={a.index === cur} truth={res.has_truth} onPick={() => seek(a.start)} />
      ))}
      <li className="note" style={{ padding: "4px 2px" }}>
        An activity is a run of lines with the same predicted theories. Changes shorter than {res.rules.min_activity_sec} s are
        folded into the activity before them and counted as brief changes.
      </li>
    </ul>
  );
}

type TxFilter = "all" | Lab | "missed" | "extra";

function TranscriptList({ res }: { res: Result }) {
  const { t, seek } = useStore();
  const [q, setQ] = useState("");
  const [f, setF] = useState<TxFilter>("all");
  const [lab, setLab] = useState<Lab>("behaviourism");
  const [followVideo, setFollow] = useState(true);
  const cur = lineAt(res.lines, t);
  const curRef = useRef<HTMLLIElement | null>(null);
  const shown = useMemo(() => {
    const s = q.trim().toLowerCase();
    return res.lines.filter((l) => {
      if (f === "missed" && !(l.human?.[lab] === 1 && !l.pred[lab])) return false;
      if (f === "extra" && !(l.human?.[lab] === 0 && l.pred[lab])) return false;
      if (f !== "all" && f !== "missed" && f !== "extra" && !l.pred[f]) return false;
      return !s || l.text.toLowerCase().includes(s) || l.speaker.toLowerCase().includes(s) || l.rules.toLowerCase().includes(s);
    });
  }, [res, q, f, lab]);
  useEffect(() => {
    if (followVideo) curRef.current?.scrollIntoView({ block: "nearest" });
  }, [cur, followVideo]);
  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="rowflex" style={{ gap: 8 }}>
        <input className="input" style={{ flex: 1, minWidth: 140, height: 32 }} placeholder="Search text, speaker or rule id" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search the transcript" />
        <select className="input" style={{ width: "auto", height: 32 }} value={f} onChange={(e) => setF(e.target.value as TxFilter)} aria-label="Which lines">
          <option value="all">All lines</option>
          {LABS.map((l) => (
            <option key={l} value={l}>
              Predicted {NAME[l].toLowerCase()}
            </option>
          ))}
          {res.has_truth && <option value="missed">Coded, not predicted</option>}
          {res.has_truth && <option value="extra">Predicted, not coded</option>}
        </select>
        {(f === "missed" || f === "extra") && (
          <select className="input" style={{ width: "auto", height: 32 }} value={lab} onChange={(e) => setLab(e.target.value as Lab)} aria-label="Theory">
            {LABS.map((l) => (
              <option key={l} value={l}>
                {NAME[l]}
              </option>
            ))}
          </select>
        )}
      </div>
      <div className="rowflex" style={{ justifyContent: "space-between" }}>
        <span className="muted small">
          {shown.length} of {res.lines.length} lines. Squares: predicted{res.has_truth ? "; underneath, the coder" : ""}.
        </span>
        <label className="switch small">
          <input type="checkbox" checked={followVideo} onChange={(e) => setFollow(e.target.checked)} />
          <span>Follow the video</span>
        </label>
      </div>
      <ul className="txlist">
        {shown.map((l) => (
          <li key={l.i} ref={l.i === cur ? curRef : undefined} aria-current={l.i === cur ? "true" : undefined} onClick={() => seek(l.start)}>
            <span className="t">{mmss(l.start)}</span>
            <span>
              <span className="who">{l.speaker}</span>
              <br />
              <Highlighted text={l.text} spans={l.highlight} />
              {l.rules && <span className="muted small"> {l.rules}</span>}
            </span>
            <span>
              <span className="marks" title={LABS.map((x) => `${NAME[x]} ${p2(l.p[x])}${l.pred[x] ? " predicted" : ""}`).join("\n")}>
                {LABS.map((x) => (
                  <i key={x} style={l.pred[x] ? { background: COLOR[x] } : { boxShadow: "inset 0 0 0 1px var(--line-2)" }} />
                ))}
              </span>
              {l.human && (
                <span className="marks" title="Coder">
                  {LABS.map((x) => (
                    <i key={x} style={l.human![x] ? { background: COLOR[x], opacity: 0.55 } : { boxShadow: "inset 0 0 0 1px var(--line-2)" }} />
                  ))}
                </span>
              )}
            </span>
          </li>
        ))}
      </ul>
      {!shown.length && <p className="note">No line matches. Clear the search or choose All lines.</p>}
    </div>
  );
}

/** Space, J/K (lines), [ ] (activities) while a lesson is open; ignored while typing */
export function useLessonKeys(res: Result | null, extra?: (e: KeyboardEvent) => boolean) {
  const { t, seek, togglePlay } = useStore();
  const tRef = useRef(t);
  tRef.current = t;
  useEffect(() => {
    if (!res) return;
    const h = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) || el.isContentEditable) return;
      if (extra && extra(e)) return e.preventDefault();
      const now = tRef.current;
      const li = lineAt(res.lines, now);
      if (e.key === " " && el.tagName !== "BUTTON" && el.tagName !== "VIDEO") togglePlay();
      else if (e.key === "j") seek(res.lines[Math.max(li - 1, 0)]?.start ?? 0);
      else if (e.key === "k") seek(res.lines[Math.min(li + 1, res.lines.length - 1)]?.start ?? now);
      else if (e.key === "[" || e.key === "]") {
        const ai = activityAt(res, now);
        const next = e.key === "]" ? Math.min(ai + 1, res.activities.length - 1) : Math.max(ai - 1, 0);
        seek(res.activities[next]?.start ?? now);
      } else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [res, seek, togglePlay, extra]);
}

export function Workspace({ res }: { res: Result }) {
  const { t, seek, openDrawer, setPage, decisions } = useStore();
  const [overlay, setOverlay] = useState(false);
  const [tab, setTab] = useState<"activities" | "moment" | "transcript">("activities");
  useLessonKeys(res);
  const left = openCount(res, decisions);
  const ai = activityAt(res, t);
  return (
    <>
      <PageHead
        crumb={res.cv_episode != null ? `Coded episode ${res.cv_episode}, cross-validated predictions` : "New lesson, final models"}
        title={res.video_name}
        stats={<LessonStats res={res} />}
      >
        <LessonActions
          res={res}
          extra={
            <button className="btn primary" onClick={() => setPage("review")} disabled={!res.review.length}>
              {res.review.length === 0 ? "Nothing to review" : left === 0 ? "Review done" : `Review ${left} ${left === 1 ? "item" : "items"}`}
            </button>
          }
        />
      </PageHead>

      <div className="ws">
        <div className="stack" style={{ gap: 16 }}>
          <section className="tile" aria-label="Video">
            <div className="tile-head">
              <h2>
                {ai >= 0 ? (
                  <>
                    Activity {ai + 1} of {res.activities.length}: <TheoryLabels labs={res.activities[ai].labs} />
                  </>
                ) : (
                  "Video"
                )}
              </h2>
              <OverlayToggle res={res} overlay={overlay} setOverlay={setOverlay} />
            </div>
            <div className="panel video-panel">
              <VideoPlayer res={res} overlay={overlay} />
            </div>
            <div className="tile-foot">
              <span>
                <kbd>Space</kbd> play or pause, <kbd>J</kbd> <kbd>K</kbd> previous or next line, <kbd>[</kbd> <kbd>]</kbd> previous or next activity
              </span>
              <b>{mmss(Math.max(t, 0))}</b>
            </div>
          </section>
          <section className="tile" aria-label="Timeline">
            <div className="panel">
              <Timeline res={res} t={t} onSeek={seek} onSegment={(lab, a, b) => openDrawer({ kind: "segment", lab, start: a, end: b })} />
            </div>
          </section>
        </div>

        <section className="tile side-tile" aria-label="Lesson details">
          <div className="tile-head">
            <div className="seg" role="tablist" aria-label="Show">
              {(
                [
                  ["activities", `Activities (${res.activities.length})`],
                  ["moment", "This moment"],
                  ["transcript", "Transcript"],
                ] as const
              ).map(([k, label]) => (
                <button key={k} role="tab" aria-selected={tab === k} aria-pressed={tab === k} onClick={() => setTab(k)}>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <div className="panel">
            {tab === "activities" && <Activities res={res} />}
            {tab === "moment" && <NowLine res={res} />}
            {tab === "transcript" && <TranscriptList res={res} />}
          </div>
        </section>
      </div>

      <SummaryBlock res={res} />
    </>
  );
}
