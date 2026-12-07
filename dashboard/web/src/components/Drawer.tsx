import { useEffect, useMemo, type ReactNode } from "react";
import { mmss, p2, parseCues } from "../fmt";
import { useStore } from "../store";
import { LABS, NAME, type Lab, type Result } from "../types";
import { ACTOR_COLOR, ACTOR_NAME, COLOR, Highlighted, PBar, Swatch } from "./ui";

function Panel({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="panel-side" role="dialog" aria-label={title}>
        <div className="panel-head">
          <h2>{title}</h2>
          <button className="btn ghost sm" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="panel-body">{children}</div>
      </aside>
    </>
  );
}

export function Drawer({ res }: { res: Result }) {
  const { drawer, openDrawer, about, setAbout } = useStore();
  if (about) return <AboutRun res={res} onClose={() => setAbout(false)} />;
  if (!drawer) return null;
  return (
    <Panel title={drawer.kind === "line" ? "Transcript line" : `${NAME[drawer.lab]} stretch`} onClose={() => openDrawer(null)}>
      {drawer.kind === "line" ? <LineDetail res={res} i={drawer.line} /> : <SegmentDetail res={res} lab={drawer.lab} a={drawer.start} b={drawer.end} />}
    </Panel>
  );
}

function KV({ k, v }: { k: string; v: ReactNode }) {
  return (
    <>
      <dt>{k}</dt>
      <dd>{v}</dd>
    </>
  );
}

function AboutRun({ res, onClose }: { res: Result; onClose: () => void }) {
  const m = res.meta;
  return (
    <Panel title="About this run" onClose={onClose}>
      <div className="sec">
        <dl className="kv">
          <KV k="Video" v={res.video_name} />
          <KV k="Predictions" v={res.cv_episode != null ? `cross-validated, episode ${res.cv_episode}` : "final models"} />
          <KV k="Transcript" v={m.transcript_source || "not recorded"} />
          {m.teacher_speaker && <KV k="Teacher speaker" v={m.teacher_speaker} />}
          <KV k="Audio/video offset" v={`${res.offset.toFixed(1)} s (video time = transcript time + offset)`} />
          <KV k="Transcript lines" v={res.lines.length} />
          <KV k="Length" v={mmss(res.duration)} />
          {res.speakers.length > 0 && <KV k="Speakers found" v={res.speakers.join(", ")} />}
        </dl>
      </div>
      {LABS.map((lab) => {
        const c = m.configs[lab];
        const issues = res.warnings.filter((w) => w.label === lab);
        return (
          <div className="sec" key={lab}>
            <h3 style={{ display: "flex", gap: 8, alignItems: "center", color: "var(--ink)" }}>
              <Swatch c={COLOR[lab]} /> {NAME[lab]}
            </h3>
            <dl className="kv">
              <KV k="Text model" v={c.text ?? "not recorded"} />
              <KV k="Video model" v={c.video ? c.video_config ?? "used" : "not used"} />
              <KV k="Threshold" v={c.threshold == null ? "not recorded" : `${c.threshold.toFixed(2)}${c.threshold_source ? `, ${c.threshold_source}` : ""}`} />
              {c.rules_status && <KV k="Rule file" v={c.rules_status} />}
              {c.extra_lessons != null && <KV k="Added lessons in training" v={c.extra_lessons} />}
            </dl>
            {issues.map((w) => (
              <p className="note" key={w.kind} style={{ color: "var(--warn)" }}>
                {w.kind === "draft" ? "The rule file is a draft that a human coder has not approved." : "The threshold was tuned in-sample, so it may not hold on a new lesson."}
              </p>
            ))}
          </div>
        );
      })}
    </Panel>
  );
}

export function LineDetail({ res, i }: { res: Result; i: number }) {
  const { seek, openDrawer } = useStore();
  const l = res.lines[i];
  if (!l) return null;
  const go = (j: number) => {
    const n = res.lines[j];
    if (!n) return;
    seek(n.start);
    openDrawer({ kind: "line", line: j });
  };
  const cues = LABS.flatMap((lab) => parseCues(l.cues[lab]).map(([rid, w]) => ({ lab, rid, w })));
  const [ges, gcues] = l.gestures.split(" | cues: ");
  return (
    <>
      <div className="sec">
        <span className="muted small">
          {mmss(l.start)} to {mmss(l.end)}, {l.speaker}
        </span>
        <p style={{ fontSize: 18, lineHeight: 1.45, margin: 0 }}>
          <Highlighted text={l.text} spans={l.highlight} />
        </p>
        <div className="rowflex">
          <button className="btn sm" onClick={() => go(i - 1)} disabled={i === 0}>
            Previous line
          </button>
          <button className="btn sm" onClick={() => go(i + 1)} disabled={i >= res.lines.length - 1}>
            Next line
          </button>
        </div>
      </div>
      <div className="sec">
        <h3>Probabilities</h3>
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
      </div>
      {l.human && (
        <div className="sec">
          <h3>Human code</h3>
          <dl className="kv">
            {LABS.map((lab) => (
              <KV key={lab} k={NAME[lab]} v={l.human![lab] == null ? "not coded" : l.human![lab] ? "yes" : "no"} />
            ))}
          </dl>
        </div>
      )}
      <div className="sec">
        <h3>Rule cues in this line</h3>
        {cues.length ? (
          <ul className="glist">
            {cues.map((c, k) => (
              <li key={k}>
                <Swatch c={COLOR[c.lab]} size={8} />
                <span>
                  <mark className="cue">{c.w}</mark>
                </span>
                <span className="n">{c.rid}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="note">No rule cue matched the words of this line.</p>
        )}
      </div>
      <div className="sec">
        <h3>Gestures around this line</h3>
        {ges && ges !== "no gesture active" ? (
          <ul className="glist">
            {ges.split(", ").map((g) => {
              const k = g.lastIndexOf(" ");
              return (
                <li key={g}>
                  <span />
                  <span>{g.slice(0, k).replace(/_/g, " ")}</span>
                  <span className="n">{g.slice(k + 1)} of the window</span>
                </li>
              );
            })}
          </ul>
        ) : (
          <p className="note">{ges ? "No gesture was active around this line." : "No gesture information for this line."}</p>
        )}
        {gcues && <p className="note">Visual cues: {gcues}</p>}
      </div>
    </>
  );
}

function SegmentDetail({ res, lab, a, b }: { res: Result; lab: Lab; a: number; b: number }) {
  const { seek, openDrawer } = useStore();
  const idx = useMemo(() => res.lines.flatMap((l, i) => (l.start >= a && l.start < b + 0.001 ? [i] : [])), [res, a, b]);
  const lines = idx.map((i) => res.lines[i]);
  const ps = lines.map((l) => l.p[lab]).filter((v): v is number => v != null);
  const mean = ps.length ? ps.reduce((s, v) => s + v, 0) / ps.length : null;
  const coded = res.has_truth ? lines.filter((l) => l.human?.[lab] === 1).length : null;
  const cues = useMemo(() => {
    const m = new Map<string, number>();
    lines.forEach((l) => parseCues(l.cues[lab]).forEach(([rid, w]) => m.set(`${rid}:${w}`, (m.get(`${rid}:${w}`) ?? 0) + 1)));
    return [...m.entries()].sort((x, y) => y[1] - x[1]);
  }, [lines, lab]);
  const ges = useMemo(
    () =>
      res.events
        .map((g) => ({ g, sec: g.spans.reduce((s, [x0, x1]) => s + Math.max(0, Math.min(x1, b) - Math.max(x0, a)), 0) }))
        .filter((r) => r.sec > 0)
        .sort((x, y) => y.sec - x.sec),
    [res, a, b],
  );
  return (
    <>
      <div className="sec">
        <span className="muted small">
          {mmss(a)} to {mmss(b)} in the transcript, {mmss(b - a)} long
        </span>
        <dl className="kv">
          <KV k="Lines" v={lines.length} />
          <KV k={`Mean ${NAME[lab].toLowerCase()} probability`} v={p2(mean)} />
          {coded != null && <KV k="Lines a human coded the same" v={`${coded} of ${lines.length}`} />}
        </dl>
        <div>
          <button className="btn primary sm" onClick={() => seek(a)}>
            Play from {mmss(a)}
          </button>
        </div>
      </div>
      <div className="sec">
        <h3>{NAME[lab]} rule cues in this stretch</h3>
        {cues.length ? (
          <ul className="glist">
            {cues.map(([k, n]) => (
              <li key={k}>
                <span />
                <span>
                  <mark className="cue">{k.slice(k.indexOf(":") + 1)}</mark> <span className="muted small">{k.slice(0, k.indexOf(":"))}</span>
                </span>
                <span className="n">{n === 1 ? "1 line" : `${n} lines`}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="note">No {NAME[lab].toLowerCase()} rule cue matched in this stretch.</p>
        )}
      </div>
      <div className="sec">
        <h3>Gestures during this stretch</h3>
        {ges.length ? (
          <ul className="glist">
            {ges.map(({ g, sec }) => (
              <li key={g.gesture}>
                <Swatch c={ACTOR_COLOR(g.actor)} size={8} />
                <span>
                  {g.gesture.replace(/_/g, " ")} <span className="muted">({ACTOR_NAME(g.actor)})</span>
                </span>
                <span className="n">{mmss(sec)}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="note">No gesture events overlap this stretch.</p>
        )}
      </div>
      <div className="sec">
        <h3>Lines</h3>
        <table className="tbl">
          <tbody>
            {idx.map((i) => {
              const l = res.lines[i];
              return (
                <tr
                  key={i}
                  className="pick"
                  onClick={() => {
                    seek(l.start);
                    openDrawer({ kind: "line", line: i });
                  }}
                >
                  <td className="mono muted small" style={{ width: 52 }}>
                    {mmss(l.start)}
                  </td>
                  <td>
                    <span className="muted">{l.speaker}:</span> {l.text}
                  </td>
                  <td className="r num">{p2(l.p[lab])}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}
