import { scaleLinear } from "d3-scale";
import { curveStepAfter, line as d3line } from "d3-shape";
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";
import { lineAt, mmss, p2 } from "../fmt";
import { LABS, NAME, type Lab, type Line, type Result } from "../types";
import { ACTOR_COLOR, COLOR, Swatch, TINT } from "./ui";

const GUTTER = 128;
const PAD_R = 8;
const OV_H = 10; // overview bar
const TOP = OV_H + 34;
const TRACK_H = 52;
const TRACK_GAP = 24;
const G_ROW = 12;
const G_GAP = 14;
const AXIS_H = 26;

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(900);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(360, e.contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

function tickStep(span: number) {
  const target = span / 7;
  return [10, 30, 60, 120, 300, 600, 900, 1200].find((s) => s >= target) ?? 1800;
}

/** union of the spans of every gesture of one actor, sorted and merged */
function merged(res: Result, actor: "teacher" | "students") {
  const all = res.events
    .filter((g) => (actor === "teacher" ? g.actor === "teacher" : g.actor !== "teacher"))
    .flatMap((g) => g.spans.map(([a, b]) => [a, b] as [number, number]))
    .sort((p, q) => p[0] - q[0]);
  const out: [number, number][] = [];
  for (const [a, b] of all) {
    const last = out[out.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else out.push([a, b]);
  }
  return out;
}

function activeGestures(res: Result, t: number) {
  return res.events.filter((g) => g.spans.some(([a, b]) => t >= a && t <= b));
}

type Hover = { x: number; y: number; t: number } | null;

export function Timeline({
  res,
  t,
  onSeek,
  onSegment,
}: {
  res: Result;
  t: number;
  onSeek: (t: number) => void;
  onSegment: (lab: Lab, a: number, b: number) => void;
}) {
  const [ref, W] = useWidth();
  const dur = Math.max(res.duration, 1);
  const [dom, setDom] = useState<[number, number]>([0, dur]);
  useEffect(() => setDom([0, dur]), [dur, res.id]);
  const [hover, setHover] = useState<Hover>(null);
  const [brush, setBrushState] = useState<[number, number] | null>(null);
  const drag = useRef<[number, number] | null>(null); // read by the handlers, so it is never stale
  const setBrush = (b: [number, number] | null) => {
    drag.current = b;
    setBrushState(b);
  };
  const [landed, setLanded] = useState<Line | null>(null);
  const landTimer = useRef<number | undefined>(undefined);

  const x = useMemo(() => scaleLinear().domain(dom).range([GUTTER, W - PAD_R]), [dom, W]);
  const ov = useMemo(() => scaleLinear().domain([0, dur]).range([GUTTER, W - PAD_R]).clamp(true), [dur, W]);
  const trackTop = (i: number) => TOP + i * (TRACK_H + TRACK_GAP);
  const gTop = trackTop(LABS.length) + 4;
  const hasG = res.events.length > 0;
  const H = gTop + (hasG ? 2 * G_ROW + G_GAP + 20 : 0) + AXIS_H;
  const teacher = useMemo(() => merged(res, "teacher"), [res]);
  const students = useMemo(() => merged(res, "students"), [res]);

  const paths = useMemo(() => {
    const y = scaleLinear().domain([0, 1]).range([TRACK_H, 0]);
    const out = {} as Record<Lab, string>;
    const last = res.lines[res.lines.length - 1];
    for (const lab of LABS) {
      const pts: [number, number | null][] = res.lines.map((l) => [l.start, l.p[lab]]);
      if (last) pts.push([last.end, last.p[lab]]);
      out[lab] =
        d3line<[number, number | null]>()
          .defined((d) => d[1] != null)
          .x((d) => x(d[0]))
          .y((d) => y(d[1] ?? 0))
          .curve(curveStepAfter)(pts) ?? "";
    }
    return out;
  }, [res, x]);

  const span = dom[1] - dom[0];
  const step = tickStep(span);
  const ticks: number[] = [];
  for (let s = Math.ceil(dom[0] / step) * step; s <= dom[1]; s += step) ticks.push(s);
  const zoomed = dom[0] > 0.5 || dom[1] < dur - 0.5;

  function local(e: MouseEvent<SVGSVGElement>) {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
    return { px: e.clientX - r.left, py: e.clientY - r.top };
  }
  const inOverview = (py: number) => py <= OV_H + 6;

  function onDown(e: MouseEvent<SVGSVGElement>) {
    const { px, py } = local(e);
    if (inOverview(py) && px >= GUTTER) {
      const s = ov.invert(px);
      setBrush([s, s]);
    }
  }
  function onMove(e: MouseEvent<SVGSVGElement>) {
    const { px, py } = local(e);
    if (drag.current) {
      setBrush([drag.current[0], ov.invert(px)]);
      return;
    }
    if (px < GUTTER || inOverview(py)) return setHover(null);
    setHover({ x: px, y: py, t: Math.min(dom[1], Math.max(dom[0], x.invert(px))) });
  }
  function onUp(e: MouseEvent<SVGSVGElement>) {
    const { px, py } = local(e);
    if (drag.current) {
      const [a, b] = [Math.min(...drag.current), Math.max(...drag.current)];
      setBrush(null);
      if (b - a >= 20) setDom([a, b]);
      else onSeek(ov.invert(px));
      return;
    }
    if (px < GUTTER - 4) return;
    const time = Math.min(dom[1], Math.max(dom[0], x.invert(px)));
    onSeek(time);
    const li = lineAt(res.lines, time);
    if (li >= 0) {
      setLanded(res.lines[li]);
      window.clearTimeout(landTimer.current);
      landTimer.current = window.setTimeout(() => setLanded(null), 2600);
    }
    LABS.forEach((lab, i) => {
      const top = trackTop(i);
      if (py >= top && py <= top + TRACK_H) {
        const seg = res.segments[lab].find(([a, b]) => time >= a && time <= b);
        if (seg) onSegment(lab, seg[0], seg[1]);
      }
    });
  }
  function onKey(e: KeyboardEvent<SVGSVGElement>) {
    const d = e.shiftKey ? 60 : 5;
    if (e.key === "ArrowRight") onSeek(Math.min(dur, t + d));
    else if (e.key === "ArrowLeft") onSeek(Math.max(0, t - d));
    else if (e.key === "Escape" && zoomed) setDom([0, dur]);
    else return;
    e.preventDefault();
  }

  const hl = hover ? res.lines[lineAt(res.lines, hover.t)] ?? null : null;
  const hg = hover ? activeGestures(res, hover.t) : [];
  const px = x(Math.min(Math.max(t, 0), dur));
  const playVisible = px >= GUTTER - 0.5 && px <= W - PAD_R + 0.5;

  return (
    <section className="timeline-sec" aria-label="Lesson timeline">
      <div className="sec-head">
        <h2>Lesson timeline</h2>
        <div className="legend" aria-hidden>
          <span>
            <svg width="20" height="10">
              <path d="M0 8 H6 V3 H14 V6 H20" stroke="var(--ink-2)" strokeWidth="1.5" fill="none" />
            </svg>
            probability
          </span>
          <span>
            <svg width="20" height="10">
              <line x1="0" x2="20" y1="5" y2="5" stroke="var(--ink-2)" strokeDasharray="2 3" />
            </svg>
            threshold
          </span>
          <span>
            <svg width="14" height="10">
              <rect width="14" height="10" rx="2" fill="#E3E6EC" />
            </svg>
            predicted
          </span>
          {res.has_truth && (
            <span>
              <svg width="14" height="10">
                <rect y="3" width="14" height="4" rx="1" fill="var(--ink)" />
              </svg>
              coded by a human
            </span>
          )}
          {hasG && (
            <>
              <span>
                <Swatch c={ACTOR_COLOR("teacher")} /> teacher gesture
              </span>
              <span>
                <Swatch c={ACTOR_COLOR("students")} /> student gesture
              </span>
            </>
          )}
        </div>
      </div>
      <div ref={ref} className="tl">
        <svg
          width={W}
          height={H}
          tabIndex={0}
          role="slider"
          aria-label="Lesson timeline. Arrow keys move 5 seconds, with Shift 1 minute. Drag on the overview bar to zoom."
          aria-valuemin={0}
          aria-valuemax={Math.round(dur)}
          aria-valuenow={Math.round(t)}
          aria-valuetext={mmss(t)}
          onMouseDown={onDown}
          onMouseMove={onMove}
          onMouseUp={onUp}
          onMouseLeave={() => {
            setHover(null);
            setBrush(null);
          }}
          onKeyDown={onKey}
          style={{ cursor: "pointer" }}
        >
          <defs>
            <clipPath id="tl-clip">
              <rect x={GUTTER} y={-12} width={Math.max(0, W - PAD_R - GUTTER)} height={H + 12} />
            </clipPath>
          </defs>

          {/* overview: dominant theory per minute; drag across it to zoom */}
          <text x={0} y={OV_H - 1}>
            Whole lesson
          </text>
          {res.minutes.map((m) => {
            const a = ov(m.minute * 60);
            const b = ov(Math.min((m.minute + 1) * 60, dur));
            return (
              <rect key={m.minute} x={a} y={0} width={Math.max(1, b - a - 1)} height={OV_H} rx={2} fill={m.dominant ? COLOR[m.dominant] : "#E3E6EC"}>
                <title>
                  {mmss(m.minute * 60)}: {m.dominant ? `${NAME[m.dominant]} has the highest mean above its threshold` : "no theory above its threshold"}
                </title>
              </rect>
            );
          })}
          {zoomed && (
            <rect x={ov(dom[0])} y={-3} width={Math.max(2, ov(dom[1]) - ov(dom[0]))} height={OV_H + 6} rx={3} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
          )}
          {brush && (
            <rect x={Math.min(ov(brush[0]), ov(brush[1]))} y={-3} width={Math.abs(ov(brush[1]) - ov(brush[0]))} height={OV_H + 6} rx={3} fill="rgba(20,23,31,0.12)" stroke="var(--ink)" />
          )}

          {LABS.map((lab, i) => {
            const top = trackTop(i);
            const thr = res.thresholds[lab];
            return (
              <g key={lab} transform={`translate(0 ${top})`}>
                <text x={0} y={16} className="name">
                  {NAME[lab]}
                </text>
                <text x={0} y={33}>
                  threshold {thr == null ? "n/a" : thr.toFixed(2)}
                </text>
                <g clipPath="url(#tl-clip)">
                  {res.segments[lab].map(([a, b], k) => (
                    <rect key={k} x={x(a)} y={0} width={Math.max(1, x(b) - x(a))} height={TRACK_H} fill={TINT[lab]} />
                  ))}
                  {res.human_segments?.[lab].map(([a, b], k) => (
                    <rect key={k} x={x(a)} y={-8} width={Math.max(1, x(b) - x(a))} height={4} rx={1} fill="var(--ink)" />
                  ))}
                  <path d={paths[lab]} fill="none" stroke={COLOR[lab]} strokeWidth={2} />
                </g>
                <line x1={GUTTER} x2={W - PAD_R} y1={TRACK_H} y2={TRACK_H} stroke="var(--line-2)" />
                {thr != null && (
                  <line x1={GUTTER} x2={W - PAD_R} y1={TRACK_H * (1 - thr)} y2={TRACK_H * (1 - thr)} stroke="var(--ink-2)" strokeDasharray="2 3" />
                )}
              </g>
            );
          })}

          {hasG && (
            <g transform={`translate(0 ${gTop})`}>
              {(
                [
                  ["Teacher gestures", teacher, "teacher"],
                  ["Student gestures", students, "students"],
                ] as const
              ).map(([label, spans, actor], k) => {
                const y = 10 + k * (G_ROW + G_GAP);
                return (
                  <g key={actor}>
                    <text x={0} y={y + 10} className="name" style={{ fontSize: 12.5 }}>
                      {label}
                    </text>
                    <line x1={GUTTER} x2={W - PAD_R} y1={y + G_ROW / 2} y2={y + G_ROW / 2} stroke="var(--line)" />
                    <g clipPath="url(#tl-clip)">
                      {spans.map(([a, b], j) => (
                        <rect key={j} x={x(Math.max(a, 0))} y={y} width={Math.max(2, x(Math.min(b, dur)) - x(Math.max(a, 0)))} height={G_ROW} rx={2} fill={ACTOR_COLOR(actor)} />
                      ))}
                    </g>
                  </g>
                );
              })}
            </g>
          )}

          <g transform={`translate(0 ${H - AXIS_H + 8})`}>
            {ticks.map((s) => (
              <text key={s} x={x(s)} y={12} textAnchor="middle">
                {mmss(s)}
              </text>
            ))}
          </g>

          {hover && <line x1={hover.x} x2={hover.x} y1={TOP - 8} y2={H - AXIS_H} stroke="var(--ink-3)" strokeOpacity={0.5} pointerEvents="none" />}
          {playVisible && (
            <g transform={`translate(${px} 0)`} pointerEvents="none">
              <line y1={TOP - 12} y2={H - AXIS_H + 2} stroke="var(--ink)" strokeWidth={1.5} />
              <rect x={-24} y={TOP - 30} width={48} height={18} rx={4} fill="var(--ink)" />
              <text y={TOP - 17} textAnchor="middle" style={{ fill: "#fff", fontWeight: 600 }}>
                {mmss(t)}
              </text>
            </g>
          )}
        </svg>

        {landed && playVisible && !hover && (
          <div className="tip" style={{ left: Math.min(Math.max(px - 135, 0), W - 270), top: TOP + 4 }} role="status">
            <div className="h">Moved to {mmss(landed.start)}</div>
            <b>{landed.speaker}:</b> {landed.text.slice(0, 100)}
            {landed.text.length > 100 ? "..." : ""}
          </div>
        )}
        {hover && hl && (
          <div className="tip" style={{ left: Math.min(hover.x + 14, W - 280), top: Math.max(0, hover.y - 10) }}>
            <div className="h">
              {mmss(hover.t)}, line from {mmss(hl.start)}
            </div>
            {LABS.map((l) => (
              <div className="r" key={l}>
                <span>
                  <Swatch c={COLOR[l]} /> {NAME[l]}
                </span>
                <span className="num" style={{ fontWeight: hl.pred[l] ? 700 : 400 }}>
                  {p2(hl.p[l])}
                  {hl.pred[l] ? " predicted" : ""}
                </span>
              </div>
            ))}
            <div className="txt">
              <b>{hl.speaker}:</b> {hl.text.slice(0, 110)}
              {hl.text.length > 110 ? "..." : ""}
            </div>
            {hg.length > 0 && <div className="txt">Gestures now: {hg.map((g) => g.gesture.replace(/_/g, " ")).join(", ")}</div>}
          </div>
        )}
      </div>
      <div className="rowflex" style={{ marginTop: 10, justifyContent: "space-between" }}>
        <p className="note">
          Click anywhere to move the video there; clicking inside a shaded stretch also opens its details. Drag across
          the whole-lesson bar to zoom in. With the timeline focused, the arrow keys step 5 seconds (1 minute with Shift).
        </p>
        {zoomed && (
          <button className="btn sm" onClick={() => setDom([0, dur])}>
            Show the whole lesson
          </button>
        )}
      </div>
    </section>
  );
}
