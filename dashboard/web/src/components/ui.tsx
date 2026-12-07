import type { ReactNode } from "react";
import type { Lab } from "../types";

/** muted pastel data colours (dataviz validator: hue and colour-blind separation pass on #F3F4F5) */
export const COLOR: Record<Lab, string> = { behaviourism: "#D48A6B", cognitivism: "#46608F", constructivism: "#68A6A6" };
export const TINT: Record<Lab, string> = { behaviourism: "#F6E6DE", cognitivism: "#E3E8F0", constructivism: "#E1EFEE" };
export const TEACHER = "#8A7BB3";
export const STUDENT = "#B8955A";
export const ACTOR_COLOR = (actor: string) => (actor === "teacher" ? TEACHER : STUDENT);
export const ACTOR_NAME = (actor: string) => (actor === "teacher" ? "teacher" : "students");

export function Swatch({ c, size = 10 }: { c: string; size?: number }) {
  return <span className="swatch" style={{ background: c, width: size, height: size }} aria-hidden />;
}

/** probability on a fixed 0-1 scale with the threshold tick */
export function PBar({ lab, p, thr }: { lab: Lab; p: number | null; thr: number | null }) {
  return (
    <div className="bar-track" role="img" aria-label={`probability ${p == null ? "missing" : p.toFixed(2)}`}>
      {p != null && <i className="bar-fill" style={{ width: `${p * 100}%`, background: COLOR[lab] }} />}
      {thr != null && <i className="bar-thr" style={{ left: `calc(${thr * 100}% - 1px)` }} title={`threshold ${thr.toFixed(2)}`} />}
    </div>
  );
}

const ICONS: Record<string, ReactNode> = {
  lessons: <path d="M3 5.5h14M3 10h14M3 14.5h9" />,
  lesson: (
    <>
      <rect x="2.5" y="4" width="15" height="10" rx="2" />
      <path d="m8.5 7 3.5 2-3.5 2V7Z" />
      <path d="M2.5 17h15" />
    </>
  ),
  transcript: (
    <>
      <path d="M5 3.5h7l3 3v10H5v-13Z" />
      <path d="M7.5 9.5h5M7.5 12.5h5" />
    </>
  ),
  summary: (
    <>
      <path d="M4 16V9M8 16V5M12 16v-5M16 16V7" />
    </>
  ),
  insights: (
    <>
      <circle cx="9" cy="9" r="5" />
      <path d="m13 13 4 4" />
    </>
  ),
  teach: (
    <>
      <path d="M4 15.5 13.5 6l1.5 1.5L5.5 17H4v-1.5Z" />
      <path d="m12 7.5 1.5 1.5" />
    </>
  ),
  review: (
    <>
      <circle cx="10" cy="10" r="7" />
      <path d="m7 10 2 2 4-4" />
    </>
  ),
  play: <path d="M7 5.5v9l7-4.5-7-4.5Z" />,
  info: (
    <>
      <circle cx="10" cy="10" r="7" />
      <path d="M10 9v5M10 6.5v.01" />
    </>
  ),
  download: <path d="M10 3.5v9M6 9l4 4 4-4M4 16.5h12" />,
  upload: <path d="M10 13V4M6 7.5l4-4 4 4M4 16.5h12" />,
};

export function Icon({ name, size = 18 }: { name: keyof typeof ICONS | string; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      {ICONS[name]}
    </svg>
  );
}

export function WarnIcon({ size = 16, color = "currentColor" }: { size?: number; color?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden>
      <path d="M8 1.8 15 14H1L8 1.8Z" fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" />
      <path d="M8 6.2v3.4" stroke={color} strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="8" cy="11.6" r="0.9" fill={color} />
    </svg>
  );
}

export function CheckIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden>
      <path d="m3 8.5 3 3 7-7" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

export function ErrorBox({ title, message, trace }: { title?: string; message: string; trace?: string | null }) {
  return (
    <div className="errbox" role="alert">
      <strong>
        <WarnIcon color="var(--error)" /> {title ?? "The request did not finish"}
      </strong>
      <div>{message}</div>
      {trace && (
        <details className="more">
          <summary>Python traceback</summary>
          <pre>{trace}</pre>
        </details>
      )}
    </div>
  );
}

export function Highlighted({ text, spans }: { text: string; spans: [number, number][] }) {
  if (!spans.length) return <>{text}</>;
  const out: ReactNode[] = [];
  let k = 0;
  spans.forEach(([a, b], i) => {
    if (a > k) out.push(text.slice(k, a));
    out.push(
      <mark className="cue" key={i}>
        {text.slice(a, b)}
      </mark>,
    );
    k = b;
  });
  if (k < text.length) out.push(text.slice(k));
  return <>{out}</>;
}

/** tiny line of one probability across the lesson (KPI tiles) */
export function Spark({ values, color, w = 220, h = 30 }: { values: (number | null)[]; color: string; w?: number; h?: number }) {
  if (!values.length) return null;
  const n = values.length;
  let d = "";
  values.forEach((v, i) => {
    if (v == null) return;
    const x = (i / Math.max(n - 1, 1)) * w;
    const y = h - v * h;
    d += `${d ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
  });
  return (
    <svg width="100%" height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden>
      <path d={d} fill="none" stroke={color} strokeWidth={2} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
