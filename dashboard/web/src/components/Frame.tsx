import { useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api";
import { pct } from "../fmt";
import { useStore, type Page } from "../store";
import { LABS, NAME, type AppConfig, type Result } from "../types";
import { COLOR, Icon, Swatch, WarnIcon } from "./ui";

export function openCount(res: Result | null, decisions: Record<string, unknown>) {
  return res ? res.review.filter((i) => !decisions[i.id]).length : 0;
}

export function Rail({ cfg }: { cfg: AppConfig | null }) {
  const { page, setPage, res, decisions } = useStore();
  const left = openCount(res, decisions);
  const items: [Page, string, string, boolean][] = [
    ["lessons", "Lessons", "lessons", false],
    ["workspace", "Lesson", "lesson", true],
    ["review", "Review", "review", true],
    ["insights", "Insights", "insights", false],
  ];
  return (
    <nav className="rail" aria-label="Pages">
      <svg className="brand" width="26" height="26" viewBox="0 0 22 22" aria-label="Learning theories">
        <rect x="3" y="11" width="4" height="8" rx="1.5" fill="#D48A6B" />
        <rect x="9" y="6" width="4" height="13" rx="1.5" fill="#46608F" />
        <rect x="15" y="3" width="4" height="16" rx="1.5" fill="#68A6A6" />
      </svg>
      {items.map(([k, label, icon, needs]) => (
        <button key={k} aria-current={page === k ? "page" : undefined} disabled={needs && !res} title={needs && !res ? "Open a lesson first" : label} onClick={() => setPage(k)}>
          <Icon name={icon} size={20} />
          {k === "review" && left > 0 && <span className="count">{left}</span>}
          {label}
        </button>
      ))}
      <div className={`foot${cfg?.demo ? " demo" : ""}`}>{cfg?.demo ? "Synthetic demo data" : cfg?.view_only ? "View only" : "Local"}</div>
    </nav>
  );
}

export function PageHead({ crumb, title, stats, children }: { crumb: string; title: string; stats?: ReactNode; children?: ReactNode }) {
  return (
    <header className="head">
      <div className="titles">
        <div className="crumb">{crumb}</div>
        <h1>{title}</h1>
      </div>
      <div className="actions">{children}</div>
      {stats && <div style={{ flexBasis: "100%" }}>{stats}</div>}
    </header>
  );
}

export function LessonStats({ res }: { res: Result }) {
  return (
    <div className="stats" aria-label="Share of the lesson per theory">
      {LABS.map((l) => {
        const s = res.summary[l];
        const n = res.activities.filter((a) => a.labs.includes(l)).length;
        return (
          <span key={l}>
            <Swatch c={COLOR[l]} />
            {NAME[l]} <b>{pct(s.pct_time)}%</b> of the time
            {s.pct_time_human != null && <> (coder {pct(s.pct_time_human)}%)</>}, {n} {n === 1 ? "activity" : "activities"}
          </span>
        );
      })}
    </div>
  );
}

/** issues popover, About this run, Export: shared by the lesson and review pages */
export function LessonActions({ res, extra }: { res: Result; extra?: ReactNode }) {
  const { setAbout } = useStore();
  const [issues, setIssues] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setIssues(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  return (
    <div className="rowflex" ref={ref} style={{ position: "relative" }}>
      {res.warnings.length > 0 && (
        <button className="btn issues-btn" onClick={() => setIssues((v) => !v)} aria-expanded={issues}>
          <WarnIcon size={15} />
          {res.warnings.length === 1 ? "1 issue with this run" : `${res.warnings.length} issues with this run`}
        </button>
      )}
      <button className="btn" onClick={() => setAbout(true)}>
        <Icon name="info" size={16} />
        About this run
      </button>
      <a className="btn" href={api.exportUrl(res.id)} download title="Coding-sheet layout: one row per line, 0/1 per theory, plus probabilities">
        <Icon name="download" size={16} />
        Export to Excel
      </a>
      {extra}
      {issues && (
        <div className="pop" role="dialog" aria-label="Issues with this run">
          <h3>Check these before trusting the predictions</h3>
          <ul>
            {res.warnings.map((w) => (
              <li key={w.label + w.kind}>
                <WarnIcon size={15} color="var(--warn)" />
                <span>
                  <b>{NAME[w.label]}</b>:{" "}
                  {w.kind === "draft"
                    ? "its rule file is still a draft, so a human coder has not approved the rules behind these cues."
                    : "its threshold was tuned in-sample, on the same data the fusion model was fit on, so it may not hold on a new lesson."}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export function RunProgress() {
  const { run } = useStore();
  const [open, setOpen] = useState(false);
  if (!run.active && !run.error) return null;
  return (
    <div style={{ position: "relative" }}>
      <button className="runbar" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <span className="row">
          <span>
            {run.error ? "Run stopped:" : "Running"} {run.name}
          </span>
          <span className="muted">{run.error ? "see log" : `${Math.round(run.frac * 100)}%`}</span>
        </span>
        <span className="track">
          <i style={{ width: `${run.frac * 100}%`, background: run.error ? "var(--error)" : undefined }} />
        </span>
        <span className="muted small">{run.error ? run.error.message.slice(0, 70) : run.msg}</span>
      </button>
      {open && (
        <div className="pop" role="dialog" aria-label="Run log">
          <h3>{run.error ? "The run stopped before it finished" : `Running ${run.name}`}</h3>
          {run.error && <p className="note" style={{ color: "var(--error)" }}>{run.error.message}</p>}
          {run.log.length > 0 && <pre className="console">{run.log.slice(-200).join("\n")}</pre>}
          {run.error?.trace && (
            <details className="more">
              <summary>Python traceback</summary>
              <pre className="console">{run.error.trace}</pre>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
