import { mmss, pct } from "../fmt";
import { useStore } from "../store";
import { LABS, NAME, type Result } from "../types";
import { COLOR, Swatch } from "./ui";

/** the numbers behind the lesson: below the workspace, read on demand */
export function SummaryBlock({ res }: { res: Result }) {
  const { seek } = useStore();
  const max = Math.max(1, ...LABS.map((l) => Math.max(res.summary[l].pct_time, res.summary[l].pct_time_human ?? 0)));
  return (
    <>
      <section className="tile" aria-label="Share of the lesson">
        <div className="tile-head">
          <h2>How much of the lesson each theory takes</h2>
          <span className="muted small">The theories are independent, so the shares can add up to more than 100%.</span>
        </div>
        <div className="panel" style={{ overflowX: "auto" }}>
          <table className="sum-rows">
            <thead>
              <tr>
                <th>Theory</th>
                <th>Predicted share of time</th>
                {res.has_truth && <th>Coder's share</th>}
                {res.has_truth && <th title="Cohen's kappa between predicted and coded lines">Agreement (kappa)</th>}
                <th>Stretches</th>
                <th>Switches on or off</th>
                <th>Longest stretch</th>
                <th>Lines predicted</th>
              </tr>
            </thead>
            <tbody>
              {LABS.map((l) => {
                const s = res.summary[l];
                return (
                  <tr key={l}>
                    <th scope="row">
                      <span className="theory">
                        <Swatch c={COLOR[l]} /> {NAME[l]}
                      </span>
                    </th>
                    <td>
                      <span className="bigc">{pct(s.pct_time)}</span>
                      <small>%</small>
                    </td>
                    {res.has_truth && (
                      <td className="mid">
                        {pct(s.pct_time_human)}
                        <small>%</small>
                      </td>
                    )}
                    {res.has_truth && <td className="mid">{s.kappa == null ? "n/a" : s.kappa.toFixed(2)}</td>}
                    <td className="mid">{s.segments}</td>
                    <td className="mid">{s.transitions}</td>
                    <td className="mid">{mmss(s.longest_sec)}</td>
                    <td className="mid">
                      {s.lines_predicted}
                      <small>of {s.lines}</small>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid-75">
        {res.has_truth ? (
          <section className="tile" aria-label="Predicted and coded share">
            <div className="tile-head">
              <h2>Predicted share next to the coder's share</h2>
            </div>
            <div className="panel stack" style={{ gap: 16 }}>
              <div className="legend">
                <span>
                  <span className="swatch" style={{ background: "var(--ink-2)", width: 16 }} /> predicted
                </span>
                <span>
                  <span className="swatch" style={{ boxShadow: "inset 0 0 0 1.5px var(--ink-2)", width: 16 }} /> coded
                </span>
              </div>
              {LABS.map((l) => {
                const s = res.summary[l];
                return (
                  <div key={l} style={{ display: "grid", gridTemplateColumns: "128px 1fr", gap: 14, alignItems: "center" }}>
                    <span className="theory">
                      <Swatch c={COLOR[l]} /> {NAME[l]}
                    </span>
                    <div style={{ display: "grid", gap: 4 }}>
                      <Bar v={s.pct_time} max={max} fill={COLOR[l]} />
                      <Bar v={s.pct_time_human ?? 0} max={max} outline={COLOR[l]} />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ) : (
          <section className="tile" aria-label="Where each theory sits">
            <div className="tile-head">
              <h2>Where each theory sits in the lesson</h2>
              <span className="muted small">Click a stretch to play it</span>
            </div>
            <div className="panel stack" style={{ gap: 12 }}>
              {LABS.map((l) => (
                <div key={l} style={{ display: "grid", gridTemplateColumns: "128px 1fr", gap: 14, alignItems: "center" }}>
                  <span className="theory">
                    <Swatch c={COLOR[l]} /> {NAME[l]}
                  </span>
                  <div style={{ position: "relative", height: 16, background: "var(--tile)", borderRadius: 4 }}>
                    {res.segments[l].map(([a, b]) => (
                      <button
                        key={a}
                        title={`${mmss(a)} to ${mmss(b)}`}
                        aria-label={`${NAME[l]} ${mmss(a)} to ${mmss(b)}`}
                        onClick={() => seek(a)}
                        style={{
                          position: "absolute",
                          left: `${(a / res.duration) * 100}%`,
                          width: `max(2px, ${((b - a) / res.duration) * 100}%)`,
                          top: 0,
                          bottom: 0,
                          border: 0,
                          padding: 0,
                          borderRadius: 3,
                          background: COLOR[l],
                          cursor: "pointer",
                        }}
                      />
                    ))}
                  </div>
                </div>
              ))}
              <div className="rowflex muted small" style={{ justifyContent: "space-between", marginLeft: 142 }}>
                <span>0:00</span>
                <span>{mmss(res.duration)}</span>
              </div>
            </div>
          </section>
        )}

        <section className="tile dark" aria-label="Longest group-work stretches">
          <div className="tile-head">
            <h2>Longest group-work stretches</h2>
          </div>
          <div className="panel">
            {res.con_longest.length ? (
              <table className="tbl">
                <tbody>
                  {res.con_longest.map((s) => (
                    <tr key={s.start}>
                      <td className="num">
                        {mmss(s.start)} to {mmss(s.end)}
                      </td>
                      <td className="num r">
                        {s.minutes.toFixed(1)} min
                      </td>
                      <td className="r">
                        <button className="btn sm" onClick={() => seek(s.start)}>
                          Play
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="note">No stretch of this lesson is predicted as constructivism.</p>
            )}
          </div>
          <div className="tile-foot">
            <span>The five longest predicted constructivism stretches, in transcript time</span>
          </div>
        </section>
      </div>
    </>
  );
}

function Bar({ v, max, fill, outline }: { v: number; max: number; fill?: string; outline?: string }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 44px", gap: 10, alignItems: "center" }}>
      <div style={{ position: "relative", height: 14 }}>
        <i
          style={{
            position: "absolute",
            left: 0,
            top: 0,
            bottom: 0,
            width: `${(v / max) * 100}%`,
            borderRadius: "0 4px 4px 0",
            background: fill ?? "transparent",
            boxShadow: outline ? `inset 0 0 0 1.5px ${outline}` : undefined,
          }}
        />
      </div>
      <span className="num small" style={{ textAlign: "right" }}>
        {pct(v)}%
      </span>
    </div>
  );
}
