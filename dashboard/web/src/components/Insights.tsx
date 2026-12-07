import { useEffect, useState } from "react";
import { api } from "../api";
import { LABS, NAME, type Insights, type Lab, type PerLab } from "../types";
import { PageHead } from "./Frame";
import { COLOR, ErrorBox, Swatch } from "./ui";

const NEG = "#9AA0AE";

export function InsightsView() {
  const [data, setData] = useState<PerLab<Insights> | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.insights().then(setData, (e) => setErr(e.message));
  }, []);
  const head = (
    <PageHead crumb="Across the 48 coded episodes, whichever lesson is open" title="Insights">
      <span className="muted small" style={{ maxWidth: "46ch" }}>
        Which words and which gestures go with each theory. These come from the mining scripts.
      </span>
    </PageHead>
  );
  if (err)
    return (
      <>
        {head}
        <ErrorBox message={err} title="The mining results could not be read" />
      </>
    );
  if (!data)
    return (
      <>
        {head}
        <div className="ins" aria-label="Loading the mining results">
          <div className="sk" style={{ height: 420 }} />
          <div className="sk" style={{ height: 420 }} />
        </div>
      </>
    );
  const zMax = Math.max(1, ...LABS.flatMap((l) => (data[l].text ?? []).map((r) => r.z)));
  const [a, b, c] = LABS;
  return (
    <>
      {head}
      <div className="ins">
        <TheoryTile lab={a} d={data[a]} zMax={zMax} />
        <TheoryTile lab={b} d={data[b]} zMax={zMax} />
        <TheoryTile lab={c} d={data[c]} zMax={zMax} wide />
      </div>
    </>
  );
}

function TheoryTile({ lab, d, zMax, wide = false }: { lab: Lab; d: Insights; zMax: number; wide?: boolean }) {
  const phrases = (
    <div>
      <h3>Trigger phrases</h3>
      <p className="how">Log-odds z score; only phrases above 1.96 are listed.</p>
      {d.text ? <Phrases lab={lab} rows={d.text} zMax={zMax} /> : <NotRun what="Text mining" cmd="python scripts/02_mine_text.py" lab={lab} />}
    </div>
  );
  const gestures = (
    <div>
      <h3>Gestures</h3>
      <p className="how">Bars: log2 odds ratio with its 95% interval. Numbers: the odds ratio. Window of 30 s each side; features seen at least 20 times.</p>
      {d.video ? <Gestures lab={lab} rows={d.video} /> : <NotRun what="Video mining" cmd="python scripts/13_mine_video.py" lab={lab} />}
    </div>
  );
  return (
    <section className={`tile${wide ? " wide" : ""}`} aria-label={NAME[lab]}>
      <div className="tile-head">
        <h2>
          <Swatch c={COLOR[lab]} size={12} /> {NAME[lab]}
        </h2>
      </div>
      {wide ? (
        <div className="panel pair">
          {phrases}
          {gestures}
        </div>
      ) : (
        <>
          <div className="panel">{phrases}</div>
          <div className="panel">{gestures}</div>
        </>
      )}
    </section>
  );
}

function NotRun({ what, cmd, lab }: { what: string; cmd: string; lab: Lab }) {
  return (
    <p className="note">
      {what} has not been run for {NAME[lab].toLowerCase()} yet. Run <code>{cmd}</code> on the GPU machine to fill this
      in.
    </p>
  );
}

function Phrases({ lab, rows, zMax }: { lab: Lab; rows: { ngram: string; z: number }[]; zMax: number }) {
  if (!rows.length) return <p className="note">No phrase clears z = 1.96 for this theory.</p>;
  return (
    <div className="hbars">
      {rows.map((r) => (
        <div className="hbar" key={r.ngram} title={`${r.ngram}: z = ${r.z.toFixed(2)}`}>
          <span className="k">{r.ngram}</span>
          <span className="area">
            <i style={{ left: 0, width: `${(r.z / zMax) * 100}%`, background: COLOR[lab] }} />
          </span>
          <span className="v">z {r.z.toFixed(1)}</span>
        </div>
      ))}
    </div>
  );
}

function Gestures({ lab, rows }: { lab: Lab; rows: NonNullable<Insights["video"]> }) {
  const [tip, setTip] = useState<{ i: number; y: number } | null>(null);
  if (!rows.length) return <p className="note">No gesture feature was seen often enough (at least 20 times).</p>;
  const l2 = (v: number | null) => (v != null && v > 0 ? Math.log2(v) : null);
  const ext = Math.max(0.5, ...rows.flatMap((r) => [Math.abs(l2(r.OR_lo) ?? 0), Math.abs(l2(r.OR_hi) ?? 0), Math.abs(r.log2_OR ?? 0)]));
  const pos = (v: number) => `${50 + (v / ext) * 50}%`;
  const t = tip ? rows[tip.i] : null;
  return (
    <div className="hbars" onMouseLeave={() => setTip(null)}>
      {rows.map((r, i) => {
        const v = r.log2_OR ?? 0;
        const lo = l2(r.OR_lo);
        const hi = l2(r.OR_hi);
        return (
          <div
            className="hbar"
            key={r.feature}
            tabIndex={0}
            onMouseEnter={(e) => setTip({ i, y: (e.currentTarget as HTMLElement).offsetTop })}
            onFocus={(e) => setTip({ i, y: (e.currentTarget as HTMLElement).offsetTop })}
            aria-label={`${r.feature}: odds ratio ${r.OR.toFixed(2)}${lo != null ? `, 95% interval ${r.OR_lo!.toFixed(2)} to ${r.OR_hi!.toFixed(2)}` : ""}`}
          >
            <span className="k">{r.feature.replace(/_/g, " ")}</span>
            <span className="area">
              <i style={{ left: v >= 0 ? "50%" : pos(v), width: `${(Math.abs(v) / ext) * 50}%`, background: r.OR >= 1 ? COLOR[lab] : NEG }} />
              {lo != null && hi != null && <span className="ci" style={{ left: pos(lo), width: `calc(${pos(hi)} - ${pos(lo)})` }} />}
              <span className="zero" style={{ left: "50%" }} />
            </span>
            <span className="v">OR {r.OR.toFixed(2)}</span>
          </div>
        );
      })}
      {t && tip && (
        <div className="tip" style={{ top: tip.y + 22, left: 40 }}>
          <div className="h">{t.feature.replace(/_/g, " ")}</div>
          <div className="r">
            <span>Odds ratio</span>
            <span className="num">{t.OR.toFixed(2)}</span>
          </div>
          <div className="r">
            <span>95% interval</span>
            <span className="num">{t.OR_lo != null && t.OR_hi != null ? `${t.OR_lo.toFixed(2)} to ${t.OR_hi.toFixed(2)}` : "n/a"}</span>
          </div>
          <div className="r">
            <span>Times seen</span>
            <span className="num">{t.n_x}</span>
          </div>
          <div className="txt">
            {t.OR >= 1 ? "More likely" : "Less likely"} during {NAME[lab].toLowerCase()} than at other times.
          </div>
        </div>
      )}
      <div className="hbar" aria-hidden>
        <span />
        <span className="muted small" style={{ display: "flex", justifyContent: "space-between" }}>
          <span>less likely</span>
          <span>more likely</span>
        </span>
        <span />
      </div>
    </div>
  );
}
