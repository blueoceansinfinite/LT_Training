export function mmss(s: number): string {
  const v = Math.max(0, Math.floor(s));
  const h = Math.floor(v / 3600);
  const m = Math.floor((v % 3600) / 60);
  const sec = String(v % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

export const p2 = (v: number | null | undefined) => (v == null ? "n/a" : v.toFixed(2));
export const pct = (v: number | null | undefined, d = 0) => (v == null ? "n/a" : v.toFixed(d));

/** Last line that starts at or before t (same rule as the Streamlit app). */
export function lineAt<T extends { start: number }>(lines: T[], t: number): number {
  let lo = 0,
    hi = lines.length - 1,
    ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (lines[mid].start <= t) {
      ans = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return ans;
}

/** 'BEH-2:repeat after me, BEH-4:again' -> [['BEH-2','repeat after me'], ...] */
export function parseCues(s: string): [string, string][] {
  return s
    .split(", ")
    .filter((c) => c.includes(":"))
    .map((c) => {
      const k = c.indexOf(":");
      return [c.slice(0, k), c.slice(k + 1)];
    });
}
