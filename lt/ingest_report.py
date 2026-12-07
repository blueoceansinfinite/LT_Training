"""Ingest report: every number here is computed from the parsed table."""
from collections import Counter

import numpy as np
import pandas as pd

from lt.report import md_kv, md_table

LABELS = ["behaviourism", "cognitivism", "constructivism"]


def run_lengths(y):
    """Lengths of consecutive runs of 1 and of 0 in a sequence (NA breaks nothing; it is dropped first)."""
    y = [int(v) for v in y if not pd.isna(v)]
    runs = {0: [], 1: []}
    if not y:
        return runs
    cur, n = y[0], 1
    for v in y[1:]:
        if v == cur:
            n += 1
        else:
            runs[cur].append(n)
            cur, n = v, 1
    runs[cur].append(n)
    return runs


def run_length_table(df):
    rows = []
    for lab in LABELS:
        r1, r0 = [], []
        for _, g in df.groupby("episode_id", sort=False):
            rr = run_lengths(g[lab].tolist())
            r1 += rr[1]
            r0 += rr[0]
        for val, rr in ((1, r1), (0, r0)):
            a = np.array(rr) if rr else np.array([np.nan])
            rows.append(dict(label=lab, value=val, n_runs=len(rr), mean=float(np.nanmean(a)),
                             median=float(np.nanmedian(a)), p90=float(np.nanpercentile(a, 90)),
                             max=float(np.nanmax(a)), singletons=int(sum(x == 1 for x in rr))))
    return pd.DataFrame(rows)


def build_report(df, D, meta, emap=None, videos=None):
    T = df[~df.is_annotation].copy()            # target lines
    out = ["# Ingest report", "", md_kv(meta), ""]

    L = D["layout"]
    out += ["## Sheet layout (detected)", "",
            md_kv({"header row (Excel)": L["header_row_excel"], "second header row": L["sub_header_row_excel"],
                   "core columns": L["core"], "LT columns": L["lt"]}), "",
            f"Ignored code columns (kept as `x_*`, never model inputs): "
            f"{', '.join(f'{k}={v}' for k, v in L['extra'].items()) or 'none in this sheet'}", ""]
    missing = [n for k, n in (("global", "Global encoding"), ("time", "Time stamp")) if k not in L["core"]]
    if not any("metacog" in k or "knowledge" in k for k in L["extra"]):
        missing.append("Knowledge / Cognitive Process / 21st-CS code columns")
    if missing:
        out += [f"**Columns the brief expects but this sheet does not have:** {', '.join(missing)}.", ""]
    if D.get("sheet_name_column"):
        out += [f"Header-less column {D['sheet_name_column']} holds a recording name on each episode's first row; "
                "kept as `sheet_episode_name` (a hint for `episode_map.csv`, not used by models).", ""]
    if D.get("unnamed_columns_ignored"):
        out += [f"Header-less columns ignored: {D['unnamed_columns_ignored']}", ""]
    if L["notes"]:
        out += ["Layout notes: " + "; ".join(L["notes"]), ""]

    # episodes
    n_ep = df.episode_id.nunique()
    out += ["## Episodes", "", f"Detection method: **{D['episode_method']}**. Episodes found: **{n_ep}** "
            f"(expected {meta.get('expected episodes')}).", ""]
    if D["markers"]:
        out += ["### Every marker found", "", md_table(pd.DataFrame(D["markers"])), ""]
    if D["episode_method"] == "episode_column":
        out += [f"Episode column {L['core'].get('episode')}: {len(D['episode_column_starts'])} contiguous blocks; "
                f"cells that are blank/non-integer (inherited previous): {D['episode_cell_problems'] or 'none'}; "
                f"episode numbers that reappear after another episode: {D.get('non_contiguous_episodes') or 'none'}; "
                f"markers disagreeing with the column: {D['marker_vs_column'] or 'none'}.", ""]
    for k, title in (("duplicate_marker_numbers", "Duplicate marker numbers"),
                     ("non_sequential_markers", "Non-sequential markers (prev, next)"),
                     ("rejected_number_markers", "Number-only cells NOT accepted as markers (out of sequence)"),
                     ("before_first_marker", "Rows before the first marker (dropped)"),
                     ("header_repeats", "Repeated header rows (skipped)")):
        v = D.get(k)
        if v:
            out += [f"- **{title}**: {v}"]
    if D.get("episode_column_starts"):
        out += ["", "<details><summary>first row of every episode (episode column)</summary>", "",
                md_table(pd.DataFrame(D["episode_column_starts"])), "", "</details>"]
    cc = D["crosscheck"]
    out += ["", "### Cross-check with timestamp resets (boundaries = episode column or markers)", "",
            f"- timestamp resets seen: {len(D['resets'])}",
            f"- episode starts whose first line is NOT a reset: {cc['markers_without_reset'] or 'none'}",
            f"- resets with NO episode start (possible missed episode boundary): "
            f"{[(r['row'], round(r['prev']), round(r['cur'])) for r in cc['resets_without_marker']] or 'none'}", ""]

    # per-episode table
    per = []
    for ep, g in df.groupby("episode_id", sort=True):
        t = g[~g.is_annotation]
        st = t.start.dropna()
        spk = Counter(t.speaker)
        title = g.episode_title.iloc[0] or (g.sheet_episode_name.iloc[0] if "sheet_episode_name" in g else "")
        row = dict(episode=ep, title=title[:40], first_row=int(g.row_in_sheet.min()),
                   last_row=int(g.row_in_sheet.max()), lines=len(t), annotations=int(g.is_annotation.sum()),
                   duration_min=round((st.max() - st.min()) / 60, 1) if len(st) else np.nan,
                   speaker1_share=round(spk.get("Speaker1", 0) / max(len(t), 1), 2),
                   speakers=" ".join(f"{k}:{v}" for k, v in spk.most_common(4)),
                   style=D["coding_style"].get(ep, ""))
        for lab in LABELS:
            row[lab[:3]] = round(float(t[lab].astype(float).mean()), 3)
        per.append(row)
    out += ["### Lines, duration, speakers and prevalence per episode", "",
            "`speaker1_share` is shown so the teacher assumption (Speaker1 = teacher) can be verified per episode.", "",
            md_table(pd.DataFrame(per)), ""]

    # label values
    lv = []
    for ep in sorted(D["label_values"]):
        for lab in LABELS:
            kinds = D["label_kinds"][ep][lab]
            lv.append(dict(episode=ep, label=lab, values=dict(D["label_values"][ep][lab]),
                           blank=kinds.get("blank", 0), text=kinds.get("text_yes", 0) + kinds.get("text_no", 0) + kinds.get("text_bad", 0)))
    lv = pd.DataFrame(lv)
    out += ["## Label coding style", "",
            "Any non-zero value = present. Blank LT cells on spoken lines count as "
            f"{meta.get('blank label as')} (config `LABEL_BLANK_AS`, a guess to confirm).", "",
            md_table(pd.DataFrame([dict(style=s, episodes=n) for s, n in Counter(D["coding_style"].values()).items()])), "",
            "<details><summary>raw values per episode and LT</summary>", "", md_table(lv), "", "</details>", ""]
    if D["text_label_values"]:
        out += ["Unparseable text labels (treated as missing):", "", md_table(pd.DataFrame(D["text_label_values"])), ""]

    # prevalence and co-occurrence
    Y = T[LABELS].astype(float)
    out += ["## Label prevalence (target lines, annotation rows excluded)", "",
            md_table(pd.DataFrame(dict(label=LABELS, positives=[int(Y[l].sum()) for l in LABELS],
                                       n=[int(Y[l].notna().sum()) for l in LABELS],
                                       prevalence=[float(Y[l].mean()) for l in LABELS],
                                       episodes_with_any=[int(T.groupby('episode_id')[l].max().astype(float).sum()) for l in LABELS]))), ""]
    co = pd.DataFrame([[int(((Y[a] == 1) & (Y[b] == 1)).sum()) for b in LABELS] for a in LABELS],
                      index=[l[:3] for l in LABELS], columns=[l[:3] for l in LABELS])
    combo = Y.fillna(-1).astype(int).astype(str).agg("".join, axis=1).value_counts()
    out += ["### Co-occurrence (count of lines with both = 1)", "", md_table(co, index=True), "",
            "### Label combinations (BEH COG CON; -1 = missing)", "",
            md_table(combo.rename_axis("combo").reset_index(name="lines")), ""]

    out += ["## Run lengths (consecutive target lines with the same label, within episode)", "",
            "Labels come in runs (activity chunks): lines are not independent.", "", md_table(run_length_table(T), nd=1), ""]

    # timestamps
    kinds = Counter()
    for ep, c in D["ts_kinds"].items():
        kinds.update(c)
    gaps = T[T.gap_after_sec.notna()][["episode_id", "row_in_sheet", "start", "gap_after_sec"]]
    ooo = T[T.ts_out_of_order][["episode_id", "row_in_sheet", "start"]]
    dup = T[T.ts_duplicate][["episode_id", "row_in_sheet", "start"]]
    out += ["## Timestamp anomalies", "", f"Timestamp value kinds: {dict(kinds)}", "",
            md_table(pd.DataFrame([
                dict(anomaly="out of order (earlier than previous line)", lines=len(ooo), episodes=ooo.episode_id.nunique()),
                dict(anomaly="duplicate of previous line", lines=len(dup), episodes=dup.episode_id.nunique()),
                dict(anomaly=f"gap > {meta.get('gap flag sec')} s to next line", lines=len(gaps), episodes=gaps.episode_id.nunique()),
                dict(anomaly="missing timestamp (inherited previous)", lines=int(T.start_is_inherited.sum()), episodes=T[T.start_is_inherited].episode_id.nunique()),
                dict(anomaly="unparseable timestamp", lines=len(D["bad_timestamps"]), episodes=len({b['episode'] for b in D['bad_timestamps']})),
            ])), ""]
    if len(ooo):
        out += ["<details><summary>out-of-order rows</summary>", "", md_table(ooo, nd=1), "", "</details>", ""]
    if len(gaps):
        out += ["<details><summary>gaps</summary>", "", md_table(gaps, nd=1), "", "</details>", ""]
    if D["bad_timestamps"]:
        out += ["<details><summary>unparseable timestamps</summary>", "", md_table(pd.DataFrame(D["bad_timestamps"][:200])), "", "</details>", ""]

    # text quirks
    out += ["## Text quirks", "",
            md_kv({"annotation-only rows": int(df.is_annotation.sum()),
                   "lines with inline annotations moved out of text": int(((df.annotation != "") & ~df.is_annotation).sum()),
                   "glued speaker cells split": len(D["glued"]),
                   "unknown section spellings": dict(D["unknown_sections"]) or "none",
                   "unknown speaker spellings": dict(D["unknown_speakers"]) or "none",
                   "empty target lines (no text after cleaning)": int((T.text == "").sum()),
                   "transcript cell types": dict(D.get("text_cell_kinds", {})),
                   "speaker values (target lines)": dict(Counter(T.speaker).most_common())}), ""]
    if D.get("text_date_cells"):
        out += ["**Transcript cells Excel auto-converted to a date** (original typed text lost; check the source):", "",
                md_table(pd.DataFrame(D["text_date_cells"])), ""]
    A = df[df.is_annotation]
    lab_ann = A[(A[LABELS].astype(float).fillna(0) > 0).any(axis=1)]
    if len(A):
        out += ["### Annotation rows (excluded from targets) - check these really are coder notes", "",
                f"{len(A)} rows; {len(lab_ann)} of them carry a non-zero LT label (if many are real speech, the "
                "'no timestamp + no speaker = annotation' rule is wrong for this sheet).", "",
                md_table(A[["episode_id", "row_in_sheet", "annotation"] + LABELS].head(25)), ""]

    # MK analysis (allowed: analysis only)
    mk = [c for c in df.columns if c.startswith("x_") and "metacog" in c]
    if mk:
        m = T[mk[0]].fillna(0).map(lambda v: float(v) != 0 if str(v).replace(".", "", 1).isdigit() else bool(v))
        both = int((m & (T.behaviourism == 1)).sum())
        out += ["## Analysis only: Metacognitive Knowledge vs Behaviourism (SH-7 / BEH-X1)", "",
                f"Column `{mk[0]}`: {int(m.sum())} MK lines, of which {both} are also coded Behaviourism "
                f"and {int((m & (T.cognitivism == 1)).sum())} Cognitivism. (Never used as a model input.)", ""]

    # mapping
    if emap is not None:
        out += ["## Episode map", ""]
        miss_name = emap[emap.episode_name == ""].episode_id.tolist()
        out += [f"- episodes without `episode_name`: {miss_name or 'none'}"]
        if videos is not None:
            have = set(videos)
            unm = [v for v in emap.video_file if v not in have]
            extra = sorted(have - set(emap.video_file))
            out += [f"- mapped video files not found in the video dir: {unm or 'none'}",
                    f"- video files not in the map (unmapped videos): {extra or 'none'}"]
        not_in_sheet = sorted(set(emap.episode_id) - set(df.episode_id))
        not_in_map = sorted(set(df.episode_id) - set(emap.episode_id))
        out += [f"- map episodes not found in the sheet: {not_in_sheet or 'none'}",
                f"- sheet episodes missing from the map: {not_in_map or 'none'}", ""]
    return "\n".join(out)
