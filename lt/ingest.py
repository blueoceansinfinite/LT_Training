"""Stage A: parse the Excel coding sheet into the canonical line table.

Every decision the parser makes is recorded in a diagnostics dict, so the ingest report
can show it. The parser never re-sorts lines: sheet order is the order.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LT_FULL = {
    "behaviourism": ("behaviourism", "behaviorism"),
    "cognitivism": ("cognitivism",),
    "constructivism": ("constructivism",),
}

# ----------------------------------------------------------------------------------------
# small parsers
# ----------------------------------------------------------------------------------------

_HMS = re.compile(r"^(\d{1,2}):(\d{1,2}):(\d{1,2})(?:[.,](\d+))?$")
_MS = re.compile(r"^(\d{1,3}):(\d{1,2})(?:[.,](\d+))?$")
_NUM = re.compile(r"^\d+(?:\.\d+)?$")


def _blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip() == ""


def parse_timestamp(v):
    """Return (seconds | None, kind). Handles datetime.time, timedelta, datetime (Excel 1899/1900
    epoch), Excel day-fraction floats, and strings h:mm:ss, mm:ss, hh:mm:ss.cc."""
    if _blank(v):
        return None, "none"
    if isinstance(v, bool):
        return None, "bad"
    if isinstance(v, dt.datetime):
        # Excel durations: day 0 = 1899-12-30 (openpyxl epoch), so 1899-12-31 00:10 = 24:10:00
        if v.year in (1899, 1900):
            return (v - dt.datetime(1899, 12, 30)).total_seconds(), "datetime"
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6, "datetime"
    if isinstance(v, dt.time):
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6, "time"
    if isinstance(v, dt.timedelta):
        return v.total_seconds(), "timedelta"
    if isinstance(v, (int, float, np.integer, np.floating)):
        x = float(v)
        if x < 0:
            return None, "bad"
        if x < 1:                       # Excel day fraction: 0.0161 -> 1391 s (0:23:11)
            return x * 86400.0, "dayfrac"
        return x, "seconds"            # GUESS: a number >= 1 is seconds (flagged as its own kind)
    s = str(v).strip()
    m = _HMS.match(s)
    if m:
        h, mi, se, fr = m.groups()
        return int(h) * 3600 + int(mi) * 60 + int(se) + (float("0." + fr) if fr else 0.0), "str_hms"
    m = _MS.match(s)
    if m:
        mi, se, fr = m.groups()
        return int(mi) * 60 + int(se) + (float("0." + fr) if fr else 0.0), "str_ms"
    if _NUM.match(s):
        return parse_timestamp(float(s))[0], "str_num"
    return None, "bad"


_YES = {"y", "yes", "x", "✓", "✔", "true"}
_NO = {"n", "no", "false", "-"}


def parse_label(v):
    """Return (0 | 1 | None, kind). Any non-zero number = present (brief). Blank -> None."""
    if _blank(v):
        return None, "blank"
    if isinstance(v, bool):
        return int(v), "one" if v else "zero"
    if isinstance(v, (int, float, np.integer, np.floating)):
        x = float(v)
        if x == 0:
            return 0, "zero"
        return 1, "one" if x == 1 else "code"
    s = str(v).strip().lower()
    try:
        return parse_label(float(s))
    except ValueError:
        pass
    if s in _YES:
        return 1, "text_yes"
    if s in _NO:
        return 0, "text_no"
    return None, "text_bad"


def norm_section(v):
    """-> (canonical | raw | None, ok)."""
    if _blank(v):
        return None, True
    t = re.sub(r"[^a-z]", "", str(v).lower())
    if not t:
        return None, True
    if t.startswith("pre"):
        return "Preassessment", True
    if "asses" in t:
        return "Assessment", True
    if "teach" in t:
        return "Teaching", True
    return str(v).strip(), False


def norm_speaker(v):
    """-> (canonical | raw | None, ok). 'Speaker 1' / 'speaker1' -> 'Speaker1'; 'Speaker1&2' kept as is."""
    if _blank(v):
        return None, True
    t = re.sub(r"\s+", "", str(v)).lower()
    m = re.fullmatch(r"speaker(\d+)", t)
    if m:
        return f"Speaker{int(m.group(1))}", True
    m = re.fullmatch(r"speaker(\d+)(?:&|and|,|/|\+)(?:speaker)?(\d+)", t)
    if m:
        return f"Speaker{int(m.group(1))}&{int(m.group(2))}", True
    return str(v).strip(), False


_GLUE = re.compile(r"^\s*(speaker\s*\d+(?:\s*(?:&|and)\s*\d+)?)\s*[:\-–]\s*(.*)$", re.I | re.S)


def split_glued_speaker(speaker_cell, text_cell):
    """Handle 'Speaker 2:yes maam 245' in either the speaker cell or the transcript cell.
    Returns (speaker_raw | None, text, glued: bool)."""
    spk = None if _blank(speaker_cell) else str(speaker_cell).strip()
    txt = "" if _blank(text_cell) else str(text_cell).strip()
    if spk:
        m = _GLUE.match(spk)
        if m and m.group(2).strip():
            rest = m.group(2).strip()
            return m.group(1), (rest + (" " + txt if txt else "")).strip(), True
    m = _GLUE.match(txt)
    if m:
        if spk is None or norm_speaker(spk)[0] == norm_speaker(m.group(1))[0]:
            return m.group(1), m.group(2).strip(), True
    return spk, txt, False


_PAREN = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")
_QUOTE = re.compile(r"(?<![\w'])'([^'\n]{2,80}?)'(?![\w])")


def extract_annotations(text):
    """Move inline coder notes ('(writing on board)', '[...]', quoted ''cleans boards'') out of the
    text. Apostrophes inside words (don't, students') are untouched. Returns (clean_text, annotation)."""
    notes = []

    def grab(m):
        g = next(x for x in m.groups() if x is not None).strip()
        if g:
            notes.append(g)
        return " "

    t = _PAREN.sub(grab, text or "")
    t = _QUOTE.sub(grab, t)
    t = re.sub(r"\s+", " ", t).strip()
    return t, "; ".join(notes)


_EP = re.compile(r"^\s*episode\s*[-–:#.]?\s*(\d+)\s*(?:[-–:.)]+\s*)?(.*)$", re.I | re.S)
_NUM_ONLY = re.compile(r"^\s*(\d{1,3})\s*[.)]?\s*$")
_NUM_TITLE = re.compile(r"^\s*(\d{1,3})\s*[-–:.)]\s*([A-Za-z].*)$", re.S)


def match_episode_marker(cell, allow_number_only):
    """-> (number, title, method) or None."""
    if _blank(cell):
        return None
    if isinstance(cell, (int, float, np.integer, np.floating)) and not isinstance(cell, bool):
        if allow_number_only and float(cell).is_integer() and 0 < cell < 1000:
            return int(cell), "", "number_only"
        return None
    s = str(cell)
    m = _EP.match(s)
    if m:
        return int(m.group(1)), m.group(2).strip(), "episode_text"
    if allow_number_only:
        m = _NUM_ONLY.match(s)
        if m:
            return int(m.group(1)), "", "number_only"
        m = _NUM_TITLE.match(s)
        if m:
            return int(m.group(1)), m.group(2).strip(), "number_title"
    return None


# ----------------------------------------------------------------------------------------
# layout
# ----------------------------------------------------------------------------------------

def _norm(v):
    return "" if _blank(v) else re.sub(r"\s+", " ", str(v)).strip().lower()


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def lt_for_header(h):
    """Map a (possibly truncated) header like 'Beha' / 'Cogn' / 'Constru' to an LT by
    prefix match (>= 3 chars) against the full name. 'Cognitive Process' does NOT match."""
    t = re.sub(r"[^a-z]", "", h.lower())
    if len(t) < 3:
        return None
    for lab, fulls in LT_FULL.items():
        for f in fulls:
            if f.startswith(t) or t.startswith(f):
                return lab
    return None


@dataclass
class Layout:
    header_row: int                    # 0-based index into the row list
    sub_row: int | None
    core: dict                         # global/speaker/transcript/time -> col idx
    lt: dict                           # label -> col idx
    extra: dict                        # x_<name> -> col idx
    header_names: set = field(default_factory=set)
    notes: list = field(default_factory=list)
    unnamed: list = field(default_factory=list)    # col idx with no header text


def find_layout(rows, max_scan=40):
    hdr = None
    for i, r in enumerate(rows[:max_scan]):
        cells = [_norm(c) for c in r]
        if any(c.startswith("transcript") for c in cells) and any(c.startswith("speaker") for c in cells):
            hdr = i
            break
    if hdr is None:
        raise ValueError("no header row with 'Transcript' and 'Speaker' in the first %d rows" % max_scan)
    row1 = [_norm(c) for c in rows[hdr]]
    ncol = max(len(r) for r in rows[hdr:hdr + 3])
    row1 += [""] * (ncol - len(row1))
    core = {}
    for j, c in enumerate(row1):
        for key, pref in (("global", "global"), ("speaker", "speaker"), ("transcript", "transcript"), ("time", "time")):
            if key not in core and c.startswith(pref):
                core[key] = j
    for key in ("speaker", "transcript"):
        if key not in core:
            raise ValueError(f"header has no {key} column")
    # second header row?  (no transcript/time content, at least one non-empty string)
    sub = None
    if hdr + 1 < len(rows):
        r2 = list(rows[hdr + 1]) + [None] * ncol
        strs = [c for c in r2[:ncol] if not _blank(c)]
        if (_blank(r2[core["transcript"]]) and ("time" not in core or _blank(r2[core["time"]]))
                and strs and all(isinstance(c, str) for c in strs)):
            sub = hdr + 1
    row2 = [_norm(c) for c in (list(rows[sub]) + [None] * ncol)[:ncol]] if sub is not None else [""] * ncol
    # per-row episode number column (real sheet: 'Episode' in the SECOND header row, column H)
    for j in range(ncol):
        if j not in core.values() and re.fullmatch(r"episode\s*(no\.?|number|id|#)?", row2[j] or row1[j] or ""):
            core["episode"] = j
            break
    # forward-fill group names across merged header cells, but not over core columns
    group, g = [], ""
    for j in range(ncol):
        if j in core.values():
            g = ""
            group.append("")
            continue
        if row1[j]:
            g = row1[j]
        group.append(g)
    lt, extra, notes = {}, {}, []
    cand = defaultdict(list)
    for j in range(ncol):
        if j in core.values():
            continue
        name = row2[j] or row1[j]
        if not name:
            continue
        lab = lt_for_header(name)
        in_lt_group = group[j].startswith("lt") or group[j].startswith("learning")
        if lab:
            cand[lab].append((j, in_lt_group))
    for lab in LT_FULL:
        c = cand.get(lab, [])
        if not c:
            raise ValueError(f"no column found for {lab}")
        pref = [j for j, g in c if g] or [j for j, _ in c]
        if len(pref) > 1:
            notes.append(f"several candidate columns for {lab}: {pref}; using the first")
        lt[lab] = pref[0]
    unnamed = []
    for j in range(ncol):
        if j in core.values() or j in lt.values():
            continue
        name = row2[j] or row1[j]
        if not name:
            unnamed.append(j)                  # header-less column (real sheet: recording names in G)
            continue
        key = "x_" + (_slug(group[j]) + "_" if (row2[j] and group[j]) else "") + _slug(name)
        while key in extra:
            key += "_dup"
        extra[key] = j
    names = {c for c in row1 + row2 if c}
    return Layout(hdr, sub, core, lt, extra, names, notes, unnamed)


def col_letter(j):
    s = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


# ----------------------------------------------------------------------------------------
# main parse
# ----------------------------------------------------------------------------------------

def read_rows(path, sheet=None):
    """Load raw cell values (types preserved) with openpyxl. Cell formatting is ignored."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet is None:
        for ws in wb.worksheets:
            head = [r for _, r in zip(range(40), ws.iter_rows(values_only=True))]
            try:
                find_layout(head)
                sheet = ws.title
                break
            except ValueError:
                continue
        if sheet is None:
            raise ValueError(f"no sheet with a Transcript/Speaker header in {path}: {wb.sheetnames}")
    ws = wb[sheet]
    rows = [tuple(r) for r in ws.iter_rows(values_only=True)]
    sheets = list(wb.sheetnames)
    wb.close()
    return rows, sheet, sheets


def _cell(r, j):
    return r[j] if j is not None and j < len(r) else None


def cell_text(v):
    """Transcript cell -> (text | None, kind). Real sheet: spoken numbers load as int/float (12345, 0.0003),
    and Excel turned one spoken fraction/date into a datetime (2026-02-07). Never use scientific notation;
    a datetime is rendered as an ISO date and flagged (the original typed text is unrecoverable)."""
    if _blank(v):
        return None, "blank"
    if isinstance(v, bool):
        return str(v), "other"
    if isinstance(v, (int, np.integer)):
        return str(int(v)), "number"
    if isinstance(v, (float, np.floating)):
        x = float(v)
        if x.is_integer():
            return str(int(x)), "number"
        s = np.format_float_positional(x, trim="-")
        return s, "number"
    if isinstance(v, dt.datetime):
        return (v.date().isoformat() if v.time() == dt.time(0) else v.isoformat(sep=" ")), "date"
    if isinstance(v, (dt.date, dt.time)):
        return v.isoformat(), "date"
    return str(v), "str"


def parse_rows(rows, cfg=None):
    """rows: list of tuples (row 0 = Excel row 1). Returns (lines DataFrame, diagnostics dict)."""
    import config as C
    cfg = cfg or {}
    MAX_LINE = cfg.get("MAX_LINE_SEC", C.MAX_LINE_SEC)
    LAST = cfg.get("LAST_LINE_SEC", C.LAST_LINE_SEC)
    GAP = cfg.get("GAP_FLAG_SEC", C.GAP_FLAG_SEC)
    RPREV = cfg.get("RESET_PREV_MIN_SEC", C.RESET_PREV_MIN_SEC)
    RCUR = cfg.get("RESET_CUR_MAX_SEC", C.RESET_CUR_MAX_SEC)
    BLANK_AS = cfg.get("LABEL_BLANK_AS", C.LABEL_BLANK_AS)
    KEEP_INLINE = cfg.get("KEEP_INLINE_ANNOTATIONS_IN_TEXT", C.KEEP_INLINE_ANNOTATIONS_IN_TEXT)

    L = find_layout(rows)
    gi, si, ti, tsi = (L.core.get(k) for k in ("global", "speaker", "transcript", "time"))
    D = dict(layout=dict(header_row_excel=L.header_row + 1,
                         sub_header_row_excel=None if L.sub_row is None else L.sub_row + 1,
                         core={k: col_letter(v) for k, v in L.core.items()},
                         lt={k: col_letter(v) for k, v in L.lt.items()},
                         extra={k: col_letter(v) for k, v in L.extra.items()},
                         notes=L.notes),
             markers=[], header_repeats=[], empty_rows=0, before_first_marker=[],
             resets=[], unknown_sections=Counter(), unknown_speakers=Counter(), glued=[],
             bad_timestamps=[], ts_kinds=defaultdict(Counter), label_kinds=defaultdict(lambda: defaultdict(Counter)),
             label_values=defaultdict(lambda: defaultdict(Counter)), text_label_values=[])

    # ---- pass 1: classify rows, detect markers and resets ----
    recs = []          # (excel_row, kind, payload, (sec, kind))
    prev_ts = None
    D["pre_header_rows"] = []
    for i in range(len(rows)):
        if i in (L.header_row, L.sub_row):
            continue
        r = rows[i]
        cells = {k: _cell(r, j) for k, j in L.core.items()}
        ltcells = {lab: _cell(r, j) for lab, j in L.lt.items()}
        excel_row = i + 1
        pre_header = i < L.header_row          # e.g. 'Episode 1- ...' typed above the header row
        if all(_blank(c) for c in r):
            D["empty_rows"] += int(not pre_header)
            continue
        normed = {_norm(c) for c in r if not _blank(c)}
        # a repeated header has no parseable timestamp (real sheet row 9796 is a student saying
        # 'transcription' with a timestamp and labels: that is speech, not a header)
        has_ts = parse_timestamp(cells.get("time"))[0] is not None
        if not has_ts and ((_norm(cells.get("transcript")).startswith("transcript")
                            and _norm(cells.get("speaker")).startswith("speaker"))
                           or (len(normed) >= 3 and normed <= L.header_names)):
            D["header_repeats"].append(excel_row)
            continue
        no_ts = _blank(cells.get("time"))
        no_lab = all(_blank(v) for v in ltcells.values())
        mk = None
        for key in ("global", "transcript", "speaker"):
            c = cells.get(key)
            if c is None:
                continue
            mk = match_episode_marker(c, allow_number_only=(key != "speaker") and no_ts and no_lab)
            if mk:
                # a spoken line that happens to start with "episode" would have a timestamp
                if mk[2] == "episode_text" and not no_ts:
                    mk = None
                    continue
                mk = (*mk, key)
                break
        if mk and mk[2] != "episode_text":
            # a bare number (e.g. a student answer '16') only counts if it continues the sequence
            last = D["markers"][-1]["episode"] if D["markers"] else None
            if last is not None and mk[0] != last + 1:
                D.setdefault("rejected_number_markers", []).append(dict(row=excel_row, value=mk[0]))
                mk = None
        if mk:
            num, title, method, key = mk
            if not title:                      # '3' in column A, title in another cell of the row
                title = next((str(cells[k]).strip() for k in ("transcript", "global", "speaker")
                              if k != key and isinstance(cells.get(k), str) and cells[k].strip()), "")
            D["markers"].append(dict(row=excel_row, episode=num, title=title, method=method,
                                     column=col_letter(L.core[key])))
            recs.append((excel_row, "marker", num, title, None))
            continue
        if pre_header:
            D["pre_header_rows"].append(excel_row)
            continue
        sec, kind = parse_timestamp(cells.get("time"))
        if sec is not None and prev_ts is not None and prev_ts >= RPREV and sec <= RCUR:
            D["resets"].append(dict(row=excel_row, prev=prev_ts, cur=sec))
        if sec is not None:
            prev_ts = sec
        recs.append((excel_row, "line", r, None, (sec, kind)))

    # ---- episode segmentation ----
    # priority: an 'Episode' column > episode marker rows > timestamp resets (resets always used as a cross-check)
    have_markers = bool(D["markers"])
    epi = L.core.get("episode")
    D["episode_method"] = "episode_column" if epi is not None else "markers" if have_markers else "timestamp_reset"
    reset_rows = {x["row"] for x in D["resets"]}
    seg = []           # (episode_id, title, excel_row, row tuple)
    cur, cur_title = None, ""
    if D["episode_method"] == "timestamp_reset":
        cur = 1
    D["episode_cell_problems"] = []
    D["episode_column_starts"] = []    # (episode, first excel row)
    D["marker_vs_column"] = []         # marker number != episode column of the next line
    pending_marker = None
    seen_eps = []
    for excel_row, kind, a, b, ts in recs:
        if kind == "marker":
            if epi is None:
                cur, cur_title = a, b
            else:
                pending_marker = (a, excel_row)
                cur_title = b
            continue
        if epi is not None:
            v = _cell(a, epi)
            num = None
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and float(v).is_integer():
                num = int(v)
            elif isinstance(v, str) and re.fullmatch(r"\s*\d+\s*", v):
                num = int(v)
            if num is None:
                D["episode_cell_problems"].append(dict(row=excel_row, value=None if v is None else str(v),
                                                       inherited=cur))
                num = cur
            if num is not None and num != cur:
                if num in seen_eps:
                    D.setdefault("non_contiguous_episodes", []).append(dict(row=excel_row, episode=num))
                seen_eps.append(num)
                D["episode_column_starts"].append(dict(episode=num, row=excel_row))
                if pending_marker and pending_marker[0] != num:
                    D["marker_vs_column"].append(dict(marker=pending_marker[0], marker_row=pending_marker[1],
                                                      column=num, row=excel_row))
                if not pending_marker:
                    cur_title = ""
                pending_marker = None
                cur = num
        elif D["episode_method"] == "timestamp_reset" and excel_row in reset_rows:
            cur += 1
        if cur is None:
            D["before_first_marker"].append(excel_row)
            continue
        seg.append((cur, cur_title, excel_row, a, ts))

    # cross-check markers vs resets
    marker_first_line = {}
    for k, (excel_row, kind, a, b, _) in enumerate(recs):
        if kind == "marker":
            for excel_row2, kind2, _r2, _b2, ts2 in recs[k + 1:]:
                if kind2 == "marker":
                    break
                if ts2[0] is not None:
                    marker_first_line[a] = excel_row2
                    break
    if epi is not None:                     # the episode column is the boundary signal; markers are optional
        marker_first_line = {s["episode"]: s["row"] for s in D["episode_column_starts"]}
    first_lines = set(marker_first_line.values())
    first_ep = next(iter(marker_first_line), None)
    D["crosscheck"] = dict(
        markers_without_reset=[dict(episode=e, first_line_row=r) for e, r in marker_first_line.items()
                               if r not in reset_rows and e != first_ep],
        resets_without_marker=[x for x in D["resets"] if x["row"] not in first_lines]
        if (have_markers or epi is not None) else [],
    )
    nums = [m["episode"] for m in D["markers"]]
    D["duplicate_marker_numbers"] = sorted(n for n, c in Counter(nums).items() if c > 1)
    D["non_sequential_markers"] = [(a, b) for a, b in zip(nums, nums[1:]) if b != a + 1]

    # ---- pass 2: build lines per episode ----
    out = []
    by_ep = defaultdict(list)
    titles = {}
    for ep, title, excel_row, r, ts in seg:
        by_ep[ep].append((excel_row, r, ts))
        titles.setdefault(ep, title)
    # header-less column whose values sit only on each episode's first row = the coders' recording name
    # (real sheet column G: '6th_sci_svs_1_08', '20220817_105612_12b_phy_mg', ...)
    D["sheet_name_column"] = None
    sheet_names = {}
    for j in L.unnamed:
        vals = [(ep, k, _cell(r, j)) for ep, items in by_ep.items() for k, (_, r, _) in enumerate(items)
                if not _blank(_cell(r, j))]
        if vals and all(k == 0 and isinstance(v, str) for _, k, v in vals) and len(vals) >= max(1, len(by_ep) // 2):
            D["sheet_name_column"] = col_letter(j)
            sheet_names = {ep: str(v).strip() for ep, _, v in vals}
            break
        if vals:
            D.setdefault("unnamed_columns_ignored", []).append(dict(column=col_letter(j), non_blank=len(vals)))
    D["text_cell_kinds"] = Counter()
    D["text_date_cells"] = []
    for ep, items in by_ep.items():
        section = speaker = None
        last_start = None
        last_parsed = None
        ep_rows = []
        for excel_row, r, (sec, kind) in items:
            g_raw = _cell(r, gi)
            s_raw_cell = _cell(r, si)
            t_raw, tkind = cell_text(_cell(r, ti))
            D["text_cell_kinds"][tkind] += 1
            if tkind == "date":
                D["text_date_cells"].append(dict(row=excel_row, episode=ep, value=t_raw))
            ts_raw = _cell(r, tsi)
            spk_raw, text, glued = split_glued_speaker(s_raw_cell, t_raw)
            if glued:
                D["glued"].append(excel_row)
            D["ts_kinds"][ep][kind] += 1
            if kind == "bad":
                D["bad_timestamps"].append(dict(row=excel_row, episode=ep, value=str(ts_raw)))
            clean, note = extract_annotations(text)
            is_ann = False
            if sec is None and kind != "bad" and spk_raw is None and text:
                is_ann = True                       # coder annotation row: no timestamp, no speaker
            if not clean and note:
                is_ann = True                       # the whole text was an annotation, e.g. "(writing on board)"
            if is_ann and not note:
                note, clean = clean, ""
            sec_norm, ok = norm_section(g_raw)
            if not ok:
                D["unknown_sections"][str(g_raw)] += 1
            if sec_norm:
                section = sec_norm
            if not is_ann and spk_raw is not None:
                sp, ok = norm_speaker(spk_raw)
                if not ok:
                    D["unknown_speakers"][str(spk_raw)] += 1
                speaker = sp
            start_inherited = False
            start = sec
            if start is None:
                start, start_inherited = last_start, True
            if sec is not None and not is_ann:
                last_start = sec
            labs = {}
            for lab, j in L.lt.items():
                v = _cell(r, j)
                y, lk = parse_label(v)
                D["label_kinds"][ep][lab][lk] += 1
                if not _blank(v):
                    D["label_values"][ep][lab][str(v)] += 1
                if lk == "text_bad":
                    D["text_label_values"].append(dict(row=excel_row, episode=ep, label=lab, value=str(v)))
                if y is None and lk == "blank" and not is_ann:
                    y = BLANK_AS
                labs[lab] = y
            rec = dict(row_in_sheet=excel_row, episode_id=int(ep), episode_title=titles.get(ep, ""),
                       sheet_episode_name=sheet_names.get(ep, ""),
                       global_encoding=section, global_encoding_raw=None if _blank(g_raw) else str(g_raw).strip(),
                       speaker="" if is_ann else (speaker or ""), speaker_cell_blank=spk_raw is None,
                       text=(text if KEEP_INLINE else clean) if not is_ann else "",
                       text_raw="" if _blank(t_raw) else str(t_raw), annotation=note, is_annotation=is_ann,
                       start=np.nan if start is None else float(start), start_is_inherited=start_inherited,
                       ts_kind=kind, **labs)
            for k, j in L.extra.items():
                v = _cell(r, j)
                rec[k] = None if _blank(v) else (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))
            # timestamp anomalies (parsed, own timestamps only)
            rec["ts_out_of_order"] = bool(sec is not None and last_parsed is not None and sec < last_parsed)
            rec["ts_duplicate"] = bool(sec is not None and last_parsed is not None and sec == last_parsed)
            if sec is not None:
                last_parsed = sec
            ep_rows.append(rec)
        estimate_end_times(ep_rows, MAX_LINE, LAST, GAP)
        out.extend(ep_rows)

    df = pd.DataFrame(out)
    if df.empty:
        return df, D
    df.insert(0, "line_id", np.arange(len(df)))
    # label coding style per episode
    styles = {}
    for ep in df.episode_id.unique():
        kinds = Counter()
        for lab in L.lt:
            kinds.update(D["label_kinds"][ep][lab])
        nz = {k for k in kinds if k in ("one", "code")}
        style = ("all_zero" if not nz else "binary" if nz == {"one"} else "codes" if nz == {"code"} else "mixed")
        if kinds.get("text_yes") or kinds.get("text_no") or kinds.get("text_bad"):
            style += "+text"
        styles[int(ep)] = style
    df["label_coding_style"] = df.episode_id.map(styles)
    D["coding_style"] = styles
    for lab in L.lt:
        df[lab] = df[lab].astype("Int8")
    return df, D


def estimate_end_times(ep_rows, max_line_sec, last_sec, gap_sec):
    """end = next own-timestamped line's start, capped at start + max_line_sec; last line and lines whose
    next start is not later than their own get start + last_sec. In place."""
    own = {k for k, r in enumerate(ep_rows) if not r["start_is_inherited"] and not r["is_annotation"]
           and not math.isnan(r["start"])}
    ptr = None
    # for every row, the next own-timestamped row strictly after it
    next_of = [None] * len(ep_rows)
    for k in range(len(ep_rows) - 1, -1, -1):
        next_of[k] = ptr
        if k in own:
            ptr = k
    for k, r in enumerate(ep_rows):
        s = r["start"]
        r["end_is_estimated"] = True
        r["gap_after_sec"] = np.nan
        if math.isnan(s):
            r["end"] = np.nan
            continue
        j = next_of[k]
        if j is None:
            r["end"] = s + last_sec
            continue
        ns = ep_rows[j]["start"]
        if ns > s:
            r["end"] = min(ns, s + max_line_sec)
            if ns - s > gap_sec:
                r["gap_after_sec"] = ns - s
        else:
            r["end"] = s + last_sec


# ----------------------------------------------------------------------------------------
# episode map
# ----------------------------------------------------------------------------------------

MAP_COLS = ["episode_id", "episode_name", "video_file", "offset_sec", "teacher_speaker", "is_hidesign", "notes"]


def episode_map_template(df, video_dir, pattern):
    from pathlib import Path
    vids = {p.name for p in Path(video_dir).glob("*")} if Path(video_dir).exists() else set()
    rows = []
    for ep in sorted(df.episode_id.unique()):
        name = pattern.format(episode_id=ep)
        notes = "video found" if name in vids else "video_file GUESSED from pattern - confirm"
        title = df.loc[df.episode_id == ep, "episode_title"].iloc[0]
        if title:
            notes += f"; sheet title: {title}"
        if "sheet_episode_name" in df.columns:
            sn = df.loc[df.episode_id == ep, "sheet_episode_name"].iloc[0]
            if sn:
                notes += f"; sheet recording name: {sn}"
        rows.append(dict(episode_id=int(ep), episode_name="", video_file=name, offset_sec=0.0,
                         teacher_speaker="Speaker1", is_hidesign=0, notes=notes))
    return pd.DataFrame(rows, columns=MAP_COLS)


def load_episode_map(path):
    m = pd.read_csv(path, dtype={"episode_name": str, "video_file": str, "teacher_speaker": str})
    missing = [c for c in MAP_COLS[:-1] if c not in m.columns]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    m["episode_name"] = m["episode_name"].fillna("")
    m["teacher_speaker"] = m["teacher_speaker"].fillna("Speaker1")
    m["offset_sec"] = m["offset_sec"].fillna(0.0).astype(float)
    m["is_hidesign"] = m["is_hidesign"].fillna(0).astype(int).astype(bool)
    return m


def name_to_episode(emap):
    """recording name (lower-cased) -> episode_id. 'episode_name' may hold several aliases split by ';'."""
    d = {}
    for ep, names in zip(emap.episode_id, emap.episode_name):
        for n in str(names).split(";"):
            n = n.strip().lower()
            if n:
                d[n] = int(ep)
    return d


def apply_episode_map(df, emap, default_teacher="Speaker1"):
    m = emap.set_index("episode_id")
    df = df.copy()
    df["episode_name"] = df.episode_id.map(m["episode_name"]).fillna("")
    df["video_id"] = df.episode_id.map(m["video_file"]).fillna("").map(lambda s: s.rsplit(".", 1)[0] if s else "")
    df["offset_sec"] = df.episode_id.map(m["offset_sec"]).fillna(0.0)
    df["is_hidesign"] = df.episode_id.map(m["is_hidesign"]).fillna(False).astype(bool)
    teach = df.episode_id.map(m["teacher_speaker"]).fillna(default_teacher)
    df["is_teacher"] = (df.speaker == teach) & ~df.is_annotation
    return df


CANON_ORDER = ["line_id", "episode_id", "episode_name", "episode_title", "sheet_episode_name", "video_id", "row_in_sheet",
               "global_encoding", "speaker", "is_teacher", "text", "annotation", "is_annotation", "start", "end",
               "end_is_estimated", "behaviourism", "cognitivism", "constructivism", "label_coding_style"]


def canonical(df):
    rest = [c for c in df.columns if c not in CANON_ORDER]
    df = df[[c for c in CANON_ORDER if c in df.columns] + rest].copy()
    for c in df.columns:
        if c.startswith("x_") and df[c].dtype == object:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() == df[c].notna().sum():
                df[c] = num
            else:                                   # mixed numbers/text: keep as text for parquet
                df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v))
    return df
