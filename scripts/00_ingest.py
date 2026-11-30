"""Stage A: coding sheet (xlsx) -> work/lines.parquet + work/reports/ingest.md

    python scripts/00_ingest.py [--excel PATH] [--sheet NAME] [--map data/episode_map.csv]

If the episode map does not exist, a template is written next to it and the script stops (exit 2):
fill in episode_name (recording names used in the rule JSONs; ';' separates aliases),
check video_file / teacher_speaker / is_hidesign, then rerun.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from lt import ingest as I  # noqa: E402
from lt.ingest_report import build_report  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--excel", type=Path, default=C.EXCEL_PATH)
ap.add_argument("--sheet", default=C.SHEET_NAME)
ap.add_argument("--map", type=Path, default=C.EPISODE_MAP)
ap.add_argument("--video_dir", type=Path, default=C.VIDEO_DIR)
a = ap.parse_args()

if not a.excel.exists():
    sys.exit(f"coding sheet not found: {a.excel}  (set LT_EXCEL or pass --excel)")
for d in (C.WORK, C.REPORTS, C.LOGS):
    d.mkdir(parents=True, exist_ok=True)

rows, sheet, sheets = I.read_rows(a.excel, a.sheet)
print(f"sheet {sheet!r} of {sheets}: {len(rows)} rows")
df, D = I.parse_rows(rows)
print(f"episodes: {df.episode_id.nunique()} via {D['episode_method']}; lines: {len(df)}")
for m in D["markers"]:
    print(f"  marker row {m['row']:>6} col {m['column']}: episode {m['episode']:>3}  {m['title'][:60]!r}  [{m['method']}]")

videos = sorted(p.name for p in a.video_dir.glob("*.mp4")) if a.video_dir.exists() else None
meta = {"source": f"{a.excel.name} / sheet '{sheet}' (all sheets: {sheets})",
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "rows in sheet": len(rows), "expected episodes": C.N_EPISODES_EXPECTED,
        "blank label as": C.LABEL_BLANK_AS, "gap flag sec": C.GAP_FLAG_SEC,
        "MAX_LINE_SEC": C.MAX_LINE_SEC, "video dir": f"{a.video_dir} ({'%d mp4' % len(videos) if videos is not None else 'not found'})"}

stop = False
if a.map.exists():
    emap = I.load_episode_map(a.map)
    df = I.apply_episode_map(df, emap, C.DEFAULT_TEACHER_SPEAKER)
else:
    a.map.parent.mkdir(parents=True, exist_ok=True)
    tmpl = I.episode_map_template(df, a.video_dir, C.VIDEO_NAME_PATTERN)
    tmpl.to_csv(a.map, index=False)
    emap = tmpl.assign(is_hidesign=tmpl.is_hidesign.astype(bool))
    stop = True
    meta["EPISODE MAP"] = f"TEMPLATE written to {a.map}: fill it in, then rerun"

rep = build_report(df, D, meta, emap, videos)
(C.REPORTS / "ingest.md").write_text(rep, encoding="utf-8")
json.dump({k: v for k, v in D.items() if k in ("layout", "markers", "crosscheck", "coding_style", "episode_method")},
          open(C.LOGS / "ingest_diagnostics.json", "w", encoding="utf-8"), indent=1, default=str)
print(f"report: {C.REPORTS / 'ingest.md'}")
if df.episode_id.nunique() != C.N_EPISODES_EXPECTED:
    print(f"WARNING: {df.episode_id.nunique()} episodes found, expected {C.N_EPISODES_EXPECTED}")
if stop:
    print(f"episode map template written to {a.map}. Fill in episode_name etc., then rerun. Stopping.")
    sys.exit(2)

df = I.canonical(df)
df.to_parquet(C.LINES_PARQUET, index=False)
print(f"wrote {C.LINES_PARQUET}: {len(df)} rows ({int((~df.is_annotation).sum())} target lines)")
