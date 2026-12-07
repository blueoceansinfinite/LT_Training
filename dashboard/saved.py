"""Save and reload a dashboard result next to infer's per-video cache, so a processed lesson opens again in seconds
(and survives a server restart) without re-running the text models.

    work/infer/<video hash>/dashboard/lines.parquet   the results DataFrame (minus the context lists)
                                      seconds.parquet per-second gesture table (S)
                                      events.parquet  gesture events (ev)
                                      info.json       infer.run's info dict + the settings the run used
"""
import json
from pathlib import Path

import pandas as pd

from lt import infer

DIRNAME = "dashboard"


def folder(video):
    return infer.cache_dir(video) / DIRNAME


def save(video, res, settings):
    df, S, ev, info = res
    d = folder(video)
    d.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in ("ctx_before", "ctx_after") if c in df]).to_parquet(d / "lines.parquet", index=False)
    for name, x in (("seconds", S), ("events", ev)):
        p = d / f"{name}.parquet"
        if x is not None:
            x.to_parquet(p, index=False)
        else:
            p.unlink(missing_ok=True)
    (d / "info.json").write_text(json.dumps(dict(info=info, settings=settings), default=str, indent=1), encoding="utf-8")


def exists(video_hash_dir):
    return (Path(video_hash_dir) / DIRNAME / "info.json").exists()


def load(video):
    """-> ((df, S, ev, info), settings) or None when the lesson was never processed with this dashboard."""
    d = folder(video)
    if not (d / "info.json").exists() or not (d / "lines.parquet").exists():
        return None
    meta = json.loads((d / "info.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(d / "lines.parquet")
    S = pd.read_parquet(d / "seconds.parquet") if (d / "seconds.parquet").exists() else None
    ev = pd.read_parquet(d / "events.parquet") if (d / "events.parquet").exists() else None
    return (df, S, ev, meta["info"]), meta.get("settings", {})
