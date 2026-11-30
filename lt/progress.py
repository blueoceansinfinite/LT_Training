"""Live progress records: work/logs/progress/<run>.json (read by scripts/status.py)."""
import json
import time


def write(name, **kw):
    import config as C
    d = C.LOGS / "progress"
    d.mkdir(parents=True, exist_ok=True)
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    kw["updated_ts"] = time.time()
    tmp = d / f"{name}.json.tmp"
    tmp.write_text(json.dumps(kw, default=str), encoding="utf-8")
    tmp.replace(d / f"{name}.json")


def fmt_eta(sec):
    if sec is None or sec != sec or sec < 0:
        return "?"
    h, r = divmod(int(sec), 3600)
    return f"{h}h{r // 60:02d}m" if h else f"{r // 60}m{r % 60:02d}s"
