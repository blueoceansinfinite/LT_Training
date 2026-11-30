"""Shared bits for the numbered CLI scripts (script dir is on sys.path, so `import _common` works)."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import config as C  # noqa: E402


def load_dataset():
    if not C.DATASET_PARQUET.exists():
        sys.exit(f"{C.DATASET_PARQUET} missing: run scripts/00_ingest.py and scripts/01_build_dataset.py")
    return pd.read_parquet(C.DATASET_PARQUET)


def name_map():
    from lt.ingest import load_episode_map, name_to_episode
    if not C.EPISODE_MAP.exists():
        sys.exit(f"{C.EPISODE_MAP} missing")
    return name_to_episode(load_episode_map(C.EPISODE_MAP))


def get_logger(name):
    C.LOGS.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(C.LOGS / f"{name}.log", encoding="utf-8")):
            h.setFormatter(fmt)
            log.addHandler(h)
    return log


def add_gpu_args(ap, bs_default):
    ap.add_argument("--bs", type=int, default=bs_default)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-gpu-mem", dest="max_gpu_mem", default=C.MAX_GPU_MEM,
                    help="hard per-process cap on the shared GPU, e.g. 20GiB")
    ap.add_argument("--quant", choices=["4bit", "none"], default="4bit",
                    help="4bit NF4 on CUDA (real runs); none = full precision (CPU tests with a tiny model)")
    ap.add_argument("--allow-draft", dest="allow_draft", action="store_true",
                    help="accept rule files with status=draft (smoke tests only)")
