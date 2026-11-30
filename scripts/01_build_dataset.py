"""work/lines.parquet -> work/dataset.parquet (target lines, context windows, episode-grouped folds).
Sheet order is kept (never re-sorted by time)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from lt.dataset import build  # noqa: E402
from lt.folds import assert_grouped, fold_table  # noqa: E402
from lt.report import md_table  # noqa: E402

lines = pd.read_parquet(C.LINES_PARQUET)
df = build(lines, C.CONTEXT, C.N_FOLDS, C.SEED, C.HIDESIGN_IDS)
assert_grouped(df)
df.to_parquet(C.DATASET_PARQUET, index=False)
ft = fold_table(df)
print(f"{len(df)} target lines, {df.episode_id.nunique()} episodes, hidesign lines excluded: {(df.fold < 0).sum()}")
print(ft.to_string(index=False))
no_pos = {lab: ft.loc[ft[lab[:3] + '_pos'] == 0, 'fold'].tolist() for lab in C.LABELS}
C.REPORTS.mkdir(parents=True, exist_ok=True)
(C.REPORTS / "folds.md").write_text(
    "# Folds (grouped by episode)\n\n" + md_table(ft) + "\n\nFolds with zero positives (per-fold metrics undefined there): "
    + str(no_pos) + "\n\nEpisode -> fold: " + str(df.groupby('episode_id').fold.first().to_dict()) + "\n", encoding="utf-8")
for lab, f in no_pos.items():
    if f:
        print(f"NOTE: {lab} has no positives in folds {f}")
