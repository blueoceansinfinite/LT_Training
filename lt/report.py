"""Small markdown helpers (no tabulate dependency)."""
import math

import pandas as pd


def _fmt(v, nd=3):
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.{nd}f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame, nd=3, index=False):
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(_fmt(v, nd) for v in row) + " |")
    return "\n".join(out)


def md_kv(d):
    return "\n".join(f"- **{k}**: {v}" for k, v in d.items())
