"""End-to-end: 00_ingest.py on a synthetic xlsx -> template + stop, then parquet + report."""
import os
import subprocess
import sys
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_ingest_script(sheet_rows, tmp_path):
    wb = openpyxl.Workbook()
    for r in sheet_rows:
        wb.active.append(list(r))
    x = tmp_path / "sheet.xlsx"
    wb.save(x)
    env = dict(os.environ, LT_WORK=str(tmp_path / "work"), LT_EXCEL=str(x),
               LT_EPISODE_MAP=str(tmp_path / "episode_map.csv"), LT_VIDEO_DIR=str(tmp_path / "videos"))
    cmd = [sys.executable, str(ROOT / "scripts" / "00_ingest.py")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert r.returncode == 2, r.stderr + r.stdout              # template written, stop
    m = pd.read_csv(tmp_path / "episode_map.csv")
    assert m.episode_id.tolist() == [1, 2]
    assert (tmp_path / "work" / "reports" / "ingest.md").exists()
    assert not (tmp_path / "work" / "lines.parquet").exists()

    m["episode_name"] = ["ep_one", "ep_two"]
    m.to_csv(tmp_path / "episode_map.csv", index=False)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    df = pd.read_parquet(tmp_path / "work" / "lines.parquet")
    for c in ["line_id", "episode_id", "episode_name", "episode_title", "video_id", "row_in_sheet", "global_encoding",
              "speaker", "is_teacher", "text", "annotation", "is_annotation", "start", "end", "end_is_estimated",
              "behaviourism", "cognitivism", "constructivism", "label_coding_style"]:
        assert c in df.columns, c
    assert any(c.startswith("x_knowledge_") for c in df.columns)
    rep = (tmp_path / "work" / "reports" / "ingest.md").read_text()
    assert "Co-occurrence" in rep and "Run lengths" in rep and "Every marker found" in rep


def test_local_env_with_bom(tmp_path):
    """local.env written by Windows PowerShell/Notepad may start with a UTF-8 BOM; it must still be read."""
    import shutil
    shutil.copy(ROOT / "config.py", tmp_path / "config.py")
    (tmp_path / "local.env").write_bytes("\ufeffLT_EXCEL=D:\\x\\transcription.xlsx\r\nHF_HOME=D:\\hf_cache\r\n".encode("utf-8"))
    env = {k: v for k, v in os.environ.items() if k not in ("LT_EXCEL", "HF_HOME")}
    r = subprocess.run([sys.executable, "-c", "import config, os; print(config.EXCEL_PATH.name, os.environ['HF_HOME'])"],
                       cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "transcription.xlsx D:\\hf_cache" in r.stdout.replace("D:\\x\\", "")
