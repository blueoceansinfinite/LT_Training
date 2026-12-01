"""End-to-end CPU run of the script chain on a synthetic coding sheet:
00_ingest -> 01_build_dataset -> 02_mine_text -> 04_run_baselines (tfidf) -> 03_suggest_cues -> 21_evaluate."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from tests.conftest import H1, H2, line, marker

ROOT = Path(__file__).resolve().parents[1]
BEH = ["write down the formula", "sit down silence", "this is known as?", "note down this question"]
COG = ["why is it so?", "what do you understand by this", "just like in your home", "suppose we add one more"]
CON = ["discuss in your group", "each group will identify", "you have to work in a group", "leader will explain"]


def synthetic_sheet(path, n_ep=12, per=40, seed=0):
    rng = np.random.default_rng(seed)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(H1)
    ws.append(H2)
    for ep in range(1, n_ep + 1):
        ws.append(list(marker(f"Episode {ep}- topic {ep}")))
        t = 5
        for k in range(per):
            chunk = (k // 8) % 3
            con_ep = ep in (2, 5, 9)
            beh, cog, con = int(chunk == 0), int(chunk == 1), int(chunk == 2 and con_ep)
            pool = BEH if beh else COG if cog else CON if con else ["okay", "yes sir", "next one"]
            text = pool[rng.integers(len(pool))] + f" w{rng.integers(50)}"
            ws.append(list(line("Teaching" if k == 0 else None, "Speaker1" if k % 3 else "Speaker2", text,
                                f"0:{t // 60:02d}:{t % 60:02d}", beh=beh, cog=2 * cog, con=con)))
            t += int(rng.integers(2, 12))
    wb.save(path)


def run(script, env, *args, ok=(0,)):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], env=env, capture_output=True, text=True)
    assert r.returncode in ok, f"{script} exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r


def test_cpu_pipeline(tmp_path):
    x = tmp_path / "sheet.xlsx"
    synthetic_sheet(x)
    env = dict(os.environ, LT_WORK=str(tmp_path / "work"), LT_EXCEL=str(x), LT_EPISODE_MAP=str(tmp_path / "map.csv"),
               LT_VIDEO_DIR=str(tmp_path / "videos"), LT_RULES_DIR=str(tmp_path / "rules"))
    run("00_ingest.py", env, ok=(2,))
    m = pd.read_csv(tmp_path / "map.csv")
    m["episode_name"] = [f"rec_{e}" for e in m.episode_id]
    m.to_csv(tmp_path / "map.csv", index=False)
    run("00_ingest.py", env)
    r = run("01_build_dataset.py", env)
    assert "480 target lines" in r.stdout
    run("02_mine_text.py", env)
    mining = tmp_path / "work" / "mining"
    assert (mining / "text_constructivism_fold0.csv").exists()
    run("04_run_baselines.py", env, "--config", "tfidf_lr")
    p = pd.read_csv(tmp_path / "work" / "preds" / "cognitivism__tfidf_lr.csv")
    assert len(p) == 480 and p.fold.nunique() == 6
    run("03_suggest_cues.py", env, "--label", "constructivism")
    assert (tmp_path / "rules" / "review" / "constructivism_suggestions.xlsx").exists()
    r = run("21_evaluate.py", env, "--B", "20")
    res = pd.read_csv(tmp_path / "work" / "results.csv")
    assert set(res.label) == {"behaviourism", "cognitivism", "constructivism"}
    assert (res[res.label == "cognitivism"].ROC_AUC > 0.8).all()     # synthetic cues are easy
    assert (tmp_path / "work" / "reports" / "results.md").exists()
    # regression (2026-12-01): a second run must not read its own *.oof.csv outputs as new configs
    run("21_evaluate.py", env, "--B", "20")
    res2 = pd.read_csv(tmp_path / "work" / "results.csv")
    assert not res2.config.str.endswith(".oof").any() and len(res2) == len(res)
    assert not list((tmp_path / "work" / "preds").glob("*.oof.oof.csv"))


def test_apply_review_only_approved_rows(tmp_path):
    """03b merges approved rows into a COPY of a rule file, bumps version, keeps status, backs up."""
    import json
    import shutil
    x = tmp_path / "sheet.xlsx"
    synthetic_sheet(x)
    env = dict(os.environ, LT_WORK=str(tmp_path / "work"), LT_EXCEL=str(x), LT_EPISODE_MAP=str(tmp_path / "map.csv"),
               LT_VIDEO_DIR=str(tmp_path / "videos"), LT_RULES_DIR=str(tmp_path / "rules"))
    run("00_ingest.py", env, ok=(2,))
    m = pd.read_csv(tmp_path / "map.csv")
    m["episode_name"] = [f"rec_{e}" for e in m.episode_id]
    m.to_csv(tmp_path / "map.csv", index=False)
    run("00_ingest.py", env)
    run("01_build_dataset.py", env)
    run("02_mine_text.py", env, "--label", "constructivism")
    run("03_suggest_cues.py", env, "--label", "constructivism")
    xl = tmp_path / "rules" / "review" / "constructivism_suggestions.xlsx"
    cues = pd.read_excel(xl, sheet_name="cues").astype({"approve (y/n)": object, "target_rule (criterion id)": object})
    ex = pd.read_excel(xl, sheet_name="examples").astype({"approve (y/n)": object, "why": object})
    cues["approve (y/n)"] = ""
    cues.loc[0, "approve (y/n)"] = "y"
    cues.loc[0, "target_rule (criterion id)"] = "CON-I1"
    ex["approve (y/n)"] = ""
    ex.loc[0, "approve (y/n)"] = "y"
    ex.loc[0, "why"] = "group task"
    with pd.ExcelWriter(xl) as w:
        cues.to_excel(w, sheet_name="cues", index=False)
        ex.to_excel(w, sheet_name="examples", index=False)
    rf = tmp_path / "constructivism.json"
    shutil.copy(ROOT / "rules" / "constructivism.json", rf)
    before = json.loads(rf.read_text())
    run("03b_apply_review.py", env, "--label", "constructivism", "--reviewer", "T", "--rules_file", str(rf))
    after = json.loads(rf.read_text())
    assert after["version"] == "0.2" and after["status"] == before["status"] == "draft"
    assert after["review"]["reviewed_by"] == "T"
    i1 = next(c for c in after["inclusion_criteria"] if c["id"] == "CON-I1")
    assert cues.ngram[0] in i1["cue_phrases"]
    n_added = (len(after["few_shot_examples"]) + len(after["negative_examples"])
               - len(before["few_shot_examples"]) - len(before["negative_examples"]))
    assert n_added == 1
    assert (tmp_path / "backup" / "constructivism_v0.1.json").exists()
