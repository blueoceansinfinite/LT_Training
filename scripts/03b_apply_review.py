"""Merge HUMAN-APPROVED rows (approve = y) from rules/review/<LT>_suggestions.xlsx into rules/<LT>.json.
This is the only code path that writes a rule file. It bumps `version`, sets review.reviewed_by and
review.date, keeps `status` unchanged (you set 'approved' yourself), validates, and backs up the old file.

  python scripts/03b_apply_review.py --label constructivism --reviewer "initials" [--dry-run]
"""
import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

import config as C
from _common import load_dataset
from lt.rules import rule_path, validate

ap = argparse.ArgumentParser()
ap.add_argument("--label", choices=C.LABELS, required=True)
ap.add_argument("--reviewer", required=True)
ap.add_argument("--dry-run", dest="dry", action="store_true")
ap.add_argument("--rules_file", default=None, help="default: rules/<label>.json (or repo root)")
ap.add_argument("--review_file", default=None, help="default: rules/review/<label>_suggestions.xlsx")
a = ap.parse_args()

xl = Path(a.review_file) if a.review_file else C.RULES_DIR / "review" / f"{a.label}_suggestions.xlsx"
path = Path(a.rules_file) if a.rules_file else rule_path(a.label)
obj = json.loads(path.read_text(encoding="utf-8"))
cues = pd.read_excel(xl, sheet_name="cues").fillna("")
exs = pd.read_excel(xl, sheet_name="examples").fillna("")
yes = lambda s: str(s).strip().lower() in ("y", "yes")  # noqa: E731
errors, changes = [], []

crit = {c["id"]: c for c in obj["inclusion_criteria"]}
for i, r in cues[cues["approve (y/n)"].map(yes)].iterrows() if len(cues) else []:
    phrase = (r["edit"] or r["ngram"]).strip()
    cid = str(r["target_rule (criterion id)"]).strip()
    if cid not in crit:
        errors.append(f"cues row {i + 2}: criterion id {cid!r} not in {list(crit)}")
        continue
    if phrase.lower() not in {p.lower() for p in crit[cid]["cue_phrases"]}:
        crit[cid]["cue_phrases"].append(phrase)
        changes.append(f"cue {phrase!r} -> {cid}")

df = load_dataset().set_index("line_id")
short = obj["short_code"].upper()
n_pos = len(obj["few_shot_examples"])
n_neg = len(obj["negative_examples"])
for i, r in exs[exs["approve (y/n)"].map(yes)].iterrows() if len(exs) else []:
    if not str(r["why"]).strip():
        errors.append(f"examples row {i + 2}: approved but 'why' is empty")
        continue
    if not str(r["episode_name"]).strip():
        errors.append(f"examples row {i + 2}: episode {r['episode_id']} has no episode_name in episode_map.csv")
        continue
    line = df.loc[int(r["line_id"])]
    lab = int(line[a.label])
    turn = lambda c: dict(speaker=c["speaker"], text=(c["text"] + (f" [{c['annotation']}]" if c["annotation"] else "")).strip())  # noqa: E731
    target_text = str(r["edit"]).strip() or line.text
    ex = dict(id="", label=lab, also_coded=[l for l in C.LABELS if l != a.label and line[l] == 1],
              source_episode=str(r["episode_name"]).strip(), source_lines=str(int(line.row_in_sheet)),
              global_encoding=line.global_encoding or "", context_before=[turn(c) for c in list(line.ctx_before)[-2:]],
              target=dict(speaker=line.speaker, text=target_text), context_after=[turn(c) for c in list(line.ctx_after)[:2]],
              why=str(r["why"]).strip(), rule_ids=[s.strip() for s in str(r["rule_ids"]).split(",") if s.strip()],
              origin=f"03_suggest_cues (line_id {int(r['line_id'])}); {str(r['comment']).strip()}".strip("; "))
    if lab == 1:
        n_pos += 1
        ex["id"] = f"{short}-EX{n_pos}"
        obj["few_shot_examples"].append(ex)
    else:
        n_neg += 1
        ex["id"] = f"{short}-NEG{n_neg}"
        obj["negative_examples"].append(ex)
    changes.append(f"example {ex['id']} from line {int(r['line_id'])}")

if errors:
    print("NOT applied, fix these rows first:\n  " + "\n  ".join(errors))
    sys.exit(1)
if not changes:
    sys.exit("nothing approved; rule file unchanged")
major, minor = (obj["version"].split(".") + ["0"])[:2]
old_version = obj["version"]
obj["version"] = f"{major}.{int(minor) + 1}"
obj["review"]["reviewed_by"] = a.reviewer
obj["review"]["date"] = dt.date.today().isoformat()
validate(obj)
print("\n".join(changes))
print(f"version {old_version} -> {obj['version']}; status stays {obj['status']!r}")
if a.dry:
    sys.exit("dry run: nothing written")
bk = path.parent / "backup"
bk.mkdir(exist_ok=True)
shutil.copy2(path, bk / f"{a.label}_v{old_version}.json")
path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {path} (backup in {bk})")
