"""Stage H (M6): measured evidence per visual cue -> rules/review/<LT>_visual_evidence.xlsx  (YOU vet these)

  python scripts/14_visual_evidence.py [--B 1000]

One row per visual_cues entry of rules/<LT>.json: the cue text, the detector rule used (rules/gestures.json
visual_cue_rules), how many lines hit it, odds ratio with episode-clustered CI, Mantel-Haenszel OR, P(LT | hit)
vs base rate, and empty reviewer columns. It never edits the rule JSONs: change strengths there yourself
(or via the review/03b workflow).
"""
import argparse
import json

import _common  # noqa: F401
import pandas as pd

import config as C
from _common import load_dataset
from lt.mining_video import gesture_stats
from lt.rules import load_rules

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args()

df = load_dataset()
F = pd.read_parquet(C.VIDEO_FEATURES).merge(df[["line_id"] + C.LABELS], on="line_id")
F = F[F.has_video & (F.fold >= 0)].reset_index(drop=True)
G = json.loads(C.GESTURES_JSON.read_text(encoding="utf-8"))
cue_rules = G.get("visual_cue_rules", {})
(C.RULES_DIR / "review").mkdir(parents=True, exist_ok=True)
for lab in C.LABELS:
    rules = load_rules(lab, allow_draft=True)
    d = F.dropna(subset=[lab])
    y = d[lab].astype(int).to_numpy()
    rows = []
    for cue in rules.get("visual_cues", []):
        cid = cue["id"]
        r = dict(id=cid, cue=cue.get("cue"), direction=cue.get("direction"), strength=cue.get("strength"),
                 detectable_from=cue.get("detectable_from"), review_note=cue.get("review_note", ""),
                 detector_rule=json.dumps(cue_rules.get(cid)) if cid in cue_rules else "NOT DETECTABLE / no rule")
        col = f"act_cue_{cid}_hit"
        if col in d:
            s = gesture_stats(d[col].fillna(0).astype(int).to_numpy(), y, d.episode_id.to_numpy(), a.B)
            r.update(lines_hit=s["n_x"], episodes_hit=s["episodes_with_x"], OR=s["OR"], OR_lo=s["OR_lo"],
                     OR_hi=s["OR_hi"], MH_OR=s["MH_OR"], MH_lo=s["MH_lo"], MH_hi=s["MH_hi"],
                     p_LT_given_hit=s["p_y_given_x"], base_rate=s["base_rate"])
            want_up = cue.get("direction") != "argues_against"
            if s["n_x"] < 20:
                r["measured"] = "too few hits to judge"
            elif (want_up and s["OR_lo"] > 1) or (not want_up and s["OR_hi"] < 1):
                r["measured"] = "consistent with the stated direction (CI excludes 1)"
            elif (want_up and s["OR_hi"] < 1) or (not want_up and s["OR_lo"] > 1):
                r["measured"] = "OPPOSITE of the stated direction (CI excludes 1)"
            else:
                r["measured"] = "inconclusive (CI includes 1)"
        r.update(reviewer_decision="", reviewer_strength="", reviewer_comment="")
        rows.append(r)
    out = C.RULES_DIR / "review" / f"{lab}_visual_evidence.xlsx"
    pd.DataFrame(rows).to_excel(out, index=False)
    print(f"{out}: {len(rows)} cues")
    print(pd.DataFrame(rows)[[c for c in ["id", "lines_hit", "OR", "OR_lo", "OR_hi", "MH_OR", "measured"]
                              if c in pd.DataFrame(rows)]].to_string(index=False))
