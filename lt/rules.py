"""Load + validate the human-owned rule JSONs. This module never writes them."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DraftRulesError(RuntimeError):
    pass


def rule_path(label, rules_dir=None):
    """rules/<label>.json; falls back to the repo root (where the drafts were delivered)."""
    for d in [Path(rules_dir)] if rules_dir else [ROOT / "rules", ROOT]:
        p = d / f"{label}.json"
        if p.exists():
            return p
    raise FileNotFoundError(f"{label}.json not found in rules/ or repo root")


def schema_path(rules_dir=None):
    for d in ([Path(rules_dir)] if rules_dir else []) + [ROOT / "rules"]:
        if (d / "schema.json").exists():
            return d / "schema.json"
    raise FileNotFoundError("rules/schema.json")


def validate(obj, schema=None):
    import jsonschema
    schema = schema or json.loads(schema_path().read_text(encoding="utf-8"))
    jsonschema.validate(obj, schema)


def load_rules(label, allow_draft=False, rules_dir=None):
    p = rule_path(label, rules_dir)
    raw = p.read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    validate(obj)
    if obj["label"] != label:
        raise ValueError(f"{p} has label {obj['label']!r}, expected {label!r}")
    if obj["status"] != "approved" and not allow_draft:
        raise DraftRulesError(f"{p.name} is status={obj['status']!r}. Approve it (status: approved) "
                              f"or pass --allow-draft (smoke tests only).")
    obj["_meta"] = dict(path=str(p), version=obj["version"], status=obj["status"],
                        sha256=hashlib.sha256(raw).hexdigest())
    return obj


def rule_meta(rules):
    m = rules["_meta"]
    return dict(rules_version=m["version"], rules_status=m["status"], rules_sha256=m["sha256"][:16])


# ---------------- leakage-safe example selection ----------------

def all_examples(rules):
    return list(rules["few_shot_examples"]) + list(rules["negative_examples"])


def source_episode_id(ex, name2ep):
    return name2ep.get(str(ex["source_episode"]).strip().lower())


def unmapped_sources(rules_list, name2ep):
    """source_episode names that are not in episode_map (never filtered: vignette, textbook examples)."""
    out = {}
    for r in rules_list:
        for ex in all_examples(r):
            if source_episode_id(ex, name2ep) is None:
                out.setdefault(ex["source_episode"], []).append(ex["id"])
    return out


def filter_examples(examples, test_episode_ids, name2ep):
    """Drop every example whose source episode is a test-fold episode. Returns (kept, dropped_ids)."""
    test = {int(e) for e in test_episode_ids}
    kept, dropped = [], []
    for ex in examples:
        ep = source_episode_id(ex, name2ep)
        if ep is not None and ep in test:
            dropped.append(ex["id"])
        else:
            kept.append(ex)
    return kept, dropped


def cue_hits(rules, text):
    """Inclusion-criterion ids whose cue phrases occur in the text (evidence for reports/dashboard)."""
    t = " " + re.sub(r"\s+", " ", (text or "").lower()) + " "
    hits = []
    for c in rules["inclusion_criteria"]:
        for ph in c.get("cue_phrases") or []:
            p = ph.lower().strip()
            if p and re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", t):
                hits.append(f"{c['id']}:{ph}")
                break
    return hits


# ---------------- MK phrasing (human codes are never model inputs) ----------------

_MK_SUBS = [
    (re.compile(r"Lines coded as Metacognitive Knowledge \(MK\)\.?", re.I),
     "Lines where the teacher shares or asks for a general learning strategy (how to study, plan, "
     "monitor or approach a problem)."),
    (re.compile(r"Lines coded as Metacognitive Knowledge \(([^)]*)\)", re.I), r"Lines where the \1"),
    (re.compile(r"\(MK lines are Cognitivism\)", re.I), "(such strategy talk is Cognitivism)"),
    (re.compile(r"MK lines are", re.I), "Strategy talk of this kind is"),
    (re.compile(r"coded (as )?Metacognitive Knowledge", re.I), "about general learning strategies"),
    (re.compile(r"\bMK\b"), "strategy talk"),
]


def phrase_without_codes(text):
    """Rephrase mentions of the MK code by what the teacher does (brief: SH-7 / BEH-X1)."""
    for pat, rep in _MK_SUBS:
        text = pat.sub(rep, text)
    return text
