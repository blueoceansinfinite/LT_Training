import copy
import hashlib
import re
from types import SimpleNamespace

import pytest

from lt import rules as R
from lt.prompts import Example, PromptBudgetError, PromptBuilder, select_fewshot

LABELS = ["behaviourism", "cognitivism", "constructivism"]


def render(msgs):
    return "\n".join(f"<{m['role']}>\n{m['content']}" for m in msgs) + "\n<assistant>\n"


def count(s):
    return len(s.split())


@pytest.fixture(scope="module")
def all_rules():
    return {l: R.load_rules(l, allow_draft=True) for l in LABELS}


def row(**kw):
    base = dict(line_id=1, speaker="Speaker1", text="why is the colour green?", annotation="", is_teacher=True,
                global_encoding="Assessment",
                ctx_before=[dict(speaker="Speaker2", text=f"before {i}", annotation="") for i in range(5)],
                ctx_after=[dict(speaker="Speaker2", text=f"after {i}", annotation="") for i in range(5)])
    base.update(kw)
    return SimpleNamespace(**base)


# ---------------- rule files ----------------
@pytest.mark.parametrize("label", LABELS)
def test_rule_files_validate(label):
    r = R.load_rules(label, allow_draft=True)
    assert r["label"] == label
    assert len(r["_meta"]["sha256"]) == 64


def test_draft_is_refused_without_flag():
    with pytest.raises(R.DraftRulesError):
        R.load_rules("behaviourism")


def test_schema_rejects_broken_file(all_rules):
    bad = copy.deepcopy(all_rules["behaviourism"])
    bad.pop("_meta")
    bad["inclusion_criteria"][0]["strength"] = "very strong"
    import jsonschema
    with pytest.raises(jsonschema.ValidationError):
        R.validate(bad)


def test_rules_module_never_writes(monkeypatch, all_rules):
    """Loading must not modify the human-owned files."""
    before = {l: hashlib.sha256(R.rule_path(l).read_bytes()).hexdigest() for l in LABELS}
    for l in LABELS:
        R.load_rules(l, allow_draft=True)
    after = {l: hashlib.sha256(R.rule_path(l).read_bytes()).hexdigest() for l in LABELS}
    assert before == after


# ---------------- leakage: few-shot ----------------
def test_fewshot_leakage_filter(all_rules):
    name2ep = {"20220801_130515_6a_sci_svs": 7, "20220817_124545_11b_chem_tr": 3}
    r = all_rules["constructivism"]
    kept, dropped = select_fewshot(r, test_episode_ids=[7], name2ep=name2ep)
    srcs = {e.id for e in kept}
    for ex in R.all_examples(r):
        if ex["source_episode"].lower() == "20220801_130515_6a_sci_svs":
            assert ex["id"] in dropped and ex["id"] not in srcs
    # vignette / textbook examples are never filtered
    assert {"CON-EX6", "CON-EX9", "CON-EX10"} <= srcs


def test_fewshot_alias_names_are_filtered(all_rules):
    # one episode known under two names: both must map to the same test episode
    name2ep = {"17_08_math_12a": 5, "20220817_133239_jkp_math_12a": 5}
    kept, dropped = select_fewshot(all_rules["behaviourism"], [5], name2ep)
    assert "BEH-EX8" in dropped
    assert all(e.id != "BEH-EX8" for e in kept)


def test_unmapped_sources_listed(all_rules):
    un = R.unmapped_sources(all_rules.values(), {})
    assert "Vignette_Sci_7" in un


# ---------------- MK phrasing ----------------
def test_no_mk_code_in_prompts(all_rules):
    for l, r in all_rules.items():
        ex, _ = select_fewshot(r, [], {})
        pb = PromptBuilder(r, render, count, max_tokens=100000)
        for sec in ("Preassessment", "Teaching", "Assessment"):
            p, _ = pb.build(row(global_encoding=sec), ex)
            assert not re.search(r"\bMK\b", p), l
            assert "coded as Metacognitive" not in p
            assert "review_note" not in p and "CONFLICT" not in p


def test_phrase_without_codes():
    s = R.phrase_without_codes("Lines coded as Metacognitive Knowledge (MK). Code those Cognitivism instead (SH-7).")
    assert "MK" not in s and "general learning strategy" in s


# ---------------- prompt content ----------------
def test_prompt_has_unit_of_coding_instruction(all_rules):
    p, info = PromptBuilder(all_rules["cognitivism"], render, count, 100000).build(row())
    assert "activity the TARGET line belongs to" in p
    assert "clearly present in the TARGET line" not in p          # old wrong instruction
    assert "Guide for this line's section ('Assessment')" in p
    assert "TARGET: Speaker1 (teacher): why is the colour green?" in p
    assert p.rstrip().endswith("<assistant>")
    assert info["dropped"] == []


def test_examples_formatted_like_query(all_rules):
    ex, _ = select_fewshot(all_rules["behaviourism"], [], {})
    p, _ = PromptBuilder(all_rules["behaviourism"], render, count, 100000).build(row(), ex[:2])
    assert p.count("TARGET:") == 3 and p.count("Before:") == 3 and "Answer: 1" in p


# ---------------- budget ----------------
@pytest.mark.parametrize("label", LABELS)
def test_budget_drop_order(all_rules, label):
    r = all_rules[label]
    ex, _ = select_fewshot(r, [], {})
    pb = PromptBuilder(r, render, count, max_tokens=100000)
    full, _ = pb.build(row(), ex)
    bare, _ = PromptBuilder(r, render, count, 100000, min_context=0).build(
        row(ctx_before=[], ctx_after=[]), [])
    budget = (count(full) + count(bare)) // 2
    p, info = PromptBuilder(r, render, count, budget).build(row(), ex)
    assert info["n_tokens"] <= budget and count(p) <= budget
    d = info["dropped"]
    order = [x for x in ("method_table", "subject_patterns") if x in d]
    assert d[:len(order)] == order                                  # brief order first
    if any(x.startswith("ctx:") for x in d):                        # context only after examples are at minimum
        first_ctx = next(i for i, x in enumerate(d) if x.startswith("ctx:"))
        assert not any(x.startswith("example:") for x in d[first_ctx:])
    pos = sum(e.label == 1 for e in ex)
    neg = sum(e.label == 0 for e in ex)
    if info["n_examples"] < len(ex):
        assert info["n_examples"] >= min(pos, 2) + min(neg, 2)
    # never dropped
    assert "Definition:" in p and "TARGET: Speaker1 (teacher): why is the colour green?" in p
    assert "Answer with a single digit" in p


def test_budget_impossible_raises(all_rules):
    with pytest.raises(PromptBudgetError):
        PromptBuilder(all_rules["behaviourism"], render, count, max_tokens=50).build(row())


def test_rag_example_from_row():
    r = SimpleNamespace(line_id=9, speaker="Speaker2", text="veins", annotation="", is_teacher=False,
                        global_encoding="Assessment", behaviourism=1,
                        ctx_before=[dict(speaker="Speaker1", text="this is known as?", annotation="")], ctx_after=[])
    e = Example.from_row(r, "behaviourism")
    assert e.label == 1 and e.target["role"] == "student" and e.id == "line9"


def test_estimate_matches_exact_and_few_exact_calls(all_rules):
    r = all_rules["cognitivism"]
    ex, _ = select_fewshot(r, [], {})
    pb = PromptBuilder(r, render, count, 1400)
    for sec in ("Teaching", "Assessment", "Preassessment"):
        p, info = pb.build(row(global_encoding=sec), ex, static_examples=True)
        assert info["n_estimated"] == info["n_tokens"]          # whitespace counter is exactly additive
    assert pb.n_exact_calls == 3                                # one exact tokenization per prompt


def test_shared_prefix_for_kv_cache(all_rules):
    r = all_rules["behaviourism"]
    ex, _ = select_fewshot(r, [], {})
    pb = PromptBuilder(r, render, count, 10**6)
    p1, i1 = pb.build(row(text="first line", global_encoding="Teaching"), ex, static_examples=True)
    p2, i2 = pb.build(row(text="another one", global_encoding="Assessment"), ex, static_examples=True)
    assert i1["prefix_chars"] == i2["prefix_chars"] > 0
    assert p1[:i1["prefix_chars"]] == p2[:i2["prefix_chars"]]
    assert "Labelled examples" in p1[:i1["prefix_chars"]]          # fixed few-shot lives in the prefix
    assert "TARGET: Speaker1 (teacher): first line" in p1[i1["prefix_chars"]:]
    assert "Guide for this line's section" in p1[i1["prefix_chars"]:]
    p3, i3 = pb.build(row(), ex[:4], static_examples=False)        # RAG: examples after the prefix
    assert "Labelled examples" in p3[i3["prefix_chars"]:]


def test_fewshot_examples_carry_roles(all_rules):
    ex, _ = select_fewshot(all_rules["behaviourism"], [], {})
    p, _ = PromptBuilder(all_rules["behaviourism"], render, count, 10**6).build(row(), ex)
    assert "Speaker1 (teacher): you should not look outside" in p
    assert "Speaker2 (student): 16.004, 16." in p


def test_force_drop(all_rules):
    pb = PromptBuilder(all_rules["behaviourism"], render, count, 10**6, force_drop=("method_table", "subject_patterns"))
    p, info = pb.build(row())
    assert "Method table" not in p and "Subject patterns" not in p
    assert info["dropped"] == ["forced:method_table", "forced:subject_patterns"]
