"""Stage C prompt builder: one prompt per (target line, LT), built from the approved rule JSON,
within a token budget.

Drop order when over budget (brief, then logged extensions):
  method_table -> subject_patterns -> weak criteria -> [mined cues] -> few-shot down to MIN per class
  -> context down to MIN_CONTEXT per side -> [ext] non-core shared rules -> [ext] roles -> remaining context
Never dropped: definition/core idea/unit of coding, the TARGET line, the answer instruction.
If it still does not fit, PromptBudgetError is raised (raise MAX_PROMPT_TOKENS or shorten the rules).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lt.rules import phrase_without_codes as _p

SYSTEM = ("You are an expert coder of classroom discourse. For ONE learning theory at a time, you decide whether "
          "the classroom activity that a transcript line belongs to follows that theory, using the codebook given.")

CORE_SHARED = {"SH-1", "SH-3", "SH-4"}


class PromptBudgetError(RuntimeError):
    pass


@dataclass
class Example:
    label: int
    target: dict                       # {speaker, text, [annotation], [role]}
    before: list = field(default_factory=list)
    after: list = field(default_factory=list)
    section: str = ""
    why: str = ""
    id: str = ""

    @classmethod
    def from_json(cls, ex):
        return cls(label=int(ex["label"]), target=dict(ex["target"]), before=list(ex["context_before"]),
                   after=list(ex["context_after"]), section=ex.get("global_encoding", ""), why=ex.get("why", ""),
                   id=ex["id"])

    @classmethod
    def from_row(cls, row, label, n_ctx=2):
        """A dataset row (namedtuple/Series) as a RAG example; short context so examples stay cheap."""
        return cls(label=int(getattr(row, label)), target=_query_turn(row),
                   before=list(row.ctx_before)[-n_ctx:] if n_ctx else [], after=list(row.ctx_after)[:n_ctx] if n_ctx else [],
                   section=row.global_encoding or "", id=f"line{row.line_id}")


def _query_turn(row):
    return dict(speaker=row.speaker, text=row.text, annotation=getattr(row, "annotation", "") or "",
                role="teacher" if bool(getattr(row, "is_teacher", False)) else "student")


def _turn(t):
    spk = t.get("speaker") or ""
    role = t.get("role")
    txt = t.get("text") or ""
    ann = t.get("annotation") or ""
    if ann:
        txt = (txt + " " if txt else "") + f"[{ann}]"
    head = f"{spk} ({role})" if role and spk else spk
    return f"{head}: {txt}" if head else txt


def fmt_block(section, before, target, after):
    lines = [f"Section: {section or 'unknown'}"]
    lines.append("Before:" + ("" if before else " (none)"))
    lines += ["  " + _turn(t) for t in before]
    lines.append("TARGET: " + _turn(target))
    lines.append("After:" + ("" if after else " (none)"))
    lines += ["  " + _turn(t) for t in after]
    return "\n".join(lines)


def fmt_example(i, ex: Example):
    s = f"Example {i}\n" + fmt_block(ex.section, ex.before, ex.target, ex.after) + f"\nAnswer: {ex.label}"
    if ex.why:
        s += f"\nWhy: {_p(ex.why)}"
    return s


def rule_sections(rules, section):
    L = rules["label"].capitalize()
    sec = {}
    sec["header"] = (f"TASK: decide whether the activity the TARGET line belongs to follows **{L}**.\n"
                     f"Definition: {_p(rules['definition'])}\nCore idea: {_p(rules['core_idea'])}\n"
                     f"Unit of coding: {_p(rules['unit_of_coding'])}")
    sec["roles"] = ("Role of the instructor in " + L + ": " + "; ".join(_p(x) for x in rules["role_of_instructor"])
                    + f"\nRole of the learner: {_p(rules['role_of_learner'])}")

    def crit(c):
        cues = c.get("cue_phrases") or []
        return f"- {c['id']} ({c['strength']}): {_p(c['rule'])}" + (f" Cues: {', '.join(cues)}." if cues else "")

    inc = rules["inclusion_criteria"]
    sec["inclusion"] = "Inclusion criteria:\n" + "\n".join(crit(c) for c in inc if c["strength"] != "weak")
    weak = [c for c in inc if c["strength"] == "weak"]
    if weak:
        sec["inclusion_weak"] = "Weak inclusion criteria:\n" + "\n".join(crit(c) for c in weak)
    sec["exclusion"] = "Exclusion criteria:\n" + "\n".join(f"- {c['id']}: {_p(c['rule'])}" for c in rules["exclusion_criteria"])
    sec["boundary"] = "Boundary conditions (a line can be 1 for several theories):\n" + "\n".join(
        f"- {c['id']}: {_p(c['rule'])}" for c in rules["boundary_conditions"])
    g = rules["global_encoding_guide"].get(section or "")
    if g:
        sec["section_guide"] = f"Guide for the '{section}' section: {_p(g)}"
    sh = rules["shared_rules"]
    sec["shared_core"] = "Shared rules:\n" + "\n".join(f"- {r['id']}: {_p(r['rule'])}" for r in sh if r["id"] in CORE_SHARED)
    other = [r for r in sh if r["id"] not in CORE_SHARED]
    if other:
        sec["shared_other"] = "More shared rules:\n" + "\n".join(f"- {r['id']}: {_p(r['rule'])}" for r in other)
    if rules.get("method_table"):
        sec["method_table"] = "Method table:\n" + "\n".join(
            f"- {m['method']} -> {m['theory']} ({_p(m['why'])})" for m in rules["method_table"])
    if rules.get("subject_patterns"):
        sec["subject_patterns"] = "Subject patterns:\n" + "\n".join(
            f"- {k}: {_p(v)}" for k, v in rules["subject_patterns"].items())
    return sec


ORDER = ["header", "roles", "inclusion", "inclusion_weak", "exclusion", "boundary", "section_guide",
         "shared_core", "shared_other", "method_table", "subject_patterns"]


def instruction(label):
    L = label.capitalize()
    return (f"Question: does the activity that the TARGET line belongs to follow {L}? Judge the TARGET together with "
            f"its context and section, teacher's intention first; short student answers take the label of their "
            f"activity. Ignore the other theories. Answer with a single digit: 1 = yes, 0 = no.")


class PromptBuilder:
    """render(messages) -> str (chat template applied, generation prompt added); count(str) -> int tokens."""

    def __init__(self, rules, render, count, max_tokens, min_per_class=2, min_context=2):
        self.rules, self.render, self.count = rules, render, count
        self.max_tokens, self.min_per_class, self.min_context = max_tokens, min_per_class, min_context
        self.label = rules["label"]
        self._sec_cache = {}

    def _sections(self, section):
        if section not in self._sec_cache:
            self._sec_cache[section] = rule_sections(self.rules, section)
        return self._sec_cache[section]

    def _assemble(self, sections, keep, examples, mined, gesture, q, nb, na):
        parts = [sections[k] for k in ORDER if k in sections and k in keep]
        if mined and "mined" in keep:
            parts.append(mined)
        if examples:
            parts.append("Labelled examples (same format as the query):\n\n" +
                         "\n\n".join(fmt_example(i + 1, e) for i, e in enumerate(examples)))
        before = q["before"][len(q["before"]) - nb:] if nb else []
        after = q["after"][:na]
        query = "Query\n" + fmt_block(q["section"], before, q["target"], after)
        if gesture:
            query += f"\nVideo at this moment (automatic detector, may be wrong): {gesture}"
        parts.append(query)
        parts.append(instruction(self.label))
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]
        return self.render(msgs)

    def build(self, row=None, examples=(), mined=None, gesture=None, query=None):
        """row: dataset row (namedtuple) or query dict {section, target, before, after}."""
        q = query or dict(section=row.global_encoding or "", target=_query_turn(row),
                          before=list(row.ctx_before), after=list(row.ctx_after))
        sections = self._sections(q["section"])
        keep = set(sections) | {"mined"}
        ex = list(examples)
        nb, na = len(q["before"]), len(q["after"])
        dropped = []

        def size():
            p = self._assemble(sections, keep, ex, mined, gesture, q, nb, na)
            return p, self.count(p)

        p, n = size()

        def ctx_steps(floor):
            nonlocal nb, na
            while nb > floor or na > floor:          # outermost line first, before-side first on ties
                if nb > floor and (nb >= na or na <= floor):
                    nb -= 1
                    yield "ctx:before"
                else:
                    na -= 1
                    yield "ctx:after"

        def steps():
            for k in ("method_table", "subject_patterns", "inclusion_weak", "mined"):
                if k in keep and (k in sections or (k == "mined" and mined)):
                    keep.discard(k)
                    yield k
            while True:
                pos = [i for i, e in enumerate(ex) if e.label == 1]
                neg = [i for i, e in enumerate(ex) if e.label == 0]
                big = pos if len(pos) >= len(neg) else neg
                if len(big) <= self.min_per_class:
                    big = neg if big is pos else pos
                if len(big) <= self.min_per_class:
                    break
                e = ex.pop(big[0])                       # first = least similar for RAG lists
                yield f"example:{e.id}"
            yield from ctx_steps(self.min_context)
            for k in ("shared_other", "roles"):
                if k in keep and k in sections:
                    keep.discard(k)
                    yield f"ext:{k}"
            yield from ctx_steps(0)

        it = steps()
        while n > self.max_tokens:
            try:
                what = next(it)
            except StopIteration:
                raise PromptBudgetError(f"prompt for {self.label} still {n} tokens > {self.max_tokens} after all "
                                        f"allowed drops ({dropped})")
            dropped.append(what)
            p, n = size()
        info = dict(n_tokens=n, dropped=dropped, n_examples=len(ex), ctx_before=nb, ctx_after=na)
        return p, info


def select_fewshot(rules, test_episode_ids, name2ep):
    """Fixed few-shot set from the JSON with test-fold examples removed. Interleaved pos/neg."""
    from lt.rules import filter_examples
    pos, dpos = filter_examples(rules["few_shot_examples"], test_episode_ids, name2ep)
    neg, dneg = filter_examples(rules["negative_examples"], test_episode_ids, name2ep)
    pos = [Example.from_json(e) for e in pos]
    neg = [Example.from_json(e) for e in neg]
    out = []
    for i in range(max(len(pos), len(neg))):
        if i < len(pos):
            out.append(pos[i])
        if i < len(neg):
            out.append(neg[i])
    return out, dpos + dneg


def mined_text(label, pos_terms, neg_terms):
    if not pos_terms and not neg_terms:
        return None
    L = label.capitalize()
    s = "Data-mined phrases (from other classrooms; statistical, may be noisy):"
    if pos_terms:
        s += f"\n- more frequent when {L} = 1: " + ", ".join(pos_terms)
    if neg_terms:
        s += f"\n- more frequent when {L} = 0: " + ", ".join(neg_terms)
    return s
