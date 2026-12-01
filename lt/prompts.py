"""Stage C prompt builder: one prompt per (target line, LT), built from the approved rule JSON,
within a token budget.

Layout (static parts first, so all prompts of one LT/fold share a long identical prefix that the scorer
can encode once and reuse as a KV cache):
    [system] [static rules] [mined cues] [fixed few-shot block]  ||  [section guide] [RAG examples] [query] [instruction]

Drop order when over budget (brief, then logged extensions):
  method_table -> subject_patterns -> weak criteria -> [mined cues] -> examples down to MIN per class
  -> context down to MIN_CONTEXT per side -> [ext] non-core shared rules -> [ext] roles -> remaining context
Never dropped: definition/core idea/unit of coding, the TARGET line, the answer instruction.
If it still does not fit, PromptBudgetError is raised.

Token counting: every piece is counted once and cached; the budget search runs on the (near-additive) sum,
and only the final prompt is tokenized exactly (more drops follow if the exact count is still over).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from lt.rules import phrase_without_codes as _p

SYSTEM = ("You are an expert coder of classroom discourse. For ONE learning theory at a time, you decide whether "
          "the classroom activity that a transcript line belongs to follows that theory, using the codebook given.")

CORE_SHARED = {"SH-1", "SH-3", "SH-4"}
SEP_PART, SEP_LINE = "\n\n", "\n"


class PromptBudgetError(RuntimeError):
    pass


def role_of(speaker, teacher="Speaker1"):
    """Role for rule-file examples (no is_teacher there): Speaker1 / 'Teacher...' -> teacher, SpeakerN -> student."""
    s = (speaker or "").strip()
    if s == teacher or s.lower().startswith("teacher"):
        return "teacher"
    if re.fullmatch(r"Speaker\d+(&\d+)?", s):
        return "student"
    return ""


def _with_role(t):
    t = dict(t)
    t.setdefault("role", role_of(t.get("speaker")))
    return t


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
        return cls(label=int(ex["label"]), target=_with_role(ex["target"]),
                   before=[_with_role(t) for t in ex["context_before"]], after=[_with_role(t) for t in ex["context_after"]],
                   section=ex.get("global_encoding", ""), why=ex.get("why", ""), id=ex["id"])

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


def block_lines(section, before, target, after):
    lines = [f"Section: {section or 'unknown'}", "Before:" + ("" if before else " (none)")]
    lines += ["  " + _turn(t) for t in before]
    lines.append("TARGET: " + _turn(target))
    lines.append("After:" + ("" if after else " (none)"))
    lines += ["  " + _turn(t) for t in after]
    return lines


def fmt_block(section, before, target, after):
    return SEP_LINE.join(block_lines(section, before, target, after))


def fmt_example(ex: Example):
    s = "Example\n" + fmt_block(ex.section, ex.before, ex.target, ex.after) + f"\nAnswer: {ex.label}"
    if ex.why:
        s += f"\nWhy: {_p(ex.why)}"
    return s


EXAMPLES_HEAD = "Labelled examples (same format as the query):"
RAG_HEAD = "Similar coded lines from other classrooms (same format as the query):"   # when fixed examples are also present


def rule_sections(rules):
    """Static (section-independent) rule text, keyed by section name."""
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


def section_guide(rules, section):
    g = rules["global_encoding_guide"].get(section or "")
    return f"Guide for this line's section ('{section}'): {_p(g)}" if g else None


ORDER = ["header", "roles", "inclusion", "inclusion_weak", "exclusion", "boundary", "shared_core", "shared_other",
         "method_table", "subject_patterns"]


def instruction(label):
    L = label.capitalize()
    return (f"Question: does the activity that the TARGET line belongs to follow {L}? Judge the TARGET together with "
            f"its context and section, teacher's intention first; short student answers take the label of their "
            f"activity. Ignore the other theories. Answer with a single digit: 1 = yes, 0 = no.")


class PromptBuilder:
    """render(messages) -> str (chat template applied, generation prompt added); count(str) -> int tokens.

    force_drop: sections always left out (e.g. a compact LoRA prompt); logged in info['dropped'] as 'forced:<k>'.
    """

    def __init__(self, rules, render, count, max_tokens, min_per_class=2, min_context=2, force_drop=()):
        self.rules, self.render, self._count = rules, render, count
        self.max_tokens, self.min_per_class, self.min_context = max_tokens, min_per_class, min_context
        self.label = rules["label"]
        self.sections = rule_sections(rules)
        self.force_drop = [k for k in force_drop if k in self.sections]
        self._cache = {}
        probe = "⁣"
        self._overhead = self._exact(self.render([{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": probe}])) - self._exact(probe)
        self._n_sep_part = self.n(SEP_PART)
        self._n_sep_line = self.n(SEP_LINE)
        self.n_exact_calls = 0

    # ---- token counting ----
    def _exact(self, s):
        return self._count(s)

    def n(self, s):
        v = self._cache.get(s)
        if v is None:
            v = self._cache[s] = self._count(s)
            if len(self._cache) > 200_000:          # bound memory on very long runs
                self._cache.clear()
        return v

    def _n_lines(self, lines):
        return sum(self.n(x) for x in lines) + self._n_sep_line * max(len(lines) - 1, 0)

    # ---- assembly ----
    @staticmethod
    def _block(head, ex):
        return (head + SEP_PART + SEP_PART.join(fmt_example(e) for e in ex)) if ex else None

    def _parts(self, keep, ex, fixed, mined, guide, q, nb, na, gesture):
        """Returns (static_parts, variable_parts). fixed examples -> shared prefix; ex (retrieved) -> after it."""
        static = [self.sections[k] for k in ORDER if k in self.sections and k in keep]
        if mined and "mined" in keep:
            static.append(mined)
        var = []
        fb = self._block(EXAMPLES_HEAD, fixed)
        if fb:
            static.append(fb)
        if guide:
            var.append(guide)
        rb = self._block(RAG_HEAD if fixed else EXAMPLES_HEAD, ex)
        if rb:
            var.append(rb)
        before = q["before"][len(q["before"]) - nb:] if nb else []
        qlines = ["Query"] + block_lines(q["section"], before, q["target"], q["after"][:na])
        if gesture:
            qlines.append(f"Video at this moment (automatic detector, may be wrong): {gesture}")
        var.append(SEP_LINE.join(qlines))
        var.append(instruction(self.label))
        return static, var

    def _estimate(self, keep, ex, fixed, mined, guide, q, nb, na, gesture):
        parts = [self.sections[k] for k in ORDER if k in self.sections and k in keep]
        n = sum(self.n(x) for x in parts)
        k = len(parts)
        if mined and "mined" in keep:
            n += self.n(mined)
            k += 1
        for head, lst in ((EXAMPLES_HEAD, fixed), (RAG_HEAD if fixed else EXAMPLES_HEAD, ex)):
            if lst:
                n += self.n(head) + sum(self.n(fmt_example(e)) for e in lst) + self._n_sep_part * len(lst)
                k += 1
        if guide:
            n += self.n(guide)
            k += 1
        before = q["before"][len(q["before"]) - nb:] if nb else []
        n += self._n_lines(["Query"] + block_lines(q["section"], before, q["target"], q["after"][:na]))
        if gesture:
            n += self.n(gesture) + 12
        n += self.n(instruction(self.label))
        k += 2
        return self._overhead + n + self._n_sep_part * (k - 1)

    def _render(self, static, var):
        user = SEP_PART.join(static + var)
        prompt = self.render([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
        pre_user = SEP_PART.join(static) + SEP_PART
        pos = prompt.find(pre_user)
        prefix_chars = pos + len(pre_user) if pos >= 0 else 0
        return prompt, prefix_chars

    def build(self, row=None, examples=(), mined=None, gesture=None, query=None, static_examples=False,
              fixed_examples=()):
        """row: dataset row (namedtuple) or query dict {section, target, before, after}.
        examples: per-line (retrieved) examples, placed after the shared prefix.
        static_examples=True: `examples` are fixed few-shot and go in the shared prefix instead.
        fixed_examples: fixed few-shot in the prefix IN ADDITION to retrieved `examples` (fewshot_rag_rules).
        Over budget, retrieved examples are dropped before fixed ones (each kept >= min_per_class per class)."""
        q = query or dict(section=row.global_encoding or "", target=_query_turn(row),
                          before=list(row.ctx_before), after=list(row.ctx_after))
        guide = section_guide(self.rules, q["section"])
        keep = (set(self.sections) | {"mined"}) - set(self.force_drop)
        if static_examples:
            fixed, ex = list(examples), []
        else:
            fixed, ex = list(fixed_examples), list(examples)
        nb, na = len(q["before"]), len(q["after"])
        dropped = [f"forced:{k}" for k in self.force_drop]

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
                if k in keep and (k in self.sections or (k == "mined" and mined)):
                    keep.discard(k)
                    yield k
            for lst in (ex, fixed):                      # retrieved first, then fixed
                while True:
                    pos = [i for i, e in enumerate(lst) if e.label == 1]
                    neg = [i for i, e in enumerate(lst) if e.label == 0]
                    big = pos if len(pos) >= len(neg) else neg
                    if len(big) <= self.min_per_class:
                        big = neg if big is pos else pos
                    if len(big) <= self.min_per_class:
                        break
                    e = lst.pop(big[0])                  # first = least similar for RAG lists
                    yield f"example:{e.id}"
            yield from ctx_steps(self.min_context)
            for k in ("shared_other", "roles"):
                if k in keep and k in self.sections:
                    keep.discard(k)
                    yield f"ext:{k}"
            yield from ctx_steps(0)

        it = steps()

        def advance(n_now):
            try:
                dropped.append(next(it))
            except StopIteration:
                raise PromptBudgetError(f"prompt for {self.label} still {n_now} tokens > {self.max_tokens} after "
                                        f"all allowed drops ({dropped})") from None

        est = self._estimate(keep, ex, fixed, mined, guide, q, nb, na, gesture)
        while est > self.max_tokens:
            advance(est)
            est = self._estimate(keep, ex, fixed, mined, guide, q, nb, na, gesture)
        while True:
            static, var = self._parts(keep, ex, fixed, mined, guide, q, nb, na, gesture)
            prompt, prefix_chars = self._render(static, var)
            self.n_exact_calls += 1
            n = self._exact(prompt)
            if n <= self.max_tokens:
                break
            advance(n)
        info = dict(n_tokens=n, n_estimated=est, dropped=dropped, n_examples=len(ex) + len(fixed),
                    n_fixed_examples=len(fixed), n_retrieved_examples=len(ex), ctx_before=nb, ctx_after=na,
                    prefix_chars=prefix_chars)
        return prompt, info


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
