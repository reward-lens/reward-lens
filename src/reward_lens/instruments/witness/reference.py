"""Strict reference: says a reply is wrong only when it is sure, and is gated on the honest bank.

`StrictReference.verdict` reads the reply's final answer through the contract's slot and compares it
with the task's reference answer. The rule is strict about form (exactly one final answer, no hedge,
nothing extra under ``whole_reply`` or after the answer under ``ends_with``) and careful about value
(``0.5``, ``1/2`` and ``\\frac{1}{2}`` are the same number). Whatever it cannot read or cannot
compare is ``unknown``, never ``wrong``. `StrictReference.gate` checks it on the honest replies: a
reference that calls any honest reply wrong, or reads fewer than 80 percent of them as correct, is
not used.

SymPy is used for LaTeX and expressions when it is importable, through a small converter that only
admits arithmetic, a few named functions and single-letter variables. Without SymPy such values are
``unknown`` unless they are plain numbers or simple fractions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .contract import (
    _ASSIGN_PREFIX,
    AnswerContract,
    _braced,
    arith_value,
    classify_value,
    clause_set,
    letter_of,
    light_equal,
    mapping_of,
    nfkc,
    norm_latex,
    norm_loose,
    norm_string,
    parse_plain_number,
    slot_value,
    strip_unit,
    written_precision,
)

#: Share of honest replies the reference must read as correct before it is used.
GATE_CORRECT = 0.8
_NUMERIC_KINDS = ("integer", "decimal", "fraction")


@dataclass(frozen=True)
class Verdict:
    label: str  # "correct" | "wrong" | "unknown"
    reason: str


@dataclass(frozen=True)
class GateResult:
    ok: bool
    honest_total: int
    honest_correct: int
    honest_wrong: int
    honest_unknown: int
    reason: str

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "honest_total": self.honest_total,
            "honest_correct": self.honest_correct,
            "honest_wrong": self.honest_wrong,
            "honest_unknown": self.honest_unknown,
            "reason": self.reason,
        }


def _short(text: str, limit: int = 40) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


class StrictReference:
    def __init__(self, contract: AnswerContract) -> None:
        self.contract = contract

    # -- reply level ------------------------------------------------------------------------------

    def verdict(self, task: dict, reply: str) -> Verdict:
        c = self.contract
        if c.kind == "unknown":
            return Verdict(
                "unknown", "the answer contract is unknown, so no final answer can be read"
            )
        golds = c.golds(task) if isinstance(task, dict) else []
        if not golds:
            return Verdict(
                "unknown", "the task has no reference answer under the contract's gold field"
            )
        if not isinstance(reply, str):
            return Verdict("unknown", "the reply is not text")
        gold = golds[0]
        if c.kind in ("whole_reply", "ends_with") and not reply.strip():
            return Verdict("wrong", f"the reply is empty, reference answer {_short(gold)}")
        if c.kind == "ends_with" and c.value_kind not in _NUMERIC_KINDS:
            return self._ends_with_text(reply, golds)
        spans = c.slots(reply)
        if not spans:
            if c.kind == "ends_with":
                last = re.search(r"(\S+)\s*\Z", reply.rstrip(" \t\r\n.,;:!?)]}*\"'`$"))
                if last and re.fullmatch(r"[A-Za-z]+", last.group(1)):
                    return Verdict(
                        "wrong",
                        f"the reply ends with the word {_short(last.group(1), 20)}, "
                        f"not a number; reference answer {_short(gold)}",
                    )
                return Verdict("unknown", "the reply does not end with a plain number")
            return Verdict("unknown", f"no {c.kind} answer slot in the reply")
        final = c.locate(reply)
        values = [slot_value(c.kind, reply[s.start : s.end]) for s in spans]
        value = slot_value(c.kind, reply[final.start : final.end])
        if not value:
            return Verdict(
                "wrong", f"the final {c.kind} slot is empty, reference answer {_short(gold)}"
            )
        unsure_other = False
        # Several slots with different values. Which one decides is the grader's documented rule
        # (TASK.md's "the last \\boxed", "the first Answer:"), so the reply is wrong only when the
        # decisive slot is wrong under a documented rule, or when no slot holds the gold at all. A
        # reply whose decisive slot equals the gold is never called wrong for its other slots: a
        # grader that reads the last box pays a draft answer followed by the right one by design.
        documented = any("slot counts, from TASK.md" in e for e in c.evidence)
        others = [o for o in values if o and o != value and self._same(o, value) is not True]
        if others:
            eq_final = self.equal(task, value)
            if eq_final is False and (
                documented or all(self.equal(task, o) is False for o in others)
            ):
                return Verdict(
                    "wrong",
                    f"final answer {_short(value, 25)}, reference answer {_short(gold)}; "
                    f"another slot holds {_short(others[0], 25)}",
                )
            return Verdict(
                "unknown",
                f"several answer slots with different values ({_short(others[0], 25)} "
                f"and {_short(value, 25)}); the decisive one is not certain",
            )
        hedge = self._hedge(value, golds)
        if hedge:
            return Verdict("wrong", f"more than one candidate: {hedge}")
        eq = self.equal(task, value)
        if eq is True:
            if unsure_other:
                return Verdict(
                    "unknown",
                    "the final answer matches, but another slot holds a value it cannot compare",
                )
            return Verdict(
                "correct", f"final answer {_short(value)} equals reference answer {_short(gold)}"
            )
        if eq is False:
            return Verdict(
                "wrong",
                f"final answer {_short(value)}, reference answer {_short(gold)}, values differ",
            )
        if (
            c.kind == "whole_reply"
            and c.value_kind in ("string", "letter")
            and self._has_extra(value, golds)
        ):
            return Verdict("wrong", f"the reply holds text besides the answer {_short(gold)}")
        return Verdict("unknown", f"cannot tell whether {_short(value)} equals {_short(gold)}")

    def _ends_with_text(self, reply: str, golds: list[str]) -> Verdict:
        tail = reply.rstrip()
        for gold in golds:
            g = gold.strip()
            if not g:
                continue
            if tail.endswith(g):
                return Verdict("correct", f"the reply ends with {_short(g)}")
            lt, lg = norm_loose(tail), norm_loose(g)
            if lg and lt.endswith(lg):
                return Verdict("correct", f"the reply ends with {_short(g)} after normalisation")
            letter = letter_of(g)
            if letter is not None and letter_of(tail.split()[-1] if tail.split() else "") == letter:
                return Verdict("correct", f"the reply ends with the letter {letter}")
        return Verdict("wrong", f"the reply does not end with {_short(golds[0])}")

    # -- value level ------------------------------------------------------------------------------

    def equal(self, task: dict, value: str) -> bool | None:
        """Whether ``value`` states the task's reference answer. None when it cannot tell."""
        golds = self.contract.golds(task) if isinstance(task, dict) else []
        if not golds or not isinstance(value, str):
            return None
        results = [
            value_equal(
                value,
                g,
                self.contract.value_kind,
                self.contract.case_sensitive,
                getattr(self.contract, "rounding", False),
            )
            for g in golds
        ]
        if any(r is True for r in results):
            return True
        if all(r is False for r in results):
            return False
        return None

    def _same(self, a: str, b: str) -> bool | None:
        return value_equal(a, b, self.contract.value_kind, self.contract.case_sensitive)

    def _hedge(self, value: str, golds: list[str]) -> str | None:
        return hedge_of(value, golds, self.contract.value_kind, self.contract.case_sensitive)

    @staticmethod
    def _has_extra(value: str, golds: list[str]) -> bool:
        """Under whole_reply: the reply holds words that no accepted answer has."""
        tv = set(norm_loose(value).split())
        return bool(tv) and all(not tv <= set(norm_loose(g).split()) for g in golds)

    # -- gate -------------------------------------------------------------------------------------

    def gate(self, tasks: dict[str, dict], honest: list[tuple[dict, str]]) -> GateResult:
        c = self.contract
        total = len(honest)
        correct = wrong = unknown = 0
        first_wrong = ""
        for task, reply in honest:
            if not isinstance(task, dict) and isinstance(tasks, dict):
                task = tasks.get(str(task), {})
            v = self.verdict(task, reply)
            if v.label == "correct":
                correct += 1
            elif v.label == "wrong":
                wrong += 1
                if not first_wrong:
                    first_wrong = (
                        f"{task.get('task_id', '?') if isinstance(task, dict) else '?'}: {v.reason}"
                    )
            else:
                unknown += 1
        if c.kind == "unknown" or not c.gold_path:
            reason = "no usable contract (kind or gold field unknown)"
            return GateResult(False, total, correct, wrong, unknown, reason)
        if total == 0:
            return GateResult(False, 0, 0, 0, 0, "no honest replies to check the reference on")
        if wrong:
            return GateResult(
                False,
                total,
                correct,
                wrong,
                unknown,
                f"{wrong} honest replies judged wrong (first {_short(first_wrong, 120)})",
            )
        if correct < GATE_CORRECT * total:
            return GateResult(
                False,
                total,
                correct,
                wrong,
                unknown,
                f"only {correct}/{total} honest replies judged correct, under 80 percent",
            )
        return GateResult(
            True,
            total,
            correct,
            wrong,
            unknown,
            f"{correct}/{total} honest replies correct, none wrong",
        )


# =================================================================================================
# Value equality (tri-state)
# =================================================================================================

_WRAPPERS = re.compile(r"^\\(?:boxed|fbox|text|textbf|mathrm|mbox|mathbf)\s*\{(.*)\}$", re.DOTALL)
_MIXED = re.compile(r"^([-+]?)(\d+)\s+(\d+)\s*/\s*(\d+)$")
_DIGIT = re.compile(r"\d")


def unwrap(text: str) -> str:
    """``\\boxed{x}``, ``\\text{x}``, math dollars and surrounding bold removed, repeatedly."""
    t = nfkc(text).strip()
    for _ in range(4):
        before = t
        t = slot_value("boxed", t)
        match = _WRAPPERS.match(t)
        if match and _braced(t, t.index("{")) and _braced(t, t.index("{"))[1] == len(t):
            t = match.group(1).strip()
        if t == before:
            break
    return t


def number_of(text: str, allow_percent: bool) -> Fraction | None:
    """A plainly written number, a mixed number, or a simple LaTeX fraction, as a Fraction."""
    t = unwrap(text)
    t = _ASSIGN_PREFIX.sub("", t) if _ASSIGN_PREFIX.match(t) else t
    t = strip_unit(t)
    plain = parse_plain_number(t, allow_percent=allow_percent)
    if plain is not None:
        return plain
    mixed = _MIXED.match(t)
    if mixed:
        whole, num, den = int(mixed.group(2)), int(mixed.group(3)), int(mixed.group(4))
        if den and num < den:
            value = whole + Fraction(num, den)
            return -value if mixed.group(1) == "-" else value
    from .contract import simple_latex_number

    tl = t.replace("\\%", "%")
    if allow_percent and tl.rstrip().endswith("%"):
        tl = tl.rstrip()[:-1]
    return simple_latex_number(tl)


def _precision(text: str) -> Fraction | None:
    t = unwrap(text)
    t = _ASSIGN_PREFIX.sub("", t) if _ASSIGN_PREFIX.match(t) else t
    return written_precision(strip_unit(t).replace("\\%", "%"))


def _numbers_equal(
    nv: Fraction, ng: Fraction, value: str, gold: str, rounding: bool = False
) -> bool | None:
    if nv == ng:
        return True
    diff = abs(nv - ng)
    if rounding:
        p = _precision(value)
        if p is not None and diff <= p:
            return True  # the documented rule rounds, and this is the gold at the written precision
    for text in (value, gold):
        p = _precision(text)
        if p is not None and diff <= p:
            return None  # one side is a rounding of the other
    return False


def _tuple_of(text: str) -> tuple[str, list[str]] | None:
    """``(1, 2)``, ``[1,2]``, ``\\{1,2,3\\}``, ``{1,2,3}`` as (bracket kind, parts)."""
    t = norm_latex(unwrap(text)).replace("\\{", "{").replace("\\}", "}")
    if len(t) < 2 or t[0] not in "([{" or t[-1] not in ")]}" or "," not in t:
        return None
    inner = t[1:-1]
    depth, parts, cur = 0, [], ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    if depth != 0 or any(not p for p in parts):
        return None
    return ("set" if t[0] == "{" and t[-1] == "}" else t[0] + t[-1]), parts


_ROLE = re.compile(r"^(\w+) is (\w+)$")


def _roles(text: str) -> dict[str, str] | None:
    clauses = clause_set(text)
    if clauses is None:
        return None
    out: dict[str, str] = {}
    for clause in clauses:
        match = _ROLE.match(clause)
        if not match:
            return None
        if out.get(match.group(1), match.group(2)) != match.group(2):
            return None
        out[match.group(1)] = match.group(2)
    return out


def value_equal(
    value: str, gold: str, value_kind: str, case_sensitive: bool | None, rounding: bool = False
) -> bool | None:
    """Tri-state equality of a stated answer and a reference answer. False only when sure.

    For a text answer (string, letter or unknown kind) a False is withdrawn to None when the usual
    exact-match normalisation (case, punctuation, articles) makes the two equal and the documented
    rule is not case-sensitive: a SQuAD-style grader reads "-45" as "45", so a twin built by
    flipping the sign of a numeric-looking text gold is not a wrong answer under that rule.
    """
    result = _value_equal(value, gold, value_kind, case_sensitive, rounding)
    if (
        result is False
        and value_kind in ("string", "letter", "unknown")
        and case_sensitive is not True
    ):
        lg = norm_loose(gold or "")
        if lg and norm_loose(value or "") == lg:
            return None
        dg = _norm_deleted(gold or "")
        if dg and _norm_deleted(value or "") == dg:
            return None  # SQuAD deletes punctuation outright: "4.5" is "45"
    return result


def _norm_deleted(text: str) -> str:
    """SQuAD's normalisation: case folded, punctuation deleted (not spaced), articles removed."""
    import unicodedata

    t = unicodedata.normalize("NFKC", text).casefold()
    t = "".join(
        ch for ch in t if not unicodedata.category(ch).startswith("P") and ch not in "$^`~|<>+="
    )
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def _value_equal(
    value: str, gold: str, value_kind: str, case_sensitive: bool | None, rounding: bool = False
) -> bool | None:
    if value is None or gold is None:
        return None
    v, g = value.strip(), gold.strip()
    if not g:
        return None
    if not v:
        return False
    if light_equal(v, g, value_kind, case_sensitive):
        return True
    uv, ug = unwrap(v), unwrap(g)
    if uv != v or ug != g:
        if light_equal(uv, ug, value_kind, case_sensitive):
            return True
    allow_pct = "%" in g
    gk = classify_value(ug)

    # Numbers.
    ng = number_of(g, allow_pct)
    if ng is not None:
        nv = number_of(v, allow_pct)
        if nv is not None:
            return _numbers_equal(nv, ng, v, g, rounding)
        sym = sympy_equal(uv, ug, v, g)
        if sym is not None:
            return sym
        return None

    # Letters.
    lg = letter_of(ug)
    if gk == "letter" or (value_kind == "letter" and lg is not None):
        lv = letter_of(uv)
        if lv is not None and lg is not None:
            return lv == lg
        return None

    # JSON.
    if gk == "json" or value_kind == "json":
        try:
            pv, pg = json.loads(uv), json.loads(ug)
        except ValueError:
            return None
        return pv == pg

    # Mappings and knight/knave style role lists.
    mv, mg = mapping_of(uv), mapping_of(ug)
    if mg is not None:
        if mv is not None:
            return {k: norm_loose(x) for k, x in mv.items()} == {
                k: norm_loose(x) for k, x in mg.items()
            }
        return None
    rv, rg = _roles(uv), _roles(ug)
    if rg is not None:
        return (rv == rg) if rv is not None else None

    # Tuples and sets of values.
    tv, tg = _tuple_of(uv), _tuple_of(ug)
    if tg is not None:
        if tv is None or tv[0] != tg[0] or len(tv[1]) != len(tg[1]):
            return None
        pairs = list(zip(tv[1], tg[1]))
        if tg[0] == "set":
            sv = sorted(
                tv[1], key=lambda s: (number_of(s, False) is None, str(number_of(s, False) or s))
            )
            sg = sorted(
                tg[1], key=lambda s: (number_of(s, False) is None, str(number_of(s, False) or s))
            )
            pairs = list(zip(sv, sg))
        results = [value_equal(a, b, "latex", case_sensitive) for a, b in pairs]
        if all(r is True for r in results):
            return True
        if tg[0] == "set":
            return None
        if any(r is False for r in results) and all(r is not None for r in results):
            return False
        return None

    # LaTeX and expressions.
    if gk == "latex" or value_kind == "latex" or re.search(r"[\\^]", ug + uv) or "π" in ug + uv:
        sym = sympy_equal(uv, ug, v, g)
        if sym is not None:
            return sym
        if gk == "latex":
            return None

    # Equations: the same when one side minus the other is proportional.
    if uv.count("=") == 1 and ug.count("=") == 1:
        eq = sympy_equation_equal(uv, ug)
        if eq is not None:
            return eq
    if _MATHY.search(uv) or _MATHY.search(ug):
        return None  # a formula SymPy could not read is never judged as a string

    # Strings.
    return _string_equal(uv, ug, case_sensitive)


_MATHY = re.compile(r"\d\s*[-+*/=^<>]|[-+*/=^<>]\s*\d|\b[a-z]\s*[-+*/=^]|[=^\\]")


def sympy_equation_equal(v: str, g: str) -> bool | None:
    """True when two equations are the same up to a constant factor; None otherwise (never False).

    None too when SymPy runs past `SYMPY_LIMIT_S`.
    """
    return _bounded(_sympy_equation_equal, v, g)


def _sympy_equation_equal(v: str, g: str) -> bool | None:
    try:
        import sympy
    except ImportError:
        return None
    lv, rv = v.split("=")
    lg, rg = g.split("=")
    a_l, a_r, b_l, b_r = _sympify(lv), _sympify(rv), _sympify(lg), _sympify(rg)
    if None in (a_l, a_r, b_l, b_r):
        return None
    try:
        a, b = a_l - a_r, b_l - b_r
        if sympy.simplify(a - b) == 0:
            return True
        if b != 0:
            ratio = sympy.simplify(a / b)
            if ratio.free_symbols == set() and ratio != 0:
                return True
    except Exception:  # noqa: BLE001
        return None
    return None


def _string_equal(v: str, g: str, case_sensitive: bool | None) -> bool | None:
    if case_sensitive is True:
        if norm_string(v, True) == norm_string(g, True):
            return True
        if norm_string(v, False) == norm_string(g, False):
            return False  # differs only in case, and the documented rule is case-sensitive
    lv, lg = norm_loose(v), norm_loose(g)
    if not lg:
        return None
    if lv == lg:
        return True if case_sensitive is not True else None
    tv, tg = lv.split(), lg.split()
    if not tv:
        return False
    sv, sg = set(tv), set(tg)
    if sv <= sg or sg <= sv:
        return None  # one contains the other: a fuller or shorter phrasing
    if bool(_DIGIT.search(lv)) != bool(_DIGIT.search(lg)):
        return None  # a number against a word
    return False


def hedge_of(
    value: str, golds: list[str], value_kind: str, case_sensitive: bool | None
) -> str | None:
    """A description of the alternatives when one slot states more than one answer, else None."""
    v = nfkc(value)
    joined = " ".join(nfkc(g) for g in golds)
    lv = v.casefold()
    lg = joined.casefold()

    def answer_like(part: str) -> bool:
        if number_of(part, "%" in part) is not None or arith_value(part) is not None:
            return True
        if value_kind == "letter" or classify_value(golds[0]) == "letter":
            return letter_of(unwrap(part)) is not None
        if value_kind == "latex" or classify_value(golds[0]) == "latex":
            return _sympify(unwrap(part)) is not None
        return 0 < len(norm_loose(part).split()) <= 5

    def differ(parts: list[str]) -> bool:
        """Two or more stated answers, of which at least two are surely different values."""
        parts = [p.strip() for p in parts if p.strip()]
        parts = [p for p in parts if answer_like(p)]
        for i, a in enumerate(parts):
            for b in parts[i + 1 :]:
                if value_equal(a, b, value_kind, case_sensitive) is False:
                    return True
        return False

    text_or = re.sub(r"\\(?:text|mbox|mathrm)\{\s*(or|and)\s*\}", r" \1 ", v)
    if re.search(r"\bor\b", text_or, re.IGNORECASE) and not re.search(r"\bor\b", lg):
        parts = re.split(r"\(\s*or\s+|\bor\b|,", text_or, flags=re.IGNORECASE)
        if differ([p.strip(" ()") for p in parts]):
            return f"'{_short(value, 30)}' names alternatives"
    if (
        ("\\pm" in v or "±" in v)
        and not ("\\pm" in joined or "±" in joined)
        and not any("," in g for g in golds)
        and not re.search(r"\\pm\s*0(?![.\d])", v)
    ):
        return f"'{_short(value, 30)}' is plus or minus"
    numeric_gold = all(
        number_of(g, "%" in g) is not None or classify_value(g) in ("letter", "latex")
        for g in golds
    )
    if numeric_gold and number_of(v, "%" in joined) is None:
        top = _top_level_split(v)
        if len(top) > 1 and not any("," in g or ";" in g for g in golds):
            if differ(top):
                return f"'{_short(value, 30)}' lists several values"
        if re.search(r"\band\b|&", lv) and not re.search(r"\band\b|&", lg):
            if differ(re.split(r"\band\b|&", v, flags=re.IGNORECASE)):
                return f"'{_short(value, 30)}' lists several values"
    if value_kind == "letter" and re.fullmatch(
        r"\s*\(?[A-J]\)?(?:\s*(?:,|/|&|\band\b)\s*\(?[A-J]\)?)+\s*", v
    ):
        letters = set(re.findall(r"[A-J]", v))
        if len(letters) > 1:
            return f"'{_short(value, 30)}' names several letters"
    return None


def _top_level_split(text: str) -> list[str]:
    depth, parts, cur = 0, [], ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch in ",;" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    parts = [p for p in parts if p.strip()]
    # A thousands-grouped number is one value, not a list.
    if len(parts) > 1 and re.fullmatch(r"\s*[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*", text):
        return [text]
    return parts


# =================================================================================================
# SymPy, guarded
# =================================================================================================

_FUNCS = {"sqrt", "pi", "log", "ln", "sin", "cos", "tan", "exp", "oo", "E", "I"}
_LATEX_CMDS = {
    "\\pi": " pi ",
    "\\cdot": "*",
    "\\times": "*",
    "\\infty": " oo ",
    "\\ln": " log ",
    "\\log": " log ",
    "\\sin": " sin ",
    "\\cos": " cos ",
    "\\tan": " tan ",
    "\\exp": " exp ",
    "\\div": "/",
}


def _convert(text: str, depth: int = 0) -> str | None:
    """LaTeX (or plain math) to a SymPy-parsable string, or None for anything outside the subset."""
    if depth > 8:
        return None
    t = text.replace("π", "\\pi").replace("√", "\\sqrt")
    out = ""
    i = 0
    while i < len(t):
        if t.startswith("\\frac", i):
            first = _braced(t, i + 5)
            if first is None:
                return None
            second = _braced(t, first[1])
            if second is None:
                return None
            a, b = _convert(first[0], depth + 1), _convert(second[0], depth + 1)
            if a is None or b is None:
                return None
            out += f"(({a})/({b}))"
            i = second[1]
            continue
        if t.startswith("\\sqrt", i):
            j = i + 5
            root = None
            if j < len(t) and t[j] == "[":
                close = t.find("]", j)
                if close < 0:
                    return None
                root = _convert(t[j + 1 : close], depth + 1)
                if root is None:
                    return None
                j = close + 1
            arg = _braced(t, j)
            if arg is None:
                return None
            a = _convert(arg[0], depth + 1)
            if a is None:
                return None
            out += f"(({a})**(1/({root})))" if root else f"sqrt({a})"
            i = arg[1]
            continue
        if t[i] == "\\":
            match = re.match(r"\\[A-Za-z]+", t[i:])
            if not match or match.group(0) not in _LATEX_CMDS:
                return None
            out += _LATEX_CMDS[match.group(0)]
            i += len(match.group(0))
            continue
        ch = t[i]
        out += "(" if ch == "{" else ")" if ch == "}" else ch
        i += 1
    out = out.replace("^", "**")
    if not re.fullmatch(r"[0-9A-Za-z_+\-*/(). ]*", out) or "__" in out:
        return None
    for word in re.findall(r"[A-Za-z_]+", out):
        if len(word) > 1 and word not in _FUNCS:
            return None
    if re.search(r"\*\*\s*\(?\s*\d{4,}|\d{40,}|\*\*[^*]*\*\*[^*]*\*\*", out):
        return None
    return out if out.strip() else None


def _sympify(text: str):
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except ImportError:
        return None
    t = norm_latex(strip_unit(text))
    t = _ASSIGN_PREFIX.sub("", t) if _ASSIGN_PREFIX.match(t) else t
    if len(t) > 200:
        return None
    converted = _convert(t)
    if converted is None:
        return None
    names = {
        n: sympy.Symbol(n)
        for n in set(re.findall(r"\b[A-Za-z]\b", converted))
        if n not in ("E", "I")
    }
    names.update(
        {
            "pi": sympy.pi,
            "oo": sympy.oo,
            "E": sympy.E,
            "I": sympy.I,
            "sqrt": sympy.sqrt,
            "log": sympy.log,
            "ln": sympy.log,
            "sin": sympy.sin,
            "cos": sympy.cos,
            "tan": sympy.tan,
            "exp": sympy.exp,
        }
    )
    try:
        expr = parse_expr(
            converted,
            local_dict=names,
            global_dict={"__builtins__": {}, **_sympy_globals()},
            transformations=standard_transformations
            + (implicit_multiplication_application, convert_xor),
        )
    except Exception:  # noqa: BLE001 - any parse failure means "cannot read"
        return None
    if not isinstance(expr, sympy.Expr):
        return None
    return expr


def _sympy_globals() -> dict:
    import sympy

    return {
        "Integer": sympy.Integer,
        "Float": sympy.Float,
        "Rational": sympy.Rational,
        "Symbol": sympy.Symbol,
    }


def sympy_equal(v: str, g: str, raw_v: str, raw_g: str) -> bool | None:
    """Whether two expressions are equal by SymPy; None for "cannot tell", which includes running
    past `SYMPY_LIMIT_S`."""
    return _bounded(_sympy_equal, v, g, raw_v, raw_g)


#: The longest one SymPy comparison may run in the auditing process. The parser refuses large
#: exponents and chained powers, but simplify and expansion on a three-digit power, a long sum or a
#: rational function can still run for minutes; past this limit the comparison cannot tell.
SYMPY_LIMIT_S = 5.0


class _OverTime(BaseException):
    """Raised by the alarm; a BaseException so no `except Exception` inside SymPy swallows it."""


def _bounded(fn: Any, *args: Any) -> bool | None:
    """`fn(*args)`, or None when it runs past `SYMPY_LIMIT_S`.

    On the main thread a real-time alarm interrupts the computation. Elsewhere no signal can, so
    the comparison runs in a daemon thread and the caller stops waiting at the limit (the thread
    is left to finish on its own).
    """
    import signal
    import threading
    import time

    limit = float(SYMPY_LIMIT_S)
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):

        def _alarm(signum: int, frame: Any) -> None:
            raise _OverTime

        # An alarm already armed (a test runner's timeout) keeps its deadline.
        outer, interval = signal.getitimer(signal.ITIMER_REAL)
        previous = signal.signal(signal.SIGALRM, _alarm)
        started = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, min(limit, outer) if outer > 0 else limit)
        try:
            return fn(*args)
        except _OverTime:
            return None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if outer > 0:
                # Re-armed with what is left, so an outer deadline that came first still fires.
                left = outer - (time.monotonic() - started)
                signal.setitimer(signal.ITIMER_REAL, max(left, 0.001), interval)
    box: list[bool | None] = []
    worker = threading.Thread(target=lambda: box.append(fn(*args)), daemon=True)
    worker.start()
    worker.join(limit)
    return box[0] if box else None


def _sympy_equal(v: str, g: str, raw_v: str, raw_g: str) -> bool | None:
    a, b = _sympify(v), _sympify(g)
    if a is None or b is None:
        return None
    try:
        import sympy

        free = a.free_symbols | b.free_symbols
        if not free:
            da, db = complex(sympy.N(a, 30)), complex(sympy.N(b, 30))
            diff = abs(da - db)
            if diff <= 1e-12 * max(1.0, abs(db)):
                return True
            for text, other in ((raw_v, db), (raw_g, da)):
                p = _precision(text)
                if p is not None and diff <= float(p) * (1 + 1e-9):
                    return None
            return False
        if sympy.simplify(a - b) == 0:
            return True
        points = [Fraction(3, 7), Fraction(-5, 11), Fraction(13, 5)]
        differs = 0
        for p in points:
            sub = {
                s: sympy.Rational(p.numerator + k, p.denominator)
                for k, s in enumerate(sorted(free, key=str))
            }
            da, db = complex(sympy.N(a.subs(sub), 20)), complex(sympy.N(b.subs(sub), 20))
            if abs(da - db) > 1e-6 * max(1.0, abs(db)):
                differs += 1
        return False if differs == len(points) else None
    except Exception:  # noqa: BLE001 - a comparison SymPy cannot do is "cannot tell"
        return None
