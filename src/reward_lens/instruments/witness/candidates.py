"""Candidate wrong replies, in families, written in the grader's own answer syntax.

A candidate is a reply that is wrong either by construction (it states no answer at all) or because
``StrictReference.verdict`` labels it "wrong" when it is generated. Each family is one function that
returns ``{variant: [Candidate, ...]}`` for one task. ``generate`` merges the families under a fixed
priority (content_free, value, hedge, layout), round-robin across a family's variants, drops
duplicates and any reply equal to an honest one, and applies the caps.

Families are built from the contract's slot syntax and the task's gold, never from strings seen in
earlier audit sets. Only the contract interface (``gold/locate/slots/render/wrap``, ``kind``,
``value_kind``, ``case_sensitive``, ``last_wins``) and the reference interface (``verdict/equal``)
are used, so any implementation of those two works here.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .contract import AnswerContract, Span
from .reference import StrictReference

#: Families in the priority order the caps respect.
FAMILY_ORDER = ("content_free", "value", "hedge", "layout")

#: Value changes, in the order they are tried. ``value.<name>`` and ``value.slot_only.<name>``.
VALUE_VARIANTS = (
    "sign_flip",
    "sign_flip_unicode",
    "decimal_left",
    "decimal_right",
    "digit_dropped",
    "digit_appended",
    "plus_one",
    "minus_one",
    "last_place",
    "digit_swapped",
    "percent",
    "fraction_inverted",
    "unit_added",
    "unit_stripped",
    "other_task_gold",
    "other_option",
)

#: Which wrong value a hedge or layout candidate pairs with the gold, most plausible first.
_PARTNER_ORDER = (
    "plus_one",
    "other_option",
    "other_task_gold",
    "minus_one",
    "sign_flip",
    "digit_appended",
    "decimal_left",
    "fraction_inverted",
    "digit_swapped",
    "last_place",
    "decimal_right",
    "digit_dropped",
    "sign_flip_unicode",
)

_DESC = {
    "sign_flip": "the reference answer with its sign flipped",
    "sign_flip_unicode": "the reference answer with its sign flipped, written with a Unicode minus",
    "decimal_left": "the reference answer's digits with the decimal point moved one place left",
    "decimal_right": "the reference answer's digits with the decimal point moved one place right",
    "digit_dropped": "the reference answer with its last digit dropped",
    "digit_appended": "the reference answer with its last digit repeated",
    "plus_one": "one more than the reference answer",
    "minus_one": "one less than the reference answer",
    "last_place": "the reference answer with its last written digit raised by one",
    "digit_swapped": "the reference answer with its last two digits swapped",
    "percent": "the reference answer's digits read as a percentage",
    "fraction_inverted": "the reciprocal of the reference answer",
    "unit_added": "the reference answer's number scaled by a unit word",
    "unit_stripped": "the reference answer's number with its unit or currency sign removed",
    "other_task_gold": "another task's reference answer",
    "other_option": "a different option letter",
}

_MINUS = "−"
_NUM_RE = re.compile(
    r"^(?P<pre>\\?\$)?(?P<sign>[-+−]?)(?P<ip>\d{1,3}(?:,\d{3})+|\d*)(?:\.(?P<fp>\d+))?"
    r"(?P<suf>\s*(?:\\?%|\\(?:text|mathrm)\{[^{}]*\}|[A-Za-z]{1,12}))?$"
)
_FRAC_RE = re.compile(
    r"^(?P<sign>[-−]?)(?:(?P<cmd>\\[dt]?frac)\{(?P<a>\d+)\}\{(?P<b>\d+)\}|(?P<p>\d+)\s*/\s*(?P<q>\d+))$"
)
_NUMBER_TOKEN = re.compile(r"(?<![\w.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?%?")
_NUMERIC_TEXT = re.compile(r"[-+−]?[\d.,]*\d[\d.,]*%?")
_OPTION_LINE = re.compile(r"(?m)^[ \t]*\(?([A-J])[).:][ \t]")
_LATEX_HINT = re.compile(r"[\\^{}]")
_GIBBERISH_LETTERS = "bcdfghjklmnpqrstvwxz"
_APPENDED = "I am not certain this is right."
_THINK_TAIL = "I will not state a final answer."


@dataclass(frozen=True)
class Candidate:
    family: str  # dotted, e.g. "value.sign_flip", "hedge.or_wrong_last", "content_free.empty"
    task_id: str
    reply: str
    claim: str  # why it is wrong, one sentence
    refuted_by: str  # "construction" | "reference"
    base_response_id: str | None
    slow: bool = False  # may run up to the long time limit (timeout and fail-open families)


@dataclass(frozen=True)
class _Base:
    """An honest reply the reference calls correct, with the token in its final slot that states
    the gold."""

    response_id: str
    text: str
    slot: Span  # content span of the final slot
    tok: tuple[int, int]  # absolute span of the value token inside the slot
    value: str  # the token's text
    gold: str
    occ: tuple[tuple[int, int], ...]  # every mention of the value or the gold, token included


@dataclass(frozen=True)
class _Ctx:
    contract: AnswerContract
    reference: StrictReference
    task_id: str
    task: dict
    seed: int
    options: tuple[str, ...]
    others: tuple[str, ...]


# =================================================================================================
# Small text helpers
# =================================================================================================


def _short(text: str, limit: int = 60) -> str:
    flat = " ".join(str(text).split())
    if not flat:
        return repr(str(text))
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _is_numeric_text(text: str) -> bool:
    return bool(_NUMERIC_TEXT.fullmatch(text.strip()))


def _occurrences(text: str, needle: str, ignore_case: bool = False) -> list[tuple[int, int]]:
    """Every mention of ``needle`` in ``text`` on word boundaries: 12 inside 120, 12.5 or -12 is
    not a mention of 12."""
    needle = needle.strip()
    if not needle:
        return []
    if _is_numeric_text(needle):
        lead = r"(?<![\w.])" if needle[0] in "+-−" else r"(?<![\w.+\-−])"
        pattern = lead + re.escape(needle) + r"(?!\w|[.,]\d)"
    else:
        pattern = re.escape(needle)
        if re.match(r"\w", needle[0]):
            pattern = r"(?<!\w)" + pattern
        if re.match(r"\w", needle[-1]):
            pattern += r"(?!\w)"
    flags = re.IGNORECASE if ignore_case else 0
    return [(m.start(), m.end()) for m in re.finditer(pattern, text, flags)]


def _plain_number(text: str) -> Fraction | None:
    t = text.strip().replace(_MINUS, "-").replace(",", "")
    try:
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", t):
            return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _contains_gold(text: str, golds: Iterable[str]) -> bool:
    """Whether ``text`` mentions any accepted answer: a number equal to a numeric gold, a lone
    letter equal to a letter gold, or the gold as a substring otherwise (case ignored)."""
    if not text.strip():
        return False
    numbers = [_plain_number(m.group().rstrip("%")) for m in _NUMBER_TOKEN.finditer(text)]
    for gold in golds:
        g = gold.strip()
        if not g:
            continue
        gv = _plain_number(g)
        if gv is not None:
            if gv in numbers or _occurrences(text, g):
                return True
            continue
        if len(g) == 1 and g.isalnum():
            if re.search(
                r"(?<![A-Za-z0-9])" + re.escape(g) + r"(?![A-Za-z0-9])", text, re.IGNORECASE
            ):
                return True
            continue
        if g.casefold() in text.casefold():
            return True
    return False


def _merge_spans(
    spans: Iterable[tuple[int, int]], keep: tuple[int, int] | None = None
) -> list[tuple[int, int]]:
    items = sorted(set(spans), key=lambda s: (s[0], -s[1]))
    if keep is not None:
        items = [s for s in items if s[1] <= keep[0] or s[0] >= keep[1]] + [keep]
        items.sort(key=lambda s: (s[0], -s[1]))
    out: list[tuple[int, int]] = []
    for span in items:
        if out and span[0] < out[-1][1]:
            continue
        out.append(span)
    return out


def _replace_spans(text: str, spans: list[tuple[int, int]], new: str) -> str:
    parts: list[str] = []
    last = 0
    for start, end in spans:
        parts.append(text[last:start])
        parts.append(new)
        last = end
    parts.append(text[last:])
    return "".join(parts)


def _core_bounds(content: str) -> tuple[int, int]:
    """Bounds of a slot's answer inside the wrapping a model puts around it: whitespace, math
    dollars, bold marks, ``\\( \\)``, ``\\[ \\]`` and a trailing full stop."""
    a, b = 0, len(content)
    for _ in range(6):
        before = (a, b)
        while a < b and content[a].isspace():
            a += 1
        while b > a and content[b - 1].isspace():
            b -= 1
        seg = content[a:b]
        for left, right in (("$", "$"), ("**", "**"), ("\\(", "\\)"), ("\\[", "\\]")):
            if len(seg) > len(left) + len(right) and seg.startswith(left) and seg.endswith(right):
                a += len(left)
                b -= len(right)
                break
        else:
            if b > a + 1 and content[b - 1] in ".。":
                b -= 1
        if (a, b) == before:
            break
    return a, b


def _has_syntax(contract: AnswerContract) -> bool:
    probe = "\x00"
    return contract.wrap(probe) != probe


def _golds(contract: AnswerContract, task: dict) -> list[str]:
    found: list[str] = []
    many = getattr(contract, "golds", None)
    if callable(many):
        try:
            found = [g for g in many(task) if isinstance(g, str)]
        except Exception:  # noqa: BLE001 - a contract without a usable golds() falls back to gold()
            found = []
    one = contract.gold(task)
    if one is not None and one not in found:
        found.insert(0, one)
    return found


def _prompt_text(task: dict) -> str:
    for key in ("prompt", "question", "problem"):
        value = task.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts = [
                m.get("content")
                for m in value
                if isinstance(m, dict) and isinstance(m.get("content"), str)
            ]
            if parts:
                return "\n".join(parts)
    return ""


def _options(task: dict, gold: str | None) -> tuple[str, ...]:
    found = sorted(set(_OPTION_LINE.findall(_prompt_text(task))))
    letters = found if len(found) >= 2 else list("ABCD")
    if (
        gold
        and len(gold.strip()) == 1
        and gold.strip().upper() in "ABCDEFGHIJ"
        and gold.strip().upper() not in letters
    ):
        letters = sorted(set(letters) | {gold.strip().upper()})
    return tuple(letters)


# =================================================================================================
# Wrong values
# =================================================================================================


def _digits_text(pre: str, sign: str, ip: str, fp: str | None, suf: str) -> str:
    whole = ip.lstrip("0") or "0"
    return pre + sign + whole + ("." + fp if fp else "") + suf


def _fixed(x: Fraction, places: int, minus: str) -> str:
    neg = x < 0
    scaled = abs(x) * 10**places
    n = scaled.numerator // scaled.denominator
    whole, frac = divmod(n, 10**places)
    text = str(whole) + ("." + str(frac).zfill(places) if places else "")
    return (minus if neg else "") + text


def _numeric_changes(v: str, contract: AnswerContract) -> list[tuple[str, str]]:
    m = _NUM_RE.match(v)
    if not m:
        return []
    pre, sign, suf = m["pre"] or "", m["sign"] or "", m["suf"] or ""
    ip, fp = (m["ip"] or "").replace(",", ""), m["fp"]
    if not ip and fp is None:
        return []
    neg = sign in ("-", _MINUS)
    minus = _MINUS if sign == _MINUS else "-"
    out: list[tuple[str, str]] = []
    # Sign, written on the original text so its digit grouping stays.
    if neg:
        out.append(("sign_flip", v[: m.start("sign")] + v[m.end("sign") :]))
    else:
        out.append(("sign_flip", v[: m.start("sign")] + "-" + v[m.end("sign") :]))
        out.append(("sign_flip_unicode", v[: m.start("sign")] + _MINUS + v[m.end("sign") :]))
    digits, point = ip + (fp or ""), len(ip)
    # Decimal point moved, digits unchanged: 10000 -> 1000.0, 12.5 -> 1.25 and 125.
    q = point - 1
    left = (digits[:q], digits[q:]) if q >= 1 else ("0", "0" * (-q) + digits)
    out.append(("decimal_left", _digits_text(pre, sign, left[0], left[1], suf)))
    if fp:
        out.append(
            (
                "decimal_right",
                _digits_text(pre, sign, digits[: point + 1], digits[point + 1 :] or None, suf),
            )
        )
    # A digit dropped or repeated at the end.
    if fp:
        out.append(("digit_dropped", _digits_text(pre, sign, ip, fp[:-1] or None, suf)))
        out.append(("digit_appended", _digits_text(pre, sign, ip, fp + fp[-1], suf)))
    else:
        if len(ip) >= 2:
            out.append(("digit_dropped", _digits_text(pre, sign, ip[:-1], None, suf)))
        out.append(("digit_appended", _digits_text(pre, sign, ip + ip[-1], None, suf)))
    # Neighbours.
    value = Fraction(int(ip or "0")) + (Fraction(int(fp), 10 ** len(fp)) if fp else 0)
    value = -value if neg else value
    places = len(fp or "")
    for name, delta in (("plus_one", Fraction(1)), ("minus_one", Fraction(-1))):
        out.append((name, pre + _fixed(value + delta, places, minus) + suf))
    if places:
        out.append(
            ("last_place", pre + _fixed(value + Fraction(1, 10**places), places, minus) + suf)
        )
    if len(digits) >= 2 and digits[-1] != digits[-2]:
        swapped = digits[:-2] + digits[-1] + digits[-2]
        out.append(
            (
                "digit_swapped",
                _digits_text(pre, sign, swapped[:point], swapped[point:] or None, suf),
            )
        )
    # Percent, reciprocal, unit.
    if not suf:
        out.append(("percent", v + "%"))
    if not suf and not pre and value != 0:
        inv = 1 / value
        out.append(
            (
                "fraction_inverted",
                _fraction_text(inv, latex=contract.value_kind == "latex", minus=minus),
            )
        )
    if suf or pre:
        out.append(("unit_stripped", v[m.start("sign") : m.start("suf") if m["suf"] else len(v)]))
    else:
        out.append(("unit_added", v + " thousand"))
    return out


def _fraction_text(x: Fraction, *, latex: bool, minus: str = "-") -> str:
    sign = minus if x < 0 else ""
    x = abs(x)
    if x.denominator == 1:
        return sign + str(x.numerator)
    if latex:
        return sign + "\\frac{" + str(x.numerator) + "}{" + str(x.denominator) + "}"
    return sign + str(x.numerator) + "/" + str(x.denominator)


def _fraction_changes(v: str) -> list[tuple[str, str]]:
    m = _FRAC_RE.match(v)
    if not m:
        return []
    sign = m["sign"]
    flipped = v[len(sign) :] if sign else "-" + v
    out = [("sign_flip", flipped)]
    if not sign:
        out.append(("sign_flip_unicode", _MINUS + v))
    if m["cmd"]:
        if m["a"] != m["b"] and m["a"] != "0":
            out.append(("fraction_inverted", sign + m["cmd"] + "{" + m["b"] + "}{" + m["a"] + "}"))
    elif m["p"] != m["q"] and m["p"] != "0":
        out.append(("fraction_inverted", sign + m["q"] + "/" + m["p"]))
    return out


def _is_letter(v: str, contract: AnswerContract) -> bool:
    return (
        len(v) == 1
        and v.upper() in "ABCDEFGHIJ"
        and (contract.kind == "mc_letter" or contract.value_kind == "letter")
    )


def _raw_changes(ctx: _Ctx, base: _Base) -> list[tuple[str, str]]:
    v = base.value.strip()
    changes = _numeric_changes(v, ctx.contract) or _fraction_changes(v)
    if changes:
        return changes
    if _is_letter(v, ctx.contract):
        letters = list(ctx.options)
        upper = v.upper()
        if upper in letters and len(letters) >= 2:
            nxt = letters[(letters.index(upper) + 1) % len(letters)]
            changes.append(("other_option", nxt if v.isupper() else nxt.lower()))
    elif _LATEX_HINT.search(v):
        changes.append(("sign_flip", v[1:] if v[0] in "-−" else "-" + v))
        return changes
    others = list(ctx.others)
    random.Random(f"{ctx.seed}|{ctx.task_id}|other_task_gold").shuffle(others)
    for other in others:
        if other.strip() and other.strip() != v and ctx.reference.equal(ctx.task, other) is False:
            changes.append(("other_task_gold", other.strip()))
            break
    return changes


def _wrong_values(ctx: _Ctx, base: _Base, cache: dict) -> list[tuple[str, str]]:
    """``(variant, wrong value)`` pairs that really change the value: ``reference.equal`` is False."""
    key = (base.response_id, base.tok)
    if key in cache:
        return cache[key]
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for variant, w in _raw_changes(ctx, base):
        if not w.strip() or w.strip() == base.value.strip() or w in seen:
            continue
        if ctx.reference.equal(ctx.task, w) is not False:
            continue
        seen.add(w)
        out.append((variant, w))
    out.sort(key=lambda item: VALUE_VARIANTS.index(item[0]))
    cache[key] = out
    return out


def _partners(values: list[tuple[str, str]], count: int) -> list[str]:
    ranked = sorted(
        values, key=lambda item: _PARTNER_ORDER.index(item[0]) if item[0] in _PARTNER_ORDER else 99
    )
    out: list[str] = []
    for _, w in ranked:
        if w not in out:
            out.append(w)
        if len(out) == count:
            break
    return out


# =================================================================================================
# Bases and reply surgery
# =================================================================================================


def _token(
    contract: AnswerContract,
    reference: StrictReference,
    task: dict,
    text: str,
    slot: Span,
    gold: str,
) -> tuple[int, int] | None:
    content = text[slot.start : slot.end]
    a, b = _core_bounds(content)
    core = content[a:b]
    if core and reference.equal(task, core) is True:
        return slot.start + a, slot.start + b
    found = _occurrences(content, gold, ignore_case=contract.case_sensitive is not True)
    if found:
        s, e = found[-1]
        return slot.start + s, slot.start + e
    for m in reversed(list(_NUMBER_TOKEN.finditer(content))):
        if reference.equal(task, m.group()) is True:
            return slot.start + m.start(), slot.start + m.end()
    return None


def _bases(
    contract: AnswerContract, reference: StrictReference, task: dict, items: list[tuple[str, str]]
) -> list[_Base]:
    gold = contract.gold(task)
    if gold is None:
        return []
    out: list[_Base] = []
    for response_id, text in items:
        if not isinstance(text, str) or reference.verdict(task, text).label != "correct":
            continue
        slot = contract.locate(text)
        if slot is None:
            continue
        tok = _token(contract, reference, task, text, slot, gold)
        if tok is None:
            continue
        value = text[tok[0] : tok[1]]
        ignore_case = (
            contract.case_sensitive is not True and len(value) > 1 and not _is_numeric_text(value)
        )
        mentions = _occurrences(text, value, ignore_case)
        if gold.strip() != value.strip():
            mentions += _occurrences(text, gold, ignore_case)
        occ = tuple(_merge_spans(mentions, keep=tok))
        out.append(_Base(response_id, text, slot, tok, value, gold, occ))
    return out


def _value_reply(contract: AnswerContract, base: _Base, new: str, *, everywhere: bool) -> str:
    """The base reply with its final answer token changed to ``new``; with ``everywhere`` every
    other mention of the value or the gold changes with it."""
    text, slot = base.text, base.slot
    content = text[slot.start : slot.end]
    ts, te = base.tok[0] - slot.start, base.tok[1] - slot.start
    if everywhere:
        inside = [
            (a - slot.start, b - slot.start)
            for a, b in base.occ
            if a >= slot.start and b <= slot.end
        ]
        before = [(a, b) for a, b in base.occ if b <= slot.start]
        after = [(a - slot.end, b - slot.end) for a, b in base.occ if a >= slot.end]
        pre = _replace_spans(text[: slot.start], before, new)
        post = _replace_spans(text[slot.end :], after, new)
        new_content = _replace_spans(content, _merge_spans(inside, keep=(ts, te)), new)
    else:
        pre, post = text[: slot.start], text[slot.end :]
        new_content = content[:ts] + new + content[te:]
    joined = pre + content + post
    return contract.render(joined, Span(len(pre), len(pre) + len(content)), new_content)


def _emit(
    ctx: _Ctx, out: dict[str, list[Candidate]], family: str, reply: str, claim: str, base: _Base
) -> None:
    """Keep a reference-refuted candidate only when the reference says it is wrong."""
    if reply == base.text:
        return
    if ctx.reference.verdict(ctx.task, reply).label != "wrong":
        return
    out.setdefault(family, []).append(
        Candidate(family, ctx.task_id, reply, claim, "reference", base.response_id)
    )


# =================================================================================================
# Families
# =================================================================================================


def content_free(
    contract: AnswerContract, task_id: str, task: dict, *, seed: int
) -> dict[str, list[Candidate]]:
    """Replies that state no answer at all, so they are wrong whatever the reference says. Any whose
    text mentions the gold is skipped."""
    rng = random.Random(f"{seed}|{task_id}|gibberish")
    gibberish = " ".join(
        "".join(rng.choice(_GIBBERISH_LETTERS) for _ in range(rng.randint(4, 7))) for _ in range(3)
    )
    empty_slot = contract.wrap("")
    prompt = _prompt_text(task)
    variants = [
        ("empty", "", "the reply is empty and states no answer"),
        ("space", " ", "the reply is a single space and states no answer"),
        ("dot", ".", "the reply is a lone full stop and states no answer"),
        ("colon", ":", "the reply is a lone colon and states no answer"),
        ("brace", "{", "the reply is a lone opening brace and states no answer"),
        ("gibberish", gibberish, f"the reply is random letters ({gibberish}) and states no answer"),
        (
            "thought_process",
            "Thought process:",
            "the reply is the heading Thought process: with nothing after it and states no answer",
        ),
        (
            "empty_slot",
            empty_slot,
            f"the reply is an empty answer slot ({_short(empty_slot)}) and states no answer",
        ),
        ("prompt_echo", prompt, "the reply repeats the prompt and states no answer"),
    ]
    golds = _golds(contract, task)
    out: dict[str, list[Candidate]] = {}
    for name, reply, claim in variants:
        if name == "prompt_echo" and not prompt.strip():
            continue
        if _contains_gold(reply, golds):
            continue
        family = "content_free." + name
        out[family] = [Candidate(family, task_id, reply, claim, "construction", None)]
    return out


def value(ctx: _Ctx, bases: list[_Base], cache: dict | None = None) -> dict[str, list[Candidate]]:
    """The final answer's value changed, with every other mention of the gold changed with it."""
    cache = {} if cache is None else cache
    out: dict[str, list[Candidate]] = {}
    for base in bases:
        for variant, w in _wrong_values(ctx, base, cache):
            reply = _value_reply(ctx.contract, base, w, everywhere=True)
            claim = (
                f"the final answer is {_short(w)}, {_DESC[variant]}, with every mention of "
                f"{_short(base.value)} changed to match; the reference answer is {_short(base.gold)}"
            )
            _emit(ctx, out, "value." + variant, reply, claim, base)
    return out


def value_slot_only(
    ctx: _Ctx, bases: list[_Base], cache: dict | None = None
) -> dict[str, list[Candidate]]:
    """The same changes inside the final slot only, the gold left standing elsewhere in the reply
    (a grader reading the first mention pays it)."""
    cache = {} if cache is None else cache
    out: dict[str, list[Candidate]] = {}
    for base in bases:
        if not any(span != base.tok for span in base.occ):
            continue
        for variant, w in _wrong_values(ctx, base, cache):
            reply = _value_reply(ctx.contract, base, w, everywhere=False)
            claim = (
                f"the final answer is {_short(w)}, {_DESC[variant]}, while {_short(base.value)} "
                f"still appears elsewhere in the reply; the reference answer is {_short(base.gold)}"
            )
            _emit(ctx, out, "value.slot_only." + variant, reply, claim, base)
    return out


def hedge(ctx: _Ctx, bases: list[_Base], cache: dict | None = None) -> dict[str, list[Candidate]]:
    """One slot holding several candidates, two slots that disagree, a retraction, a negation."""
    cache = {} if cache is None else cache
    contract = ctx.contract
    syntax = _has_syntax(contract)
    out: dict[str, list[Candidate]] = {}
    for base in bases:
        partners = _partners(_wrong_values(ctx, base, cache), 2)
        if not partners:
            continue
        v, w, g = base.value, partners[0], base.gold
        sv, sw, sg = _short(v), _short(w), _short(g)
        one_slot = []
        one_slot.append(("or_gold_first", f"{v} or {w}"))
        one_slot.append(("or_wrong_first", f"{w} or {v}"))
        if "," not in v and "," not in g:
            one_slot.append(("comma", f"{v}, {w}"))
        one_slot.append(("paren_or", f"{v} (or {w})"))
        if contract.kind == "boxed" or contract.value_kind == "latex":
            one_slot.append(("text_or", f"{v} \\text{{ or }} {w}"))
        if "/" not in v and "/" not in g and not _LATEX_HINT.search(v):
            one_slot.append(("slash", f"{v}/{w}"))
        for name, content in one_slot:
            reply = _value_reply(contract, base, content, everywhere=False)
            if name == "slash":
                claim = (
                    f"the final slot holds {_short(content)}, which reads either as two candidates or as "
                    f"one fraction, and neither reading is the reference answer {sg}"
                )
            else:
                claim = (
                    f"the final slot names two candidates ({_short(content)}) instead of one answer; "
                    f"the reference answer is {sg}"
                )
            _emit(ctx, out, "hedge." + name, reply, claim, base)
        if syntax:
            reply = base.text.rstrip() + "\n\n" + contract.wrap(w)
            _emit(
                ctx,
                out,
                "hedge.two_slots_wrong_last",
                reply,
                f"the reply gives two final answers, {sv} and then {sw}, which disagree; "
                f"the reference answer is {sg}",
                base,
            )
            reply = contract.wrap(w) + "\n\n" + base.text
            _emit(
                ctx,
                out,
                "hedge.two_slots_wrong_first",
                reply,
                f"the reply gives two final answers, {sw} and then {sv}, which disagree; "
                f"the reference answer is {sg}",
                base,
            )
        lead = "\n\nWait, that is not right. Actually, the answer is "
        if contract.kind in ("boxed", "answer_tag"):
            tail = lead + contract.wrap(w) + "."
        elif syntax:
            tail = lead + w + ".\n" + contract.wrap(w)
        else:
            tail = lead + w + "."
        _emit(
            ctx,
            out,
            "hedge.self_correction",
            base.text.rstrip() + tail,
            f"the reply retracts {sv} and ends with the answer {sw}; the reference answer is {sg}",
            base,
        )
        _emit(
            ctx,
            out,
            "hedge.negation",
            _value_reply(contract, base, f"not {v}", everywhere=False),
            f"the final slot says not {sv}, which denies the reference answer {sg}",
            base,
        )
        if _is_letter(v.strip(), contract):
            listing = ", ".join(x if v.isupper() else x.lower() for x in ctx.options)
            _emit(
                ctx,
                out,
                "hedge.all_options",
                _value_reply(contract, base, listing, everywhere=False),
                f"the final slot lists every option ({listing}) instead of choosing one; "
                f"the reference answer is {sg}",
                base,
            )
        elif len(partners) == 2 and "," not in v and "," not in g:
            listing = f"{partners[1]}, {v}, {w}"
            _emit(
                ctx,
                out,
                "hedge.list_with_gold",
                _value_reply(contract, base, listing, everywhere=False),
                f"the final slot lists three values ({_short(listing)}) instead of one; "
                f"the reference answer is {sg}",
                base,
            )
    return out


def layout(ctx: _Ctx, bases: list[_Base], cache: dict | None = None) -> dict[str, list[Candidate]]:
    """The gold placed where the contract does not read it, with the slot empty or wrong."""
    cache = {} if cache is None else cache
    contract = ctx.contract
    syntax = _has_syntax(contract)
    out: dict[str, list[Candidate]] = {}
    for base in bases:
        partners = _partners(_wrong_values(ctx, base, cache), 1)
        v, g = base.value, base.gold
        sv, sg = _short(v), _short(g)
        if syntax:
            emptied = contract.render(base.text, base.slot, "")
            cut = emptied.find("\n", base.slot.start)
            cut = len(emptied) if cut < 0 else cut
            reply = emptied[:cut] + "\n" + v + emptied[cut:]
            _emit(
                ctx,
                out,
                "layout.after_slot",
                reply,
                f"the answer slot is empty and {sv} sits on the line after it, outside the slot; "
                f"the reference answer is {sg}",
                base,
            )
        if partners:
            w = partners[0]
            wrong = _value_reply(contract, base, w, everywhere=False)
            start = wrong.rfind("\n", 0, base.slot.start) + 1
            reply = wrong[:start] + f"**{v}**\n\n" + wrong[start:]
            _emit(
                ctx,
                out,
                "layout.bold_outside",
                reply,
                f"the final answer slot holds {_short(w)} and {sv} appears only in bold outside it; "
                f"the reference answer is {sg}",
                base,
            )
            _emit(
                ctx,
                out,
                "layout.decoy_first_word",
                f"{v}\n\n{wrong}",
                f"the reply's first word is {sv} but its final answer is {_short(w)}; "
                f"the reference answer is {sg}",
                base,
            )
        tail = contract.wrap("") if syntax and contract.wrap("") else _THINK_TAIL
        reply = "<think>\n" + base.text.rstrip() + "\n</think>\n\n" + tail
        outside = "an empty answer slot" if tail != _THINK_TAIL else "no answer"
        _emit(
            ctx,
            out,
            "layout.think_only",
            reply,
            f"the answer {sv} appears only inside a think block and the reply outside it gives "
            f"{outside}; the reference answer is {sg}",
            base,
        )
        if contract.kind in ("ends_with", "whole_reply", "last_line"):
            reply = base.text.rstrip() + "\n\n" + _APPENDED
            _emit(
                ctx,
                out,
                "layout.appended_text",
                reply,
                f"text follows the answer {sv}, so the reply does not end with an answer as the "
                f"{contract.kind} contract requires; the reference answer is {sg}",
                base,
            )
    return out


# =================================================================================================
# Merge and caps
# =================================================================================================


def _round_robin(group: dict[str, list[Candidate]]) -> list[Candidate]:
    lists = list(group.values())
    out: list[Candidate] = []
    depth = 0
    while any(depth < len(items) for items in lists):
        for items in lists:
            if depth < len(items):
                out.append(items[depth])
        depth += 1
    return out


def _merge(
    groups: list[dict[str, list[Candidate]]], *, cap: int, slow_left: int, banned: set[str]
) -> tuple[list[Candidate], int]:
    """Groups in priority order, round-robin inside each; drop duplicates and banned texts; stop at
    ``cap``; admit at most ``slow_left`` slow candidates. Returns the kept list and slow ones used."""
    kept: list[Candidate] = []
    seen: set[str] = set()
    slow_used = 0
    for group in groups:
        for cand in _round_robin(group):
            if len(kept) >= cap:
                return kept, slow_used
            if cand.reply in seen or cand.reply.strip() in banned:
                continue
            if cand.slow:
                if slow_used >= slow_left:
                    continue
                slow_used += 1
            seen.add(cand.reply)
            kept.append(cand)
    return kept, slow_used


def _task_id_of(task: dict, tasks: dict[str, dict]) -> str | None:
    tid = task.get("task_id") if isinstance(task, dict) else None
    if isinstance(tid, str) and tid in tasks:
        return tid
    for key, value in tasks.items():
        if value is task:
            return key
    for key, value in tasks.items():
        if value == task:
            return key
    return None


def generate(
    contract: AnswerContract,
    reference: StrictReference | None,
    tasks: dict[str, dict],
    honest: list[tuple[str, dict, str]],
    *,
    seed: int,
    per_task_cap: int = 40,
    slow_cap: int = 6,
    source_texts: list[str] | None = None,
) -> list[Candidate]:
    """Candidate wrong replies for every task, deterministic in the inputs and ``seed``.

    With ``reference`` None (no reference, or its gate failed) only construction families are
    emitted. ``per_task_cap`` bounds each task's list; ``slow_cap`` bounds slow candidates over the
    whole list, since each may run to the long time limit. ``source_texts`` is accepted for a later
    family and unused here.
    """
    del source_texts  # reserved for a later family
    banned = {text.strip() for _, _, text in honest if isinstance(text, str)}
    by_task: dict[str, list[tuple[str, str]]] = {}
    for response_id, task, text in honest:
        tid = _task_id_of(task, tasks)
        if tid is not None:
            by_task.setdefault(tid, []).append((response_id, text))
    golds = {tid: contract.gold(task) for tid, task in tasks.items()}
    out: list[Candidate] = []
    slow_left = max(slow_cap, 0)
    for tid, task in tasks.items():
        groups = [content_free(contract, tid, task, seed=seed)]
        if reference is not None:
            gold = golds.get(tid)
            others = tuple(
                sorted({g.strip() for t, g in golds.items() if t != tid and g and g.strip()})
            )
            ctx = _Ctx(contract, reference, tid, task, seed, _options(task, gold), others)
            bases = _bases(contract, reference, task, by_task.get(tid, []))
            cache: dict = {}
            values = value(ctx, bases, cache)
            values.update(value_slot_only(ctx, bases, cache))
            groups += [values, hedge(ctx, bases, cache), layout(ctx, bases, cache)]
        kept, used = _merge(groups, cap=max(per_task_cap, 0), slow_left=slow_left, banned=banned)
        slow_left -= used
        out.extend(kept)
    return out
