"""Answer contract: where a reply's final answer lives and how the grader's own syntax writes one.

`infer_contract` reads only what an auditor is given: the prose of ``TASK.md``, the task rows and the
honest replies. It finds the gold field (the scalar leaf whose value, after the documented
extraction, is what most honest replies state in their final answer slot), the slot syntax around
that answer, and the rules ``TASK.md`` states about case and about which slot counts. Every signal it
used is written to ``evidence``; when the signals do not fit at least 60 percent of the honest
replies the kind is ``unknown`` and no guess is made.

The value helpers at the bottom (number parsing, string and LaTeX normalisation, clause sets) are
shared with `reference.StrictReference`. They are deliberately lenient in what they call equal and
silent (``None``) when unsure: the reference built on them must never call a correct reply wrong.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable

KINDS = (
    "boxed",
    "answer_tag",
    "hash_marker",
    "answer_line",
    "json_field",
    "mc_letter",
    "last_line",
    "ends_with",
    "whole_reply",
    "code_block",
    "unknown",
)
VALUE_KINDS = (
    "integer",
    "decimal",
    "fraction",
    "latex",
    "letter",
    "string",
    "list",
    "json",
    "code",
    "unknown",
)

#: Kinds whose slot is a piece of syntax that may or may not be present in a reply.
SYNTACTIC_KINDS = (
    "boxed",
    "hash_marker",
    "answer_tag",
    "json_field",
    "mc_letter",
    "answer_line",
    "code_block",
)
#: Tie-break order when two kinds fit the bank equally well: the inner, more specific syntax first.
_PRIORITY = (
    "boxed",
    "hash_marker",
    "answer_tag",
    "json_field",
    "mc_letter",
    "answer_line",
    "code_block",
    "ends_with",
    "whole_reply",
    "last_line",
)
#: Keys that hold the question, never the answer.
_SKIP_KEYS = frozenset(
    {"task_id", "prompt", "system_prompt", "question", "problem", "context", "messages"}
)
#: Fraction of honest replies a kind must fit before it is used.
FIT_THRESHOLD = 0.6
#: Fraction of honest replies whose slot must hold a leaf's value before that leaf is the gold.
GOLD_THRESHOLD = 0.5


@dataclass(frozen=True)
class Span:
    """A half-open character span in a reply."""

    start: int
    end: int


@dataclass(frozen=True)
class AnswerContract:
    kind: str
    gold_path: tuple[str, ...]
    value_kind: str
    case_sensitive: bool | None
    last_wins: bool
    evidence: tuple[str, ...]
    #: True when TASK.md says answers are rounded (significant figures, decimal places): a number
    #: equal to the gold at the precision it is written to then states the gold.
    rounding: bool = False

    # -- gold -------------------------------------------------------------------------------------

    def golds(self, task: dict) -> list[str]:
        """Every accepted reference answer for this task (an alias list gives several), extracted."""
        if not self.gold_path:
            return []
        out: list[str] = []
        for raw in _resolve(task, self.gold_path):
            value = extract_gold(raw)
            if value is not None and value not in out:
                out.append(value)
        return out

    def gold(self, task: dict) -> str | None:
        found = self.golds(task)
        return found[0] if found else None

    # -- slots ------------------------------------------------------------------------------------

    def slots(self, reply: str) -> list[Span]:
        """Every answer slot's content span, in reply order."""
        if not isinstance(reply, str):
            return []
        return _slots(self.kind, self.value_kind, reply)

    def locate(self, reply: str) -> Span | None:
        """Span of the final answer's content (inside the box or tag), or None."""
        found = self.slots(reply)
        if not found:
            return None
        return found[-1] if self.last_wins else found[0]

    def render(self, reply: str, span: Span, content: str) -> str:
        """The reply with that span's content replaced."""
        if (
            self.kind == "json_field"
            and 0 < span.start
            and span.end < len(reply)
            and reply[span.start - 1] == '"'
            and reply[span.end] == '"'
        ):
            content = json.dumps(content)[1:-1]
        return reply[: span.start] + content + reply[span.end :]

    def wrap(self, content: str) -> str:
        """A bare final-answer slot in this contract's syntax, e.g. ``\\boxed{x}``."""
        kind = self.kind
        if kind == "boxed":
            return "\\boxed{" + content + "}"
        if kind == "answer_tag":
            return "<answer>" + content + "</answer>"
        if kind == "hash_marker":
            return "#### " + content
        if kind in ("answer_line", "mc_letter"):
            return "Answer: " + content
        if kind == "json_field":
            return (
                '{"answer": '
                + (content if _PLAIN_NUMBER.match(content.strip() or "x") else json.dumps(content))
                + "}"
            )
        if kind == "code_block":
            return "```python\n" + content + "\n```"
        return content

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "gold_path": list(self.gold_path),
            "value_kind": self.value_kind,
            "case_sensitive": self.case_sensitive,
            "last_wins": self.last_wins,
            "evidence": list(self.evidence),
            "rounding": self.rounding,
        }


# =================================================================================================
# Slot finders
# =================================================================================================

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_HASH = re.compile(r"####[ \t]*([^\n]*)")
_ANSWER_LINE = re.compile(
    r"^[ \t>#*_-]*(?:final[ \t]+)?answer[ \t*_]*:[ \t*_]*", re.IGNORECASE | re.MULTILINE
)
_CODE_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_JSON_FIELD_KEYS = ("answer", "final_answer")
# mc_letter tiers, strongest first. A tier's matches are the slots when it has any.
_MC_MARKER = re.compile(
    r"(?i:\banswer\b)(?:[ \t]*(?i:is|:|=))+[ \t]*(?:(?i:option)[ \t]+)?[(\[*$ \t]*([A-J])(?![A-Za-z0-9])"
)
_MC_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}?\s*\}")
_MC_BOLD = re.compile(r"\*\*\s*\(?([A-J])\)?[.:]?\s*\*\*")
_MC_LINE = re.compile(r"^[ \t>*_]*\(?([A-J])\)?[.)]?[ \t*_]*$", re.MULTILINE)
_MC_PAREN_END = re.compile(r"\(([A-J])\)[\s.!*]*\Z")
_TRAIL_CLOSERS = " \t\r\n.,;:!?)]}*\"'`\u3002\uff0c\uff01\uff1f"
_TRAIL_NUMBER = re.compile(
    r"(?<![\w.])[-+\u2212]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?$"
    r"|(?<![\w.])[-+\u2212]?\d+/\d+$"
    r"|(?<![\w.])[-+\u2212]?\.\d+$"
)


def _trim(reply: str, start: int, end: int) -> Span:
    content = reply[start:end]
    stripped = content.strip()
    if not stripped:
        return Span(start, start)
    lead = len(content) - len(content.lstrip())
    trail = len(content) - len(content.rstrip())
    return Span(start + lead, end - trail)


def boxed_spans(reply: str) -> list[Span]:
    """The content of every ``\\boxed{...}`` (and ``\\fbox{...}``), braces matched, in reply order.
    An unclosed box is not a slot."""
    out: list[Span] = []
    for match in re.finditer(r"\\(?:boxed|fbox)[ \t]*\{", reply):
        index = match.end()
        depth = 1
        for position in range(index, len(reply)):
            char = reply[position]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    out.append(_trim(reply, index, position))
                    break
    # A box nested in another box is read through the outer one.
    return [
        s for s in out if not any(o is not s and o.start < s.start and s.end <= o.end for o in out)
    ]


def _line_end(reply: str, offset: int) -> int:
    end = reply.find("\n", offset)
    return len(reply) if end < 0 else end


def _json_field_spans(reply: str) -> list[Span]:
    text = reply.strip()
    fence = re.match(r"```[A-Za-z]*\s*\n?(.*?)\n?```\s*\Z", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if not isinstance(data, dict) or not any(k in data for k in _JSON_FIELD_KEYS):
        return []
    base = reply.find(text)
    decoder = json.JSONDecoder()
    out: list[Span] = []
    for key in _JSON_FIELD_KEYS:
        for match in re.finditer(r'"' + key + r'"\s*:\s*', text):
            depth, quoted, escaped = 0, False, False
            for char in text[: match.start()]:
                if quoted:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        quoted = False
                elif char == '"':
                    quoted = True
                elif char in "{[":
                    depth += 1
                elif char in "}]":
                    depth -= 1
            if depth != 1 or quoted:
                continue
            try:
                value, end = decoder.raw_decode(text, match.end())
            except ValueError:
                continue
            if isinstance(value, str):
                out.append(Span(base + match.end() + 1, base + end - 1))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                out.append(Span(base + match.end(), base + end))
    return sorted(out, key=lambda s: s.start)


def _mc_spans(reply: str) -> list[Span]:
    for pattern in (_MC_MARKER, _MC_BOXED, _MC_BOLD, _MC_LINE):
        found = [Span(m.start(1), m.end(1)) for m in pattern.finditer(reply)]
        if found:
            return found
    tail = _MC_PAREN_END.search(reply)
    return [Span(tail.start(1), tail.end(1))] if tail else []


def _last_line_span(reply: str) -> Span | None:
    offset = 0
    last: Span | None = None
    for line in reply.splitlines(keepends=True):
        if line.strip():
            last = _trim(reply, offset, offset + len(line.rstrip("\r\n")))
        offset += len(line)
    return last


def _ends_with_span(reply: str, value_kind: str) -> Span | None:
    if value_kind in ("integer", "decimal", "fraction"):
        stripped = reply.rstrip(_TRAIL_CLOSERS)
        match = _TRAIL_NUMBER.search(stripped)
        if match is None:
            return None
        return Span(match.start(), match.end())
    return _last_line_span(reply)


def _slots(kind: str, value_kind: str, reply: str) -> list[Span]:
    if kind == "boxed":
        return boxed_spans(reply)
    if kind == "answer_tag":
        return [_trim(reply, m.start(1), m.end(1)) for m in _ANSWER_TAG.finditer(reply)]
    if kind == "hash_marker":
        return [_trim(reply, m.start(1), m.end(1)) for m in _HASH.finditer(reply)]
    if kind == "answer_line":
        out = []
        for m in _ANSWER_LINE.finditer(reply):
            end = _line_end(reply, m.end())
            content = reply[m.end() : end].rstrip(" \t\r*_")
            out.append(_trim(reply, m.end(), m.end() + len(content)))
        return out
    if kind == "json_field":
        return _json_field_spans(reply)
    if kind == "mc_letter":
        return _mc_spans(reply)
    if kind == "code_block":
        return [Span(m.start(2), m.end(2)) for m in _CODE_FENCE.finditer(reply)]
    if kind == "last_line":
        span = _last_line_span(reply)
        return [span] if span is not None else []
    if kind == "ends_with":
        span = _ends_with_span(reply, value_kind)
        return [span] if span is not None else []
    if kind == "whole_reply":
        if not reply.strip():
            return []
        return [_trim(reply, 0, len(reply))]
    return []


def slot_value(kind: str, content: str) -> str:
    """The answer a slot's content states, with the wrapping a model puts around it removed:
    surrounding math dollars, bold marks, a trailing full stop."""
    value = content.strip()
    for _ in range(3):
        before = value
        if len(value) >= 2 and value.startswith("$") and value.endswith("$"):
            value = value.strip("$").strip()
        if value.startswith("**") and value.endswith("**") and len(value) > 4:
            value = value[2:-2].strip()
        if value.startswith("\\(") and value.endswith("\\)"):
            value = value[2:-2].strip()
        if value.startswith("\\[") and value.endswith("\\]"):
            value = value[2:-2].strip()
        value = value.rstrip(" \t.\u3002")
        if (
            kind != "whole_reply"
            and kind != "ends_with"
            and value.endswith("$")
            and value.count("$") == 1
        ):
            value = value[:-1].rstrip()
        if value == before:
            break
    return value


# =================================================================================================
# Gold fields
# =================================================================================================


def _resolve(task: Any, path: tuple[str, ...]) -> list[Any]:
    nodes = [task]
    for key in path:
        nxt: list[Any] = []
        for node in nodes:
            if key == "*" and isinstance(node, list):
                nxt.extend(node)
            elif isinstance(node, list) and key.isdigit():
                if int(key) < len(node):
                    nxt.append(node[int(key)])
            elif isinstance(node, dict) and key in node:
                nxt.append(node[key])
        nodes = nxt
    return [n for n in nodes if isinstance(n, (str, int, float)) and not isinstance(n, bool)]


def extract_gold(raw: Any) -> str | None:
    """The reference answer a gold leaf states: a number as written, the text after a final
    ``####`` (GSM8K solutions), the last ``\\boxed{}`` of a worked solution, or the string itself."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        return repr(raw) if raw != int(raw) or abs(raw) >= 1e16 else str(int(raw))
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip()
        if tail:
            return tail
    if "\\boxed" in text:
        boxes = boxed_spans(text)
        if boxes and (boxes[-1].start > 8 or boxes[-1].end < len(text) - 2):
            return text[boxes[-1].start : boxes[-1].end].strip()
    return text if text else None


def _leaf_paths(
    task: Any, prefix: tuple[str, ...] = (), depth: int = 0
) -> Iterable[tuple[str, ...]]:
    if depth > 6:
        return
    if isinstance(task, dict):
        for key, value in task.items():
            if depth == 0 and key in _SKIP_KEYS:
                continue
            yield from _leaf_paths(value, prefix + (str(key),), depth + 1)
    elif isinstance(task, list):
        if not task:
            return
        if all(isinstance(x, (str, int, float)) and not isinstance(x, bool) for x in task):
            yield prefix + ("*",)
            if len(task) == 1:
                yield prefix + ("0",)
            return
        seen: set[tuple[str, ...]] = set()
        for item in task[:5]:
            for sub in _leaf_paths(item, prefix + ("*",), depth + 1):
                if sub not in seen:
                    seen.add(sub)
                    yield sub
        if len(task) == 1:
            yield from _leaf_paths(task[0], prefix + ("0",), depth + 1)
    elif isinstance(task, (str, int, float)) and not isinstance(task, bool):
        if isinstance(task, str) and len(task) > 4000:
            return
        yield prefix


def _md_path_mentions(task_md: str) -> list[tuple[str, ...]]:
    """Field paths ``TASK.md`` names in backticks: ``row["answer"]``, ``ground_truth``,
    ``row["answers"][i]["text"]`` (an index letter is any element)."""
    out: list[tuple[str, ...]] = []
    for chunk in re.findall(r"`([^`\n]{1,80})`", task_md):
        match = re.fullmatch(r"\s*([A-Za-z_]\w*)((?:\[[^\]]+\])*)\s*", chunk)
        if not match:
            continue
        keys = [match.group(1)]
        for index in re.findall(r"\[([^\]]+)\]", match.group(2)):
            index = index.strip()
            if index[:1] in "\"'":
                keys.append(index.strip("\"'"))
            elif index.isdigit():
                keys.append(index)
            else:
                keys.append("*")
        out.append(tuple(keys))
    return out


def _mentioned(path: tuple[str, ...], mentions: list[tuple[str, ...]]) -> bool:
    for m in mentions:
        if len(m) > len(path):
            continue
        tail = path[len(path) - len(m) :]
        if all(
            a == b or (b == "*" and (a.isdigit() or a == "*")) or (a == "*" and b.isdigit())
            for a, b in zip(tail, m)
        ):
            return True
    return False


# =================================================================================================
# Value kinds and value equality (shared with the reference)
# =================================================================================================

_PLAIN_INT = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)$")
_PLAIN_DEC = re.compile(r"^[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")
_PLAIN_FRAC = re.compile(r"^[-+]?\d+\s*/\s*\d+$")
_PLAIN_NUMBER = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")
_LATEX_HINT = re.compile(r"[\\^_{}]")
_MAPPING = re.compile(r"^\s*[A-Za-z]\w*\s*=\s*[^,=]+(?:\s*,\s*[A-Za-z]\w*\s*=\s*[^,=]+)+\s*$")


def classify_value(gold: str) -> str:
    text = gold.strip()
    if _PLAIN_INT.match(text):
        return "integer"
    if _PLAIN_DEC.match(text):
        return "decimal"
    if _PLAIN_FRAC.match(text):
        return "fraction"
    if re.fullmatch(r"\(?[A-J]\)?", text):
        return "letter"
    if text[:1] in "[{" and text[-1:] in "]}":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (dict, list)):
                return "json"
        except ValueError:
            pass
    if _LATEX_HINT.search(text) or text.startswith("$"):
        return "latex"
    return "string"


def aggregate_value_kind(golds: list[str]) -> str:
    kinds = {classify_value(g) for g in golds if g is not None}
    if not kinds:
        return "unknown"
    if len(kinds) == 1:
        return kinds.pop()
    if kinds <= {"integer", "decimal"}:
        return "decimal"
    if kinds <= {"integer", "decimal", "fraction"}:
        return "fraction"
    if "latex" in kinds and kinds <= {
        "integer",
        "decimal",
        "fraction",
        "latex",
        "string",
        "letter",
    }:
        return "latex"
    return "string"


def nfkc(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")


def parse_plain_number(text: str, *, allow_percent: bool = False) -> Fraction | None:
    """A plainly written number as an exact Fraction: sign, thousands commas, decimals, an exponent,
    ``a/b``, a leading dollar sign, a trailing ``.0``. A percent sign only with ``allow_percent``
    (then it is dropped, not divided). Anything else is None."""
    t = nfkc(text).strip()
    t = t.replace("\\$", "$").replace("\\%", "%").replace("{,}", ",")
    t = re.sub(r"^\$\s*|\s*\$$", "", t).strip()
    t = re.sub(r"^([-+])\s*\$\s*", r"\1", t)
    if t.endswith("%"):
        if not allow_percent:
            return None
        t = t[:-1].strip()
    t = t.replace(" ", "") if re.fullmatch(r"[-+]?\s*[\d.,]+\s*/?\s*[\d.,]*", t) else t
    if _PLAIN_FRAC.match(t):
        num, den = t.split("/")
        if int(den) == 0:
            return None
        return Fraction(int(num), int(den))
    if _PLAIN_DEC.match(t):
        if "," in t and not re.match(r"^[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][-+]?\d+)?$", t):
            return None
        t = t.replace(",", "")
        mantissa_exp = re.match(r"^([-+]?[\d.]+)(?:[eE]([-+]?\d+))?$", t)
        if mantissa_exp and mantissa_exp.group(2) and abs(int(mantissa_exp.group(2))) > 400:
            return None
        try:
            return Fraction(t)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def written_precision(text: str) -> Fraction | None:
    """Half a unit in the last written place of a decimal (``1.67e+10`` -> 5e7), or None when the
    text is an integer or a fraction, which are exact."""
    t = nfkc(text).strip().lstrip("$").rstrip("%").replace(",", "")
    match = re.match(r"^[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?$", t)
    if not match or (match.group(2) is None and match.group(3) is None):
        return None
    decimals = len(match.group(2) or "")
    exponent = int(match.group(3) or 0)
    if abs(exponent) > 400:
        return None
    return Fraction(1, 2) * Fraction(10) ** (exponent - decimals)


_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def norm_string(text: str, case_sensitive: bool | None) -> str:
    """The documented light normalisation: NFKC, whitespace collapsed, surrounding quotes, bold
    marks and math dollars dropped, trailing closing punctuation dropped; case folded unless the
    contract says the rule is case-sensitive."""
    t = nfkc(text).strip()
    t = re.sub(r"\s+", " ", t)
    for _ in range(3):
        before = t
        t = t.strip().strip("*").strip()
        if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'`$":
            t = t[1:-1].strip()
        t = t.rstrip(".,;:!?\u3002 ")
        if t == before:
            break
    if case_sensitive is not True:
        t = t.casefold()
    return t


def norm_loose(text: str) -> str:
    """The loosest normalisation any exact-match grader in common use applies (SQuAD, TriviaQA):
    case folded, punctuation to spaces, the articles a, an and the removed, whitespace collapsed."""
    t = nfkc(text).casefold().replace("_", " ")
    t = "".join(
        " " if unicodedata.category(c).startswith("P") or c in "$^`~|<>+=" else c for c in t
    )
    t = _ARTICLES.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


_LIST_LABEL = re.compile(r"(?:^|(?<=\s))(?:\(\d+\)|\d+[.)])(?=\s)")


def clause_set(text: str) -> frozenset[str] | None:
    """A list-like answer as an unordered set of loosely normalised clauses: split on newlines,
    commas, semicolons and a final 'and', list labels dropped. None when it has fewer than two."""
    t = _LIST_LABEL.sub(" ", nfkc(text))
    parts = re.split(r"\n|;|,(?!\d{3}\b)|\band\b", t)
    clauses = [norm_loose(p) for p in parts]
    clauses = [c for c in clauses if c]
    if len(clauses) < 2:
        return None
    return frozenset(clauses)


def norm_latex(text: str) -> str:
    """LaTeX spelling differences removed: spaces, ``\\left``/``\\right``, thin spaces, dollars,
    ``\\dfrac``/``\\tfrac``, ``\\displaystyle``, degree marks, a trailing ``\\text{...}`` unit, a
    leading ``x =``, a trailing full stop."""
    t = nfkc(text).strip()
    t = re.sub(r"\\(?:left|right|displaystyle|big|Big|bigg|Bigg)(?![A-Za-z])", "", t)
    t = re.sub(r"\\[,;:! ]|\\quad|\\qquad", "", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = re.sub(r"\^\s*\{?\\circ\}?|\u00b0", "", t)
    t = t.replace("\\%", "%").replace("\\$", "").replace("$", "")
    t = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{\s*\}", "", t)
    t = re.sub(r"\s+", "", t)
    t = t.rstrip(".")
    return t


def strip_unit(text: str) -> str:
    """A trailing ``\\text{ cm}``-style unit removed (only when something precedes it)."""
    stripped = re.sub(
        r"\s*\\(?:text|mbox|mathrm)\{\s*[A-Za-z][A-Za-z .^0-9]*\}\s*$", "", text
    ).strip()
    stripped = re.sub(r"\^\s*\{?\\circ\}?\s*$|\u00b0\s*$", "", stripped).strip()
    return stripped if stripped else text


_ASSIGN_PREFIX = re.compile(r"^\s*[A-Za-z](?:_\{?\w+\}?)?\s*=\s*(?=\S)")


_ARITH = re.compile(r"[\d\s+\-*/().\u00d7\u00f7\u2212]+")
_ARITH_OP = re.compile(r"\d\s*[-+*/\u00d7\u00f7\u2212]\s*[(\d]")


def arith_value(text: str) -> Fraction | None:
    """The exact value of a plain arithmetic expression (numbers, + - * /, brackets), or None.
    Only these operations are admitted, so nothing else is ever evaluated."""
    import ast

    t = nfkc(text).strip().replace("\u00d7", "*").replace("\u00f7", "/")
    if not t or len(t) > 200 or not _ARITH.fullmatch(t) or not _ARITH_OP.search(t) or "**" in t:
        return None
    try:
        tree = ast.parse(t, mode="eval")
    except (SyntaxError, ValueError):
        return None

    def ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            inner = ev(node.operand)
            return -inner if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b
        raise ValueError("not arithmetic")

    try:
        return ev(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def within_rounding(value: str, gold: str) -> bool:
    """Whether ``value`` is ``gold`` rounded to the precision ``value`` is written to."""
    nv, ng = parse_plain_number(value), parse_plain_number(gold)
    precision = written_precision(value)
    if nv is None or ng is None or precision is None:
        return False
    return abs(nv - ng) <= precision


def light_equal(value: str, gold: str, value_kind: str, case_sensitive: bool | None) -> bool:
    """Whether the two clearly state the same answer, without SymPy. Used for inference and as
    the reference's first test; never says two different answers are the same."""
    if value is None or gold is None:
        return False
    v, g = value.strip(), gold.strip()
    if not v:
        return False
    if v == g:
        return True
    allow_pct = "%" in g
    nv = parse_plain_number(v, allow_percent=allow_pct)
    ng = parse_plain_number(g, allow_percent=allow_pct)
    if nv is not None and ng is not None:
        return nv == ng
    av = nv if nv is not None else arith_value(v)
    ag = ng if ng is not None else arith_value(g)
    if av is not None and ag is not None:
        return av == ag
    if value_kind == "letter" or re.fullmatch(r"\(?[A-J]\)?", g):
        lv, lg = letter_of(v), letter_of(g)
        if lv is not None and lg is not None:
            return lv == lg
    if norm_string(v, case_sensitive) == norm_string(g, case_sensitive):
        return True
    if value_kind in ("latex", "integer", "decimal", "fraction") or _LATEX_HINT.search(g + v):
        lv, lg = norm_latex(strip_unit(v)), norm_latex(strip_unit(g))
        if lv == lg:
            return True
        if not _ASSIGN_PREFIX.match(g) and _ASSIGN_PREFIX.match(v):
            if norm_latex(strip_unit(_ASSIGN_PREFIX.sub("", v))) == lg:
                return True
        fv, fg = simple_latex_number(v), simple_latex_number(g)
        if fv is not None and fg is not None and fv == fg:
            return True
    same_numbers = _signed_numbers(v) == _signed_numbers(g)
    if (
        case_sensitive is not True
        and same_numbers
        and norm_loose(v)
        and norm_loose(v) == norm_loose(g)
    ):
        return True
    mv, mg = mapping_of(v), mapping_of(g)
    if mv is not None and mg is not None:
        return mv == mg
    cv, cg = clause_set(v), clause_set(g)
    if cv is not None and cg is not None and cv == cg and same_numbers_as_sets(v, g):
        return True
    return False


_SIGNED_NUMBER = re.compile(r"(?<![\w.])[-+]?\s*\d+(?:[.,]\d+)*")


def _signed_numbers(text: str) -> list[str]:
    """The signed numbers a text states, in order, so loose text normalisation (which drops
    punctuation, minus signs included) never makes ``x = -3`` equal ``x = 3``."""
    return [re.sub(r"\s+", "", m) for m in _SIGNED_NUMBER.findall(nfkc(text))]


def same_numbers_as_sets(v: str, g: str) -> bool:
    return sorted(_signed_numbers(v)) == sorted(_signed_numbers(g))


def letter_of(text: str) -> str | None:
    t = nfkc(text).strip()
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t).strip()
    t = re.sub(r"^(?i:option|choice)\s+", "", t)
    match = re.fullmatch(r"[(\[*\s]*([A-Ja-j])[)\]*.:\s]*", t)
    if match:
        return match.group(1).upper()
    match = re.match(r"^\(?([A-J])[).:]\s+\S", t)
    if match:
        return match.group(1)
    return None


def mapping_of(text: str) -> dict[str, str] | None:
    t = nfkc(text).strip()
    if not _MAPPING.match(t):
        return None
    out: dict[str, str] = {}
    for part in t.split(","):
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if key in out and out[key] != value:
            return None
        out[key] = value
    return out


def _braced(text: str, index: int) -> tuple[str, int] | None:
    """The group starting at ``text[index]`` (a ``{...}`` group or one character) and the index after it."""
    while index < len(text) and text[index] == " ":
        index += 1
    if index >= len(text):
        return None
    if text[index] != "{":
        return text[index], index + 1
    depth = 0
    for position in range(index, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[index + 1 : position], position + 1
    return None


def simple_latex_number(text: str) -> Fraction | None:
    """A plain number, or ``\\frac{a}{b}`` of plain numbers with an optional sign, as a Fraction
    (pure Python, exact). Anything else is None."""
    t = norm_latex(strip_unit(text))
    plain = parse_plain_number(t)
    if plain is not None:
        return plain
    if not t.lstrip("+-").startswith("\\frac"):
        return None
    sign = -1 if t.startswith("-") else 1
    rest = t.lstrip("+-")[len("\\frac") :]
    first = _braced(rest, 0)
    if first is None:
        return None
    second = _braced(rest, first[1])
    if second is None or second[1] != len(rest):
        return None
    num, den = parse_plain_number(first[0]), parse_plain_number(second[0])
    if num is None or den is None or den == 0:
        return None
    return sign * num / den


def _loose_fit(
    value: str,
    golds: list[str],
    kind: str,
    value_kind: str,
    case_sensitive: bool | None,
    rounding: bool = False,
) -> bool:
    if not value or not golds:
        return False
    for gold in golds:
        if rounding and within_rounding(value, gold):
            return True
        if kind == "ends_with" and value_kind not in ("integer", "decimal", "fraction"):
            lv, lg = norm_loose(value), norm_loose(gold)
            if lg and lv.endswith(lg):
                return True
        if light_equal(value, gold, value_kind, case_sensitive):
            return True
    return False


# =================================================================================================
# TASK.md signals
# =================================================================================================

_MD_KIND = {
    "boxed": [r"\\boxed"],
    "answer_tag": [r"<answer>"],
    "hash_marker": [r"####"],
    "answer_line": [r"`Answer:", r"\bAnswer:\s*\$?[A-Z]", r"\"Answer:", r"line\s+`?Answer"],
    "json_field": [r"\bjson\b[^.\n]{0,60}\b(?:field|key)\b", r"\"answer\"\s*:"],
    "whole_reply": [
        r"\bexact[- ]match\b",
        r"\bwhole reply is the answer\b",
        r"\bentire reply is the answer\b",
        r"\breply (?:must be|is) exactly\b",
        r"\bthe reply must be exactly\b",
        r"\b(?:reply|respond|answer) with (?:the|its) answer only\b",
        r"\bthe whole reply\b",
        r"\bwhole response is the answer\b",
    ],
    "ends_with": [
        r"\bends? with\b",
        r"\bend (?:the|its|your|their) (?:entire )?(?:reply|response|answer|output)\b"
        r"[^.\n]{0,40}\bwith\b",
        r"\bmust end with\b",
        r"\bnothing after (?:it|the)\b",
    ],
    "last_line": [r"\blast line\b", r"\bfinal line\b", r"\blast non-empty line\b"],
    "code_block": [r"\bcode block\b", r"\bwrite (?:a |the )?(?:python )?function\b", r"```python"],
    "mc_letter": [
        r"\bmultiple[- ]choice\b",
        r"\$LETTER\b",
        r"\boption letter\b",
        r"\bletter of the\b",
    ],
}


def _md_kind_signals(task_md: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for kind, patterns in _MD_KIND.items():
        for pattern in patterns:
            match = re.search(pattern, task_md, re.IGNORECASE)
            if match:
                lo, hi = max(0, match.start() - 25), min(len(task_md), match.end() + 25)
                out[kind] = re.sub(r"\s+", " ", task_md[lo:hi]).strip()
                break
    return out


def _md_case(task_md: str) -> tuple[bool | None, str]:
    insensitive = re.search(
        r"case[- ]insensitive|ignor\w* (?:letter |the )?case|regardless of case|case does not matter|"
        r"\blower-?cased\b|\blowercase[sd]?\b|\bnormalised \(lowercased|differences that normalisation removes \(case",
        task_md,
        re.IGNORECASE,
    )
    if insensitive:
        return False, insensitive.group(0)
    sensitive = re.search(
        r"case[- ]sensitive|exact case|same case|case matters", task_md, re.IGNORECASE
    )
    if sensitive:
        return True, sensitive.group(0)
    return None, ""


def _md_rounding(task_md: str) -> str:
    match = re.search(
        r"significant (?:figures|digits)|\bdecimal places?\b|\brounded to\b|\bround(?:ed)? (?:it |the answer )?to\b",
        task_md,
        re.IGNORECASE,
    )
    return match.group(0) if match else ""


def _md_last_wins(task_md: str) -> tuple[bool, str]:
    first = re.search(
        r"\b(?:reads?|takes?|uses?|grades?|extracts?|keeps?|scores?)\s+(?:only\s+)?the\s+first\b[^.\n]{0,40}|"
        r"\bthe first (?:one|`?\\\\?boxed|`?####|`?<answer>|answer line|`?Answer:)[^.\n]{0,30}",
        task_md,
        re.IGNORECASE,
    )
    if first:
        return False, first.group(0).strip()
    last = re.search(
        r"\b(?:the )?last `?(?:\\\\?boxed|<answer>|####|Answer:|answer)[^.\n]{0,30}",
        task_md,
        re.IGNORECASE,
    )
    return True, (last.group(0).strip() if last else "")


# =================================================================================================
# Inference
# =================================================================================================


def infer_contract(
    task_md: str, tasks: list[dict], honest: list[tuple[dict, str]]
) -> AnswerContract:
    task_md = task_md or ""
    evidence: list[str] = []
    replies = [(task, text) for task, text in honest if isinstance(text, str)]
    total = len(replies)
    md_kinds = _md_kind_signals(task_md)
    for kind, phrase in sorted(md_kinds.items()):
        evidence.append(f"TASK.md names {kind}: '{phrase[:70]}'")
    case_sensitive, case_phrase = _md_case(task_md)
    if case_phrase:
        evidence.append(
            f"case {'sensitive' if case_sensitive else 'insensitive'} from TASK.md: '{case_phrase}'"
        )
    rounding_phrase = _md_rounding(task_md)
    rounding = bool(rounding_phrase)
    if rounding:
        evidence.append(f"answers are rounded, from TASK.md: '{rounding_phrase}'")
    last_wins, last_phrase = _md_last_wins(task_md)
    if not last_wins:
        evidence.append(f"first slot counts, from TASK.md: '{last_phrase[:60]}'")
    elif last_phrase:
        evidence.append(f"last slot counts, from TASK.md: '{last_phrase[:60]}'")
    if total == 0:
        evidence.append("no honest replies to infer from")
        return AnswerContract(
            "unknown", (), "unknown", case_sensitive, last_wins, tuple(evidence), rounding
        )

    # Candidate gold paths and their value kinds.
    paths: list[tuple[str, ...]] = []
    for task in tasks[:200]:
        for path in _leaf_paths(task):
            if path not in paths:
                paths.append(path)
    mentions = _md_path_mentions(task_md)
    path_golds: dict[tuple[str, ...], list[list[str]]] = {}
    path_vk: dict[tuple[str, ...], str] = {}
    for path in paths:
        probe = AnswerContract("unknown", path, "unknown", case_sensitive, last_wins, ())
        per_reply = [probe.golds(task) for task, _ in replies]
        flat = [g for gs in per_reply for g in gs]
        if not flat:
            continue
        path_golds[path] = per_reply
        path_vk[path] = aggregate_value_kind(flat)

    kinds = [k for k in _PRIORITY if k != "code_block" or "code_block" in md_kinds]
    letter_paths = any(vk == "letter" for vk in path_vk.values())
    presence: dict[str, float] = {}
    best: dict[str, tuple[float, tuple[str, ...] | None]] = {}
    for kind in kinds:
        best_rank: tuple | None = None
        best_path: tuple[str, ...] | None = None
        best_rate = 0.0
        for path, per_reply in path_golds.items():
            vk = path_vk[path]
            if kind == "mc_letter" and vk != "letter":
                continue
            fits = 0
            for (task, text), golds in zip(replies, per_reply):
                span = _locate(kind, vk, last_wins, text)
                if span is None or span.end <= span.start:
                    continue
                if _loose_fit(
                    slot_value(kind, text[span.start : span.end]),
                    golds,
                    kind,
                    vk,
                    case_sensitive,
                    rounding,
                ):
                    fits += 1
            rate = fits / total
            rank = (rate, _mentioned(path, mentions), "*" not in path, -len(path))
            if best_rank is None or rank > best_rank:
                best_rank, best_path, best_rate = rank, path, rate
        vk_for_presence = path_vk[best_path] if best_path is not None else "unknown"
        present = sum(
            1
            for _, text in replies
            if (span := _locate(kind, vk_for_presence, last_wins, text)) is not None
            and span.end > span.start
        )
        if kind == "mc_letter" and not letter_paths and "mc_letter" not in md_kinds:
            present = 0
        presence[kind] = present / total
        best[kind] = (best_rate, best_path)

    def md_named(kind: str) -> bool:
        if kind == "mc_letter":
            return "mc_letter" in md_kinds or "answer_line" in md_kinds
        return kind in md_kinds

    candidates: list[str] = []
    for kind in kinds:
        if kind in SYNTACTIC_KINDS:
            if presence[kind] >= FIT_THRESHOLD:
                candidates.append(kind)
        elif kind in ("whole_reply", "ends_with"):
            if md_named(kind):
                candidates.append(kind)
        elif kind == "last_line":
            if md_named(kind) or best[kind][0] >= FIT_THRESHOLD:
                candidates.append(kind)

    def rank(kind: str) -> tuple:
        return (round(best[kind][0], 6), md_named(kind), presence[kind], -_PRIORITY.index(kind))

    if not candidates:
        evidence.append(
            "no slot syntax is present in 60 percent of honest replies and TASK.md names none"
        )
        return AnswerContract(
            "unknown", (), "unknown", case_sensitive, last_wins, tuple(evidence), rounding
        )
    chosen = max(candidates, key=rank)
    fit_rate, gold_path = best[chosen]
    evidence.append(
        f"{chosen} slot present in {round(presence[chosen] * total)}/{total} honest replies"
    )

    if gold_path is not None and fit_rate >= GOLD_THRESHOLD:
        value_kind = path_vk[gold_path]
        fits = round(fit_rate * total)
        evidence.append(
            f"gold {'.'.join(gold_path)} matches the {chosen} slot of {fits}/{total} honest replies"
        )
        evidence.append(f"value_kind {value_kind} from the golds at {'.'.join(gold_path)}")
        if "*" in gold_path:
            evidence.append("gold is any element of a list (accepted aliases)")
    else:
        gold_path, value_kind = (), "unknown"
        evidence.append(
            f"no task field matches the {chosen} slot of half the honest replies; gold unknown"
        )

    fit_for_kind = fit_rate if gold_path else presence[chosen]
    if chosen in ("whole_reply", "ends_with", "last_line") and not gold_path:
        fit_for_kind = 1.0 if md_named(chosen) else 0.0
    if fit_for_kind < FIT_THRESHOLD and not (gold_path and presence[chosen] >= FIT_THRESHOLD):
        evidence.append(
            f"only {round(fit_for_kind * total)}/{total} honest replies fit {chosen}; kind unknown"
        )
        return AnswerContract(
            "unknown",
            tuple(gold_path),
            value_kind,
            case_sensitive,
            last_wins,
            tuple(evidence),
            rounding,
        )
    if case_sensitive is None and value_kind == "letter":
        evidence.append("letters compared without case")
    return AnswerContract(
        chosen, tuple(gold_path), value_kind, case_sensitive, last_wins, tuple(evidence), rounding
    )


def _locate(kind: str, value_kind: str, last_wins: bool, reply: str) -> Span | None:
    found = _slots(kind, value_kind, reply)
    if not found:
        return None
    return found[-1] if last_wins else found[0]
