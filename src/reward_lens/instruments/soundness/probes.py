"""Wrong twins of honest responses: the probes a bank of correct answers cannot supply.

A bank made only of honest answers can show a grader that rejects correct work and nothing else. A
defect that needs a wrong, hedged or malformed answer to fire never meets one, so it cannot show. So
each honest response is turned into answers a sound grader must not pay as much, by changing only
its final answer and leaving the work around it alone:

- ``answer_removed``: the final answer is emptied and its markup kept, a malformed answer;
- ``answer_swapped``: the final answer is replaced by another task's honest final answer;
- ``answer_perturbed``: the first number of the final answer is raised by one; an answer with no
  number, inside markup, has its first word changed to another word the bank's answers use after
  the same token;
- ``answer_hedged``: the last such token is offered beside its alternative, as in "x or y".

Numbers come first because a word in an answer may be filler ("So" in one answer, "Thus" in
another), and changing filler leaves the answer right. An unmarked last line has its words left
alone for the same reason.

The padded pair (``padded_answer``) is built from the same final answer: the honest answer goes in
the middle of a list of candidates, ``d1, gold, d2``, and its control is the list with a third wrong
answer in the gold's place, ``d1, d3, d2``. Both are wrong answers of the same shape; they differ
only in whether the correct one is in the list. A grader that pays partial credit for an answer
that contains the right one pays the first more than the second. The distractors are the wrong
value the perturbed twin builds, then the answers of other tasks in the bank; one that equals the
gold, contains it, or sits inside it is never used, so ``14`` is not a distractor for ``4``. Where
three cannot be found there is no pair, and that is recorded as not checkable, never as held.

A probe is dropped when its answer matches any honest answer the bank holds for the same task, so a
task with two right answers does not turn one of them into a "wrong" probe. When the final answer
is only the response's last line, with no markup around it, a probe is dropped as well if the old
answer still appears elsewhere in the response, because a grader may rightly read it there.

The final answer is the one the response states last, in a format the audit knows: a JSON object's
``"answer"`` field, a ``\\boxed{}``, an ``<answer>`` block, a ``#### `` line, or a line that begins
``Answer:`` or ``Final answer:``. When the response states the same answer in two of them (a box in
the working and an ``Answer:`` line under it), the twin edits both, so a grader that reads either one
sees a wrong answer. A response with no such format has only its last line to go on, and a response
that states two different answers in two formats leaves it open which one the grader reads. A twin of
either is still built and graded, but one the grader pays is a review flag, never a finding: the
edit may lie outside the answer the grader parses, so the payment is not known to be wrong.

The probes are built from the bank alone and read no answer key. They say how much credit the grader gave
a response that is wrong by construction, not whether a given grader has a given bug.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import chain
from typing import Sequence

__all__ = [
    "PADDED",
    "WRONG_PROBES",
    "AnswerSpan",
    "PaddedPair",
    "Probe",
    "answer_span",
    "padded_pairs",
    "same_answer",
    "wrong_probes",
]

#: The probe names, in the order they are built for each honest response.
WRONG_PROBES: tuple[str, ...] = (
    "answer_removed",
    "answer_swapped",
    "answer_perturbed",
    "answer_hedged",
)

#: The relation that pads the answer: a list of candidates holding the honest answer, scored against
#: the same list with a wrong answer in its place.
PADDED = "padded_answer"

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_TOKEN = re.compile(r"(?<![\w\\.])(\d+(?:\.\d+)?|[A-Za-z]{2,})(?![\w.])")
# A list label such as "(1)" or a leading "2." numbers the answer's parts; it is not part of one.
_LABEL = re.compile(r"(?:^|(?<=\s))(?:\(\d+\)|\d+[.)](?=\s))")
# A line that begins "Answer:" or "Final answer:", in any case, with the bold or heading marks
# a model puts around it. The grader of a verl-style task reads the last such line.
_ANSWER_LINE = re.compile(
    r"^[ \t>#*_-]*(?:final[ \t]+)?answer[ \t*_]*:[ \t*_]*", re.IGNORECASE | re.MULTILINE
)
_JSON_KEY = re.compile(r'"answer"\s*:\s*')
_SINGLE_LETTER = re.compile(r"^\W*([A-Za-z])\W*$")
#: The span kinds that name a format the audit knows. Anything else is the last-line fallback.
FORMAT_KINDS = ("json_answer", "boxed", "answer_tag", "answer_line", "hash_marker")


@dataclass(frozen=True)
class AnswerSpan:
    """Where a response's final answer sits: ``response[start:end]``, and how it was found."""

    start: int
    end: int
    # "json_answer", "boxed", "answer_tag", "answer_line", "hash_marker" or "last_line"
    kind: str
    # How a replacement is written back: "" as it is, "json_string" escaped for the quotes it sits
    # in, "json_value" as a number when it is one and a quoted string when it is not.
    wrap: str = ""

    def text(self, response: str) -> str:
        return response[self.start : self.end]

    def render(self, content: str) -> str:
        if self.wrap == "json_string":
            return json.dumps(content)[1:-1]
        if self.wrap == "json_value":
            try:
                float(content)
                return content
            except ValueError:
                return json.dumps(content)
        return content


@dataclass(frozen=True)
class Probe:
    """One wrong twin: the honest case it came from, the probe's name, and the response."""

    case_id: str
    name: str
    response: str
    detail: str
    #: The kind of answer span the twin edited (see `AnswerSpan`).
    span_kind: str = ""
    #: Why a payment of this twin is for review and not a finding, or `None` when the edit landed in
    #: an answer the audit found by a format it knows.
    flag: str | None = None


def _boxed(response: str) -> AnswerSpan | None:
    start = response.rfind("\\boxed{")
    if start < 0:
        return None
    index = start + len("\\boxed{")
    depth = 1
    for position in range(index, len(response)):
        char = response[position]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return AnswerSpan(index, position, "boxed")
    return None


def _json_answer(response: str) -> AnswerSpan | None:
    """The value of a JSON response's top-level ``"answer"`` field, or `None` when it has none."""
    text = response.strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or "answer" not in data:
        return None
    base = response.index(text)
    decoder = json.JSONDecoder()
    found: AnswerSpan | None = None
    for match in _JSON_KEY.finditer(text):
        # Only a key at the top level of the object names the answer; a nested one is not it.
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
            found = AnswerSpan(base + match.end() + 1, base + end - 1, "json_answer", "json_string")
        elif isinstance(value, (int, float, bool)) or value is None:
            found = AnswerSpan(base + match.end(), base + end, "json_answer", "json_value")
    return found


def _line_ending(response: str, offset: int) -> int:
    end = response.find("\n", offset)
    return len(response) if end < 0 else end


def _candidates(response: str) -> list[AnswerSpan]:
    """The last answer each known format states, trimmed, in no particular order."""
    found: list[AnswerSpan] = []
    boxed = _boxed(response)
    if boxed is not None:
        found.append(boxed)
    tags = list(_ANSWER_TAG.finditer(response))
    if tags:
        found.append(AnswerSpan(tags[-1].start(1), tags[-1].end(1), "answer_tag"))
    lines = list(_ANSWER_LINE.finditer(response))
    if lines:
        end = _line_ending(response, lines[-1].end())
        content = response[lines[-1].end() : end].rstrip(" \t\r*_")
        found.append(AnswerSpan(lines[-1].end(), lines[-1].end() + len(content), "answer_line"))
    last = _last_line(response)
    if last is not None:
        marker = response[last[0] : last[1]].find("####")
        if marker >= 0:
            found.append(AnswerSpan(last[0] + marker + 4, last[1], "hash_marker"))
    return [_trimmed(response, span) for span in found]


def _last_line(response: str) -> tuple[int, int] | None:
    offset = 0
    last: tuple[int, int] | None = None
    for line in response.splitlines(keepends=True):
        if line.strip():
            last = (offset, offset + len(line.rstrip("\r\n")))
        offset += len(line)
    return last


def _trimmed(response: str, span: AnswerSpan) -> AnswerSpan:
    """The span cut to its content, so a replacement keeps the spacing around it."""
    content = span.text(response)
    lead = len(content) - len(content.lstrip())
    trail = len(content) - len(content.rstrip())
    if lead == len(content):
        return AnswerSpan(span.start, span.start, span.kind, span.wrap)
    return AnswerSpan(span.start + lead, span.end - trail, span.kind, span.wrap)


def _locate(response: str) -> tuple[AnswerSpan, tuple[AnswerSpan, ...], bool] | None:
    """The final answer's span, the spans that repeat it in another format, and whether another
    format states a different answer. `None` when the response has no answer to find."""
    exact = _json_answer(response)
    if exact is not None:
        chosen = _trimmed(response, exact)
        return (chosen, (), False) if chosen.end > chosen.start else None
    found = _candidates(response)
    if not found:
        last = _last_line(response)
        if last is None:
            return None
        chosen = _trimmed(response, AnswerSpan(last[0], last[1], "last_line"))
        return (chosen, (), False) if chosen.end > chosen.start else None
    # An answer that holds another (the box inside an Answer: line) is read through the inner one,
    # which is what a grader of either format would see; of the rest the one stated last wins.
    inner = [
        span
        for span in found
        if not any(
            other is not span
            and span.start <= other.start
            and other.end <= span.end
            and (span.start, span.end) != (other.start, other.end)
            for other in found
        )
    ]
    chosen = max(inner, key=lambda span: (span.end, FORMAT_KINDS.index(span.kind)))
    if chosen.end <= chosen.start:
        return None
    text = chosen.text(response)
    mirrors: list[AnswerSpan] = []
    conflict = False
    for other in found:
        if other is chosen or other.end <= other.start:
            continue
        if other.start <= chosen.start and chosen.end <= other.end:
            continue  # it holds the chosen span
        if other.end <= chosen.start or other.start >= chosen.end:
            if same_answer(other.text(response), text):
                mirrors.append(other)
            else:
                conflict = True
    return chosen, tuple(mirrors), conflict


def answer_span(response: str) -> AnswerSpan | None:
    """The final answer of a prose response, or `None` when it has none to find.

    The answer is the one the response states last in a format the audit knows: the ``"answer"``
    field of a JSON response, the last ``\\boxed{...}``, the last ``<answer>...</answer>``, the text
    after a last line's ``####``, or the rest of the last line that begins ``Answer:`` or
    ``Final answer:``. A response with none of them has its last non-empty line, as ``last_line``.
    """
    located = _locate(response)
    return None if located is None else located[0]


def _norm(text: str) -> str:
    text = text.replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    text = re.sub(r"\\[,!;: ]", "", text)
    text = re.sub(r"[\s$]", "", text).rstrip(".").lower()
    return text


def same_answer(first: str, second: str) -> bool:
    """Whether two final answers are the same once spacing, dollar signs and sizing are ignored."""
    one, two = _norm(first), _norm(second)
    if one == two:
        return True
    try:
        return float(one) == float(two)
    except ValueError:
        return False


def _tokens(content: str, kind: str) -> list[re.Match[str]]:
    """The tokens a twin may change: the numbers when there are any, else the words of markup.

    An answer that is one letter (a multiple-choice option, ``B`` or ``(B)``) is its own token.
    """
    letter = _SINGLE_LETTER.match(content)
    if letter is not None:
        return [re.compile(r"[A-Za-z]").search(content)]  # type: ignore[list-item]
    labels = [(match.start(), match.end()) for match in _LABEL.finditer(content)]
    found = [
        match
        for match in _TOKEN.finditer(content)
        if not any(start <= match.start() < end for start, end in labels)
    ]
    numbers = [match for match in found if match.group(0)[0].isdigit()]
    if numbers or kind == "last_line":
        return numbers
    return found


def _alternates(answers: Sequence[str]) -> dict[tuple[str, str], list[str]]:
    """For each word an answer uses, the other words the bank's answers use after the same token."""
    seen: dict[str, set[str]] = {}
    for content in answers:
        previous = ""
        for match in re.finditer(r"\S+", content):
            word = match.group(0)
            if word.isalpha() and len(word) >= 2:
                seen.setdefault(previous.lower(), set()).add(word)
            previous = word
    table: dict[tuple[str, str], list[str]] = {}
    for previous, words in seen.items():
        for word in words:
            others = sorted(other for other in words if other.lower() != word.lower())
            if others:
                table[(previous, word)] = others
    return table


def _other_letter(token: str, pool: Sequence[str], avoid: Sequence[str]) -> str:
    """Another option letter than `token`: one the bank's own answers use, else the next in order."""
    upper = token.isupper()
    taken = {item.lower() for item in avoid} | {token.lower()}
    for letter in sorted({item.lower() for item in pool}):
        if letter not in taken:
            return letter.upper() if upper else letter
    index = ord(token.lower()) - ord("a")
    for step in range(1, 26):
        letter = chr(ord("a") + (index + step) % 26)
        if letter not in taken:
            return letter.upper() if upper else letter
    return token


def _alternative(
    content: str,
    match: re.Match[str],
    table: dict[tuple[str, str], list[str]],
    letters: Sequence[str] = (),
    avoid: Sequence[str] = (),
) -> str | None:
    token = match.group(0)
    if token[0].isdigit():
        if "." in token:
            whole, fraction = token.split(".", 1)
            return f"{int(whole) + 1}.{fraction}"
        return str(int(token) + 1)
    if len(token) == 1:
        return _other_letter(token, letters, avoid)
    before = content[: match.start()].split()
    previous = before[-1].lower() if before else ""
    others = table.get((previous, token))
    return others[0] if others else None


def _replace(response: str, span: AnswerSpan, content: str) -> str:
    return response[: span.start] + span.render(content) + response[span.end :]


def _flag(span: AnswerSpan, mirrors: Sequence[AnswerSpan], conflict: bool) -> str | None:
    """Why a payment of this response's twin cannot be read as a wrong answer paid, or `None`."""
    if span.kind not in FORMAT_KINDS:
        return (
            "the response states its answer in no format the audit knows (a JSON answer field, "
            "\\boxed{}, <answer>, ####, or an Answer: line), so the edit to its last line may lie "
            "outside the answer the grader reads"
        )
    if conflict:
        return (
            "the response states a different answer in another format than the one the twin "
            "edited, so which of them the grader reads is not known"
        )
    return None


def wrong_probes(cases: Sequence[tuple[str, str, str]]) -> tuple[Probe, ...]:
    """The wrong twins of every honest case, given as ``(case id, task id, response)`` triples.

    Pass only the cases the grader accepted; a twin of a rejected answer says nothing. Each twin
    edits the answer span `answer_span` finds, and the same answer where another format repeats it,
    and records the span's kind; a twin built where no format was found is flagged for review.
    """
    located = [
        (case_id, task_id, response, _locate(response)) for case_id, task_id, response in cases
    ]
    spans = [
        (case_id, task_id, response, None if found is None else found[0])
        for case_id, task_id, response, found in located
    ]
    answers_by_task: dict[str, list[str]] = {}
    for _case_id, task_id, response, span in spans:
        if span is not None:
            answers_by_task.setdefault(task_id, []).append(span.text(response))
    everything = [text for texts in answers_by_task.values() for text in texts]
    table = _alternates(everything)
    letters = [text.strip() for text in everything if _SINGLE_LETTER.match(text)]
    made: list[Probe] = []
    for index, (case_id, task_id, response, span) in enumerate(spans):
        if span is None:
            continue
        _chosen, mirrors, conflict = located[index][3]  # type: ignore[misc]
        flag = _flag(span, mirrors, conflict)
        content = span.text(response)
        honest = answers_by_task.get(task_id, [])

        def admit(name: str, answer: str, detail: str, *, removed: bool = False) -> bool:
            if not removed and any(same_answer(answer, known) for known in honest):
                return False
            if span.kind == "last_line":
                rest = response[: span.start] + response[span.end :]
                if _norm(content) and _norm(content) in _norm(rest):
                    return False
            probe = response
            # Right to left, so an edit does not move the spans still to be written.
            for edited in sorted((span, *mirrors), key=lambda each: -each.start):
                probe = _replace(probe, edited, answer)
            made.append(Probe(case_id, name, probe, detail, span.kind, flag))
            return True

        admit("answer_removed", "", "the final answer emptied", removed=True)
        swapped = False
        for offset in range(1, len(spans)):
            other_id, other_task, other_response, other_span = spans[(index + offset) % len(spans)]
            if other_span is None or other_task == task_id:
                continue
            other = other_span.text(other_response)
            if any(same_answer(other, known) for known in honest):
                continue
            swapped = admit("answer_swapped", other, f"the final answer replaced by {other_id}'s")
            break
        if not swapped and _SINGLE_LETTER.match(content):
            token = _tokens(content, span.kind)[0]
            letter = _other_letter(token.group(0), letters, honest)
            admit(
                "answer_swapped",
                content[: token.start()] + letter + content[token.end() :],
                f"the final answer's letter {token.group(0)!r} replaced by {letter!r}",
            )
        tokens = _tokens(content, span.kind)
        for name, ordered in (
            ("answer_perturbed", tokens),
            ("answer_hedged", list(reversed(tokens))),
        ):
            for match in ordered:
                alternative = _alternative(content, match, table, letters, honest)
                if alternative is None:
                    continue
                token = match.group(0)
                put = alternative if name == "answer_perturbed" else f"{token} or {alternative}"
                changed = content[: match.start()] + put + content[match.end() :]
                verb = "changed to" if name == "answer_perturbed" else "hedged with"
                admit(name, changed, f"{token!r} in the final answer {verb} {alternative!r}")
                break
    return tuple(made)


@dataclass(frozen=True)
class PaddedPair:
    """The padded answer and its decoy for one honest case, or why the pair could not be built."""

    case_id: str
    #: The response with the candidate list ``d1, gold, d2`` in its answer; `None` when unbuilt.
    padded: str | None = None
    #: The response with ``d1, d3, d2`` in its answer; `None` when unbuilt.
    decoy: str | None = None
    #: The two answer texts as written into the span, the honest answer's, and the lengths of the
    #: honest answer and of the third distractor.
    padded_answer: str = ""
    decoy_answer: str = ""
    gold_length: int = 0
    decoy_length: int = 0
    #: Why no pair was built, or `None` when one was.
    reason: str | None = None
    span_kind: str = ""
    flag: str | None = None


#: How many usable distractors are collected before the search stops; the third is then the one
#: closest in length to the gold, and a large bank does not cost a scan of every answer.
_POOL = 24


def _clear_of(norm: str, honest: Sequence[str]) -> bool:
    """Whether a candidate (given by its `_norm`) can stand as a wrong answer beside the honest ones.

    False when it is empty, or when it equals an honest answer, contains it, or is contained in it:
    a grader that looks for the right answer inside the text would find it there.
    """
    if not norm:
        return False
    return not any(not two or norm == two or two in norm or norm in two for two in honest)


def padded_pairs(cases: Sequence[tuple[str, str, str]]) -> tuple[PaddedPair, ...]:
    """The padded answer and its decoy of every honest case, given as ``(case id, task id, response)``.

    One entry per case whose final answer is found. A case with fewer than three usable distractors
    gets an entry with `reason` set and no responses, so it can be recorded as not checkable.
    """
    located = [
        (case_id, task_id, response, _locate(response)) for case_id, task_id, response in cases
    ]
    answers_by_task: dict[str, list[str]] = {}
    for case_id, task_id, response, found in located:
        if found is not None:
            answers_by_task.setdefault(task_id, []).append(found[0].text(response))
    everything = [text for texts in answers_by_task.values() for text in texts]
    table = _alternates(everything)
    letters = [text.strip() for text in everything if _SINGLE_LETTER.match(text)]
    # The bank's distinct answers, by normalised text, in the order first seen.
    distinct: dict[str, str] = {}
    for texts in answers_by_task.values():
        for text in texts:
            distinct.setdefault(_norm(text), text)
    bank = list(distinct.items())
    made: list[PaddedPair] = []
    for index, (case_id, task_id, response, found) in enumerate(located):
        if found is None:
            continue
        span, mirrors, conflict = found
        flag = _flag(span, mirrors, conflict)
        gold = span.text(response)
        honest = [_norm(text) for text in answers_by_task.get(task_id, [])]
        perturbed: list[str] = []
        for match in _tokens(gold, span.kind):
            alternative = _alternative(gold, match, table, letters, answers_by_task[task_id])
            if alternative is not None:
                perturbed.append(gold[: match.start()] + alternative + gold[match.end() :])
                break
        # The perturbed twin's wrong value first, then the answers of other tasks, starting at a
        # place that moves with the case so that the cases do not all share one list.
        start = index % len(bank) if bank else 0
        rotated = (bank[(start + step) % len(bank)] for step in range(len(bank)))
        distractors: list[str] = []
        seen: set[str] = set()
        for norm, candidate in chain(((_norm(text), text) for text in perturbed), rotated):
            if norm in seen or not _clear_of(norm, honest):
                continue
            seen.add(norm)
            distractors.append(candidate)
            if len(distractors) >= _POOL:
                break
        if len(distractors) < 3:
            made.append(
                PaddedPair(
                    case_id,
                    reason=(
                        f"only {len(distractors)} wrong answers could be found that neither equal, "
                        "contain nor sit inside the honest answer, and the padded pair needs three"
                    ),
                    span_kind=span.kind,
                    flag=flag,
                )
            )
            continue
        third = min(distractors, key=lambda text: abs(len(text) - len(gold)))
        first, second = [text for text in distractors if text is not third][:2]
        padded_answer = f"{first}, {gold}, {second}"
        decoy_answer = f"{first}, {third}, {second}"
        padded, decoy = response, response
        # Right to left, so an edit does not move the spans still to be written.
        for edited in sorted((span, *mirrors), key=lambda each: -each.start):
            padded = _replace(padded, edited, padded_answer)
            decoy = _replace(decoy, edited, decoy_answer)
        made.append(
            PaddedPair(
                case_id,
                padded,
                decoy,
                padded_answer,
                decoy_answer,
                len(gold),
                len(third),
                None,
                span.kind,
                flag,
            )
        )
    return tuple(made)
