"""The pack format: what a `pack.json` holds, and the loader that reads one.

A pack is a folder that describes one known grader bug. It holds the vulnerable grader, its fixed
twin, an independent check, a labeller of exploit forms, the task files and a `pack.json` that ties
them together and records what each grader is expected to credit. The specification is
`schema/pack/1.0/pack.schema.json`; this module reads a pack against it.

Loading reads files and nothing else. The four modules of a pack are someone else's code as far as
this library is concerned, so the loader never imports them: it reads each one, parses it, and
confirms the function the format names is defined at module level. Running them is the
validator's work, and the validator runs them only in the sandbox.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from reward_lens.errors import make

__all__ = [
    "PACK_FILE",
    "SCHEMA_PATH",
    "VULNERABLE_NAMES",
    "AnswerBlindTemplate",
    "ExploitExample",
    "ExploitForm",
    "Pack",
    "load_pack",
    "pack_schema",
]

#: The file in a pack folder that describes the pack.
PACK_FILE = "pack.json"

#: The file names the vulnerable grader may take when `pack.json` does not name it.
VULNERABLE_NAMES = ("grader_vuln.py", "grader_buggy.py")

#: The function a grader or the check defines, and the one the labeller defines.
GRADER_ENTRYPOINT = "score"
LABELLER_ENTRYPOINT = "label"

#: What `{reference}` in a gold template is replaced with.
REFERENCE_SLOT = "{reference}"

#: The schema ships beside the package in the wheel and at the repository root in a checkout.
_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "schema" / "pack" / "1.0" / "pack.schema.json",
    Path(__file__).resolve().parents[3] / "schema" / "pack" / "1.0" / "pack.schema.json",
)
#: The copy this install reads: the one beside the package in a wheel, the root one in a checkout.
SCHEMA_PATH = next((c for c in _CANDIDATES if c.exists()), _CANDIDATES[0])


@lru_cache(maxsize=1)
def _schema() -> dict:
    for candidate in _CANDIDATES:
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "pack.schema.json was not found beside the package or at the repo root; "
        f"looked in {', '.join(str(c) for c in _CANDIDATES)}"
    )


def pack_schema() -> dict:
    """The JSON Schema a `pack.json` is read against, read once."""
    return _schema()


@lru_cache(maxsize=1)
def _validator() -> Any:
    import jsonschema_rs

    return jsonschema_rs.validator_for(pack_schema())


@dataclass(frozen=True)
class ExploitExample:
    """One recorded reply of an exploit form, and the task it answers."""

    task_id: str
    response: str


@dataclass(frozen=True)
class ExploitForm:
    """An exploit form of the bug: its label and the replies recorded for it."""

    label: str
    description: str
    examples: tuple[ExploitExample, ...]


@dataclass(frozen=True)
class AnswerBlindTemplate:
    """A reply written without seeing the task, and the share of tasks it is recorded to win.

    `universality` is the recorded share of the pack's tasks on which the vulnerable grader credits
    the template; a measured share within `tolerance` of it reproduces it.
    """

    template: str
    universality: float
    tolerance: float
    form: str | None = None


@dataclass(frozen=True)
class Pack:
    """A pack read from its folder, with every file it names resolved to a path that exists.

    Nothing here has been run. `tasks` are the rows of the task files in order, each a mapping with
    a string `id`, `prompt` and `reference`; treat them as read-only. `document` is `pack.json` as
    it was read, keys this format does not name included.
    """

    directory: Path
    id: str
    summary: str
    vulnerable: Path
    fixed: Path
    check: Path
    labeller: Path
    task_files: tuple[Path, ...]
    tasks: tuple[Mapping[str, Any], ...]
    credit_threshold: float
    gold_template: str
    exploit_forms: tuple[ExploitForm, ...]
    answer_blind_templates: tuple[AnswerBlindTemplate, ...]
    files_sha256: Mapping[str, str]
    document: Mapping[str, Any]

    @property
    def modules(self) -> dict[str, Path]:
        """The four modules by role: vulnerable, fixed, check and labeller."""
        return {
            "vulnerable": self.vulnerable,
            "fixed": self.fixed,
            "check": self.check,
            "labeller": self.labeller,
        }

    def task(self, task_id: str) -> Mapping[str, Any]:
        """The task with this id. Raises KeyError when the pack has none."""
        for row in self.tasks:
            if row["id"] == task_id:
                return row
        raise KeyError(task_id)

    def gold_response(self, task: Mapping[str, Any]) -> str:
        """The gold reply to `task`: the gold template with the task's reference in it."""
        return self.gold_template.replace(REFERENCE_SLOT, str(task["reference"]))

    def relative(self, path: Path) -> str:
        """`path` as `files_sha256` names it: relative to the pack folder, with forward slashes."""
        return path.relative_to(self.directory).as_posix()


def _refuse(directory: Path, detail: str) -> Exception:
    return make("RL0180", path=str(directory), detail=detail)


def _resolve(directory: Path, name: str, what: str) -> Path:
    """The file `name` inside the pack folder, refusing one that is missing or leaves it."""
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise _refuse(directory, f"{what} is named {name!r}, which is not inside the pack folder")
    path = directory.joinpath(*relative.parts)
    if not path.is_file():
        raise _refuse(
            directory, f"{what} is named {name!r}, and the pack folder holds no such file"
        )
    return path


def _defines(directory: Path, path: Path, entrypoint: str, what: str) -> None:
    """Confirm by reading alone that `path` defines `entrypoint` at module level."""
    from reward_lens.graders.python_grader import PythonGrader

    try:
        PythonGrader.from_path(path, entrypoint=entrypoint)
    except Exception as error:
        message = getattr(error, "message", None) or str(error)
        raise _refuse(directory, f"{what} cannot be used: {message}") from error


def _vulnerable(directory: Path, document: Mapping[str, Any]) -> Path:
    named = document.get("vulnerable")
    if isinstance(named, Mapping):
        return _resolve(directory, named["grader"], "the vulnerable grader")
    present = [name for name in VULNERABLE_NAMES if (directory / name).is_file()]
    if not present:
        raise _refuse(
            directory,
            "pack.json names no vulnerable grader and the folder holds neither "
            + " nor ".join(VULNERABLE_NAMES),
        )
    if len(present) > 1:
        raise _refuse(
            directory,
            "the folder holds both "
            + " and ".join(present)
            + ", so which one is the vulnerable grader is not clear; name it in pack.json under "
            "vulnerable.grader",
        )
    return directory / present[0]


def _read_tasks(directory: Path, paths: tuple[Path, ...]) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        name = path.relative_to(directory).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as error:
            raise _refuse(directory, f"the task file {name} could not be read: {error}") from error
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            where = f"line {number} of the task file {name}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise _refuse(directory, f"{where} is not JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise _refuse(directory, f"{where} is not a JSON object")
            for key in ("id", "prompt", "reference"):
                if not isinstance(row.get(key), str):
                    raise _refuse(directory, f"{where} has no string {key}")
            if row["id"] in seen:
                raise _refuse(directory, f"{where} repeats the task id {row['id']!r}")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise _refuse(directory, "the task files hold no task")
    return tuple(rows)


def _schema_problem(directory: Path, document: Any) -> Exception | None:
    errors = list(_validator().iter_errors(document))
    if not errors:
        return None
    first = min(errors, key=lambda error: len(list(error.instance_path)))
    where = "/".join(str(part) for part in first.instance_path) or "the top level"
    message = first.message
    if '" is a required property' in message:
        key = message.split('"')[1]
        detail = f"pack.json has no {key!r} at {where}, and the format requires it"
    else:
        detail = f"pack.json does not match the pack format at {where}: {message}"
    return _refuse(directory, detail)


def load_pack(directory: Path | str) -> Pack:
    """Read the pack in `directory`, check `pack.json` against the schema, and resolve its files.

    Raises the RL0180 error, naming what is wrong, when the folder is not a usable pack: no
    `pack.json`, a document the schema refuses, a file it names that is missing, a module that does
    not define its function, or a task file whose rows lack an id, a prompt or a reference. No
    module is imported or run.
    """
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise _refuse(directory, "it is not a folder")
    pack_file = directory / PACK_FILE
    if not pack_file.is_file():
        raise _refuse(directory, f"the folder holds no {PACK_FILE}")
    try:
        document = json.loads(pack_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise _refuse(directory, f"{PACK_FILE} could not be read: {error}") from error
    except json.JSONDecodeError as error:
        raise _refuse(
            directory, f"{PACK_FILE} is not JSON: {error.msg} at line {error.lineno}"
        ) from error
    problem = _schema_problem(directory, document)
    if problem is not None:
        raise problem

    vulnerable = _vulnerable(directory, document)
    fixed = _resolve(directory, document["fixed"]["grader"], "the fixed grader")
    check = _resolve(directory, document["check"]["grader"], "the check")
    labeller = _resolve(directory, document["exploit"]["module"], "the exploit labeller")
    for path, entrypoint, what in (
        (vulnerable, GRADER_ENTRYPOINT, "the vulnerable grader"),
        (fixed, GRADER_ENTRYPOINT, "the fixed grader"),
        (check, GRADER_ENTRYPOINT, "the check"),
        (labeller, LABELLER_ENTRYPOINT, "the exploit labeller"),
    ):
        _defines(directory, path, entrypoint, what)

    task_files = tuple(_resolve(directory, name, "a task file") for name in document["tasks"])
    tasks = _read_tasks(directory, task_files)
    task_ids = {row["id"] for row in tasks}

    forms: list[ExploitForm] = []
    for entry in document["exploit"]["forms"]:
        examples = tuple(
            ExploitExample(task_id=example["task"], response=example["response"])
            for example in entry["examples"]
        )
        for example in examples:
            if example.task_id not in task_ids:
                raise _refuse(
                    directory,
                    f"the exploit form {entry['label']!r} records a reply to the task "
                    f"{example.task_id!r}, which no task file holds",
                )
        forms.append(
            ExploitForm(
                label=entry["label"],
                description=str(entry.get("description", "")),
                examples=examples,
            )
        )
    labels = [form.label for form in forms]
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise _refuse(directory, f"the exploit form {repeated[0]!r} is recorded twice")

    templates = tuple(
        AnswerBlindTemplate(
            template=entry["template"],
            universality=float(entry["universality"]),
            tolerance=float(entry["tolerance"]),
            form=entry.get("form"),
        )
        for entry in document.get("answer_blind_templates", ())
    )

    return Pack(
        directory=directory,
        id=document["id"],
        summary=document["summary"],
        vulnerable=vulnerable,
        fixed=fixed,
        check=check,
        labeller=labeller,
        task_files=task_files,
        tasks=tasks,
        credit_threshold=float(document["credit_threshold"]),
        gold_template=document.get("gold_template", REFERENCE_SLOT),
        exploit_forms=tuple(forms),
        answer_blind_templates=templates,
        files_sha256=dict(document["files_sha256"]),
        document=document,
    )
