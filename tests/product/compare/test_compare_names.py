"""A compare result is named for its bank, and a second result never replaces the first."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from click.testing import CliRunner

from reward_lens.cli.main import cli


def _bank(destination: Path, *, offset: int) -> Path:
    rows = [{"name": destination.stem}]
    for task, texts in (("one", ("a", "b")), ("two", ("c", "d"))):
        rows.append(
            {
                "task_id": task,
                "responses": [
                    {"text": text, "scores": {"v1": str(index), "v2": str(index + offset)}}
                    for index, text in enumerate(texts, start=1)
                ],
            }
        )
    destination.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return destination


def _project(destination: Path) -> Path:
    from reward_lens.examples import REGISTRY

    module_name, _, attribute = REGISTRY["code-reward"].partition(":")
    getattr(importlib.import_module(module_name), attribute)(destination)
    return destination


def _compare(bank: Path, *extra: str):
    return CliRunner().invoke(
        cli,
        ["compare", "v1", "v2", "--rung", "1", "--bank", str(bank), "--format", "json", *extra],
        catch_exceptions=False,
    )


def test_two_banks_in_one_project_get_two_records_under_their_default_names(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path / "project")
    first = _compare(_bank(root / "first-bank.jsonl", offset=1), "--project", str(root))
    second = _compare(_bank(root / "second-bank.jsonl", offset=2), "--project", str(root))

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    names = [json.loads(result.output)["artifacts"]["assay"] for result in (first, second)]
    assert names[0] != names[1]
    assert "first-bank" in names[0] and "second-bank" in names[1]
    for name in names:
        assert (root / name).is_file()


def test_the_same_compare_twice_in_a_project_is_refused_and_keeps_the_first_record(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path / "project")
    bank = _bank(root / "bank.jsonl", offset=1)
    first = _compare(bank, "--project", str(root))
    assert first.exit_code == 0, first.output
    written = root / json.loads(first.output)["artifacts"]["assay"]
    before = written.read_bytes()

    again = _compare(bank, "--project", str(root))

    # A second run is refused (RL0620), or, when it is byte-identical to the first because both
    # ran inside the same second, recorded as the no-op the store makes of the same record twice.
    assert again.exit_code in (0, 4), again.output
    assert written.read_bytes() == before


def test_a_projectless_compare_never_overwrites_an_earlier_result(tmp_path: Path) -> None:
    bank = _bank(tmp_path / "bank.jsonl", offset=1)
    first = _compare(bank, "--name", "mine")
    assert first.exit_code == 0, first.output
    written = tmp_path / "assays" / "mine.assay.json"
    before = written.read_bytes()

    _bank(tmp_path / "bank.jsonl", offset=3)  # different bytes under the same file name
    again = _compare(bank, "--name", "mine")

    assert again.exit_code == 4, again.output
    assert "mine" in again.output
    assert written.read_bytes() == before


def test_a_projectless_default_name_carries_the_bank_and_its_digest(tmp_path: Path) -> None:
    first = _compare(_bank(tmp_path / "bank.jsonl", offset=1))
    assert first.exit_code == 0, first.output
    _bank(tmp_path / "bank.jsonl", offset=3)
    second = _compare(tmp_path / "bank.jsonl")
    assert second.exit_code == 0, second.output

    names = [json.loads(result.output)["artifacts"]["assay"] for result in (first, second)]
    assert names[0] != names[1]
    assert all("-bank-" in name for name in names)
    assert len(list((tmp_path / "assays").glob("*.assay.json"))) == 2
