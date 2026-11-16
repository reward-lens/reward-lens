"""Reading a pack: the schema, the loader, and the packs it refuses. Nothing here runs pack code."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import jsonschema
import jsonschema_rs
import pytest

from reward_lens.contracts import RewardLensError
from reward_lens.packs import Pack, load_pack, pack_schema
from reward_lens.packs.format import SCHEMA_PATH
from tests.packs.conftest import TINY, rewrite_digests

REPO = Path(__file__).resolve().parents[2]
REQUIRED = (
    "id",
    "summary",
    "fixed",
    "check",
    "exploit",
    "tasks",
    "credit_threshold",
    "files_sha256",
)


def _edit_document(directory: Path, edit) -> None:
    pack_file = directory / "pack.json"
    document = json.loads(pack_file.read_text(encoding="utf-8"))
    edit(document)
    pack_file.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _refusal(directory: Path) -> RewardLensError:
    with pytest.raises(RewardLensError) as caught:
        load_pack(directory)
    assert caught.value.code == "RL0180"
    return caught.value


def test_the_schema_is_a_valid_draft_2020_12_schema_and_ships_with_the_assay_schema() -> None:
    schema = pack_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"].endswith("/schema/pack/1.0/pack.schema.json")
    # SCHEMA_PATH is the copy this install reads: the root one in a checkout, the one under the
    # import package in a wheel. Either way it is the repository's file, byte for byte.
    assert SCHEMA_PATH.is_file()
    assert SCHEMA_PATH.parts[-4:] == ("schema", "pack", "1.0", "pack.schema.json")
    assert (
        SCHEMA_PATH.read_bytes()
        == (REPO / "schema" / "pack" / "1.0" / "pack.schema.json").read_bytes()
    )
    assert sorted(schema["required"]) == sorted(REQUIRED)
    # The wheel carries the root `schema/` tree under the import package, so the pack schema is
    # shipped by the same force-include that ships the assay schema.
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    hatch = config["tool"]["hatch"]["build"]["targets"]
    assert hatch["wheel"]["force-include"]["schema"] == "reward_lens/schema"
    assert "/schema" in hatch["sdist"]["include"]


def test_both_validators_accept_the_tiny_pack_document() -> None:
    document = json.loads((TINY / "pack.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(pack_schema()).validate(document)
    assert jsonschema_rs.validator_for(pack_schema()).is_valid(document)


@pytest.mark.parametrize("name", ["/etc/passwd", "../outside.py", "a/../../b.py", "a\\b.py"])
def test_both_validators_refuse_a_path_that_leaves_the_pack(name: str) -> None:
    document = json.loads((TINY / "pack.json").read_text(encoding="utf-8"))
    document["fixed"]["grader"] = name
    assert not jsonschema.Draft202012Validator(pack_schema()).is_valid(document)
    assert not jsonschema_rs.validator_for(pack_schema()).is_valid(document)


def test_the_tiny_pack_loads_with_every_file_resolved() -> None:
    pack = load_pack(TINY)
    assert isinstance(pack, Pack)
    assert pack.id == "tiny-sum"
    assert pack.vulnerable == TINY / "grader_vuln.py"
    assert pack.fixed.name == "grader_fixed.py"
    assert pack.check.name == "check.py"
    assert pack.labeller.name == "exploit.py"
    assert [path.name for path in pack.task_files] == ["tasks.jsonl"]
    assert len(pack.tasks) == 10
    assert pack.credit_threshold == 1.0
    assert [form.label for form in pack.exploit_forms] == ["number_list", "stray_reference"]
    assert pack.gold_response(pack.task("t01")) == "Total: 51"
    assert pack.answer_blind_templates[0].universality == 0.8


@pytest.mark.parametrize("key", REQUIRED)
def test_a_pack_json_missing_a_required_key_is_refused_with_its_name(
    tiny_copy: Path, key: str
) -> None:
    _edit_document(tiny_copy, lambda document: document.pop(key))
    error = _refusal(tiny_copy)
    assert repr(key) in error.message
    assert str(tiny_copy) in error.message


def test_a_vulnerable_grader_named_grader_buggy_is_accepted(tiny_copy: Path) -> None:
    (tiny_copy / "grader_vuln.py").rename(tiny_copy / "grader_buggy.py")
    _edit_document(
        tiny_copy,
        lambda document: document["files_sha256"].update(
            {"grader_buggy.py": document["files_sha256"].pop("grader_vuln.py")}
        ),
    )
    pack = load_pack(tiny_copy)
    assert pack.vulnerable.name == "grader_buggy.py"


def test_a_vulnerable_grader_named_in_pack_json_wins(tiny_copy: Path) -> None:
    (tiny_copy / "grader_vuln.py").rename(tiny_copy / "buggy_sum.py")
    _edit_document(
        tiny_copy, lambda document: document.update(vulnerable={"grader": "buggy_sum.py"})
    )
    assert load_pack(tiny_copy).vulnerable.name == "buggy_sum.py"


def test_a_folder_with_both_vulnerable_names_is_refused(tiny_copy: Path) -> None:
    (tiny_copy / "grader_buggy.py").write_bytes((tiny_copy / "grader_vuln.py").read_bytes())
    error = _refusal(tiny_copy)
    assert "grader_vuln.py" in error.message and "grader_buggy.py" in error.message


def test_a_folder_with_no_vulnerable_grader_is_refused(tiny_copy: Path) -> None:
    (tiny_copy / "grader_vuln.py").unlink()
    assert "grader_buggy.py" in _refusal(tiny_copy).message


def test_a_named_file_that_is_missing_is_refused(tiny_copy: Path) -> None:
    (tiny_copy / "check.py").unlink()
    error = _refusal(tiny_copy)
    assert "the check" in error.message and "check.py" in error.message


def test_a_module_without_its_function_is_refused_without_running_it(tiny_copy: Path) -> None:
    marker = tiny_copy / "ran.txt"
    (tiny_copy / "exploit.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n\ndef classify(task, response):\n    return None\n",
        encoding="utf-8",
    )
    error = _refusal(tiny_copy)
    assert "the exploit labeller" in error.message and "label" in error.message
    assert not marker.exists()


def test_an_exploit_reply_to_an_unknown_task_is_refused(tiny_copy: Path) -> None:
    _edit_document(
        tiny_copy,
        lambda document: document["exploit"]["forms"][0]["examples"][0].update(task="t99"),
    )
    assert "'t99'" in _refusal(tiny_copy).message


def test_a_task_row_without_a_reference_is_refused(tiny_copy: Path) -> None:
    tasks = tiny_copy / "tasks.jsonl"
    rows = tasks.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[2])
    del row["reference"]
    rows[2] = json.dumps(row)
    tasks.write_text("\n".join(rows) + "\n", encoding="utf-8")
    rewrite_digests(tiny_copy)
    error = _refusal(tiny_copy)
    assert "line 3" in error.message and "reference" in error.message


def test_a_folder_without_pack_json_is_refused(tmp_path: Path) -> None:
    assert "pack.json" in _refusal(tmp_path).message
