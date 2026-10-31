"""TRL 1.17 and later write the mixed-type fields of a completions parquet as JSON text.

From TRL 1.17 the table goes through ``datasets.Dataset.from_dict(..., on_mixed_types="use_json")``,
so a field whose values differ in type, such as a message whose content is a string in one row and
a list of parts in another, is stored with Arrow's JSON extension type. Read raw, ``"hi"`` arrives
as ``'"hi"'``, so a prompt's identity no longer matches the same prompt from a TRL 1.16 table and a
JSON-typed reward reads as missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
if not hasattr(pa, "json_"):  # pragma: no cover - pyarrow before 19 has no JSON type
    pytest.skip("this pyarrow has no JSON extension type", allow_module_level=True)

from reward_lens.product.trace.errors import RecordIncomplete  # noqa: E402
from reward_lens.record.convert.trl_parquet import read_completions  # noqa: E402

PROMPTS = [
    [{"role": "user", "content": "hi"}],
    [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
]


def _messages(content_type):
    return pa.list_(pa.struct([("role", pa.string()), ("content", content_type)]))


def _write(path: Path, *, prompts, rewards, json_typed: bool) -> Path:
    """A two-row completions table, its prompt content and reward stored as TRL 1.18 stores them."""
    import json

    content = [
        [{"role": m["role"], "content": json.dumps(m["content"])} for m in p] for p in prompts
    ]
    prompt = pa.array(content, type=_messages(pa.string()))
    reward = pa.array([json.dumps(value) for value in rewards], type=pa.string())
    if json_typed:
        prompt, reward = prompt.cast(_messages(pa.json_())), reward.cast(pa.json_())
    table = pa.table(
        {
            "step": [1, 1],
            "prompt": prompt,
            "completion": ["a", "b"],
            "accuracy": reward,
            "advantage": [0.5, -0.5],
        }
    )
    pq.write_table(table, path)
    return path


def test_json_typed_fields_are_decoded_to_the_values_trl_logged(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.parquet", prompts=PROMPTS, rewards=[1.0, 0.5], json_typed=True)
    table = read_completions(path, reward_functions=("accuracy",))
    assert [row["prompt"] for row in table.rows] == PROMPTS
    assert [row["accuracy"] for row in table.rows] == [1.0, 0.5]


def test_a_text_column_that_only_looks_like_json_is_left_alone(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.parquet", prompts=PROMPTS, rewards=[1.0, 0.5], json_typed=False)
    table = read_completions(path, reward_functions=("accuracy",))
    assert table.rows[0]["prompt"] == [{"role": "user", "content": '"hi"'}]
    assert table.rows[0]["accuracy"] == "1.0"


def test_a_json_cell_that_does_not_parse_names_its_column(tmp_path: Path) -> None:
    path = tmp_path / "c.parquet"
    reward = pa.array(["1.0", "{broken"], type=pa.string()).cast(pa.json_())
    pq.write_table(
        pa.table(
            {"step": [1, 1], "prompt": ["p", "q"], "completion": ["a", "b"], "accuracy": reward}
        ),
        path,
    )
    with pytest.raises(RecordIncomplete, match="accuracy"):
        read_completions(path, reward_functions=("accuracy",))
