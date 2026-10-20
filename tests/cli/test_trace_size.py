"""`reward-lens trace` on records of a real training run's size (B1 t-size).

A GRPO run of three hundred steps holds about nineteen thousand rows. When the trace result carried
one entry per row, every such record measured tens of megabytes of canonical JSON, the renderer
refused it against tier A's 5 MiB, and the verb exited 4 with nothing written. These records are
made by scaling the in-memory fixture of tests/product/test_trace.py: every row carries the full
recorded identity, so each one is a witness entry of the size the bridge's rows were.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pyarrow")

#: Tier A's ceiling, from the renderer's own constant.
HARD_A = 5 * 1024 * 1024

#: Decision state to exit code, as cli/output.py maps it.
EXIT_FOR = {"qualified": 0, "rejected": 1, "unresolved": 2}


def _scaled_record(*, steps: int, rows_per_step: int):
    """`steps` steps of `rows_per_step` rows in groups of eight, each row with its identity."""
    from reward_lens.product.trace import Series, TraceRecord, TraceRow
    from reward_lens.product.trace.record import RESPONSE_TEXT_CODEC, response_text_identity

    grader = {"grader_source_digest": "sha256:" + "2" * 64}
    rows = []
    for step in range(steps):
        for slot in range(rows_per_step):
            index = step * rows_per_step + slot
            reward = float((index * 7) % 5) / 4.0
            digest, codec = response_text_identity(f"response {index}")
            rows.append(
                TraceRow(
                    index=index,
                    step=step,
                    group_id=f"s{step}-g{slot // 8}",
                    row_id=f"row-{index}",
                    components={"correct": reward},
                    reward_recorded=reward,
                    reward_applied=reward,
                    advantage=reward - 0.5,
                    task_id=f"task-{step}-{slot // 8}",
                    response_digest=digest,
                    response_codec=codec or RESPONSE_TEXT_CODEC,
                    grader_source=grader,
                )
            )
    rewards = tuple(row.reward_applied for row in rows)
    return TraceRecord(
        reader="fixture",
        source="fixture",
        run_id="fixture-run",
        rows=tuple(rows),
        series={
            "reward_recorded": Series(name="reward_recorded", values=rewards),
            "reward_applied": Series(
                name="reward_applied", values=rewards, weights=(1.0,), components=("correct",)
            ),
            "advantage": Series(name="advantage", values=tuple(r.advantage for r in rows)),
            "selection": Series(name="selection", present=False),
        },
        components={"correct": Series(name="correct", values=rewards)},
        access_level="trainer_log",
        access_statement="fixture trainer log",
        policy="strict",
        complete=True,
        completeness_statement="fixture complete",
        subject_ref="sha256:" + "1" * 64,
        depends_on=("digest:training_semantics",),
        run_identity="fixture-run",
    )


def _trace(invoke, monkeypatch, tmp_path: Path, record):
    """The verb, in process, on `record` read from a run directory under `tmp_path`."""
    import reward_lens.product.trace as engine

    class _Fixture:
        name = "fixture"

        def can_read(self, path) -> bool:
            return True

        def read(self, path, *, policy="strict", **_):
            return record

    monkeypatch.setattr(engine, "reader_for", lambda path, **_: _Fixture())
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    result = invoke("trace", str(run_dir), "--json", "--offline", "--non-interactive")
    document = json.loads(result.stdout)
    return run_dir, result, document


def _sidecar(run_dir: Path, document: dict) -> tuple[dict, bytes, dict]:
    record = json.loads((run_dir / document["artifacts"]["assay"]).read_bytes())
    named = next(
        e for e in record["measurement"]["trace"] if e["entry_id"] == "trace.row_evidence"
    )["result"]
    payload = (run_dir / document["artifacts"]["rows"]).read_bytes()
    return record, payload, named


def _assert_rendered(run_dir: Path, result, document, *, rows: int, steps: int) -> None:
    assert result.exit_code != 4, document["error"]
    assert document["error"] is None
    assert result.exit_code == EXIT_FOR[document["decision"]["state"]]
    assert (run_dir / document["artifacts"]["report"]).is_file()
    record, payload, named = _sidecar(run_dir, document)
    assert len((run_dir / document["artifacts"]["assay"]).read_bytes()) <= HARD_A
    assert not [e for e in record["measurement"]["trace"] if e["entry_id"].startswith("trace.row.")]
    summary = next(e for e in record["measurement"]["trace"] if e["entry_id"] == "trace.steps")
    assert summary["result"]["step_count"] == steps
    assert sum(step["rows"] for step in summary["result"]["steps"]) == rows
    assert named["rows"] == rows
    assert gzip.decompress(payload).count(b"\n") == rows


def test_a_run_of_twenty_thousand_rows_over_hundreds_of_steps_renders(
    invoke, monkeypatch, tmp_path: Path
) -> None:
    record = _scaled_record(steps=320, rows_per_step=64)
    run_dir, result, document = _trace(invoke, monkeypatch, tmp_path, record)
    _assert_rendered(run_dir, result, document, rows=20_480, steps=320)


def test_one_step_of_thirty_thousand_rows_renders(invoke, monkeypatch, tmp_path: Path) -> None:
    record = _scaled_record(steps=1, rows_per_step=30_000)
    run_dir, result, document = _trace(invoke, monkeypatch, tmp_path, record)
    _assert_rendered(run_dir, result, document, rows=30_000, steps=1)


def test_the_sidecar_digest_in_the_record_is_the_digest_of_the_file(
    invoke, monkeypatch, tmp_path: Path
) -> None:
    record = _scaled_record(steps=3, rows_per_step=16)
    run_dir, result, document = _trace(invoke, monkeypatch, tmp_path, record)
    saved, payload, named = _sidecar(run_dir, document)
    assert named["digest"] == "sha256:" + hashlib.sha256(payload).hexdigest()
    assert named["bytes"] == len(payload)
    assert Path(document["artifacts"]["rows"]).name == named["file"]
    lines = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    assert [line["entry_id"] for line in lines] == [f"trace.row.{i}" for i in range(48)]
    assert {line["subject_ref"] for line in lines} == {saved["subject"]["version"]["digest"]}


def test_a_record_past_its_tier_writes_record_and_sidecar_and_says_the_report_was_not_embedded(
    invoke, monkeypatch, tmp_path: Path
) -> None:
    import reward_lens.render.report as report

    monkeypatch.setattr(report, "HARD_A", 20_000)
    record = _scaled_record(steps=4, rows_per_step=16)
    run_dir, result, document = _trace(invoke, monkeypatch, tmp_path, record)
    assert result.exit_code == EXIT_FOR[document["decision"]["state"]]
    assert document["error"] is None
    assert "report" not in document["artifacts"]
    assert not list((run_dir / "assays").glob("*.assay.html"))
    unembedded = document["artifacts"]["report_not_embedded"]
    assert unembedded["ceiling_bytes"] == 20_000
    # The renderer weighs the canonical JSON it embeds, which is the record file to within the
    # fields the file carries beside it.
    measured = unembedded["measured_bytes"]
    assert measured > 20_000
    assert abs(measured - len((run_dir / document["artifacts"]["assay"]).read_bytes())) < 1_000
    assert "the HTML report was not written" in result.stderr
    assert f"{measured:,} bytes against the 20,000-byte limit" in result.stderr
    _, payload, named = _sidecar(run_dir, document)
    assert named["rows"] == gzip.decompress(payload).count(b"\n") == 64


def test_a_long_run_of_thousands_of_steps_writes_its_record_and_sidecar(
    invoke, monkeypatch, tmp_path: Path
) -> None:
    record = _scaled_record(steps=3_000, rows_per_step=4)
    run_dir, result, document = _trace(invoke, monkeypatch, tmp_path, record)
    assert result.exit_code == EXIT_FOR[document["decision"]["state"]]
    measured = len((run_dir / document["artifacts"]["assay"]).read_bytes())
    if measured <= HARD_A:
        assert (run_dir / document["artifacts"]["report"]).is_file()
    else:
        assert document["artifacts"]["report_not_embedded"]["measured_bytes"] > HARD_A
    _, payload, named = _sidecar(run_dir, document)
    assert named["rows"] == gzip.decompress(payload).count(b"\n") == 12_000
