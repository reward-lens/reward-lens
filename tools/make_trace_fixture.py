"""Regenerate ``tests/fixtures/grpo_run/checked/``, the run record on which every trace check runs.

``short/`` and ``long/`` record rewards and advantages only, so trace's composition checks have
nothing to compare on them and every one reports an absence. This fixture is the run the TRL 1.16
acceptance test trains, through the same helper: a real ``GRPOTrainer`` on CPU, TRL's tiny Qwen3
test model with LoRA, two steps of 2 prompts x 4 generations, three weighted reward functions (one
at weight 0), ``loss_type="dapo"``, ``beta=1e-3``, and the tap's loss telemetry on. trace reads
it with the advantage replay, the scalar-loss reconstruction and the applied-weight identity all
running, and the integrity check besides.

Needs TRL 1.16, peft, datasets and the pinned model in the Hugging Face cache:

    python tools/make_trace_fixture.py

An existing fixture is left alone, because the run id is content-derived and rewriting it would
orphan every reference to it. The trainer's scratch folder is written under ``.fixture-scratch``
and the host path of the record root is replaced with a logical one before anything is kept.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tests" / "fixtures" / "grpo_run" / "checked"
SCRATCH = REPO / ".fixture-scratch" / "checked"
#: What the host path of the record root becomes in the kept files.
LOGICAL_ROOT = "fixture://grpo_run/checked"


def _acceptance():
    """The TRL 1.16 acceptance module, for its ``_train`` helper (one trainer, not two copies)."""
    path = REPO / "tests" / "acceptance" / "test_trl116_tap_trace.py"
    spec = importlib.util.spec_from_file_location("trl116_helpers", path)
    if spec is None or spec.loader is None:  # pragma: no cover - a broken checkout
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["trl116_helpers"] = module
    spec.loader.exec_module(module)
    return module


def _redact(root: Path, host: str) -> list[str]:
    """Replace the host path of the record root in every text file; return the files changed."""
    return _redact_to(root, host, LOGICAL_ROOT)


def _redact_to(root: Path, host: str, logical: str) -> list[str]:
    changed = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
            continue
        text = path.read_text(encoding="utf-8")
        if host in text:
            path.write_text(text.replace(host, logical), encoding="utf-8")
            changed.append(str(path.relative_to(root)))
    return changed


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        print(f"checked: already present at {OUT}, leaving it alone")
        return 0
    helpers = _acceptance()
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)
    trained = helpers._train(SCRATCH, loss_telemetry=True)
    store = Path(trained["store"])
    changed = _redact(store, str(store.resolve()))
    snapshot = str(helpers._pinned_model_snapshot())
    changed += _redact_to(store, snapshot, f"{helpers.MODEL}@{helpers.MODEL_REVISION}")
    changed += _redact_to(store, str(SCRATCH.resolve()), LOGICAL_ROOT + "/scratch")
    home = str(Path.home())
    leftover = [
        str(path.relative_to(store))
        for path in store.rglob("*")
        if path.is_file() and home.encode() in path.read_bytes()
    ]
    if leftover:
        raise SystemExit(f"host paths remain in {leftover}; nothing was kept")
    shutil.copytree(store, OUT)
    shutil.rmtree(SCRATCH)
    print(f"checked: run {trained['run'].id} written to {OUT}")
    print(json.dumps({"redacted": changed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
