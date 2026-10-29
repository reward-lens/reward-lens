"""The tap names the TRL releases it was tested on and checks the seams it hooks at attach.

Stub trainer classes stand in for TRL here, so no model and no training. Under an installed TRL the
last tests diff the real ``GRPOTrainer`` and its source against the recorded seams, the batch keys
the loss telemetry reads, and the 32 ``_metrics`` keys of TRL 1.16.0 to 1.18.1.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

from reward_lens.tap.adapters.trl import TRLTap
from reward_lens.tap.adapters.trl_seams import (
    INPUT_KEYS,
    METRIC_KEYS,
    SEAMS,
    TESTED_TRL,
    TapSeamError,
    verify_trl_seams,
)


class _Trainer:
    """Every hooked method with its TRL 1.16.0 parameters, and what ``attach`` touches."""

    def __init__(self) -> None:
        self.callbacks: list[object] = []

    def add_callback(self, callback: object) -> None:
        self.callbacks.append(callback)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return 0.0

    def _generate_and_score_completions(self, inputs):
        return inputs

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        compute_aux_loss=False,
        sampling_mask=None,
    ):
        return None, None

    def get_high_entropy_mask(self, entropies, mask, threshold):
        return mask

    @staticmethod
    def get_off_policy_mask(
        advantages, per_token_logps, sampling_per_token_logps, mask, off_policy_threshold
    ):
        return mask


class _NoGenerate(_Trainer):
    _generate_and_score_completions = None  # type: ignore[assignment]


class _RenamedLoss(_Trainer):
    def compute_loss(self, model, batch, return_outputs=False, num_items_in_batch=None):
        return 0.0


def test_a_tested_trl_with_every_seam_is_intact_and_appended_parameters_are_named() -> None:
    report = verify_trl_seams(_Trainer(), trl_version="1.16.0")
    assert report.tested and report.intact
    assert report.extended == (
        "_get_per_token_logps_and_entropies appends compute_aux_loss, sampling_mask",
    )


def test_a_missing_method_or_a_renamed_parameter_breaks_the_seam() -> None:
    missing = verify_trl_seams(_NoGenerate(), trl_version="1.16.0")
    assert missing.missing == ("_generate_and_score_completions",) and not missing.intact
    renamed = verify_trl_seams(_RenamedLoss(), trl_version="1.16.0")
    assert not renamed.intact
    assert "compute_loss takes (self, model, batch" in renamed.changed[0]


def test_strict_raises_on_a_broken_seam_and_on_an_untested_release() -> None:
    with pytest.raises(TapSeamError) as caught:
        verify_trl_seams(_NoGenerate(), strict=True, trl_version="1.16.0")
    assert caught.value.code == "RL0712" and caught.value.exit_code == 5
    assert "_generate_and_score_completions" in caught.value.message
    with pytest.raises(TapSeamError, match="not a release the tap was tested on"):
        verify_trl_seams(_Trainer(), strict=True, trl_version="1.99.0")
    assert verify_trl_seams(_Trainer(), strict=True, trl_version="1.18.1").intact


def test_a_strict_tap_refuses_at_attach_and_the_environment_turns_it_on(monkeypatch) -> None:
    with pytest.raises(TapSeamError):
        TRLTap(strict=True).attach(_NoGenerate())
    monkeypatch.setenv("REWARD_LENS_TAP_STRICT", "1")
    assert TRLTap().strict is True
    monkeypatch.delenv("REWARD_LENS_TAP_STRICT")
    assert TRLTap().strict is False


def test_a_lenient_tap_warns_declines_loss_telemetry_and_keeps_the_report() -> None:
    tap = TRLTap(loss_telemetry=True)
    with pytest.warns(RuntimeWarning, match="the trainer has no _generate_and_score_completions"):
        tap.attach(_NoGenerate())
    assert "loss telemetry was not installed" in tap.loss_telemetry_refusal
    assert tap.trl_seams is not None and tap.trl_seams.as_dict()["intact"] is False


def test_an_intact_tested_trainer_attaches_without_a_warning(monkeypatch) -> None:
    monkeypatch.setattr(
        "reward_lens.tap.adapters.trl_seams.installed_trl_version", lambda: "1.16.0"
    )
    tap = TRLTap()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tap.attach(_Trainer())
    assert tap.trl_seams is not None and tap.trl_seams.as_dict()["intact"] is True


# -- against the installed TRL -------------------------------------------------------------------


def _installed_trainer_source() -> tuple[str, str]:
    trl = pytest.importorskip("trl")
    pytest.importorskip("torch")
    from trl.trainer import grpo_trainer

    return str(trl.__version__), Path(grpo_trainer.__file__).read_text(encoding="utf-8")


def test_the_installed_trl_keeps_every_seam_the_tap_hooks() -> None:
    version, _ = _installed_trainer_source()
    if version not in TESTED_TRL or version == "1.13.0":
        pytest.skip(f"TRL {version} is not one of the loss-telemetry releases in TESTED_TRL")
    from trl import GRPOTrainer

    report = verify_trl_seams(GRPOTrainer, trl_version=version)
    assert report.intact, report.summary()
    assert set(SEAMS) <= {name for name in dir(GRPOTrainer)}


def test_the_installed_trl_writes_the_recorded_metrics_and_batch_keys() -> None:
    version, source = _installed_trainer_source()
    if version not in TESTED_TRL or version == "1.13.0":
        pytest.skip(f"TRL {version} is not one of the loss-telemetry releases in TESTED_TRL")
    written = set(re.findall(r'_metrics\[mode\]\[f?"([^"]+)"\]', source))
    assert written == set(METRIC_KEYS), (
        f"TRL {version} adds {sorted(written - set(METRIC_KEYS))} "
        f"and drops {sorted(set(METRIC_KEYS) - written)}"
    )
    absent = [key for key in INPUT_KEYS if f'"{key}"' not in source]
    assert not absent, f"TRL {version} never names the batch keys {absent}"
