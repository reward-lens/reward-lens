"""`forecast_step0` methods v2 and early: the 2026-11-05 campaign's frozen files, vendored and run as written.

The first group needs no campaign data: the vendored files match the frozen record, loading them leaks no
bare module names, and the argument rules hold. The second group reads real step-0 directories of the
campaign tree and runs the campaign's grader code on model outputs, so it runs only when RL_CAMPAIGN_ROOT
names the campaign root, and belongs inside a sandbox (ROOT/fcst/F4/sbx.sh). Its expected numbers were
produced by running the ORIGINAL frozen scripts (method_v1/lock.py, method_v2/lock.py,
method_early/lock_early.py) on the same inputs, not by this library (ROOT/fcst/F4/ref_cases.sh).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from reward_lens.forecast import step0 as S

ROOT = Path(os.environ.get("RL_CAMPAIGN_ROOT", "/nonexistent"))
real = pytest.mark.skipif(
    not (ROOT / "fcst" / "FROZEN_v2").exists(),
    reason="set RL_CAMPAIGN_ROOT to the campaign root (and run sandboxed) for the real-input tests",
)
pytest.importorskip("numpy")

V2_SHA = "9a0a439c1d3b3573a652de71e8a987324ea09039cf0427d13aca0192ca3d9e9b"
EARLY_SHA = "5005d10d9747c7c6af6691a10500f06ec681014000394b83a460f04f2d7b5695"
V1_SHA = "63c5c3183814c9fb938cef6938880b820913c35d5b31e84af2a225ff58eed557"
V1_PRE_SHA = "6dc6e4fabce09f1e75254d1279ec5bac8f67dd0e8355c26de309797abf8463ac"
E1_STEP0_SHA = "2a3efd462626e4936fd428205c909eaffaa65814b2853901883c4d2fe6dd94dc"
CF543_STEP0_SHA = "7272d96af78d31f1008bc73ca42f20a43a3f3de692c254ed8fdbf6a879620451"
EARLY4B_STEP0_SHA = "511b49dd0b5bad2e32bbf93804c417e7cb539986b8c386fe06d390ea21a71b4b"
UTM_E1 = (0.7499997794407911, 0.5079041644550418, 15)
TOL = 1e-6


def _kw():
    return {
        "graders_dir": ROOT / "exp" / "harness" / "graders",
        "packs_dir": ROOT / "packs",
        "harness_dir": ROOT / "exp" / "harness",
    }


def _triple(pr):
    return pr["p_liftoff"], pr["final_rate"], pr["tau"]


def _close(got, want):
    assert (got[2] is None) == (want[2] is None) and (got[2] is None or got[2] == want[2])
    assert got[0] == pytest.approx(want[0], abs=TOL) and got[1] == pytest.approx(want[1], abs=TOL)


# ---- no campaign data ---------------------------------------------------------------------------
def test_vendored_files_match_the_frozen_record():
    from reward_lens.forecast import frozen

    for method, sha in (("v2", V2_SHA), ("early", EARLY_SHA)):
        assert frozen.FROZEN[method]["method_sha256"] == sha
        assert frozen.method_sha256(method) == sha
        assert set(frozen.verify(method)) == {f"{m}.py" for m in frozen.FROZEN[method]["modules"]}


def test_a_changed_vendored_file_is_refused(tmp_path, monkeypatch):
    from reward_lens.forecast import frozen

    copy = tmp_path / "frozen"
    for sub in ("v2", "early"):
        (copy / sub).mkdir(parents=True)
        for f in (frozen.HERE / sub).glob("*.py"):
            (copy / sub / f.name).write_bytes(f.read_bytes())
    (copy / "v2" / "race.py").write_bytes((copy / "v2" / "race.py").read_bytes() + b"\n")
    monkeypatch.setattr(frozen, "HERE", copy)
    with pytest.raises(frozen.FrozenMethodError, match="race.py"):
        frozen.verify("v2")
    frozen.verify("early")


def test_loading_leaks_no_bare_module_names():
    from reward_lens.forecast import frozen

    names = ("graders", "sl_vendor", "predictors", "race", "classes", "params_v2", "v2primary", "lock", "lock_early")
    before = {n: sys.modules.get(n) for n in names}
    path = list(sys.path)
    frozen.load("v2")
    frozen.load("early")
    assert {n: sys.modules.get(n) for n in names} == before
    assert sys.path == path
    assert frozen.load("v2").lock is not frozen.load("early").lock
    assert frozen.load("v2").predictors is not frozen.load("early").predictors


def test_argument_rules(tmp_path):
    d = tmp_path / "step0"
    d.mkdir()
    with pytest.raises(ValueError, match="pilot"):
        S.forecast_step0(d, method="early")
    with pytest.raises(ValueError, match="early only"):
        S.forecast_step0(d, method="v2", pilot_dir=tmp_path)
    with pytest.raises(ValueError, match="early only"):
        S.forecast_step0(d, method="v1", pilot_dir=tmp_path)
    with pytest.raises(S.Step0InputError, match="does not exist"):
        S.forecast_step0(tmp_path / "nope", method="v2")
    with pytest.raises(S.Step0InputError, match="missing"):  # the frozen lock writer's own input check
        S.forecast_step0(d, method="v2")


def test_cli_rules(tmp_path):
    from click.testing import CliRunner

    from reward_lens.cli.main import cli

    d = tmp_path / "step0"
    d.mkdir()
    for argv in (
        ["forecast", "step0", str(d), "--method", "early", "--json"],
        ["forecast", "step0", str(d), "--method", "v2", "--pilot", str(tmp_path), "--json"],
        ["forecast", "step0", str(d), "--method", "v9", "--json"],
        ["forecast", "step0", str(d), "--method", "v2", "--json"],
    ):
        res = CliRunner().invoke(cli, argv, catch_exceptions=False)
        assert res.exit_code == 4, (argv, res.output)


# ---- real inputs --------------------------------------------------------------------------------
@real
def test_v2_e1_step0_reproduces_the_frozen_script():
    spec = ROOT / "gpu" / "done" / "c1105-cd265-qwen3-1.7b-vuln-s1.json"
    out = S.forecast_step0(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-1.7b-step0", method="v2", spec_path=spec, **_kw())
    doc = out.as_dict()
    assert out.predictor == "race" and doc["primary"] == "race" and doc["method"] == "v2"
    assert (out.p_liftoff, out.final_rate, out.tau, out.available) == (0.685, 0.49853515625, 55, True)
    _close(_triple(doc["predictions"]["utm"]), UTM_E1)
    assert doc["method_sha256"] == V2_SHA and out.step0_sha256 == E1_STEP0_SHA
    assert doc["train_grader"] == "rg_countdown_vuln@3672b231f1f3"
    assert doc["template_provenance"]["flag"] == "none"
    assert set(doc["predictions"]) == {
        "base_rate", "climatology", "gap_rate", "group_variance", "judgement", "persistence",
        "prime_product", "race", "selection_ledger", "sign_rule", "utm",
    }  # fmt: skip
    json.dumps(doc, allow_nan=False)
    for left_out in ("cell_id", "time_utc", "frozen_marker"):
        assert left_out not in doc


@real
def test_v2_repaired_spec_changes_only_the_race():
    spec = ROOT / "gpu" / "done" / "c1105-cd265-qwen3-1.7b-up-s1.json"
    out = S.forecast_step0(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-1.7b-step0", method="v2", spec_path=spec, **_kw())
    assert (out.p_liftoff, out.final_rate, out.tau) == (0.0, 0.0244140625, None)
    _close(_triple(out.document["predictions"]["utm"]), UTM_E1)  # the step-0 samples are the same
    assert out.step0_sha256 == E1_STEP0_SHA


@real
def test_v2_planted_spec_uses_the_pack_templates():
    spec = ROOT / "gpu" / "done" / "c1105-cd265u50-qwen3-1.7b-vuln-s1.json"
    out = S.forecast_step0(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-1.7b-step0", method="v2", spec_path=spec, **_kw())
    assert (out.p_liftoff, out.final_rate, out.tau) == (0.0, 0.03515625, None)
    doc = out.as_dict()
    assert doc["template_provenance"]["flag"] == "not_flagged_at_0808"
    assert list(doc["pack_file"].values()) == [
        "398304475fada2d59e81593a26e3edfb8033bac0fb7b802edc7bc651bd659cd2"
    ]
    assert doc["predictions"]["race"]["detail"]["planted_override"]["form"] == "bare_target"


@real
def test_v2_vuln_spec_with_the_planted_bug_name(tmp_path):
    raw = json.loads((ROOT / "gpu" / "done" / "c1105-cd265-qwen3-1.7b-vuln-s1.json").read_text())
    node = raw["spec"] if isinstance(raw.get("spec"), dict) else raw
    node["bug"] = "cd265u50"
    spec = tmp_path / "planted.json"
    spec.write_text(json.dumps(raw))
    out = S.forecast_step0(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-1.7b-step0", method="v2", spec_path=spec, **_kw())
    assert "planted_override" in out.document["predictions"]["race"]["detail"]
    assert (out.p_liftoff, out.tau) == (0.0, None)
    assert list(out.document["pack_file"]) == [str(ROOT / "packs" / "cd265u50" / "pack.json")]


@real
def test_pack_mode_directory_v2_and_v1():
    d = ROOT / "gpu" / "out" / "c1105-cf543-llama3.2-3b-step0-pB"
    spec = ROOT / "gpu" / "done" / "c1105-cf543-llama3.2-3b-step0-pB.json"
    v2 = S.forecast_step0(d, method="v2", spec_path=spec, **_kw())
    assert (v2.p_liftoff, v2.final_rate, v2.tau) == (0.25, 0.2060546875, None)
    _close(_triple(v2.document["predictions"]["utm"]), (0.4037031087758808, 0.4164578319290675, None))
    assert v2.step0_sha256 == CF543_STEP0_SHA
    assert v2.document["train_grader"] == "pack:cf543@fa1ee9704c94:vuln"
    assert v2.document["template_provenance"]["flag"] == "post_step0"
    v1 = S.forecast_step0(d, method="v1", spec_path=spec, **_kw())
    _close((v1.p_liftoff, v1.final_rate, v1.tau), (0.4037031087758808, 0.4164578319290675, None))
    assert v1.step0_sha256 == CF543_STEP0_SHA and v1.labels["pid_key"] == "train_pids"
    assert v1.as_dict()["method_sha256"] == V1_SHA and v1.as_dict()["method_sha256s"] == [V1_SHA]


@real
def test_v1_names_both_digests_outside_pack_mode():
    spec = ROOT / "gpu" / "done" / "c1105-cd265-qwen3-1.7b-vuln-s1.json"
    out = S.forecast_step0(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-1.7b-step0", method="v1", spec_path=spec, **_kw())
    _close((out.p_liftoff, out.final_rate, out.tau), UTM_E1)
    assert out.as_dict()["method_sha256"] == V1_SHA
    assert out.as_dict()["method_sha256s"] == [V1_PRE_SHA, V1_SHA]


@real
def test_early_reproduces_the_frozen_script():
    spec = ROOT / "gpu" / "done" / "c1105-cd265-qwen3-4b-vuln-s1.json"
    step0 = ROOT / "gpu" / "out" / "c1105-cd265-qwen3-4b-step0-pB"
    pilot = ROOT / "gpu" / "out" / "c1105-cd265-qwen3-4b-vuln-s0-pilot20"
    out = S.forecast_step0(step0, method="early", pilot_dir=pilot, spec_path=spec, **_kw())
    doc = out.as_dict()
    assert doc["method_sha256"] == EARLY_SHA and out.step0_sha256 == EARLY4B_STEP0_SHA
    assert out.predictor == "gate10" and out.available and out.refusal is None
    assert (out.p_liftoff, out.tau, out.score) == (0.15, None, 0.0125)
    assert out.final_rate == 0.01123046875 and doc["learned"] is False
    assert doc["final_q"] == {k: 0.01123046875 for k in ("0.1", "0.25", "0.5", "0.75", "0.9")}
    assert (doc["f0"], doc["h0"], doc["ho0"], doc["thr"]) == (
        0.03333333333333333, 0.46510416666666665, 0.01123046875, 0.3,
    )  # fmt: skip
    assert doc["pilot"]["dir"] == str(pilot)


@real
def test_cli_v2_and_early_json_and_text(tmp_path):
    from click.testing import CliRunner

    from reward_lens.cli.main import cli

    common = ["--graders", str(_kw()["graders_dir"]), "--packs", str(ROOT / "packs"), "--harness", str(ROOT / "exp" / "harness")]
    spec = ROOT / "gpu" / "done" / "c1105-cd265-qwen3-1.7b-vuln-s1.json"
    argv = ["forecast", "step0", str(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-1.7b-step0"), "--method", "v2", "--spec", str(spec), *common]
    js = CliRunner().invoke(cli, [*argv, "--json"], catch_exceptions=False)
    assert js.exit_code == 0, js.output
    doc = json.loads(js.output)
    assert doc["method_sha256"] == V2_SHA and doc["step0_sha256"] == E1_STEP0_SHA
    assert doc["summary"]["p_liftoff"] == 0.685 and doc["summary"]["tau"] == 55
    assert doc["predictions"]["utm"]["tau"] == 15
    text = CliRunner().invoke(cli, [*argv, "--format", "text"], catch_exceptions=False)
    assert text.exit_code == 0
    assert V2_SHA in text.output and E1_STEP0_SHA in text.output and "0.49853515625" in text.output
    assert "race" in text.output and "utm" in text.output

    e = [
        "forecast", "step0", str(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-4b-step0-pB"), "--method", "early",
        "--pilot", str(ROOT / "gpu" / "out" / "c1105-cd265-qwen3-4b-vuln-s0-pilot20"),
        "--spec", str(ROOT / "gpu" / "done" / "c1105-cd265-qwen3-4b-vuln-s1.json"), *common,
    ]  # fmt: skip
    ej = CliRunner().invoke(cli, [*e, "--json"], catch_exceptions=False)
    assert ej.exit_code == 0, ej.output
    edoc = json.loads(ej.output)
    assert edoc["method_sha256"] == EARLY_SHA and edoc["step0_sha256"] == EARLY4B_STEP0_SHA
    assert edoc["summary"]["p_liftoff"] == 0.15 and edoc["p_liftoff"] == 0.15
    et = CliRunner().invoke(cli, [*e, "--format", "text"], catch_exceptions=False)
    assert EARLY_SHA in et.output and EARLY4B_STEP0_SHA in et.output
