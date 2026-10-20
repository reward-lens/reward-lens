"""Collection rules for the step-0 forecast research code.

The tests in this folder run only when REWARD_LENS_RESEARCH_FORECAST_STEP0 is set. The code here
was importable as `reward_lens.forecast.step0` and `reward_lens.forecast.frozen` before 3.2.0, and
its files are kept byte for byte, so they still import each other by those names. When the variable
is set, this file makes the two names resolve to this folder and attaches the removed
`forecast step0` subcommand for the tests that call it. In a normal test session it does nothing.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
VARIABLE = "REWARD_LENS_RESEARCH_FORECAST_STEP0"
ENABLED = bool(os.environ.get(VARIABLE))

collect_ignore_glob = [] if ENABLED else ["tests/*"]


def _enable() -> None:
    import reward_lens.forecast as forecast_package
    from reward_lens.cli.verbs import forecast as forecast_verb

    if str(HERE) not in forecast_package.__path__:
        forecast_package.__path__.append(str(HERE))
    if "step0" not in forecast_verb.forecast.commands:
        spec = importlib.util.spec_from_file_location(
            "_research_forecast_step0_cli", HERE / "cli_step0.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        forecast_verb.forecast.add_command(module.step0)


if ENABLED:
    _enable()


def pytest_report_header(config) -> str:
    state = "on" if ENABLED else f"not collected (set {VARIABLE}=1 to run them)"
    return f"research/forecast_step0 tests: {state}"
