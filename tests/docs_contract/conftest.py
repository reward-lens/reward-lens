"""Markers of the documentation contract tests."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: runs real commands for minutes (the README's first run). Deselect with -m 'not slow'.",
    )
