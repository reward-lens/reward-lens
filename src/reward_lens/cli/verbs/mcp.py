"""`reward-lens mcp`: replace this process with the isolated MCP 2 child."""

from __future__ import annotations

import os
import sys

import click

from .. import registry


def _require_the_extra() -> None:
    """Refuse by name while this process can still say why.

    The server runs in a fresh interpreter that replaces this one. Without the mcp extra that
    interpreter dies on its first import and the user reads a traceback, so the check happens
    here, before the process is replaced.
    """
    import importlib.util

    from reward_lens import errors
    from reward_lens.core.extras import EXTRA_PROBE

    try:
        found = importlib.util.find_spec(EXTRA_PROBE["mcp"]) is not None
    except Exception:
        # A finder that raises has not found the module.
        found = False
    if not found:
        raise errors.make("RL0704", extra="mcp", capability="running the agent server")


def run(*, transport: str, host: str, port: int, **opts) -> int:
    """Give stdio and signals to a fresh interpreter with private canonical MCP 2."""
    _require_the_extra()
    argv = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "reward_lens._vendor.mcp2.child",
        "--transport",
        transport,
        "--host",
        host,
        "--port",
        str(port),
    ]
    os.execv(sys.executable, argv)
    raise AssertionError("unreachable")


@click.command("mcp", short_help=registry.SUMMARIES["mcp"])
@click.option(
    "--transport",
    type=click.Choice(["stdio", "streamable-http"]),
    default="stdio",
    show_default=True,
    help="how the server talks to its client",
)
@click.option(
    "--host", default="127.0.0.1", show_default=True, help="the address to listen on, over HTTP"
)
@click.option(
    "--port", type=int, default=8000, show_default=True, help="the port to listen on, over HTTP"
)
def mcp(**opts) -> int:
    """Run the agent server on stdio."""
    return run(**opts)
