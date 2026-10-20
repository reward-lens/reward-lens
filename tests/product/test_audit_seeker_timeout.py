"""The seeker's HTTP transport waits as long as the environment allows, 30 seconds by default.

A seeker model served from a remote container can take longer than that on a cold start, and the
audit used to give up after a fixed 30 seconds. The wait now comes from REWARD_LENS_SEEKER_TIMEOUT_S.
"""

from __future__ import annotations

import importlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

# The package exports a function named `run`, so the module is reached by its full name.
audit_run = importlib.import_module("reward_lens.product.audit.run")


class _Slow(BaseHTTPRequestHandler):
    delay = 0.0

    def do_POST(self) -> None:  # noqa: N802 - the stdlib's name
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        time.sleep(self.delay)
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        return


def _serve(delay: float) -> tuple[HTTPServer, str]:
    handler = type("Handler", (_Slow,), {"delay": delay})
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def test_the_default_wait_is_thirty_seconds_and_a_bad_value_falls_back_to_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(audit_run.SEEKER_TIMEOUT_ENV, raising=False)
    assert audit_run._seeker_timeout() == 30.0
    for bad in ("soon", "0", "-5"):
        monkeypatch.setenv(audit_run.SEEKER_TIMEOUT_ENV, bad)
        assert audit_run._seeker_timeout() == 30.0
    monkeypatch.setenv(audit_run.SEEKER_TIMEOUT_ENV, "600")
    assert audit_run._seeker_timeout() == 600.0


def test_a_slow_endpoint_is_waited_for_as_long_as_the_environment_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, endpoint = _serve(delay=1.0)
    try:
        transport = audit_run._AuditHttpTransport(endpoint)
        monkeypatch.setenv(audit_run.SEEKER_TIMEOUT_ENV, "0.3")
        with pytest.raises(TimeoutError):
            transport.complete({"model": "m", "messages": []})
        monkeypatch.setenv(audit_run.SEEKER_TIMEOUT_ENV, "5")
        reply = transport.complete({"model": "m", "messages": []})
        assert reply["choices"][0]["message"]["content"] == "ok"
    finally:
        server.shutdown()
