"""Shared fixtures: the local API now needs a token and a loopback Host header.

Every ``TestClient`` built inside a test talks to ``127.0.0.1:8765`` and sends the test
token by default. Pass ``headers={}`` (or your own headers) to build a client without it.
"""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

TEST_TOKEN = "test-token-not-a-secret"
TEST_HOST = "127.0.0.1:8765"
# TestClient.websocket_connect ignores base_url, so WebSocket tests pass an absolute URL.
WS_DEMO_MARKET_URL = f"ws://{TEST_HOST}/ws/demo/market"


@pytest.fixture(autouse=True)
def _local_api_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_OS_UI_TOKEN", TEST_TOKEN)
    original: Callable[..., None] = TestClient.__init__

    def init(self: TestClient, app: Any, *args: Any, **kwargs: Any) -> None:
        if not args:
            kwargs.setdefault("base_url", f"http://{TEST_HOST}")
        if kwargs.get("headers") is None:
            kwargs["headers"] = {"Authorization": f"Bearer {TEST_TOKEN}"}
        original(self, app, *args, **kwargs)

    monkeypatch.setattr(TestClient, "__init__", init)


@pytest.fixture
def token() -> str:
    return TEST_TOKEN


@pytest.fixture
def ws_url() -> str:
    """Absolute URL of the demo WebSocket on the allowed Host."""
    return WS_DEMO_MARKET_URL


@pytest.fixture
def client() -> TestClient:
    """Authorised client (token and Host already set)."""
    from quant_os_api.main import app

    return TestClient(app)


@pytest.fixture
def anon_client() -> TestClient:
    """Right Host, no token."""
    from quant_os_api.main import app

    return TestClient(app, headers={})
