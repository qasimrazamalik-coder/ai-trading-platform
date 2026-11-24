"""The local guard: token on every non-public route, Host allowlist, no CORS."""

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Route
from starlette.testclient import WebSocketDisconnect

from quant_os_api.main import app
from quant_os_api.security import LocalGuardMiddleware, is_public_path

UNAUTHORIZED = {"error": "unauthorized"}
BAD_HOST = {"error": "bad host"}


def test_health_public(anon_client: TestClient) -> None:
    response = anon_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_protected_route_401_without_token(anon_client: TestClient) -> None:
    response = anon_client.get("/paper/orders")
    assert response.status_code == 401
    assert response.json() == UNAUTHORIZED


def test_protected_route_ok_with_token(client: TestClient) -> None:
    assert client.get("/paper/orders").status_code == 200


def test_wrong_token_is_401_and_never_echoed(anon_client: TestClient) -> None:
    response = anon_client.get("/paper/orders", headers={"Authorization": "Bearer nope-12345"})
    assert response.status_code == 401
    assert response.json() == UNAUTHORIZED
    assert "nope-12345" not in response.text
    assert "nope-12345" not in str(response.headers)


@pytest.mark.parametrize(
    "header",
    ["{token}", "Basic {token}", "Bearer", "Bearer ", "Token {token}"],
)
def test_malformed_authorization_is_401(anon_client: TestClient, token: str, header: str) -> None:
    response = anon_client.get(
        "/paper/orders", headers={"Authorization": header.format(token=token)}
    )
    assert response.status_code == 401


def test_bearer_scheme_is_case_insensitive(anon_client: TestClient, token: str) -> None:
    response = anon_client.get("/paper/orders", headers={"Authorization": f"bearer {token}"})
    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/health", "/paper/orders", "/docs", "/"])
def test_wrong_host_rejected(client: TestClient, path: str) -> None:
    response = client.get(path, headers={"Host": "evil.example:8765"})
    assert response.status_code == 400
    assert response.json() == BAD_HOST


@pytest.mark.parametrize("host", ["127.0.0.1:9999", "127.0.0.1", "localhost", "[::1]:8765"])
def test_wrong_port_or_name_rejected(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"Host": host})
    assert response.status_code == 400


def test_localhost_host_allowed(client: TestClient) -> None:
    assert client.get("/health", headers={"Host": "localhost:8765"}).status_code == 200


def test_no_cors_headers(client: TestClient) -> None:
    origin = {"Origin": "http://localhost:3000"}
    simple = client.get("/health", headers=origin)
    assert "access-control-allow-origin" not in simple.headers
    preflight = client.options(
        "/paper/orders",
        headers={**origin, "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in preflight.headers
    assert "access-control-allow-methods" not in preflight.headers


def test_no_token_configured_refuses(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    monkeypatch.delenv("QUANT_OS_UI_TOKEN")
    assert client.get("/paper/orders").status_code == 401
    assert client.get("/paper/orders", headers={"Authorization": "Bearer "}).status_code == 401
    assert client.get("/health").status_code == 200


def test_empty_token_configured_refuses(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    monkeypatch.setenv("QUANT_OS_UI_TOKEN", "")
    assert client.get("/paper/orders", headers={"Authorization": "Bearer "}).status_code == 401


def test_token_is_read_at_request_time(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    assert client.get("/paper/orders").status_code == 200
    monkeypatch.setenv("QUANT_OS_UI_TOKEN", "rotated-token")
    assert client.get("/paper/orders").status_code == 401
    rotated = {"Authorization": "Bearer rotated-token"}
    assert client.get("/paper/orders", headers=rotated).status_code == 200


def _registered_http_routes() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for route in app.routes:
        if isinstance(route, APIRoute | Route):
            path = route.path.replace("{client_order_id}", "x")
            for method in sorted((route.methods or set()) - {"HEAD"}):
                found.append((method, path))
    return found


def test_route_inventory_is_not_empty() -> None:
    routes = _registered_http_routes()
    assert ("GET", "/health") in routes
    assert ("DELETE", "/paper/orders/x") in routes
    assert ("GET", "/openapi.json") in routes


@pytest.mark.parametrize(("method", "path"), _registered_http_routes())
def test_every_registered_route_except_health_needs_the_token(
    anon_client: TestClient, method: str, path: str
) -> None:
    response = anon_client.request(method, path)
    if path == "/health":
        assert response.status_code == 200
    else:
        assert response.status_code == 401, (method, path)
        assert response.json() == UNAUTHORIZED


def test_docs_need_token_and_work_with_it(anon_client: TestClient, client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert anon_client.get(path).status_code == 401
        assert client.get(path).status_code == 200


def test_unknown_paths_are_not_public(anon_client: TestClient) -> None:
    assert anon_client.get("/some/new/route").status_code == 401


def test_static_asset_paths_are_public(anon_client: TestClient) -> None:
    # Nothing is mounted yet, so these are 404s, but they must get past the guard.
    assert anon_client.get("/assets/app.js").status_code == 404
    assert anon_client.get("/favicon.ico").status_code == 404


@pytest.mark.parametrize(
    ("path", "public"),
    [
        ("/health", True),
        ("/", True),
        ("/index.html", True),
        ("/favicon.ico", True),
        ("/assets/app.js", True),
        ("/assets/a/b.css", True),
        ("/assets/../paper/orders", False),
        ("/assets/..\\paper", False),
        ("/assetsx", False),
        ("/healthz", False),
        ("/paper/orders", False),
        ("/docs", False),
        ("/ws/demo/market", False),
    ],
)
def test_is_public_path(path: str, public: bool) -> None:
    assert is_public_path(path) is public


def test_constructor_arguments_and_provider_are_injectable() -> None:
    inner = FastAPI()

    @inner.get("/secret")
    def secret() -> dict[str, str]:
        return {"ok": "yes"}

    tokens = ["first"]
    inner.add_middleware(
        LocalGuardMiddleware,
        token_provider=lambda: tokens[0],
        allowed_hosts=frozenset({"testserver"}),
    )
    probe = TestClient(inner, base_url="http://testserver", headers={})
    assert probe.get("/secret").status_code == 401
    assert probe.get("/secret", headers={"Authorization": "Bearer first"}).status_code == 200
    tokens[0] = "second"
    assert probe.get("/secret", headers={"Authorization": "Bearer first"}).status_code == 401
    assert probe.get("/secret", headers={"Host": "evil"}).status_code == 400


# --- WebSocket: header token is exempt, Host still applies, route authenticates itself -----


def _first_close_code(anon_client: TestClient, ws_url: str, first_message: object) -> int:
    with anon_client.websocket_connect(ws_url) as socket:
        socket.send_json(first_message)
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
    return int(closed.value.code)


def test_websocket_without_auth_message_is_closed_4401(
    anon_client: TestClient, ws_url: str
) -> None:
    assert _first_close_code(anon_client, ws_url, {"type": "hello"}) == 4401


def test_websocket_with_wrong_token_is_closed_4401(anon_client: TestClient, ws_url: str) -> None:
    assert _first_close_code(anon_client, ws_url, {"type": "auth", "token": "wrong"}) == 4401


def test_websocket_with_non_object_first_message_is_closed_4401(
    anon_client: TestClient, ws_url: str, token: str
) -> None:
    assert _first_close_code(anon_client, ws_url, ["auth", token]) == 4401


def test_websocket_with_non_string_token_is_closed_4401(
    anon_client: TestClient, ws_url: str
) -> None:
    assert _first_close_code(anon_client, ws_url, {"type": "auth", "token": 12345}) == 4401


def test_websocket_streams_after_auth_message(
    anon_client: TestClient, ws_url: str, token: str
) -> None:
    with anon_client.websocket_connect(ws_url) as socket:
        socket.send_json({"type": "auth", "token": token})
        payload = socket.receive_json()
    assert payload["type"] == "candle"
    assert payload["synthetic"] is True


def test_websocket_refused_when_no_token_configured(
    monkeypatch: pytest.MonkeyPatch, anon_client: TestClient, ws_url: str
) -> None:
    monkeypatch.delenv("QUANT_OS_UI_TOKEN")
    assert _first_close_code(anon_client, ws_url, {"type": "auth", "token": ""}) == 4401


def test_websocket_bad_host_is_rejected_before_accept() -> None:
    bad = TestClient(app, headers={})
    with (
        pytest.raises(WebSocketDisconnect),
        bad.websocket_connect("ws://evil.example:8765/ws/demo/market"),
    ):
        pass
