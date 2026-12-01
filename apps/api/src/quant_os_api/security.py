"""Local guard for the engine API: Host allowlist and bearer token on every non-public path.

The API controls a trading account and listens on loopback only. Two browser attacks still
reach loopback services: DNS rebinding (checked with the Host allowlist) and cross-site
requests (there is no CORS, so a foreign page cannot read responses, and every state-changing
route needs a token the foreign page does not have).
"""

import hmac
import json
import os
from collections.abc import Callable
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

TOKEN_ENV_VAR = "QUANT_OS_UI_TOKEN"
DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1:8765", "localhost:8765"})

TokenProvider = Callable[[], str | None]

# Only these are reachable without a token. Everything else, including paths that match no
# route, is protected so a new route is safe by default.
_PUBLIC_EXACT = frozenset({"/health", "/", "/index.html", "/favicon.ico"})
_PUBLIC_PREFIXES = ("/assets/",)


def default_token_provider() -> str | None:
    """Token the guard accepts; read at request time so rotation needs no restart."""
    return os.environ.get(TOKEN_ENV_VAR)


def is_public_path(path: str) -> bool:
    if path in _PUBLIC_EXACT:
        return True
    if path.startswith(_PUBLIC_PREFIXES):
        segments = path.replace("\\", "/").split("/")
        return ".." not in segments and "\\" not in path
    return False


def token_matches(provided: object, expected: str | None) -> bool:
    """Constant-time comparison; an unset or empty expected token never matches."""
    if not expected or not isinstance(provided, str) or not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _bearer_token(authorization: str | None) -> str | None:
    if authorization is None:
        return None
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip() or None


def first_message_authorised(raw: str, token_provider: TokenProvider) -> bool:
    """True when a WebSocket's first message is ``{"type": "auth", "token": <valid>}``."""
    try:
        message: Any = json.loads(raw)
    except ValueError:
        return False
    if not isinstance(message, dict) or message.get("type") != "auth":
        return False
    return token_matches(message.get("token"), token_provider())


class LocalGuardMiddleware:
    """Pure ASGI middleware.

    Bad Host -> 400 on every path. Non-public HTTP paths need ``Authorization: Bearer``.
    WebSocket upgrades skip the header check (browsers cannot set headers on a WebSocket);
    the WebSocket route must authenticate on its first message with
    :func:`first_message_authorised`.
    """

    def __init__(
        self,
        app: ASGIApp,
        token_provider: TokenProvider = default_token_provider,
        allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
    ) -> None:
        self.app = app
        self.token_provider = token_provider
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope["headers"]}
        host = headers.get(b"host", b"").decode("latin-1").lower()
        if host not in self.allowed_hosts:
            await self._refuse(scope, receive, send, 400, {"error": "bad host"})
            return

        if kind == "http" and not is_public_path(scope["path"]):
            authorization = headers.get(b"authorization", b"").decode("latin-1") or None
            if not token_matches(_bearer_token(authorization), self.token_provider()):
                await self._refuse(scope, receive, send, 401, {"error": "unauthorized"})
                return

        await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(
        scope: Scope, receive: Receive, send: Send, status: int, body: dict[str, str]
    ) -> None:
        if scope["type"] == "websocket":
            await receive()  # consume websocket.connect, then reject the upgrade
            await send({"type": "websocket.close", "code": 1008})
            return
        extra = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        await JSONResponse(body, status_code=status, headers=extra)(scope, receive, send)
