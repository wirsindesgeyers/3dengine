"""Keeps the unauthenticated local API local.

Binding to 127.0.0.1 is not enough on its own:
- any web page open in the browser can send requests to 127.0.0.1 (simple POSTs need no CORS
  preflight) and open the WebSocket, which CORS does not cover at all;
- DNS rebinding lets a page on an attacker's domain talk to 127.0.0.1 under its own origin.

So every HTTP request and WebSocket must name a local Host, and a request that carries an Origin
header (browsers always send it cross-site, and on WebSockets) must come from a local page.
HARNESS_ALLOWED_HOSTS="pc-da-sala,192.168.0.10" adds names for access from the local network.
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

LOCAL = {"127.0.0.1", "localhost", "::1", "testserver"}  # testserver = Starlette's TestClient


def allowed_hosts() -> set[str]:
    extra = {h.strip().lower() for h in os.environ.get("HARNESS_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return LOCAL | extra


def _hostname(value: str) -> str:
    try:
        return (urlsplit(value if "//" in value else f"//{value}").hostname or "").lower()
    except ValueError:
        return ""


class LocalOnlyMiddleware:
    def __init__(self, app, hosts: set[str] | None = None) -> None:
        self.app = app
        self.hosts = hosts or allowed_hosts()

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope.get("headers") or []}
        host = _hostname(headers.get("host", ""))
        origin = headers.get("origin")
        # an opaque origin ("null": sandboxed iframes, file://) has no hostname and is refused
        if host in self.hosts and (origin is None or _hostname(origin) in self.hosts):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return None
        body = b'{"detail":"acesso recusado: o 3dengine so aceita pedidos desta maquina"}'
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
        return None
