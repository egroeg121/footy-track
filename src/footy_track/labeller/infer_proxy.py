"""Reverse proxy: ``/infer/*`` on the labeller -> the inference web app, desktop GPU first.

The inference app (``footy_track.inference.web``) normally runs on the desktop GPU box. This
lets users reach it through the labeller's address (``http://merlin:8011/infer``). When the
desktop is unreachable the proxy falls back to a second instance of the same app on merlin
(CPU, loopback; see ``deploy/footy-infer-web-cpu.service``).

Environment:

* ``FOOTY_INFER_UPSTREAM``  primary, default ``http://100.74.96.107:8080`` (backend ``desktop-gpu``)
* ``FOOTY_INFER_FALLBACK``  fallback, default ``http://127.0.0.1:8090`` (backend ``merlin-cpu``);
  ``off`` disables it.

Routing:

* New work (pages, config, held-out list, ``POST /api/jobs|demo|heldout/*``) goes to the primary
  when a cached (8 s) health check says it is up, else to the fallback. A connect failure while
  starting a request also falls through to the other backend (nothing of the body has been sent).
* ``POST /infer/api/jobs/<id>/rerun`` creates a NEW job, but from the input the source job holds, so it
  goes to the source job's owner (no fallback to another backend); the new job's owner is
  registered from the 201 response, like any new work. A held-out Run that reuses a finished job
  answers 200 and is tagged the same way.
* Jobs live on the instance that ran them. ``/infer/api/jobs/<id>...`` and ``/infer/jobs/<id>`` go
  to the remembered owner; unknown ids try the preferred backend then the other on 404.
* ``GET /infer/api/jobs`` merges both lists and adds ``"backend"`` to each job.
* ``GET /infer-proxy/status`` says which backend is active; HTML pages get a small banner script
  injected (``/infer-proxy/banner.js``) when the fallback is active.

Original match videos for the long view (``/infer/api/match-info|match-video/<key>``, see
``footy_track.match_video``) are answered here when this machine has the file, else forwarded.

Everything else is streamed both ways (uploads go up to 8 GB; overlay mp4s need HTTP Range, so
``Range`` goes upstream and 206 / ``Content-Range`` / ``Accept-Ranges`` come back). Redirects are
not followed; a ``Location`` pointing at an upstream is rewritten to this host (``/`` -> ``/infer``).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import time
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from footy_track import match_video
from footy_track.inference.run_match import default_upstream

DEFAULT_FALLBACK = "http://127.0.0.1:8090"
PRIMARY, FALLBACK = "desktop-gpu", "merlin-cpu"
OFFLINE_MESSAGE = "Inference box (desktop) is offline"
HEALTH_TTL_S = 8.0
HEALTH_TIMEOUT_S = 1.5

# RFC 9110 hop-by-hop headers, plus host (the client sets the upstream's own).
_HOP_BY_HOP = {
    "server", "date",  # uvicorn adds its own
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailer", "transfer-encoding", "upgrade", "host",
}
_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)
_NEW_WORK = re.compile(r"^/infer/api/(jobs|demo|heldout/[^/]+|matches/[^/]+|jobs/[^/]+/rerun)$")
_MATCH_RUN = re.compile(r"^/infer/api/matches/[^/]+$")  # whole matches: never on the CPU fallback
_JOB_PATH = re.compile(r"^/infer/(?:api/)?jobs/([^/]+)")

router = APIRouter()
_client: httpx.AsyncClient | None = None
_health: dict[str, tuple[bool, float]] = {}
_owner: dict[str, str] = {}  # job id -> backend name


def upstreams() -> dict[str, str]:
    """Backend name -> base URL, in preference order (fallback omitted when disabled)."""
    out = {PRIMARY: default_upstream()}
    fb = os.environ.get("FOOTY_INFER_FALLBACK", "").strip() or DEFAULT_FALLBACK
    if fb.lower() not in ("off", "none", "disabled"):
        out[FALLBACK] = fb.rstrip("/")
    return out


def _token_ok(request: Request) -> bool:
    """The inference app's optional shared token, for what the proxy answers itself."""
    token = os.environ.get("FOOTY_INFERENCE_TOKEN", "")
    if not token:
        return True
    auth = request.headers.get("authorization", "")
    given = auth[7:] if auth.lower().startswith("bearer ") else request.cookies.get("footy_token", "")
    return hmac.compare_digest(given.encode(), token.encode())


def upstream_base() -> str:
    return upstreams()[PRIMARY]


def get_client() -> httpx.AsyncClient:
    """The shared upstream client (tests monkeypatch this to inject a fake transport)."""
    global _client
    if _client is None:
        # No read/write timeout: big uploads and long downloads are normal.
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=5.0),
            follow_redirects=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
        )
    return _client


def _now() -> float:
    return time.monotonic()


async def is_up(base: str) -> bool:
    """Cheap, cached health check: any HTTP answer from ``/infer/api/config`` counts as up."""
    hit = _health.get(base)
    if hit and _now() - hit[1] < HEALTH_TTL_S:
        return hit[0]
    try:
        r = await get_client().get(f"{base}/infer/api/config", timeout=HEALTH_TIMEOUT_S)
        ok = r.status_code < 500
    except httpx.HTTPError:
        ok = False
    _health[base] = (ok, _now())
    return ok


def _mark_down(base: str) -> None:
    _health[base] = (False, _now())


async def preferred_order() -> list[str]:
    """Backends to try for new work: the primary if healthy, then whatever else is configured."""
    ups = upstreams()
    names = list(ups)
    if await is_up(ups[PRIMARY]):
        return names
    return names[1:] + names[:1]  # fallback first; the primary stays a last resort


def _forward_headers(headers, drop: frozenset[str] = frozenset()) -> list[tuple[str, str]]:
    # Tokens named in ``Connection`` are hop-by-hop too.
    items = list(headers.multi_items() if hasattr(headers, "multi_items") else headers.items())  # starlette items() keeps duplicates
    named = {t.strip().lower() for k, v in items if k.lower() == "connection" for t in v.split(",")}
    skip = _HOP_BY_HOP | named | drop
    return [(k, v) for k, v in items if k.lower() not in skip]


def _rewrite_location(location: str, bases: list[str] | str) -> str:
    """Point an upstream redirect back at this host (``/`` becomes ``/infer``)."""
    rel = location
    for base in [bases] if isinstance(bases, str) else bases:
        if location.startswith(base):
            rel = location[len(base):]
            break
    if urlsplit(rel).scheme or rel.startswith("//"):
        return location  # somewhere else entirely
    if rel in ("", "/"):
        return "/infer"
    if rel.startswith("/?"):
        return "/infer" + rel[1:]
    return rel


def _offline(request: Request, detail: str, tried: list[str]) -> Response:
    ups = upstreams()
    msg = OFFLINE_MESSAGE
    if FALLBACK in tried:
        msg += ", and the merlin CPU fallback is not running either"
    wants_html = "text/html" in request.headers.get("accept", "") and "/api/" not in request.url.path
    if wants_html:
        return HTMLResponse(
            f"<!doctype html><title>Inference offline</title><h2>{msg}</h2>"
            f"<p>The labeller could not reach the inference app at <code>{', '.join(ups[n] for n in tried)}</code>. "
            "Start it on the desktop (tmux session <code>footy-infer-web</code>) or the merlin CPU unit "
            "(<code>systemctl --user start footy-infer-web-cpu</code>) and reload.</p>",
            status_code=503,
        )
    return JSONResponse({"detail": msg, "tried": tried, "error": detail}, status_code=503)


async def _body(request: Request) -> AsyncIterator[bytes]:
    async for chunk in request.stream():
        yield chunk


async def _send(request: Request, name: str, *, body: bool, drop: frozenset[str] = frozenset()) -> httpx.Response:
    base = upstreams()[name]
    url = f"{base}{request.url.path}"
    if request.url.query:
        url += f"?{request.url.query}"
    client = get_client()
    req = client.build_request(
        request.method, url, headers=_forward_headers(request.headers, drop),
        content=_body(request) if body else None,
    )
    return await client.send(req, stream=True)


def _passthrough(up: httpx.Response) -> StreamingResponse:
    bases = list(upstreams().values())
    out = [(k, _rewrite_location(v, bases) if k.lower() == "location" else v) for k, v in _forward_headers(up.headers)]
    resp = StreamingResponse(up.aiter_raw(), status_code=up.status_code, background=BackgroundTask(up.aclose))
    # Explicit headers only (content-length, content-range, set-cookie ...): keep multiples.
    resp.raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in out]
    return resp


async def _small(up: httpx.Response, name: str, *, tag: bool, inject: bool) -> Response:
    """Buffer a small response (JSON / HTML page) so it can be tagged or get the banner script."""
    raw = await up.aread()
    await up.aclose()
    headers = {k: v for k, v in _forward_headers(up.headers) if k.lower() not in ("content-length",)}
    headers_d = dict(headers)
    ctype = up.headers.get("content-type", "")
    body = raw
    if tag and up.status_code < 300 and "json" in ctype:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                jid = data.get("id") or data.get("job_id")
                if jid:
                    _owner[str(jid)] = name
                data["backend"] = name
                body = json.dumps(data).encode()
        except ValueError:
            pass
    if inject and "text/html" in ctype and b"</body>" in raw:
        body = raw.replace(b"</body>", b'<script src="/infer-proxy/banner.js"></script></body>', 1)
    resp = Response(body, status_code=up.status_code)
    resp.raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers_d.items()]
    resp.headers["content-length"] = str(len(body))
    return resp


async def _fetch_list(name: str, request: Request) -> tuple[str, httpx.Response | None]:
    base = upstreams()[name]
    try:
        r = await get_client().get(
            f"{base}/infer/api/jobs", headers=_forward_headers(request.headers), timeout=10.0
        )
        return name, r
    except httpx.HTTPError:
        _mark_down(base)
        return name, None


async def _merged_list(request: Request) -> Response:
    results = await asyncio.gather(*[_fetch_list(n, request) for n in upstreams()])
    jobs: list[dict] = []
    first_bad: httpx.Response | None = None
    for name, r in results:
        if r is None:
            continue
        if r.status_code != 200:
            first_bad = first_bad or r
            continue
        try:
            data = r.json()
        except ValueError:
            continue
        for j in data:
            if isinstance(j, dict):
                j["backend"] = name
                if j.get("id"):
                    _owner[str(j["id"])] = name
                jobs.append(j)
    if not any(r is not None and r.status_code == 200 for _, r in results):
        if first_bad is not None:  # e.g. 401: show the real answer so the page can ask for the token
            return Response(first_bad.content, first_bad.status_code, media_type=first_bad.headers.get("content-type"))
        return _offline(request, "list", list(upstreams()))
    jobs.sort(key=lambda j: j.get("created") or 0, reverse=True)
    return JSONResponse(jobs)


@router.get("/infer-proxy/status", include_in_schema=False)
async def status() -> dict:
    ups = upstreams()
    up = {n: await is_up(b) for n, b in ups.items()}
    active = next((n for n in ups if up[n]), None)
    return {
        "active": active,
        "fallback_active": active == FALLBACK,
        "backends": {n: {"url": b, "up": up[n]} for n, b in ups.items()},
    }


_BANNER_JS = r"""(async function () {
  try {
    const s = await (await fetch("/infer-proxy/status", { cache: "no-store" })).json();
    if (!s.fallback_active) return;
    const d = document.createElement("div");
    d.style.cssText = "background:#7a4b00;color:#fff;padding:10px 14px;font:14px system-ui;text-align:center";
    d.textContent = "Desktop is offline: running on merlin CPU, expect it to be very slow; " +
      "use Max clips / Max frames. Jobs started now live on merlin, not the desktop.";
    document.body.insertBefore(d, document.body.firstChild);
  } catch (e) { /* banner is optional */ }
})();
"""


@router.get("/infer-proxy/banner.js", include_in_schema=False)
async def banner_js() -> Response:
    return Response(_BANNER_JS, media_type="application/javascript", headers={"Cache-Control": "no-store"})


# registered before the catch-all below, so these two paths land here
@router.api_route("/infer/api/match-info/{key}", methods=["GET", "HEAD"], include_in_schema=False)
@router.api_route("/infer/api/match-video/{key}", methods=["GET", "HEAD"], include_in_schema=False)
async def match_file(request: Request, key: str) -> Response:
    local = match_video.local_response(request.url.path)
    if local is None:
        return await proxy(request)
    return local if _token_ok(request) else JSONResponse({"detail": "A valid token is required."}, 401)


@router.api_route("/infer", methods=_METHODS, include_in_schema=False)
@router.api_route("/infer/{path:path}", methods=_METHODS, include_in_schema=False)
async def proxy(request: Request, path: str = "") -> Response:
    p = request.url.path.rstrip("/") or "/infer"
    if p == "/infer/api/jobs" and request.method == "GET":
        return await _merged_list(request)

    new_work = request.method == "POST" and bool(_NEW_WORK.match(p))
    has_body = request.method in ("POST", "PUT", "PATCH") or "content-length" in request.headers
    m = _JOB_PATH.match(p)
    job_id = m.group(1) if m else None
    is_page = request.method == "GET" and (p == "/infer" or p.startswith("/infer/jobs"))

    if job_id and job_id in _owner and _owner[job_id] in upstreams():
        order, retry_404 = [_owner[job_id]], False
    else:
        order, retry_404 = await preferred_order(), job_id is not None
    if _MATCH_RUN.match(p):
        order = [PRIMARY]
    drop = frozenset({"accept-encoding"}) if is_page else frozenset()

    up: httpx.Response | None = None
    name = ""
    tried: list[str] = []
    err = ""
    for i, name in enumerate(order):
        tried.append(name)
        try:
            up = await _send(request, name, body=has_body, drop=drop)
        except _CONNECT_ERRORS as e:
            _mark_down(upstreams()[name])
            err = type(e).__name__
            up = None
            continue
        except httpx.TimeoutException as e:
            return JSONResponse({"detail": f"Inference backend {name} timed out", "error": type(e).__name__}, status_code=504)
        if up.status_code == 404 and retry_404 and i + 1 < len(order):
            await up.aclose()
            up = None
            continue
        break
    if up is None:
        return _offline(request, err, tried)

    if job_id and up.status_code < 400:
        _owner[job_id] = name
    if new_work and up.status_code in (200, 201):  # 200: held-out Run reused a finished job
        return await _small(up, name, tag=True, inject=False)
    if request.method == "GET" and job_id and re.fullmatch(r"/infer/api/jobs/[^/]+", p):
        return await _small(up, name, tag=True, inject=False)
    if is_page and "text/html" in up.headers.get("content-type", ""):
        return await _small(up, name, tag=False, inject=True)
    return _passthrough(up)
