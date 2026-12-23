"""The RL front: the one process on the validator's public port. It routes miners (and trainer pods) to the RL
controller of each task, which listens on a local port (the supervisor's map file names them).

* ``/rl/<task>/<rest>``  ->  ``http://127.0.0.1:<port>/rl/<rest>`` of that task's controller;
* ``/rl/<rest>`` and every non-``/rl`` path  ->  the default task's controller (503 while it restarts);
* ``/rl/internal/audit/*`` and ``/rl/internal/market``  ->  the base market named by ``X-Reliquary-Base``:
  ``model@revision``, or a model alone when one revision of it runs (409 ``base_ambiguous`` when several do); no
  header: the only one when there is one. A dot, empty or encoded-slash segment there is refused;
* ``GET /rl/tasks``  ->  the live tasks with their auction views and models (miners pick a task from it);
* ``GET /corpus/jobs/<job>/status``  ->  the base market serving that client job (the first to answer 200), else
  404 ``corpus_job_not_served`` (the host's proxy asks the order control first).

Trainer paths (``/rl/<task>/trainer/*``) cross the front only over HTTPS (the request's scheme: the host's TLS
terminator's ``X-Forwarded-Proto``, believed only from the addresses ``behind_terminator`` trusts) unless
``allow_plain_trainer``. The bare ``/rl/trainer/*`` is never proxied. The front
adds no rate limit: lease and trainer traffic are the controller's to judge.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.background import BackgroundTask

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 64 * 1024 * 1024
AUCTION_TIMEOUT_S = 2.0
STALE_VIEW_S = 300.0     # a busy market (its view timed out) stays listed this long on its last view
DRAW_FLOOR = 0.9
STATUS_TIMEOUT_S = 10.0
_JOB_STATUS = re.compile(r"/corpus/jobs/[A-Za-z0-9][A-Za-z0-9_-]{0,127}/status")
# A Tinker market holds one long-poll per sample call: a customer's RL step is thousands at once.
POOL_TIMEOUT_S = 30.0
MAX_TASK_CONNECTIONS = 4096
_HOP_BY_HOP = {"x-forwarded-prefix", "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
               "transfer-encoding", "upgrade", "host"}


class _BodyTooLarge(Exception):
    pass


def _base_of(bases: dict, want: str) -> tuple[dict | None, str]:
    """The relay's target among the supervisor's ``bases`` (keyed ``model@revision``) for the header ``want``."""
    if not want:
        return (next(iter(bases.values())), "") if len(bases) == 1 else (None, "base_unknown")
    if want in bases:
        return bases[want], ""
    same = [v for k, v in bases.items() if (v.get("model") or k.rpartition("@")[0] or k) == want]
    if len(same) == 1:
        return same[0], ""
    return None, "base_ambiguous" if same else "base_unknown"


def _traversal(request: Request, path: str) -> bool:
    """A dot or empty segment, or an encoded slash, dot or backslash, in a relayed path."""
    raw = request.scope.get("raw_path", b"").decode("latin-1").lower()
    segments = path.split("/")[1:]
    return (any(s in ("", ".", "..") for s in segments) or "%2f" in raw or "%2e" in raw or "%5c" in raw
            or "\\" in path)


def _refuse(status: int, error: str) -> JSONResponse:
    return JSONResponse({"error": error}, status_code=status, headers={"Cache-Control": "no-store"})


class _TaskMap:
    """The supervisor's map file, re-read when it changes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._stamp: tuple[int, int] | None = None
        self._value: dict[str, Any] = {"default": None, "tasks": {}, "bases": {}, "retired": {}}

    def get(self) -> dict[str, Any]:
        try:
            stat = self.path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp != self._stamp:
                raw = json.loads(self.path.read_text())
                tasks = {str(t): v for t, v in (raw.get("tasks") or {}).items() if int(v["port"]) > 0}
                default = raw.get("default")
                bases = {str(b): v for b, v in (raw.get("bases") or {}).items() if int(v["port"]) > 0}
                retired = {str(t): v for t, v in (raw.get("retired") or {}).items() if int(v["port"]) > 0}
                self._value = {"default": str(default) if default is not None else None, "tasks": tasks,
                               "bases": bases, "retired": retired}
                self._stamp = stamp
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning("rl front: task map %s unreadable; keeping the last one", self.path)
        return self._value


def _task_client(port: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=5.0, pool=POOL_TIMEOUT_S),
                             limits=httpx.Limits(max_connections=MAX_TASK_CONNECTIONS, max_keepalive_connections=256))


def build_front_app(map_path: Path, *, client_factory: Callable[[int], httpx.AsyncClient] = _task_client,
                    allow_plain_trainer: bool = False, max_body: int = MAX_BODY_BYTES) -> Starlette:
    """One httpx client (so one connection pool) per task port: a hung task cannot use up the connections the
    others need. The trainer TLS gate reads the request's scheme (serve it through ``behind_terminator``)."""
    tasks_map = _TaskMap(map_path)
    clients: dict[int, httpx.AsyncClient] = {}
    last_views: dict[str, tuple[float, dict]] = {}   # task -> (when, its last listed view)

    def client_for(port: int) -> httpx.AsyncClient:
        if port not in clients:
            clients[port] = client_factory(port)
        return clients[port]

    def upstream_url(port: int, path: str, query: str) -> str:
        return f"http://127.0.0.1:{port}{path}" + (f"?{query}" if query else "")

    async def proxy(request: Request, port: int, path: str, prefix: str | None) -> Response:
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_body:
            return _refuse(413, "body_too_large")
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP]
        if prefix is not None:
            headers.append(("x-forwarded-prefix", prefix))
        http = client_for(port)
        has_body = request.method not in ("GET", "HEAD", "OPTIONS") and (
            declared not in (None, "0") or "transfer-encoding" in request.headers)

        async def body() -> AsyncIterator[bytes]:
            seen = 0
            async for chunk in request.stream():
                seen += len(chunk)
                if seen > max_body:
                    raise _BodyTooLarge
                yield chunk

        upstream_request = http.build_request(request.method, upstream_url(port, path, request.url.query),
                                              headers=headers, content=body() if has_body else None)
        try:
            upstream = await http.send(upstream_request, stream=True)
        except _BodyTooLarge:
            return _refuse(413, "body_too_large")
        except httpx.ConnectError:
            return _refuse(503, "task_down")
        except httpx.PoolTimeout:
            return _refuse(503, "task_busy")
        except httpx.TimeoutException:
            return _refuse(504, "task_timeout")
        except httpx.HTTPError as exc:
            if isinstance(exc.__cause__, _BodyTooLarge):
                return _refuse(413, "body_too_large")
            logger.warning("rl front: upstream error %s", type(exc).__name__)
            return _refuse(502, "task_error")
        out = [(k, v) for k, v in upstream.headers.multi_items() if k.lower() not in _HOP_BY_HOP]

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_raw():   # raw: a gzip body stays gzip
                    yield chunk
            finally:
                await upstream.aclose()

        response = StreamingResponse(chunks(), status_code=upstream.status_code,
                                     background=BackgroundTask(upstream.aclose))
        response.raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in out]
        return response

    async def task_view(task_id: str, port: int, model: Any = None) -> dict | None:
        view = await auction_view(task_id, port)
        if view is not None:
            view["model"] = model if isinstance(model, dict) else None
        return view

    async def auction_view(task_id: str, port: int) -> dict | None:
        """The task's listed view; a slow answer reuses its last one (``STALE_VIEW_S``): miners follow the list,
        and a market missing from it for a moment would lose their leases."""
        try:
            r = await asyncio.wait_for(client_for(port).get(upstream_url(port, "/rl/auction", ""),
                                                            timeout=AUCTION_TIMEOUT_S), AUCTION_TIMEOUT_S)
            if r.status_code != 200:   # live, but no auction view (not auctioned)
                return {"task_id": task_id, "environments": {}, "auction": None, "draw_floor": DRAW_FLOOR}
            view = r.json()
            envs = {env: v.get("share") for env, v in (view.get("environments") or {}).items()}
            listed = {"task_id": task_id, "environments": envs, "auction": view, "draw_floor": DRAW_FLOOR}
            last_views[task_id] = (time.monotonic(), listed)
            return listed
        except (httpx.TimeoutException, asyncio.TimeoutError):
            seen = last_views.get(task_id)
            if seen is not None and time.monotonic() - seen[0] <= STALE_VIEW_S:
                return json.loads(json.dumps(seen[1]))
            return None
        except (httpx.HTTPError, ValueError, AttributeError):
            last_views.pop(task_id, None)
            return None

    async def tasks(request: Request) -> Response:
        listed = tasks_map.get()["tasks"]
        views = await asyncio.gather(*(task_view(t, int(v["port"]), v.get("model")) for t, v in listed.items()))
        return JSONResponse([v for v in views if v is not None], headers={"Cache-Control": "no-store"})

    async def job_status(path: str, bases: dict) -> Response:
        """A client job's status from the base market that serves it."""
        for base in bases.values():
            port = int(base["port"])
            try:
                r = await client_for(port).get(upstream_url(port, path, ""), timeout=STATUS_TIMEOUT_S)
            except httpx.HTTPError:
                continue
            if r.status_code == 200:
                return Response(r.content, media_type="application/json", headers={"Cache-Control": "no-store"})
        return JSONResponse({"detail": "corpus_job_not_served"}, status_code=404, headers={"Cache-Control": "no-store"})

    async def route(request: Request) -> Response:
        path = request.url.path
        current = tasks_map.get()
        if request.method == "GET" and _JOB_STATUS.fullmatch(path):
            return await job_status(path, current["bases"])
        if path.startswith("/rl/internal/audit/") or path == "/rl/internal/market":
            # A base market's audit and market routes: the base is named by X-Reliquary-Base.
            if _traversal(request, path):
                return _refuse(404, "not_found")
            bases = current["bases"]
            hit, why = _base_of(bases, request.headers.get("x-reliquary-base", "").strip())
            if hit is None:
                return _refuse(404 if not bases else 409, why)
            return await proxy(request, int(hit["port"]), path.replace("/rl/internal/market", "/rl/market"), None)
        segments = path.split("/")   # "", "rl", <task>, ...
        if segments[1:2] == ["rl"] and "" in segments[2:-1]:
            return _refuse(404, "not_found")
        if path == "/rl/tasks" and request.method == "GET":
            return await tasks(request)
        if len(segments) > 3 and segments[1] == "rl" and segments[2] in current["tasks"]:
            task, rest = segments[2], "/rl/" + "/".join(segments[3:])
            prefix = f"/rl/{task}"
            if segments[3] == "trainer":
                if not allow_plain_trainer and request.url.scheme != "https":
                    return _refuse(403, "trainer_needs_tls")
        elif len(segments) > 3 and segments[1] == "rl" and segments[2] in current["retired"]:
            # A retired market order: its miners still deliver what they leased through this address.
            if segments[3] == "trainer":
                return _refuse(404, "not_found")
            port = int(current["retired"][segments[2]]["port"])
            return await proxy(request, port, "/rl/" + "/".join(segments[3:]), f"/rl/{segments[2]}")
        else:
            if segments[1:3] == ["rl", "trainer"]:
                return _refuse(404, "not_found")
            task, rest, prefix = current["default"], path, None
            if task is None:
                return _refuse(404, "task_unknown")
            if task not in current["tasks"]:
                return _refuse(503, "task_down")          # the default is restarting
        return await proxy(request, int(current["tasks"][task]["port"]), rest, prefix)

    methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
    return Starlette(routes=[Route("/{rest:path}", route, methods=methods)])


def behind_terminator(front, trusted: str | list[str] = "127.0.0.1"):
    """``front`` as served: the scheme and client address come from ``X-Forwarded-*`` only on connections from
    ``trusted`` (the host's TLS terminator), never from anyone else."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    return ProxyHeadersMiddleware(front, trusted_hosts=trusted)


__all__ = ["DRAW_FLOOR", "MAX_BODY_BYTES", "behind_terminator", "build_front_app"]
