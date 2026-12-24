"""The RL front: one public app routing to a controller per RL task (stub controllers over ASGI)."""
from __future__ import annotations

import asyncio
import gzip
import json

import pytest

httpx = pytest.importorskip("httpx")

from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse, Response  # noqa: E402
from starlette.routing import Route  # noqa: E402

from reliquary.validator.rl_front import build_front_app  # noqa: E402


def controller(name: str, shares: dict[str, float]) -> Starlette:
    async def echo(request: Request) -> JSONResponse:
        body = await request.body()
        return JSONResponse({"prefix": request.headers.get("x-forwarded-prefix"), "task": name, "path": request.url.path, "method": request.method,
                             "query": request.url.query, "body": body.decode(),
                             "x": request.headers.get("x-test")})

    async def auction(request: Request) -> JSONResponse:
        return JSONResponse({"lag_target": 3, "environments": {e: {"share": s} for e, s in shares.items()}})

    async def zipped(request: Request) -> Response:
        return Response(gzip.compress(b'{"z":1}'), media_type="application/json",
                        headers={"Content-Encoding": "gzip"})

    return Starlette(routes=[Route("/rl/auction", auction), Route("/rl/zipped", zipped),
                             Route("/rl/{rest:path}", echo, methods=["GET", "POST"]),
                             Route("/{rest:path}", echo, methods=["GET", "POST"])])


class Stack:
    def __init__(self, tmp_path, tasks, default="a", **front_kwargs):
        self.apps = {8001: controller("a", {"math": 0.5, "code": 0.5}), 8002: controller("b", {"if": 1.0})}
        self.down = set()
        spec = {"default": default, "tasks": {t: {"port": p, "run": f"run-{t}"} for t, p in tasks.items()}}
        self.map = tmp_path / "map.json"
        self.map.write_text(json.dumps(spec))

        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError

        class Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(inner, request):
                port = request.url.port
                if port in self.down or port not in self.apps:
                    raise httpx.ConnectError("refused", request=request)
                assert request.url.host == "127.0.0.1"
                return await httpx.ASGITransport(app=self.apps[port]).handle_async_request(request)

        self.hung = set()
        self.closed = 0

        class Hang(httpx.AsyncBaseTransport):
            async def handle_async_request(inner, request):
                await asyncio.Event().wait()

        self.transports = {}

        def factory(port):
            return httpx.AsyncClient(transport=Hang() if port in self.hung else Transport())

        self.front = build_front_app(self.map, client_factory=factory, **front_kwargs)

    def client(self):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.front), base_url="http://front")


@pytest.fixture
def stack(tmp_path):
    return Stack(tmp_path, {"a": 8001, "b": 8002})


async def test_a_task_path_reaches_its_controller(stack):
    async with stack.client() as c:
        r = await c.post("/rl/b/lease/request?x=1", content=b"hello", headers={"x-test": "t"})
    assert r.status_code == 200
    assert r.json() == {"prefix": "/rl/b", "task": "b", "path": "/rl/lease/request", "method": "POST", "query": "x=1",
                        "body": "hello", "x": "t"}


async def test_a_bare_path_reaches_the_default_task(stack):
    async with stack.client() as c:
        rl = await c.get("/rl/state")
        other = await c.get("/state")
    assert rl.json()["prefix"] is None
    assert rl.json()["task"] == "a" and rl.json()["path"] == "/rl/state"
    assert other.json()["task"] == "a" and other.json()["path"] == "/state"


async def test_a_down_task_answers_503_and_others_still_work(stack):
    stack.down.add(8002)
    async with stack.client() as c:
        down = await c.get("/rl/b/state")
        up = await c.get("/rl/a/state")
    assert down.status_code == 503 and down.json()["error"] == "task_down"
    assert up.status_code == 200 and up.json()["task"] == "a"


async def test_bare_paths_answer_503_while_the_default_task_is_not_mapped(tmp_path):
    s = Stack(tmp_path, {"b": 8002}, default="a")
    async with s.client() as c:
        r = await c.get("/rl/state")
    assert r.status_code == 503 and r.json()["error"] == "task_down"


async def test_an_unknown_task_answers_404_and_without_a_default_bare_paths_do(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default=None)
    async with s.client() as c:
        # "ghost" is not a task: the whole path is a bare one, and there is no default
        assert (await c.get("/rl/ghost/trainer/x")).status_code == 404
        assert (await c.get("/rl/state")).status_code == 404
        assert (await c.get("/state")).status_code == 404


async def test_tasks_lists_live_tasks_with_their_auction(stack):
    async with stack.client() as c:
        both = (await c.get("/rl/tasks")).json()
        stack.down.add(8002)
        live = (await c.get("/rl/tasks")).json()
    assert {t["task_id"] for t in both} == {"a", "b"}
    a = next(t for t in both if t["task_id"] == "a")
    assert a["environments"] == {"math": 0.5, "code": 0.5} and a["draw_floor"] == 0.9
    assert a["auction"]["lag_target"] == 3
    assert [t["task_id"] for t in live] == ["a"]


async def test_gzip_passes_through_untouched(stack):
    async with stack.client() as c:
        r = await c.get("/rl/a/zipped")
    assert r.headers["content-encoding"] == "gzip" and r.json() == {"z": 1}


async def two_chunks():
    for _ in range(2):
        yield b"x" * 6


async def test_a_body_over_the_limit_is_refused(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, max_body=10)
    async with s.client() as c:
        declared = await c.post("/rl/a/x", content=b"x" * 11)
        streamed = await c.post("/rl/a/x", content=two_chunks())
        fine = await c.post("/rl/a/x", content=b"x" * 10)
    assert declared.status_code == 413 and streamed.status_code == 413 and fine.status_code == 200


def _from(app, host):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(host, 40000)), base_url="http://front")


async def test_trainer_paths_need_tls_unless_allowed(tmp_path):
    from reliquary.validator.rl_front import behind_terminator

    s = Stack(tmp_path, {"a": 8001})
    https = {"X-Forwarded-Proto": "https"}
    served = behind_terminator(s.front, "127.0.0.1")
    async with _from(served, "127.0.0.1") as c:                   # through the host's terminator
        plain = await c.get("/rl/a/trainer/step")
        tls = await c.get("/rl/a/trainer/step", headers=https)
        http = await c.get("/rl/a/trainer/step", headers={"X-Forwarded-Proto": "http"})
        bare = await c.get("/rl/trainer/step", headers=https)
    assert plain.status_code == 403 and plain.json()["error"] == "trainer_needs_tls"
    assert http.status_code == 403
    assert tls.status_code == 200 and tls.json()["path"] == "/rl/trainer/step"
    assert bare.status_code == 404   # operator trainers keep their own loopback listener
    async with _from(served, "203.0.113.9") as c:                 # straight to the port: the header is not believed
        assert (await c.get("/rl/a/trainer/step", headers=https)).status_code == 403
    async with _from(s.front, "127.0.0.1") as c:                  # no terminator trusted at all
        assert (await c.get("/rl/a/trainer/step", headers=https)).status_code == 403
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.front), base_url="https://front") as c:
        assert (await c.get("/rl/a/trainer/step")).status_code == 200

    open_ = Stack(tmp_path, {"a": 8001}, allow_plain_trainer=True)
    async with open_.client() as c:
        assert (await c.get("/rl/a/trainer/step")).status_code == 200
        assert (await c.get("/rl/trainer/step")).status_code == 404


async def test_a_hung_task_does_not_delay_the_others_or_tasks_listing(stack, monkeypatch):
    import reliquary.validator.rl_front as front

    monkeypatch.setattr(front, "AUCTION_TIMEOUT_S", 0.3)
    stack.hung.add(8002)
    async with stack.client() as c:
        stuck = asyncio.create_task(c.get("/rl/b/state"))
        await asyncio.sleep(0.05)
        ok = await asyncio.wait_for(c.get("/rl/a/state"), 1.0)
        listed = await asyncio.wait_for(c.get("/rl/tasks"), 2.0)
        stuck.cancel()
    assert ok.status_code == 200
    assert [t["task_id"] for t in listed.json()] == ["a"]


async def test_a_pool_timeout_answers_503_task_busy(tmp_path):
    s = Stack(tmp_path, {"a": 8001})

    class Busy(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise httpx.PoolTimeout("busy", request=request)

    s.front = build_front_app(s.map, client_factory=lambda port: httpx.AsyncClient(transport=Busy()))
    async with s.client() as c:
        r = await c.get("/rl/a/state")
    assert r.status_code == 503 and r.json()["error"] == "task_busy"


async def test_the_upstream_is_closed_after_the_response(tmp_path):
    s = Stack(tmp_path, {"a": 8001})
    closed = []

    class Tracked(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"{}"

        async def aclose(self):
            closed.append(1)

    class T(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return httpx.Response(200, stream=Tracked())

    s.front = build_front_app(s.map, client_factory=lambda port: httpx.AsyncClient(transport=T()))
    async with s.client() as c:
        assert (await c.get("/rl/a/state")).status_code == 200
    assert closed


async def test_a_live_task_without_an_auction_is_listed_with_null(tmp_path):
    s = Stack(tmp_path, {"a": 8001})

    class Plain(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return httpx.Response(409, json={"error": "not_auctioned"})

    s.front = build_front_app(s.map, client_factory=lambda port: httpx.AsyncClient(transport=Plain()))
    async with s.client() as c:
        listed = (await c.get("/rl/tasks")).json()
    assert listed == [{"task_id": "a", "environments": {}, "auction": None, "draw_floor": 0.9, "model": None}]


async def test_empty_segments_under_rl_are_refused(stack):
    async with stack.client() as c:
        for path in ("/rl//trainer/x", "/rl/a//trainer/x", "/rl/a//state"):
            r = await c.get(path, headers={"X-Forwarded-Proto": "https"})
            assert r.status_code == 404, path


async def test_tasks_name_each_tasks_model_from_the_map(tmp_path):
    s = Stack(tmp_path, {"a": 8001, "b": 8002})
    spec = json.loads(s.map.read_text())
    spec["tasks"]["a"]["model"] = {"id": "Qwen/Qwen3.5-4B", "revision": "r1"}
    s.map.write_text(json.dumps(spec))
    async with s.client() as c:
        listed = {t["task_id"]: t for t in (await c.get("/rl/tasks")).json()}
    assert listed["a"]["model"] == {"id": "Qwen/Qwen3.5-4B", "revision": "r1"} and listed["b"]["model"] is None


def _with_bases(s, bases):
    spec = json.loads(s.map.read_text())
    spec["bases"] = bases
    s.map.write_text(json.dumps(spec))


async def test_audit_paths_go_to_the_base_named_by_the_header(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default="a")
    _with_bases(s, {"M1": {"port": 8002, "revision": "r"}, "M2": {"port": 8001, "revision": "r"}})
    async with s.client() as c:
        r = await c.post("/rl/internal/audit/claim", json={}, headers={"X-Reliquary-Base": "M1"})
        assert r.json()["task"] == "b" and r.json()["path"] == "/rl/internal/audit/claim"
        assert (await c.post("/rl/internal/audit/claim", json={}, headers={"X-Reliquary-Base": "M2"})).json()["task"] == "a"
        assert (await c.post("/rl/internal/audit/claim", json={}, headers={"X-Reliquary-Base": "nope"})).status_code == 409


async def test_a_single_base_needs_no_header_and_market_path_is_rewritten(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default="a")
    _with_bases(s, {"M1": {"port": 8002, "revision": "r"}})
    async with s.client() as c:
        assert (await c.post("/rl/internal/audit/x/result", json={})).json()["task"] == "b"
        r = await c.get("/rl/internal/market")
        assert r.json()["task"] == "b" and r.json()["path"] == "/rl/market"


async def test_two_bases_without_header_answer_409_and_none_answers_404(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default="a")
    async with s.client() as c:
        r = await c.post("/rl/internal/audit/claim", json={})
        assert r.status_code == 404 and r.json() == {"error": "base_unknown"}
        _with_bases(s, {"M1": {"port": 8002, "revision": "r"}, "M2": {"port": 8001, "revision": "r"}})
        r = await c.post("/rl/internal/audit/claim", json={})
        assert r.status_code == 409 and r.json() == {"error": "base_unknown"}


async def test_base_markets_are_keyed_by_model_at_revision(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default="a")
    _with_bases(s, {"Q4@r1": {"port": 8001, "model": "Q4", "revision": "r1"},
                    "Q4@r2": {"port": 8002, "model": "Q4", "revision": "r2"},
                    "Q9@r1": {"port": 8002, "model": "Q9", "revision": "r1"}})
    async with s.client() as c:
        async def task(base):
            return await c.post("/rl/internal/audit/claim", json={}, headers={"X-Reliquary-Base": base})

        assert (await task("Q4@r1")).json()["task"] == "a" and (await task("Q4@r2")).json()["task"] == "b"
        assert (await task("Q9")).json()["task"] == "b", "a model alone picks its single live revision"
        both = await task("Q4")
        assert both.status_code == 409 and both.json() == {"error": "base_ambiguous"}
        assert (await task("Q4@r3")).status_code == 409


async def test_the_audit_relay_refuses_traversal_segments(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default="a")
    _with_bases(s, {"M1@r": {"port": 8002, "model": "M1", "revision": "r"}})
    async with s.client() as c:
        for path in ("/rl/internal/audit/%2e%2e/%2e%2e/rl/x", "/rl/internal/audit/%2E%2e/claim",
                     "/rl/internal/audit/a%2f..%2fb", "/rl/internal/audit//claim"):
            r = await c.post(path, json={})
            assert r.status_code == 404 and r.json() == {"error": "not_found"}, path
        assert (await c.post("/rl/internal/audit/claim", json={})).json()["task"] == "b"
    from reliquary.validator.rl_front import _traversal

    for path in ("/rl/internal/audit/../../rl/x", "/rl/internal/audit/./claim", "/rl/internal/market/.."):
        assert _traversal(Request({"type": "http", "path": path, "raw_path": path.encode(), "headers": []}), path)
    assert not _traversal(Request({"type": "http", "path": "/rl/internal/audit/claim", "headers": []}),
                          "/rl/internal/audit/claim")


async def test_a_card_started_before_its_market_waits_through_the_fronts_answers(tmp_path, monkeypatch):
    """No base mapped yet (404), the market down behind the front (503): the first heartbeat retries."""
    from reliquary.validator import corpus_audit_executor as mod

    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:                                # the market comes up behind the front
            _with_bases(s, {"M1@r": {"port": 8002, "model": "M1", "revision": "r"}})
            s.down.add(8002)
        if len(waits) == 3:
            s.down.discard(8002)
            s.apps[8002] = beat

    async def heartbeat(request):
        return JSONResponse({"executor_id": "e", "model_id": "M1", "model_revision": "r"})

    beat = Starlette(routes=[Route("/rl/internal/audit/heartbeat", heartbeat, methods=["POST"])])
    s = Stack(tmp_path, {"a": 8001}, default="a")
    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)
    async with s.client() as c:
        ex = mod.AuditExecutor(http=c, executor_id="e", token="t", model_id="M1", model_revision="r",
                               prefix="/rl/internal/audit", base_market=True, load_model=lambda m, r: None)
        answer = await ex._first_heartbeat()
    assert answer["model_id"] == "M1" and len(waits) == 3 and waits == sorted(waits)
    assert max(waits) <= mod.START_RETRY_MAX_SECONDS


async def test_a_job_status_comes_from_the_base_market_that_serves_it(tmp_path):
    s = Stack(tmp_path, {"a": 8001}, default="a")

    async def serves(request: Request) -> JSONResponse:
        job = request.path_params["job"]
        if job != "order-gen-x":
            return JSONResponse({"detail": "corpus_job_not_served"}, status_code=404)
        return JSONResponse({"job_id": job, "state": "open"})

    s.apps[8003] = Starlette(routes=[Route("/corpus/jobs/{job}/status", serves)])
    _with_bases(s, {"M1@r": {"port": 8002, "model": "M1", "revision": "r"},
                    "M2@r": {"port": 8003, "model": "M2", "revision": "r"}})
    s.apps[8002] = Starlette(routes=[Route("/corpus/jobs/{job}/status", lambda r: JSONResponse({}, status_code=404))])
    async with s.client() as c:
        r = await c.get("/corpus/jobs/order-gen-x/status")
        assert r.status_code == 200 and r.json() == {"job_id": "order-gen-x", "state": "open"}
        r = await c.get("/corpus/jobs/order-gen-y/status")
        assert r.status_code == 404 and r.json() == {"detail": "corpus_job_not_served"}
        s.down.add(8003)
        assert (await c.get("/corpus/jobs/order-gen-x/status")).status_code == 404


def _with_retired(s, retired):
    spec = json.loads(s.map.read_text())
    spec["retired"] = retired
    s.map.write_text(json.dumps(spec))


async def test_a_retired_orders_address_still_reaches_its_market_and_is_not_listed(tmp_path):
    s = Stack(tmp_path, {"a": 8001})
    _with_retired(s, {"old": {"port": 8002}})
    async with s.client() as c:
        sent = await c.post("/rl/old/tinker/submit", content=b"{}")
        listed = (await c.get("/rl/tasks")).json()
        trainer = await c.get("/rl/old/trainer/tinker/config")
    assert sent.status_code == 200
    assert sent.json()["task"] == "b" and sent.json()["path"] == "/rl/tinker/submit"
    assert sent.json()["prefix"] == "/rl/old"
    assert [t["task_id"] for t in listed] == ["a"]
    assert trainer.status_code == 404, "a retired order's trainer has nothing left to read"


async def test_a_busy_task_stays_listed_on_its_last_view(stack, monkeypatch):
    import reliquary.validator.rl_front as front

    monkeypatch.setattr(front, "AUCTION_TIMEOUT_S", 0.3)
    async with stack.client() as c:
        first = (await c.get("/rl/tasks")).json()
        async def busy(request):
            await asyncio.Event().wait()

        stack.apps[8002] = Starlette(routes=[Route("/rl/auction", busy)])   # its next view times out
        listed = await asyncio.wait_for(c.get("/rl/tasks"), 2.0)
        monkeypatch.setattr(front, "STALE_VIEW_S", 0.0)
        later = await asyncio.wait_for(c.get("/rl/tasks"), 2.0)
    assert [t["task_id"] for t in listed.json()] == ["a", "b"] and listed.json() == first
    assert [t["task_id"] for t in later.json()] == ["a"], "not past STALE_VIEW_S"
