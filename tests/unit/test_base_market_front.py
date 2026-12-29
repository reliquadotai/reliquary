"""The base market's front processes, run for real before a core: a FastAPI app on a Unix socket, its fronts on a port."""
import asyncio
import contextlib
import json
import os
import signal
import threading
import time
import types

import httpx
import pytest
import uvicorn

from reliquary.base_market import front as fr
from reliquary.base_market.front import (
    ADMIT_PATH, CHECKED_HEADER, CHECKS, REQUESTS, REVEAL, Answers, FrontPool, Kept, fronts_from_env)
from reliquary.base_market.runtime import CHECKED, build_base_app
from reliquary.models.registry import family_by_id
from reliquary.moe.reveals import RevealBook
from reliquary.moe.routing import encode_routing, routing_sha256, routing_shape
from reliquary.tinker_market.jobs import JobBoard
from reliquary.tinker_market.store import Commitment

BASE = "qwen4-35b-a3b"
SHAPE = routing_shape(family_by_id(BASE))
VALIDATOR = "5Validator"


def _keypair(seed="//Miner"):
    bt = pytest.importorskip("bittensor_wallet")
    return bt.Keypair.create_from_uri(seed)


def _signed(key, path, build, **fields):
    body = {"miner_hotkey": key.ss58_address, "at": int(time.time())} | fields
    kw = {k: v for k, v in body.items() if k != "miner_hotkey"}
    binding = build(hotkey=key.ss58_address, validator_hotkey=VALIDATOR, path=path, **kw)
    return body | {"signature": key.sign(binding).hex()}


class Market:
    """What ``build_base_app`` reads of a market, on a real board and reveal book."""

    def __init__(self, tmp_path):
        self.outcomes, self.views, self.admits, self.banned = [], 0, [], set()
        self.board = JobBoard(vocab_size=100, lease_s=30)
        self.contacts = []
        self.board.note_contact = lambda miner, now=None, **kw: self.contacts.append(miner)
        self.reveals = RevealBook(tmp_path / "routing.sqlite3", base=BASE, shape=SHAPE, deadline_s=600.0,
                                  on_outcome=lambda *a: self.outcomes.append(a))
        self.orders, self.detached, self._finish_task = {}, {}, None
        self.sessions = self.registered = self.audit = self.on_routing_stats = None
        self.saved = False

    def note_alive(self):
        return 0.0

    async def run_forever(self):
        await asyncio.sleep(3600)

    def known(self, order):
        return True

    async def gateway_auth(self, token):
        return token == "tok"

    async def admit(self, hotkey):
        self.admits.append(hotkey)
        return "banned" if hotkey in self.banned else True

    async def on_verdicts(self, rows):
        return {}

    def config(self):
        return {}

    def view(self):
        self.views += 1
        return {"kind": "tinker", "checked": CHECKED.get()}

    def signals(self):
        return {"at": time.time()}

    def job_status(self, job_id):
        return None

    def current(self):
        return None

    def save(self):
        self.saved = True

    def close(self):
        self.reveals.close()


@contextlib.contextmanager
def _served(market, *, count=2, verify=True):
    book = market.reveals
    fronts = FrontPool(count, host="127.0.0.1", port=0, validator_hotkey=VALIDATOR, verify=verify,
                       book=(str(book.path), book.base, book.deadline_s))
    app = build_base_app(market, validator_hotkey=VALIDATOR, verify=verify, fronts=fronts)

    @app.api_route("/echo/{rest:path}", methods=["GET", "POST", "DELETE"])
    async def echo(request: fr_request):
        return {"method": request.method, "query": str(request.url.query), "body": (await request.body()).decode(),
                "headers": {k: v for k, v in request.headers.items() if k != CHECKED_HEADER},
                "checked": CHECKED.get()}

    server = uvicorn.Server(uvicorn.Config(app, uds=fronts.core, log_level="error", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    until = time.monotonic() + 30
    while not server.started and time.monotonic() < until:
        time.sleep(0.02)
    port = fronts._socket.getsockname()[1]
    client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20)
    try:
        while True:                                       # a front is importing: the port is held, nobody accepts yet
            try:
                if client.get("/rl/market").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert time.monotonic() < until, "no front answered"
        yield types.SimpleNamespace(client=client, fronts=fronts, server=server, thread=thread)
    finally:
        client.close()
        server.should_exit = True
        thread.join(20)
        assert not thread.is_alive()


from starlette.requests import Request as fr_request  # noqa: E402


def test_a_reveal_never_reaches_the_core_which_counts_it(tmp_path):
    from reliquary.tinker_market import signing

    key, other, market = _keypair(), _keypair("//Other"), Market(tmp_path)
    rows = 4
    canon = bytes(list(range(SHAPE.top_k)) * (rows * SHAPE.layers))
    ask = _signed(key, "/tinker/routing-requests", signing.build_requests_binding)
    for k in range(2):
        market.reveals.request("j1", k, Commitment(key.ss58_address, routing_sha256(canon), 2, 3, 0.0))
    with _served(market) as s:
        def reveal(who, index, text):
            return s.client.post(REVEAL, json=_signed(who, "/tinker/routing", signing.build_reveal_binding,
                                                      job_id="j1", index=index, routing=text))

        assert s.client.post(REQUESTS, json=ask).json() == {
            "requests": [{"job_id": "j1", "index": 0}, {"job_id": "j1", "index": 1}]}
        assert reveal(other, 0, encode_routing(canon)).status_code == 403
        assert reveal(key, 7, "x").status_code == 404
        assert reveal(key, 0, encode_routing(canon)).json() == {"ok": True}
        bad = reveal(key, 1, "junk")
        assert (bad.status_code, bad.json()) == (409, {"ok": False, "error": "invalid"})
        forged = _signed(key, "/tinker/routing", signing.build_reveal_binding, job_id="j1", index=0, routing="x")
        assert s.client.post(REVEAL, json=forged | {"index": 1}).json() == {"error": "bad signature"}
        assert s.client.post(REQUESTS, json=ask | {"at": 5}).json() == {"error": "stale or missing 'at'"}
        assert s.client.post(REQUESTS, json=[1]).status_code == 400
        assert market.reveals.routing("j1", 0) == canon and market.outcomes == []
        market.reveals.sweep()
        assert market.outcomes == [(key.ss58_address, "revealed", "j1/0"), (key.ss58_address, "invalid", "j1/1")]
        assert set(market.admits) == {key.ss58_address, other.ss58_address} and len(market.admits) <= 4
        assert key.ss58_address in market.contacts
    assert market.saved


def test_a_banned_miner_reveals_nothing(tmp_path):
    from reliquary.tinker_market import signing

    key, market = _keypair(), Market(tmp_path)
    market.banned.add(key.ss58_address)
    with _served(market, count=1) as s:
        got = s.client.post(REQUESTS, json=_signed(key, "/tinker/routing-requests", signing.build_requests_binding))
        assert (got.status_code, got.json()) == (403, {"error": "hotkey not admitted: banned"})
        assert market.contacts == []


def test_the_core_trusts_only_what_a_front_checked(tmp_path):
    from reliquary.tinker_market import signing

    key, market = _keypair(), Market(tmp_path)
    with _served(market, count=1) as s:
        good = _signed(key, "/tinker/lease", signing.build_lease_binding, max_jobs=1, adapters_held=[])
        assert s.client.post("/rl/tinker/lease", json=good).json() == {"jobs": []}
        bad = good | {"signature": "00" * 64}
        assert s.client.post("/rl/tinker/lease", json=bad).status_code == 401
        # The header is a front's alone, and a path written otherwise is still checked by the core.
        for headers in ({CHECKED_HEADER: "x"}, {CHECKED_HEADER: s.fronts.secret}):
            assert s.client.post("/rl/tinker/lease?a=1", json=bad, headers=headers).status_code == 401
            assert s.client.get("/echo/a", headers=headers).json()["checked"] is False
            assert s.client.post(ADMIT_PATH, json={"hotkey": "5A"}, headers=headers).status_code == 404
        for path in ("/rl/x/../tinker/lease", "/rl/tinker/%6cease", "//rl/tinker/lease", "/rl/tinker/lease/"):
            status = _raw_post(s, path, json.dumps(bad).encode())
            assert status in (307, 401, 404), (path, status)


def _raw_post(s, path, body) -> int:
    """The path as written: a client library would tidy it."""
    import socket

    with socket.create_connection(("127.0.0.1", s.client.base_url.port), timeout=10) as c:
        c.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}"
                  "\r\nConnection: close\r\n\r\n".encode() + body)
        return int(c.makefile("rb").readline().split()[1])


def test_every_signed_route_of_the_core_is_checked_as_the_core_does():
    """A miner route the front does not know is checked by the core; one it knows is bound to the same path."""
    import inspect
    import re

    from reliquary.tinker_market import routes

    text = inspect.getsource(routes)
    signed = re.findall(r'miner_error\(body, "([^"]+)"', text)
    assert sorted(bound for bound, _ in CHECKS.values()) == sorted(signed)
    assert all(path == "/rl" + bound for path, (bound, _) in CHECKS.items())
    assert fr.CLOCK_SKEW_S == routes.CLOCK_SKEW_S


def test_the_rest_goes_to_the_core_as_it_came(tmp_path):
    market = Market(tmp_path)
    with _served(market) as s:
        got = s.client.post("/echo/a?x=1&y=%2F", content=b"\x7b}", headers={
            "authorization": "Bearer tok", "x-forwarded-prefix": "/rl/o1", "content-type": "text/weird"}).json()
        assert (got["method"], got["query"], got["body"]) == ("POST", "x=1&y=%2F", "{}")
        assert got["headers"]["authorization"] == "Bearer tok" and got["headers"]["x-forwarded-prefix"] == "/rl/o1"
        assert got["headers"]["content-type"] == "text/weird"
        assert s.client.delete("/echo/a").json()["method"] == "DELETE"
        assert s.client.get("/rl/none").status_code == 404
        assert s.client.get("/corpus/jobs/j/status").json() == {"detail": "corpus_job_not_served"}
        big = b"z" * (3 << 20)                            # past aiohttp's default bound
        assert len(s.client.post("/echo/a", content=big).json()["body"]) == len(big)
        before = market.views
        for _ in range(40):
            assert s.client.get("/rl/auction").json()["kind"] == "tinker"
        assert market.views - before <= 8


def test_a_front_that_dies_is_started_again_and_all_end_with_the_market(tmp_path, monkeypatch):
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "core-only")
    market = Market(tmp_path)
    with _served(market) as s:
        environ = open(f"/proc/{s.fronts._procs[0].pid}/environ").read()
        assert "PATH=" in environ and "core-only" not in environ
        first = [p.pid for p in s.fronts._procs]
        os.kill(first[0], signal.SIGKILL)
        until, answered = time.monotonic() + 15, 0
        while s.fronts._procs[0].pid == first[0] and time.monotonic() < until:
            with contextlib.suppress(httpx.ReadError, httpx.RemoteProtocolError):    # one the dead front held
                answered += httpx.get(s.client.base_url.join("/rl/market"), timeout=5).status_code == 200
            time.sleep(0.05)
        assert answered, "the other front goes on"
        assert s.fronts._procs[0].pid != first[0] and s.fronts._procs[1].pid == first[1]
        procs, port = list(s.fronts._procs), s.client.base_url.port
    assert all(p.returncode is not None for p in procs) and not s.fronts.dir.exists()
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{port}/rl/market")


def test_answers_are_read_once_and_given_while_read_again():
    async def run():
        clock, reads, gate = [0.0], [], asyncio.Event()
        answers = Answers(Kept(1.0, 10.0, most=2), clock=lambda: clock[0])

        async def read():
            reads.append(clock[0])
            await gate.wait()
            return len(reads)

        gate.set()
        assert await asyncio.gather(*(answers.get("a", read) for _ in range(5))) == [1] * 5 and len(reads) == 1
        clock[0] = 5.0
        gate.clear()
        assert await asyncio.wait_for(answers.get("a", read), 1) == 1, "the old one, a slow core or not"
        gate.set()
        await asyncio.sleep(0.01)
        assert await answers.get("a", read) == 2

        async def broken():
            raise OSError("core gone")

        clock[0] = 7.0
        assert await answers.get("a", broken) == 2
        clock[0] = 60.0
        with pytest.raises(OSError):
            await answers.get("a", broken)
        assert await answers.get("b", read, keep=lambda a: False) and "b" not in answers._held
        for key in "cde":
            await answers.get(key, read)
        assert len(answers._held) == 2

    asyncio.run(run())


def test_the_number_of_fronts():
    assert (fronts_from_env({}), fronts_from_env({fr.FRONTS_ENV: "0"}), fronts_from_env({fr.FRONTS_ENV: "5"})) == (3, 0, 5)
    with pytest.raises(ValueError):
        fronts_from_env({fr.FRONTS_ENV: "99"})
