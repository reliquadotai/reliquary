"""The base market's front: the processes that hold its public port, before the one that decides (the core).

The core (``runtime.BaseMarket``) hands out the work and counts the pay, alone, on one core of the machine: whatever
else it does keeps every miner waiting. So ``FRONTS_ENV`` processes (0: none, the core holds the port itself) share the
port and do what needs none of its state:

* **Signatures.** A miner's request is checked here, then goes to the core with ``CHECKED_HEADER``: a secret of this
  start, so the core still checks whatever comes without it (a path not in ``CHECKS`` as well).
* **Routing reveals** (``POST /rl/tinker/routing`` and ``/routing-requests``). Read, checked and written to the reveal
  book here (``moe.reveals``, one SQLite file every process opens). What each reveal came to waits in the book for the
  core (``RevealBook.report``), which alone counts it. Whether a hotkey is admitted is asked of the core and kept
  ``ADMIT.fresh_s``.
* **Public pages** (``PAGES``). One read of the core a second, whoever asks.

Everything else goes to the core as it came, over a Unix socket in a directory only this user opens. A front that dies
is started again alone; they all die with the core.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from reliquary.tinker_market import signing

logger = logging.getLogger("reliquary.base_market.front")

FRONTS_ENV = "RELIQUARY_BASE_MARKET_FRONTS"
DEFAULT_FRONTS = 3
SECRET_ENV = "RELIQUARY_BASE_MARKET_FRONT_SECRET"      # core -> its fronts only, made at each start
CHECKED_HEADER = "x-reliquary-front"
# What a front keeps of the core's environment: it reads what anyone sends, and needs none of the core's credentials.
FRONT_ENV = ("PATH", "PYTHONPATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TZ", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
ADMIT_PATH = "/internal/front/admit"
CLOCK_SKEW_S = 120
CORE_KEEPALIVE_S, FRONT_KEEPALIVE_S = 75, 20           # a front lets an idle connection go before the core closes it
STOP_S = 5.0
THREADS = 4                                            # a front's, for the signatures and reveals of large requests
RESTART_S = 1.0

_LEASE, _SUBMIT, _ASK = "/rl/tinker/lease", "/rl/tinker/submit", "/rl/tinker/ask"
REQUESTS, REVEAL = "/rl/tinker/routing-requests", "/rl/tinker/routing"
# path -> (the path its signature is bound to, its check): as ``tinker_market.routes`` checks each
CHECKS: dict[str, tuple[str, Callable[..., bool]]] = {
    _LEASE: ("/tinker/lease", signing.verify_lease),
    _SUBMIT: ("/tinker/submit", signing.verify_submit),
    _ASK: ("/tinker/ask", lambda body, **kw: (signing.verify_ask_usd if "micro_usd_per_munits" in body
                                              else signing.verify_ask)(body, **kw)),
    REQUESTS: ("/tinker/routing-requests", signing.verify_requests),
    REVEAL: ("/tinker/routing", signing.verify_reveal),
}
PAGES = re.compile(r"/rl/auction|/rl/market|/rl/tinker/stats|/corpus/jobs/[^/]+/status")
_HOP = frozenset(("connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
                  "transfer-encoding", "upgrade", "content-length", "host", CHECKED_HEADER))


def fronts_from_env(env: Mapping[str, str]) -> int:
    count = int(env.get(FRONTS_ENV, "").strip() or DEFAULT_FRONTS)
    if not 0 <= count <= 32:
        raise ValueError(f"{FRONTS_ENV}: 0 to 32")
    return count


@dataclass(frozen=True)
class Kept:
    """How long an answer is given again: as it is (``fresh_s``), then while a new one is read (``stale_s``)."""
    fresh_s: float
    stale_s: float
    most: int = 4096


PAGE, ADMIT = Kept(1.0, 5.0, 1024), Kept(5.0, 120.0)


class Answers:
    """Answers kept by key: one read at a time for a key, whoever asks. A failed read keeps nothing."""

    def __init__(self, kept: Kept, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.kept, self.clock = kept, clock
        self._held: dict = {}                            # key -> (read at, answer), oldest read first
        self._reads: dict = {}

    async def get(self, key, read: Callable[[], Awaitable], keep: Callable[[object], bool] = lambda answer: True):
        held = self._held.get(key)
        age = None if held is None else self.clock() - held[0]
        if age is not None and age < self.kept.fresh_s:
            return held[1]
        task = self._reads.get(key)
        if task is None:
            task = self._reads[key] = asyncio.create_task(self._read(key, read, keep))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())       # heard, if nobody waits for it
        if age is not None and age < self.kept.stale_s:
            return held[1]
        return await asyncio.shield(task)

    async def _read(self, key, read, keep):
        at = self.clock()
        try:
            answer = await read()
            self._held.pop(key, None)
            if keep(answer):
                self._held[key] = (at, answer)
                while len(self._held) > self.kept.most:
                    self._held.pop(next(iter(self._held)))
            return answer
        finally:
            self._reads.pop(key, None)


def build_front(*, core: str, secret: str, validator_hotkey: str, reveals=None, verify: bool = True,
                now: Callable[[], float] = time.time):
    """The front's aiohttp application. ``core``: the core's Unix socket; ``reveals``: its reveal book, None on a base
    without replay (the core then answers those paths)."""
    import aiohttp
    from aiohttp import web
    from yarl import URL

    state: dict = {}
    pages, admitted = Answers(PAGE), Answers(ADMIT)

    def error(status: int, message: str) -> web.Response:
        return web.json_response({"error": message}, status=status)

    async def ask_core(method: str, path: str, *, headers, body: bytes | None, checked: bool):
        sent = [(k, v) for k, v in headers if k.lower() not in _HOP]
        if checked:
            sent.append((CHECKED_HEADER, secret))
        async with state["session"].request(method, URL("http://core" + path, encoded=True), headers=sent, data=body,
                                            allow_redirects=False) as answer:
            got = [(k, v) for k, v in answer.headers.items() if k.lower() not in _HOP]
            return answer.status, got, await answer.read()

    async def admit(hotkey: str):
        async def read():
            status, _, raw = await ask_core("POST", ADMIT_PATH, headers=[("content-type", "application/json")],
                                            body=json.dumps({"hotkey": hotkey}).encode(), checked=True)
            if status != 200:
                raise aiohttp.ClientError(f"core answered {status}")
            return json.loads(raw)["admitted"]
        return await admitted.get(hotkey, read)

    def refused(body, path: str) -> web.Response | None:
        """As ``routes.build_router``'s ``miner_error``, up to the admission."""
        hotkey = body.get("miner_hotkey")
        if not isinstance(hotkey, str) or not hotkey:
            return error(400, "miner_hotkey required")
        at = body.get("at")
        if type(at) is not int or abs(now() - at) > CLOCK_SKEW_S:
            return error(401, "stale or missing 'at'")
        bound, check = CHECKS[path]
        if verify and not check(body, validator_hotkey=validator_hotkey, path=bound):
            return error(401, "bad signature")
        return None

    async def reveal(body: dict, path: str) -> web.Response:
        verdict = await admit(body["miner_hotkey"])
        if verdict is not True:
            return error(403, f"hotkey not admitted: {verdict or 'refused'}")
        if path == REQUESTS:
            found = await asyncio.to_thread(reveals.open_for, body["miner_hotkey"])
            return web.json_response({"requests": [{"job_id": j, "index": i} for j, i in found]})
        job_id, index, text = body.get("job_id"), body.get("index"), body.get("routing")
        if not isinstance(job_id, str) or type(index) is not int or not isinstance(text, str):
            return error(400, "job_id: a string, index: an integer, routing: a string")
        try:
            outcome = await asyncio.to_thread(reveals.reveal, body["miner_hotkey"], job_id, index, text)
        except KeyError:
            return error(404, "no such routing request")
        except PermissionError as why:
            return error(403, str(why))
        if outcome != "revealed":
            return web.json_response({"ok": False, "error": outcome}, status=409)
        return web.json_response({"ok": True})

    async def serve(request: web.Request) -> web.Response:
        path, raw, checked = request.path, None, False
        try:
            if request.method == "GET" and PAGES.fullmatch(path):
                key = (request.raw_path, request.headers.get("x-forwarded-prefix", ""))
                status, headers, body = await pages.get(
                    key, lambda: ask_core("GET", request.raw_path, headers=list(request.headers.items()), body=None,
                                          checked=False), keep=lambda answer: answer[0] == 200)
                return web.Response(status=status, headers=_multi(headers), body=body)
            if request.can_read_body:
                raw = await request.read()
            # Only the exact path: one written otherwise ("/rl/x/../tinker/lease") goes on unchecked, for the core.
            if request.method == "POST" and request.raw_path in CHECKS:
                try:
                    body = json.loads(raw or b"")
                    if not isinstance(body, dict):
                        raise ValueError("an object")
                except (ValueError, RecursionError):
                    return error(400, "a JSON object required")
                # Large ones off the loop: a submission's digest, a reveal's text.
                why = (refused(body, path) if len(raw) < 65_536 else await asyncio.to_thread(refused, body, path))
                if why is not None:
                    return why
                if reveals is not None and path in (REQUESTS, REVEAL):
                    return await reveal(body, path)
                checked = verify
            status, headers, body = await ask_core(request.method, request.raw_path,
                                                   headers=list(request.headers.items()), body=raw, checked=checked)
            return web.Response(status=status, headers=_multi(headers), body=body)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as why:
            logger.warning("base market front: %s %s: no answer from the core: %r", request.method, path, why)
            return error(503, "market not answering")

    async def session(app):
        # Few threads, few memory pools: each one keeps the largest reveals it read (MB each).
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(THREADS, "front"))
        state["session"] = aiohttp.ClientSession(
            connector=aiohttp.UnixConnector(path=core, limit=0, keepalive_timeout=FRONT_KEEPALIVE_S),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=5.0), auto_decompress=False,
            skip_auto_headers=("User-Agent", "Accept", "Accept-Encoding", "Content-Type"))
        yield
        await state["session"].close()

    app = web.Application(client_max_size=0)             # the bound is the RL front's, before this one
    app.cleanup_ctx.append(session)
    app.router.add_route("*", "/{path:.*}", serve)
    return app


def _multi(headers):
    from multidict import CIMultiDict

    return CIMultiDict(headers)


class FrontPool:
    """The core's side: its Unix socket, the public port and the front processes, started again one by one."""

    def __init__(self, count: int, *, host: str, port: int, validator_hotkey: str, verify: bool = True,
                 book: tuple[str, str, float] | None = None) -> None:
        """``book``: the reveal book's path, base (a model family's id) and deadline."""
        self.count, self.host, self.port = count, host, port
        self.secret = secrets.token_hex(32)
        self.dir = Path(tempfile.mkdtemp(prefix="rq-market-"))      # 0700
        self.core = str(self.dir / "core.sock")
        self.args = ["--core", self.core, "--validator-hotkey", validator_hotkey,
                     *([] if verify else ["--no-verify"]),
                     *([] if book is None else ["--book", book[0], "--base", book[1], "--deadline-s", repr(book[2])])]
        self._socket: socket.socket | None = None
        self._procs: list[subprocess.Popen] = []
        self._watch: asyncio.Task | None = None

    def start(self) -> None:
        """Once the market is ready: until then the port refuses, as a market still loading always did."""
        self._socket = socket.create_server((self.host, self.port), backlog=2048)
        self._procs = [self._spawn() for _ in range(self.count)]
        self._watch = asyncio.create_task(self._keep())
        logger.info("base market: %d fronts on %s:%d", self.count, *self._socket.getsockname()[:2])

    def _spawn(self) -> subprocess.Popen:
        fd = self._socket.fileno()
        return subprocess.Popen([sys.executable, "-m", "reliquary.base_market.front", "--fd", str(fd), "--parent",
                                 str(os.getpid()), *self.args], pass_fds=(fd,), stdin=subprocess.DEVNULL,
                                env={k: os.environ[k] for k in FRONT_ENV if k in os.environ}
                                | {"MALLOC_ARENA_MAX": "2", SECRET_ENV: self.secret})

    async def _keep(self) -> None:
        while True:
            await asyncio.sleep(RESTART_S)
            for k, proc in enumerate(self._procs):
                if proc.poll() is None:
                    continue
                logger.error("base market: a front ended (%s); started again", proc.returncode)
                try:
                    self._procs[k] = self._spawn()
                except OSError:
                    logger.exception("base market: a front not started; retried")

    async def stop(self) -> None:
        if self._watch is not None:
            self._watch.cancel()
        for proc in self._procs:
            if proc.poll() is None:
                proc.terminate()
        until = time.monotonic() + STOP_S
        while any(p.poll() is None for p in self._procs) and time.monotonic() < until:
            await asyncio.sleep(0.05)
        for proc in self._procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if self._socket is not None:
            self._socket.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def main(argv=None) -> None:
    from aiohttp import web

    from reliquary.validator.corpus_split import _set_parent_death_signal

    p = argparse.ArgumentParser(prog="python -m reliquary.base_market.front")
    p.add_argument("--fd", type=int, required=True)
    p.add_argument("--parent", type=int, required=True)
    p.add_argument("--core", required=True)
    p.add_argument("--validator-hotkey", required=True)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--book", default="")
    p.add_argument("--base", default="")
    p.add_argument("--deadline-s", type=float, default=0.0)
    args = p.parse_args(argv)
    _set_parent_death_signal()
    if os.getppid() != args.parent:                      # it died before the line above
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    secret = os.environ.pop(SECRET_ENV)
    book = None
    if args.book:
        from reliquary.models.registry import family_by_id
        from reliquary.moe.reveals import RevealBook
        from reliquary.moe.routing import routing_shape

        book = RevealBook(args.book, base=args.base, shape=routing_shape(family_by_id(args.base)),
                          deadline_s=args.deadline_s, on_outcome=None)
    listening = socket.socket(fileno=args.fd)
    listening.setblocking(False)
    web.run_app(build_front(core=args.core, secret=secret, validator_hotkey=args.validator_hotkey, reveals=book,
                            verify=not args.no_verify),
                sock=listening, access_log=None, print=None, shutdown_timeout=1.0, keepalive_timeout=CORE_KEEPALIVE_S, backlog=2048)


if __name__ == "__main__":
    main()
