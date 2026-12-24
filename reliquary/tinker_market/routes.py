"""HTTP routes of a Tinker market, laid out as an RL order controller's so the RL front serves it unchanged
(``/rl/<task>/<rest>`` -> this process's ``/rl/<rest>``; ``/rl/<task>/trainer/*`` over TLS only).

Miners (signed, ``signing.py``): ``POST /rl/tinker/lease`` (long poll, up to ``MAX_WAIT_S``) and
``POST /rl/tinker/submit``. The order's gateway pod (bearer: its trainer executor token, ``executor_trainer_auth``,
as a hosted order's trainer pod): ``POST /rl/trainer/tinker/jobs``, ``GET /rl/trainer/tinker/jobs/{id}/result``
(long poll), ``DELETE /rl/trainer/tinker/jobs/{id}``, ``POST /rl/trainer/tinker/verdicts`` (the training forward's
verdict per sample, for pay), ``GET /rl/trainer/tinker/config`` (the task and its base model). ``GET /rl/tinker/stats``:
the queue. ``GET /rl/auction``: the market's public view (``view``; the RL front lists it in ``GET /rl/tasks``, where
Tinker miners find the markets of their base model). On a replay base a gateway job takes ``routing``
(``"commit"``, the default, or ``"upload"``) and each result sequence carries ``routing_sha256`` (and ``routing``).
Reveals on a replay base (``reveals``, ``moe/reveals.py``; 404 elsewhere): the gateway or auditor requests a
sequence's routing (``POST /rl/trainer/tinker/routing-requests``) and reads it
(``GET /rl/trainer/tinker/routing/{job_id}/{index}``); the miner reads its open requests
(``POST /rl/tinker/routing-requests``) and reveals one sequence per call (``POST /rl/tinker/routing``). The
auditor posts a replayed sequence's statistic (``POST /rl/trainer/tinker/routing-stats``, ``routing_stats``; 404
elsewhere), attributed to the miner of the sequence's commitment.
"""
from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from reliquary.tinker_market import signing
from reliquary.tinker_market.checkpoints import CheckpointRefused, OrderCheckpoints
from reliquary.moe.reveals import RevealBook
from reliquary.moe.routing import encode_routing
from reliquary.tinker_market.jobs import Adapter, JobBoard, JobError, JobResult, SampleJob

MAX_WAIT_S = 20.0
REFUSED_WAIT_S = 5.0          # a lease the auction refuses answers after this, not at once (no busy loop)
MAX_JOBS_PER_LEASE = 64
CLOCK_SKEW_S = 120


def _strs(value) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise TypeError("a list of strings")
    return value


def _ints(value) -> list[int]:
    if not isinstance(value, list) or not all(type(v) is int for v in value):
        raise TypeError("a list of integers")
    return value


def _record(body: dict) -> dict:
    """A checkpoint commit's shape (the store checks the values: scope, size, existence)."""
    for field in ("model_id", "kind", "name", "commit_id"):
        if not isinstance(body[field], str):
            raise TypeError(f"{field}: a string")
    created, ttl = body["created_at"], body.get("ttl_seconds")
    if type(created) not in (int, float) or not (ttl is None or type(ttl) is int):
        raise TypeError("created_at: a number, ttl_seconds: an integer or null")
    files = body["files"]
    if not isinstance(files, list) or not all(
            isinstance(f, dict) and isinstance(f.get("name"), str) and type(f.get("size")) is int
            and isinstance(f.get("sha256"), str) for f in files):
        raise TypeError("files: a list of {name, size, sha256}")
    return body


# a sample job's images, as the harness bounds an episode's
MAX_JOB_IMAGES = 64


def gateway_job_images(value) -> tuple[str, ...]:
    """A gateway job's ``images``: base64 data URIs in prompt order (none for a text job)."""
    if value is None:
        return ()
    if not isinstance(value, list) or len(value) > MAX_JOB_IMAGES or not all(
            isinstance(uri, str) and uri.startswith("data:image/") and ";base64," in uri for uri in value):
        raise ValueError(f"images: at most {MAX_JOB_IMAGES} base64 data URIs (data:image/...)")
    return tuple(value)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


MINER_PREFIX = "/rl/tinker"
GATEWAY_PREFIX = "/rl/trainer/tinker"
AUCTION_PATH = "/rl/auction"     # what the RL front reads of each task for its task list


def build_router(board: JobBoard, *, gateway_auth: Callable[[str], Awaitable[bool]], validator_hotkey: str,
                 admit: Callable[[str], bool | str | None | Awaitable] = lambda hotkey: True,
                 on_verdicts: Callable[[list[dict]], object] = lambda verdicts: None,
                 on_delivery: Callable[[str, str, list[int]], None] = lambda job_id, miner, counts: None,
                 config: Callable[[], dict] = lambda: {},
                 view: Callable[[], dict] = lambda: {"kind": "tinker", "open": True, "environments": {}},
                 verify: bool = True, now: Callable[[], float] = time.time,
                 checkpoints: OrderCheckpoints | None = None, reveals: RevealBook | None = None,
                 routing_stats: Callable[[str, str, int, int, int, int], object] | None = None) -> APIRouter:
    """``gateway_auth(token)``: the gateway pod's bearer (``executor_trainer_auth`` of the task). ``admit``: may this hotkey mine here (registered, not banned): True, or the refusal's reason (a str), sync or
    async. ``on_delivery(job_id, miner, tokens per sequence)``: a submission accepted (the ledger's record of who
    delivered what). ``on_verdicts``: the pay ledger's intake; its return value is sent back to the gateway.
    ``routing_stats(miner, job_id, index, cells_over, cells, first_row)``: one replayed sequence's statistic over
    its completion rows (``first_row``: its prompt's last token)."""
    router = APIRouter()

    async def gateway(request: Request) -> bool:
        header = request.headers.get("authorization", "")
        ok = header.startswith("Bearer ") and await gateway_auth(header[7:])
        if ok:
            board.note_gateway()                # the gateway's heartbeat (outage())
        return ok

    async def miner_error(body: dict, path: str, check) -> JSONResponse | None:
        hotkey = body.get("miner_hotkey")
        if not isinstance(hotkey, str) or not hotkey:
            return _error(400, "miner_hotkey required")
        at = body.get("at")
        if type(at) is not int or abs(now() - at) > CLOCK_SKEW_S:
            return _error(401, "stale or missing 'at'")
        if verify and not check(body, validator_hotkey=validator_hotkey, path=path):
            return _error(401, "bad signature")
        verdict = admit(hotkey)
        if inspect.isawaitable(verdict):
            verdict = await verdict
        if verdict is not True:
            return _error(403, f"hotkey not admitted: {verdict or 'refused'}")
        board.note_contact(hotkey)
        return None

    @router.post(f"{MINER_PREFIX}/lease")
    async def lease(request: Request):
        body = await request.json()
        refused = await miner_error(body, "/tinker/lease", signing.verify_lease)
        if refused is not None:
            return refused
        max_jobs, free, ctx = body.get("max_jobs"), body.get("free_tokens"), body.get("max_context")
        images = body.get("max_images")
        if any(v is not None and (type(v) is not int or v < 0) for v in (free, ctx, images)):
            return _error(400, "free_tokens, max_context and max_images: non-negative integers")
        low = 0 if free is not None else 1             # max_jobs 0 with free_tokens: a heartbeat
        if type(max_jobs) is not int or not low <= max_jobs <= MAX_JOBS_PER_LEASE:
            return _error(400, f"max_jobs in [{low}, {MAX_JOBS_PER_LEASE}]")
        held = [str(a) for a in body.get("adapters_held") or []]
        wait_s = min(float(body.get("wait_s") or 0.0), MAX_WAIT_S) if max_jobs else 0.0
        deadline = time.monotonic() + wait_s
        while True:
            jobs = board.lease(body["miner_hotkey"], max_jobs=max_jobs, adapters_held=held, free_tokens=free,
                               max_context=ctx, max_images=images)
            remaining = deadline - time.monotonic()
            refusal = board.refusal
            detail = getattr(board.pricing, "refusal_detail", None)
            extra = ({k: v for k, v in detail(body["miner_hotkey"]).items() if k != "error"}
                     if refusal is not None and detail is not None else {})
            if jobs or remaining <= 0:
                return {"jobs": jobs} | ({"reason": refusal} | extra if refusal is not None and not jobs else {})
            if refusal is not None:             # jobs are free, but none for this offer now (the auction)
                await asyncio.sleep(min(remaining, REFUSED_WAIT_S))
                return {"jobs": [], "reason": refusal} | extra
            if board._new_job.is_set():         # free jobs exist but none for this miner (e.g. reserved): no spin
                await asyncio.sleep(min(remaining, 1.0))
            else:
                await board.wait_for_jobs(remaining)

    @router.post(f"{MINER_PREFIX}/ask")
    async def ask(request: Request):
        """A hotkey's offer on a market priced by auction (pricing.py): micro-alpha per million verified tokens and
        the jobs it holds at once. Without one, a hotkey is served at the ceiling until the miners' release."""
        body = await request.json()
        usd = "micro_usd_per_munits" in body
        refused = await miner_error(body, "/tinker/ask", signing.verify_ask_usd if usd else signing.verify_ask)
        if refused is not None:
            return refused
        pricing = board.pricing
        if pricing is None:
            return _error(409, "not_auctioned")
        if usd:                                 # a per-base market's offer: USD per million work units
            micro = body.get("micro_usd_per_munits")
            post_usd = getattr(pricing, "post_usd", None)
            if post_usd is None:
                return _error(409, "not_usd_priced")
            if type(micro) is not int or micro <= 0:
                return _error(400, "micro_usd_per_munits: a positive integer")
            why = post_usd(body["miner_hotkey"], micro / 1e6)
            if why is not None:
                return _error(400, why)
            return {"accepted": True, "pricing": pricing.mode, "auction": pricing.view(body["miner_hotkey"])}
        micro, capacity = body.get("micro_alpha_per_mtoken"), body.get("capacity")
        if type(micro) is not int or type(capacity) is not int:
            return _error(400, "micro_alpha_per_mtoken and capacity: integers")
        why = pricing.auction.post_ask(body["miner_hotkey"], micro / 1e6, capacity)
        if why is not None:
            return _error(400, why)
        return {"accepted": True, "pricing": pricing.mode, "auction": pricing.auction.view(body["miner_hotkey"])}

    @router.post(f"{MINER_PREFIX}/submit")
    async def submit(request: Request):
        body = await request.json()
        refused = await miner_error(body, "/tinker/submit", signing.verify_submit)
        if refused is not None:
            return refused
        try:
            result = board.submit_result(body["miner_hotkey"], str(body.get("job_id")), body.get("sequences") or [])
        except JobError as error:
            return _error(409, str(error))
        counts = [len(seq["tokens"]) for seq in result.sequences]
        if result.price is None:
            on_delivery(result.job_id, result.miner, counts)
        else:
            on_delivery(result.job_id, result.miner, counts, price=result.price)
        return {"ok": True}

    @router.post(f"{MINER_PREFIX}/routing-requests")
    async def reveal_requests(request: Request):
        if reveals is None:
            return _error(404, "no routing reveals on this base")
        body = await request.json()
        refused = await miner_error(body, "/tinker/routing-requests", signing.verify_requests)
        if refused is not None:
            return refused
        return {"requests": [{"job_id": job_id, "index": index}
                             for job_id, index in reveals.open_for(body["miner_hotkey"])]}

    @router.post(f"{MINER_PREFIX}/routing")
    async def reveal(request: Request):
        if reveals is None:
            return _error(404, "no routing reveals on this base")
        body = await request.json()
        refused = await miner_error(body, "/tinker/routing", signing.verify_reveal)
        if refused is not None:
            return refused
        job_id, index, text = body.get("job_id"), body.get("index"), body.get("routing")
        if not isinstance(job_id, str) or type(index) is not int or not isinstance(text, str):
            return _error(400, "job_id: a string, index: an integer, routing: a string")
        try:
            outcome = reveals.reveal(body["miner_hotkey"], job_id, index, text)
        except KeyError:
            return _error(404, "no such routing request")
        except PermissionError as error:
            return _error(403, str(error))
        if outcome != "revealed":
            return JSONResponse({"ok": False, "error": outcome}, status_code=409)
        return {"ok": True}

    @router.post(f"{GATEWAY_PREFIX}/routing-requests")
    async def request_routing(request: Request):
        if reveals is None:
            return _error(404, "no routing reveals on this base")
        if not await gateway(request):
            return _error(401, "gateway token required")
        body = await request.json()
        job_id, index = body.get("job_id"), body.get("index")
        if not isinstance(job_id, str) or type(index) is not int:
            return _error(400, "job_id: a string, index: an integer")
        commitment = board.commitment(job_id, index)
        if commitment is None:
            return _error(404, "no such commitment")
        reveals.request(job_id, index, commitment)
        return {"ok": True}

    @router.get(f"{GATEWAY_PREFIX}/routing/{{job_id}}/{{index}}")
    async def read_routing(job_id: str, index: int, request: Request):
        if reveals is None:
            return _error(404, "no routing reveals on this base")
        if not await gateway(request):
            return _error(401, "gateway token required")
        state = reveals.state(job_id, index)
        if state is None:
            return _error(404, "no such routing request")
        routing = reveals.routing(job_id, index) if state == "revealed" else None
        return {"state": state} | ({} if routing is None else {"routing": encode_routing(routing)})

    @router.post(f"{GATEWAY_PREFIX}/routing-stats")
    async def post_routing_stats(request: Request):
        if routing_stats is None:
            return _error(404, "no routing statistics on this base")
        if not await gateway(request):
            return _error(401, "gateway token required")
        body = await request.json()
        job_id, index, over, cells = (body.get(k) for k in ("job_id", "index", "cells_over", "cells"))
        if not isinstance(job_id, str) or not all(type(v) is int for v in (index, over, cells)) \
                or not 0 <= over <= cells or cells <= 0:
            return _error(400, "job_id: a string, index, cells_over, cells: integers, 0 <= cells_over <= cells > 0")
        commitment = board.commitment(job_id, index)
        if commitment is None:
            return _error(404, "no such commitment")
        routing_stats(commitment.miner, job_id, index, over, cells, commitment.prompt_len - 1)
        return {"ok": True}

    @router.post(f"{GATEWAY_PREFIX}/jobs")
    async def submit_job(request: Request):
        if not await gateway(request):
            return _error(401, "gateway token required")
        body = await request.json()
        try:
            adapter = body.get("adapter")
            board.submit(SampleJob(
                job_id=str(body["job_id"]), prompt_tokens=tuple(int(t) for t in body["prompt_tokens"]),
                num_samples=int(body["num_samples"]), max_tokens=int(body["max_tokens"]),
                temperature=float(body.get("temperature", 1.0)), stop=tuple(body.get("stop") or ()),
                adapter=None if adapter is None else Adapter(str(adapter["sha256"]), str(adapter["url"]),
                                                             int(adapter.get("rank", 32))),
                nonce=str(body["nonce"]), routing_mode=body.get("routing"), draw=body.get("draw"),
                draw_offset=int(body.get("draw_offset") or 0), images=gateway_job_images(body.get("images"))))
        except (KeyError, TypeError, ValueError) as error:
            return _error(400, str(error))
        return {"ok": True}

    @router.get(f"{GATEWAY_PREFIX}/jobs/{{job_id}}/result")
    async def job_result(job_id: str, request: Request, wait_s: float = 0.0):
        if not await gateway(request):
            return _error(401, "gateway token required")
        try:
            result = await board.result(job_id, min(max(wait_s, 0.0), MAX_WAIT_S), reread=True)
        except JobError as error:
            return _error(404, str(error))
        if result is None:
            return {"state": "pending"}
        if isinstance(result, str):
            return {"state": "failed", "error": result}
        assert isinstance(result, JobResult)
        return {"state": "done", "miner": result.miner, "sequences": result.sequences}

    @router.delete(f"{GATEWAY_PREFIX}/jobs/{{job_id}}")
    async def cancel(job_id: str, request: Request):
        if not await gateway(request):
            return _error(401, "gateway token required")
        board.cancel(job_id)
        return {"ok": True}

    @router.get(f"{GATEWAY_PREFIX}/config")
    async def gateway_config(request: Request):
        """What the order's gateway pod starts from: the task and its base model (``config``)."""
        if not await gateway(request):
            return _error(401, "gateway token required")
        return config()

    @router.post(f"{GATEWAY_PREFIX}/verdicts")
    async def verdicts(request: Request):
        if not await gateway(request):
            return _error(401, "gateway token required")
        body = await request.json()
        rows = body.get("verdicts")
        if not isinstance(rows, list):
            return _error(400, "verdicts: a list")
        counts = on_verdicts(rows)
        if inspect.isawaitable(counts):
            counts = await counts
        return {"ok": True, "received": len(rows)} | (counts if isinstance(counts, dict) else {})

    async def checkpoint_call(request: Request, parse: Callable[[dict], tuple], call: Callable):
        """A gateway-authenticated checkpoint route: ``parse(body)`` -> args (a bad shape is a 400), then
        ``call(*args)`` on a thread (boto3), refusals mapped."""
        if not await gateway(request):
            return _error(401, "gateway token required")
        if checkpoints is None:
            return _error(503, "checkpoints not available")
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise TypeError("a JSON object")
            args = parse(body)
        except (KeyError, TypeError, ValueError) as error:
            return _error(400, f"bad request: {error}")
        try:
            return await asyncio.to_thread(call, *args)
        except CheckpointRefused as refused:
            status = {"scope": 403, "size": 413}.get(refused.code, 409)
            return JSONResponse({"error": refused.code}, status_code=status)

    @router.post(f"{GATEWAY_PREFIX}/checkpoints/uploads")
    async def checkpoint_uploads(request: Request):
        return await checkpoint_call(
            request, lambda b: (_strs(b["keys"]), _ints(b["sizes"])),
            lambda keys, sizes: {"urls": checkpoints.grant_uploads(keys, sizes)})

    @router.post(f"{GATEWAY_PREFIX}/checkpoints/reads")
    async def checkpoint_reads(request: Request):
        def parse(b: dict) -> tuple:
            if "name" in b:                    # one checkpoint by name (a resuming pod), else raw keys
                return ("name", *_strs([b["model_id"], b["kind"], b["name"]]))
            return ("keys", _strs(b["keys"]))

        def call(mode, *args) -> dict:
            if mode == "keys":
                return {"urls": checkpoints.grant_reads(*args)}
            entry, urls = checkpoints.read_checkpoint(*args)
            return {"entry": entry, "urls": urls}
        return await checkpoint_call(request, parse, call)

    @router.post(f"{GATEWAY_PREFIX}/checkpoints/commit")
    async def checkpoint_commit(request: Request):
        return await checkpoint_call(request, lambda b: (_record(b),),
                                     lambda record: {"ok": True, "entry": checkpoints.commit(record)})

    @router.post(f"{GATEWAY_PREFIX}/checkpoints/delete")
    async def checkpoint_delete(request: Request):
        def call(model_id, kind, name) -> dict:
            checkpoints.delete(model_id, kind, name)
            return {"ok": True}
        return await checkpoint_call(request, lambda b: tuple(_strs([b["model_id"], b["kind"], b["name"]])), call)

    @router.post(f"{GATEWAY_PREFIX}/checkpoints/final-done")
    async def checkpoint_final_done(request: Request):
        def call(model_ids) -> dict:
            checkpoints.final_done(model_ids)
            return {"ok": True}
        return await checkpoint_call(request, lambda b: (_strs(b["model_ids"]),), call)

    @router.get(f"{MINER_PREFIX}/stats")
    async def stats():
        return board.stats()

    @router.get(AUCTION_PATH)
    async def auction():
        """The market as ``GET /rl/tasks`` lists it (``view``), with its queue."""
        return view() | {"queue": board.stats()}

    return router
