"""The RL lease routes (rl-async-design.md §4.2-4.3, P2). The async validator (``rl_async_service.mount_rl_async``,
``RELIQUARY_RL_MODE=async``) builds a ``LeaseBook`` and a ``LeaseCollector`` and mounts ``build_rl_lease_router``
(``ValidatorServer.mount_rl_lease_router``).

* ``POST {prefix}/lease`` ``{miner_hotkey, at, environment, checkpoint, prompt_ids, signature}``, signed by the
  hotkey for this validator and route (``build_rl_lease_binding``), within ``request_skew_s`` of now. The
  checks follow the allocation route (``sandbox/rl_routes.py``): the body bounded in size and time, at most
  ``MAX_PREAUTH`` decoded and verified at once (the signature in a worker thread), the registration checked, a
  signature answered once (``request_reused``), the hotkey's minute counted after verification. The request then
  waits for its interval and is resolved with the others (``LeaseCollector``). The answer lists the caller's leases
  and, per refused prompt, only ``taken`` / ``cooling`` / ``blacklisted`` / ``quota`` / ``stale`` / ``banned`` / ``full``.
  The answer also carries ``lease_expiry_s``, the env's fixed lease lifetime: how long a prompt refused as
  ``taken`` can stay held by a rival before it is scanned or free again.
* ``GET {prefix}/quota?hotkey=``: the hotkey's explainable quota (public, like ``/rl/pay``; it lists no lease), with
  every served env's ``lease_expiry_s``.
* ``GET {prefix}/lease/mine?hotkey=&at=&signature=``: the caller's own open leases (``LeaseBook.open_leases``),
  signed by the hotkey for this validator and route (``build_rl_lease_mine_binding``) within ``request_skew_s``: a
  miner that lost its journal recovers them. Nobody else's lease is listed; a signature is answered once.
* ``GET {prefix}/lease/commitments``: the commitments of the leasable checkpoints and the revealed secrets.
* ``GET {prefix}/prompts/state?since=&environment=``: the prompt lifecycle (``LeaseBook.prompt_state``): the scans
  after cursor ``since`` and the state (cooldown until k, blacklisted) of the prompts they moved. Public, no hotkey.
* ``POST {prefix}/submit`` (mounted when ``submissions`` is given; header ``X-Reliquary-Hotkey``, checked registered
  before the body is read, at most ``MAX_SUBMIT_READS`` bodies read and inflated at once, 2 per hotkey, then its
  own preauth pool) ``{miner_hotkey, at, lease_id, rollouts:
  [{index, tokens, force_span, episode?}], k_generated?, signature}``: a completed lease (``protocol/rl_submit.py``: every
  index, completion tokens only, compressed), signed over ``rollouts_digest`` of the rollouts as sent
  (``build_rl_submit_binding``), authenticated like a lease request with its own per-minute bound, inflated only
  after. ``k_generated`` (the checkpoint the miner generated on) is informational, unsigned and ignored: the lease's
  k is the generation checkpoint. Graded off the event loop (``RlSubmissions.submit``); the answer is the verdict
  and the validator's rewards. A resend of a lease already graded answers its original verdict again (200,
  idempotent: the lease id is the key). A malformed group is refused before the lease is touched (it stays open); a
  grader outage answers 503 (resend). The lease's ownership and expiry are checked at arrival, before a grading slot
  (``MAX_GRADING``, ``MAX_GRADING_PER_HOTKEY`` per hotkey) is taken; the lease is then held open
  (``RlSubmissions.hold``) so the expiry sweep cannot end it while the group waits.
* ``POST {prefix}/asks`` ``{miner_hotkey, at, environment, micro_alpha_per_mtoken, capacity, signature}`` (a task
  priced by contract): the hotkey's standing offer on the env's market ``rl|<environment>``, kept across the RL
  tasks of the env; capacity 0 withdraws it; a post not newer than the last one kept answers 409 ``stale_ask``.
* ``POST {prefix}/exit`` ``{miner_hotkey, at, environment, signature}`` (a task priced by contract): the hotkey
  leaves its contract on the env with notice (``OrderContracts.exit``).
* ``GET {prefix}/pay?hotkey=`` (mounted when ``pay`` is given, an ``rl_ledger.RlPayLedger``): per-env prices and
  per-hotkey accrued / paid / forfeited (public, like the window board it replaces when mounted on the server).
"""
from __future__ import annotations

import asyncio
import os
import json
import logging
import math
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from reliquary.environment.grader_client import GraderInfrastructureError
from reliquary.protocol.rl_submit import (
    GROUP_ROLLOUTS, GZIP, HOTKEY_HEADER, MAX_EPISODE_SUBMIT_BODY_BYTES, MAX_SUBMIT_BODY_BYTES, decode_tokens, inflate_body,
    rollouts_digest,
)
from reliquary.protocol.signatures import (
    hotkey_signature_bytes, verify_rl_ask_signature, verify_rl_exit_signature, verify_rl_lease_forfeit_signature,
    verify_rl_lease_mine_signature, verify_rl_lease_signature, verify_rl_standing_ask_signature,
    verify_rl_submit_signature,
)
from reliquary.constants import MAX_NEW_TOKENS_PROTOCOL_CAP
from reliquary.validator.corpus_registration import NOT_REGISTERED
from reliquary.validator.rl_leases import (
    MAX_PROMPTS_PER_REQUEST, LeaseAnswer, LeaseBook, LeaseCollector, LeaseRequest,
)

logger = logging.getLogger(__name__)

# The statuses follow the sandbox routes' (``sandbox/routes.py``): 4xx the miner must change, 429/503 retry after
# ``Retry-After``. This module does not import them: the validator serves leases without the sandbox package.
LEASE_STATUS: dict[str, int] = {
    "stale_request": 400, "body_too_large": 413, "malformed_request": 422, "body_timeout": 408,
    "signature_required": 401, "bad_signature": 403, "hotkey_not_registered": 403,
    "lease_invalid": 409, "request_reused": 409, "lease_rate": 429,
    "lease_busy": 503, "registration_unavailable": 503, "internal_error": 500,
    "lease_unknown": 404, "lease_closed": 409, "lease_not_yours": 403, "grading_unavailable": 503,
    "hotkey_required": 401, "submit_busy": 503, "not_auctioned": 404, "ask_invalid": 422, "wrong_task": 403,
    "not_contract_priced": 404, "environment_not_served": 404, "stale_ask": 409, "exit_refused": 409,
}
# Set by the RL front (``rl_front``) on a task path's requests only: ``/rl/<task>``. A miner on a task path signs
# that path (``/rl/<task>/lease``), so its signature holds for that task alone.
FORWARDED_PREFIX_HEADER = "x-forwarded-prefix"
REQUEST_SKEW_S = 120
RETRY_AFTER_S = 10
SS58_FORMAT = 42
LEASE_MAX_PER_MINUTE = 120
MAX_BODY_BYTES = 32 * 1024
BODY_TIMEOUT_S = 10.0
MAX_PREAUTH = 8
MAX_TRACKED_HOTKEYS = 4096
SUBMIT_MAX_PER_MINUTE = 600          # a submission ends a lease: the quota bounds them, this bounds the verify cost
MINE_MAX_PER_MINUTE = 30             # a miner reads its own leases at start, not in a loop
SUBMIT_BODY_TIMEOUT_S = 30.0
EPISODE_SUBMIT_BODY_TIMEOUT_S = 120.0  # an episode body (up to MAX_EPISODE_SUBMIT_BODY_BYTES) over a slow link
MAX_GRADING = 4                       # groups graded at once (CPU); the others wait their turn
MAX_GRADING_PER_HOTKEY = 2            # one hotkey's groups in grading at once: its others wait behind them
MAX_SUBMIT_READS = 8                  # /rl/submit bodies read and inflated at once (registered hotkeys only)
MAX_SUBMIT_READS_PER_HOTKEY = 2


def rl_lease_path(prefix: str = "/rl") -> str:
    return f"{prefix}/lease"


def signed_route(http: Request, route: str, *, task_id: str | None, prefix: str = "/rl") -> str:
    """The path the caller signed: ``route``, or behind the front's task prefix the same route under
    ``/rl/<task_id>``. A prefix naming another task (or any, on a controller without a task id) is ``wrong_task``."""
    forwarded = http.headers.get(FORWARDED_PREFIX_HEADER)
    if forwarded is None:
        return route
    if task_id is None or forwarded != f"/rl/{task_id}":
        raise _Refused(_refusal("wrong_task", {"prefix": forwarded[:128]}))
    return forwarded + route[len(prefix):]


class RlLeaseRequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    environment: str = Field(min_length=1, max_length=128)
    checkpoint: int = Field(ge=0, strict=True)
    prompt_ids: list[int] = Field(min_length=1, max_length=MAX_PROMPTS_PER_REQUEST)
    signature: str = Field(default="", max_length=256)


class RlAskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    environment: str = Field(min_length=1, max_length=128)
    micro_alpha_per_mtoken: int = Field(ge=1, le=10**15, strict=True)
    capacity: int = Field(ge=1, le=10_000, strict=True)
    signature: str = Field(default="", max_length=256)


class RlStandingAskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    environment: str = Field(min_length=1, max_length=128)
    micro_alpha_per_mtoken: int = Field(ge=1, le=10**15, strict=True)
    capacity: int = Field(ge=0, le=10_000, strict=True)          # 0 withdraws the offer
    signature: str = Field(default="", max_length=256)


class RlExitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    environment: str = Field(min_length=1, max_length=128)
    signature: str = Field(default="", max_length=256)


class RlLeaseForfeitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    lease_id: str = Field(min_length=1, max_length=64)
    signature: str = Field(default="", max_length=256)
    # The miner's reading (logged only): the controller releases a lease on its own session records, never on this.
    reason: Literal["sandbox_failure"] | None = None


class RlSubmitRollout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, strict=True)
    tokens: str = Field(min_length=1, max_length=MAX_SUBMIT_BODY_BYTES)
    force_span: tuple[int, int] | None = None
    episode: dict[str, Any] | None = None       # an episode env's rollout: {spans, stop, transcript} (§4.10)


class RlSubmitRequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    lease_id: str = Field(min_length=1, max_length=64)
    rollouts: list[RlSubmitRollout] = Field(min_length=1, max_length=GROUP_ROLLOUTS)
    k_generated: int | None = Field(default=None, ge=0, strict=True)   # informational: unsigned, ignored
    # Optional, unsigned, never scored or paid: the miner process's /miner/setup instance_id, so the dashboard can
    # attribute the group to the cards that process declared (a hotkey may run several kinds of cards).
    instance_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{16,64}$")
    signature: str = Field(default="", max_length=256)


def submitted_rollouts(body: RlSubmitRequestBody, *, max_tokens: int, rollouts: int = GROUP_ROLLOUTS):
    """The group in index order as ``rl_submit.Rollout``; ValueError unless indices are exactly 0..rollouts-1 and
    every rollout decodes (``decode_tokens``) with a well-formed span inside its completion, and an episode's
    transcript is within the gateway's ``MAX_TRANSCRIPT_BYTES``."""
    from reliquary.protocol.corpus_submission import MAX_TRANSCRIPT_BYTES
    from reliquary.validator.rl_submit import Rollout

    if sorted(r.index for r in body.rollouts) != list(range(rollouts)):
        raise ValueError(f"rollout indices must be exactly 0..{rollouts - 1}")
    group = []
    for item in sorted(body.rollouts, key=lambda r: r.index):
        tokens = decode_tokens(item.tokens, max_tokens=max_tokens)
        span = item.force_span
        if span is not None and not (0 <= span[0] < span[1] <= len(tokens)):
            raise ValueError("force span must lie inside the completion")
        if item.episode is not None:
            transcript = item.episode.get("transcript")
            size = len(json.dumps(transcript, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
            if size > MAX_TRANSCRIPT_BYTES:
                raise ValueError(f"rollout {item.index}: a transcript of {size} bytes (at most {MAX_TRANSCRIPT_BYTES})")
        group.append(Rollout(tokens, span, item.episode))            # an episode's spans are read strictly
    if len({r.episode is None for r in group}) > 1:
        raise ValueError("a group is all episodes or none")
    return group


def ss58_address(address) -> str | None:
    """``address`` re-encoded as an ss58 format-42 account address, or None (fail closed without the decoder)."""
    if not isinstance(address, str) or not address:
        return None
    try:
        from scalecodec.utils.ss58 import ss58_decode, ss58_encode

        public_key = ss58_decode(address)
        if not isinstance(public_key, str) or len(public_key) != 64:
            return None
        return ss58_encode(public_key, SS58_FORMAT)
    except Exception:
        return None


class _Refused(Exception):
    def __init__(self, response: JSONResponse) -> None:
        self.response = response


def _answer(content: dict) -> JSONResponse:
    return JSONResponse(status_code=200, content=content, headers={"Cache-Control": "no-store"})


def _refusal(reason: str, detail: dict | None = None, retry_after: float | None = None) -> JSONResponse:
    status = LEASE_STATUS[reason]
    headers = {"Cache-Control": "no-store"}
    if status in (429, 503):
        headers["Retry-After"] = str(max(1, math.ceil(retry_after or 1)))
    return JSONResponse(status_code=status, content={"reason": reason, "detail": dict(detail or {})},
                        headers=headers)




async def _read_within(request: Request, cap: int, deadline_s: float) -> bytes:
    async def read() -> bytes:
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > cap:
            raise _Refused(_refusal("body_too_large", {"max_bytes": cap}))
        chunks, received = [], 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > cap:
                raise _Refused(_refusal("body_too_large", {"max_bytes": cap}))
            chunks.append(chunk)
        return b"".join(chunks)

    try:
        return await asyncio.wait_for(read(), deadline_s)
    except TimeoutError:
        raise _Refused(_refusal("body_timeout", {"max_seconds": deadline_s})) from None


def _no_constants(name: str):
    raise ValueError(f"{name} is not JSON")


def _decode(raw: bytes, model: type[BaseModel] = RlLeaseRequestBody) -> tuple[BaseModel, str]:
    try:
        body = json.loads(raw.decode("utf-8"), parse_constant=_no_constants)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _Refused(_refusal("malformed_request", {"why": "the body is not JSON"})) from None
    if not isinstance(body, dict):
        raise _Refused(_refusal("malformed_request", {"why": "the body is not a JSON object"}))
    try:
        parsed = model.model_validate(body)
    except ValidationError as exc:
        errors = [{"loc": [str(part) for part in error.get("loc", ())], "type": str(error.get("type"))}
                  for error in exc.errors(include_url=False, include_input=False, include_context=False)[:8]]
        raise _Refused(_refusal("malformed_request", {"errors": errors})) from None
    hotkey = ss58_address(parsed.miner_hotkey)
    if hotkey is None:
        raise _Refused(_refusal("malformed_request", {"errors": [{"loc": ["miner_hotkey"], "type": "ss58_address"}]}))
    return parsed, hotkey


def build_rl_lease_router(*, book: LeaseBook, collector: LeaseCollector, validator_hotkey: str,
                          prefix: str = "/rl", request_skew_s: int = REQUEST_SKEW_S,
                          retry_after_s: int = RETRY_AFTER_S,
                          verify: Callable[..., bool] = verify_rl_lease_signature,
                          registration: Callable[[str], Awaitable[str | None]] | None = None,
                          clock: Callable[[], float] = time.time, submissions=None,
                          verify_submit: Callable[..., bool] = verify_rl_submit_signature,
                          verify_mine: Callable[..., bool] = verify_rl_lease_mine_signature,
                          verify_forfeit: Callable[..., bool] = verify_rl_lease_forfeit_signature,
                          verify_ask: Callable[..., bool] = verify_rl_ask_signature,
                          verify_standing_ask: Callable[..., bool] = verify_rl_standing_ask_signature,
                          verify_exit: Callable[..., bool] = verify_rl_exit_signature,
                          pay=None, max_episode_body_bytes: int | None = None,
                          admit: Callable[[str, int], Awaitable[tuple[str, dict] | None]] | None = None,
                          task_id: str | None = None,
                          prompt_of: Callable[[str, int], dict | None] | None = None,
                          prompt_rows: Callable[[], dict] | None = None) -> APIRouter:
    """``max_episode_body_bytes``: the inflated ``/rl/submit`` body an episode group may send (None: no episode
    env served; every body within ``MAX_SUBMIT_BODY_BYTES``). A single-turn group stays within
    ``MAX_SUBMIT_BODY_BYTES`` either way. Bodies may be gzipped (``Content-Encoding: gzip``). ``admit(env,
    prompt_idx)``: why a prompt is not leasable now beyond the book's rules (an episode task the sandbox fleet
    cannot host), or None; its refusals are answered beside the book's, the other prompts go to the book.
    ``task_id``: the task this controller serves behind the RL front; a signed request that came through a task path
    is verified against that path (``signed_route``). ``prompt_of(env, prompt_idx)``: the prompt a granted lease
    carries (``{"text", "system"}``, never the answer), or None (the miner renders it); ``prompt_rows()``: the rows
    each single-turn env leases, served at ``GET <prefix>/prompts/rows``. With both, a miner needs no env data."""
    from reliquary.validator.lease_observations import observe
    observation_path = os.environ.get("RELIQUARY_OWNER_LEASE_DB") if task_id else None
    audience = ss58_address(validator_hotkey)
    if audience is None:
        raise ValueError("validator_hotkey must be an ss58 account address")
    router = APIRouter()
    router.owner_lease_book = (task_id, book) if task_id and observation_path else None
    path = rl_lease_path(prefix)
    retry_s = retry_after_s
    skew = request_skew_s
    preauth = asyncio.Semaphore(MAX_PREAUTH)
    recent: OrderedDict[str, deque] = OrderedDict()
    recent_submits: OrderedDict[str, deque] = OrderedDict()
    recent_mine: OrderedDict[str, deque] = OrderedDict()
    used: OrderedDict[str, float] = OrderedDict()
    grading = asyncio.Semaphore(MAX_GRADING)
    submit_preauth = asyncio.Semaphore(MAX_PREAUTH)          # /rl/submit's own: a lease request never waits on it
    reads = asyncio.Semaphore(MAX_SUBMIT_READS)
    reading: dict[str, int] = {}                             # hotkey -> bodies being read
    graders: dict[str, list] = {}                            # hotkey -> [its grading semaphore, users]

    def remember(hotkey: str, signature: str, now: float, *, minutes: OrderedDict = recent,
                 per_minute: int = LEASE_MAX_PER_MINUTE) -> JSONResponse | None:
        while used and next(iter(used.values())) < now:
            used.popitem(last=False)
        if signature in used:
            return _refusal("request_reused", {})
        times = minutes.setdefault(hotkey, deque())
        minutes.move_to_end(hotkey)
        while times and times[0] <= now - 60.0:
            times.popleft()
        if len(times) >= per_minute:
            return _refusal("lease_rate", {"max_per_minute": per_minute}, times[0] + 60.0 - now)
        times.append(now)
        used[signature] = now + 2 * skew + 1
        while len(minutes) > MAX_TRACKED_HOTKEYS:
            minutes.popitem(last=False)
        return None

    async def registered(hotkey: str) -> None:
        if registration is None:
            return
        try:
            why = await registration(hotkey)
        except Exception as exc:
            logger.warning("lease registration check failed (%s)", type(exc).__name__)
            why = "unavailable"
        if why == NOT_REGISTERED:
            raise _Refused(_refusal("hotkey_not_registered", {"why": why}))
        if why is not None:
            raise _Refused(_refusal("registration_unavailable", {"why": str(why)}, retry_s))

    def route_of(http: Request, route: str) -> str:
        return signed_route(http, route, task_id=task_id, prefix=prefix)

    async def authenticate(raw: bytes, model: type[BaseModel] = RlLeaseRequestBody,
                           check: Callable[[BaseModel, str, str], bool] | None = None,
                           minutes: OrderedDict = recent,
                           per_minute: int = LEASE_MAX_PER_MINUTE, *, signed: str) -> tuple[BaseModel, str]:
        request, hotkey = await asyncio.to_thread(_decode, raw, model)
        if not request.signature:
            raise _Refused(_refusal("signature_required", {}))
        await registered(hotkey)
        now = float(clock())
        if abs(int(now) - request.at) > skew:
            raise _Refused(_refusal("stale_request", {"max_skew_s": skew, "now": int(now)}))
        if check is None:
            def check(request: BaseModel, hotkey: str, signed: str) -> bool:
                return verify(hotkey, at=request.at, environment=request.environment, checkpoint=request.checkpoint,
                              prompt_ids=list(request.prompt_ids), signature=request.signature,
                              validator_hotkey=audience, path=signed)
        try:
            verified = bool(await asyncio.to_thread(check, request, hotkey, signed))
        except _Refused:
            raise
        except Exception:
            verified = False
        if not verified:
            raise _Refused(_refusal("bad_signature"))
        signature = hotkey_signature_bytes(request.signature)
        refused = remember(hotkey, request.signature if signature is None else signature.hex(), now,
                           minutes=minutes, per_minute=per_minute)
        if refused is not None:
            raise _Refused(refused)
        return request, hotkey

    @router.post(path)
    async def lease(http: Request) -> JSONResponse:
        try:
            signed = route_of(http, path)
            raw = await _read_within(http, MAX_BODY_BYTES, BODY_TIMEOUT_S)
            if preauth.locked():
                return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
            async with preauth:
                request, hotkey = await authenticate(raw, signed=signed)
            prompts, unplaced = tuple(request.prompt_ids), {}
            if admit is not None and prompts:
                verdicts = await asyncio.gather(*(admit(request.environment, int(p)) for p in prompts))
                unplaced = {int(p): v[0] for p, v in zip(prompts, verdicts) if v is not None}
                prompts = tuple(p for p in prompts if int(p) not in unplaced)
            asked = LeaseRequest(hotkey=hotkey, environment=request.environment,
                                 prompt_ids=prompts, checkpoint=request.checkpoint)
            try:
                answer = await collector.request(asked) if prompts else LeaseAnswer()
            except ValueError as exc:
                return _refusal("lease_invalid", {"why": str(exc)})
            answer.refused.update(unplaced)
            now = float(clock())
            content = answer.to_dict()
            if prompt_of is not None and content["leases"]:
                prompts_of = await asyncio.to_thread(
                    lambda: [prompt_of(str(x["environment"]), int(x["prompt_idx"])) for x in content["leases"]])
                for public, prompt in zip(content["leases"], prompts_of):
                    if prompt is not None:
                        public["prompt"] = prompt
            # SQLite reads under the book's lock: off the event loop, like every other book call
            latest, granted, in_use = await asyncio.to_thread(
                lambda: (book.latest_checkpoint, book.quota_of(hotkey, now), book.in_use(hotkey)))
            content.update(latest=latest, quota=granted, in_use=in_use,
                           lease_expiry_s=float(book.config.expiry_s[request.environment]))
            if answer.leases:
                if observation_path:
                    await observe(observation_path, "rl_grants", task_id, hotkey, answer.leases)
                logger.info("rl leases: %d to %s on %s k=%d (%d refused)", len(answer.leases), hotkey[:12],
                            request.environment, request.checkpoint, len(answer.refused))
            return _answer(content)
        except _Refused as refused:
            return refused.response
        except Exception as exc:
            logger.error("rl lease failed (%s)", type(exc).__name__)
            return _refusal("internal_error")

    if prompt_rows is not None:
        rows_answer = {"environments": prompt_rows()}

        @router.get(f"{prefix}/prompts/rows")
        async def rows() -> JSONResponse:
            """The rows each single-turn env leases (``{start, end, exclude?}``, as ``parse_prompt_rows`` reads them):
            a miner plans its prompts from them instead of its own copy of the env."""
            return JSONResponse(content=rows_answer, headers={"Cache-Control": "max-age=60"})

    @router.get(f"{prefix}/quota")
    async def quota(hotkey: str = "") -> JSONResponse:
        address = ss58_address(hotkey)
        if address is None:
            return _refusal("malformed_request", {"errors": [{"loc": ["hotkey"], "type": "ss58_address"}]})
        now = float(clock())

        def read() -> dict:
            if book.auctions is not None:            # an auctioned task: the allowances its offers won
                # Unsigned: priced by contract, the view tells only whether the hotkey holds a contract.
                view = (book.auctions.view(address, own=False) if contract_priced()
                        else book.auctions.view(address))
                state = {"hotkey": address, "quota": book.quota_of(address, now), "auction": view}
            else:
                state = book.quota.state(address, now)
            state.update(in_use=book.in_use(address), max_lag=book.config.max_lag, latest=book.latest_checkpoint,
                         lease_expiry_s=expiry_map())
            return state

        return _answer(await asyncio.to_thread(read))

    def expiry_map() -> dict[str, float]:
        return {name: float(seconds) for name, seconds in sorted(book.config.expiry_s.items())}

    mine_path = f"{prefix}/lease/mine"

    @router.get(mine_path)
    async def my_leases(http: Request, hotkey: str = "", at: str = "", signature: str = "") -> JSONResponse:
        try:
            signed = route_of(http, mine_path)
        except _Refused as refused:
            return refused.response
        address = ss58_address(hotkey)
        if address is None:
            return _refusal("malformed_request", {"errors": [{"loc": ["hotkey"], "type": "ss58_address"}]})
        if not (at.isascii() and at.isdigit()) or len(at) > 19:
            return _refusal("malformed_request", {"errors": [{"loc": ["at"], "type": "int"}]})
        if not signature:
            return _refusal("signature_required", {})
        if len(signature) > 256:
            return _refusal("malformed_request", {"errors": [{"loc": ["signature"], "type": "too_long"}]})
        when, now = int(at), float(clock())
        if abs(int(now) - when) > skew:
            return _refusal("stale_request", {"max_skew_s": skew, "now": int(now)})
        if preauth.locked():
            return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
        async with preauth:
            try:
                verified = bool(await asyncio.to_thread(verify_mine, address, at=when, signature=signature,
                                                        validator_hotkey=audience, path=signed))
            except Exception:
                verified = False
        if not verified:
            return _refusal("bad_signature")
        raw = hotkey_signature_bytes(signature)
        refused = remember(address, signature if raw is None else raw.hex(), now, minutes=recent_mine,
                           per_minute=MINE_MAX_PER_MINUTE)
        if refused is not None:
            return refused

        def read() -> dict:
            return {"leases": [lease.to_public() for lease in book.open_leases(address, now)],
                    "latest": book.latest_checkpoint, "in_use": book.in_use(address),
                    "lease_expiry_s": expiry_map()}

        return _answer(await asyncio.to_thread(read))

    forfeit_path = f"{prefix}/lease/forfeit"

    def check_forfeit(request: RlLeaseForfeitBody, hotkey: str, signed: str) -> bool:
        return verify_forfeit(hotkey, at=request.at, lease_id=request.lease_id, signature=request.signature,
                              validator_hotkey=audience, path=signed)

    @router.post(forfeit_path)
    async def forfeit(http: Request) -> JSONResponse:
        """A miner gives up an open lease of its own: charged as its expiry, or released when our sandbox side
        verifiably failed it (``LeaseBook.forfeit``)."""
        try:
            signed = route_of(http, forfeit_path)
            raw = await _read_within(http, MAX_BODY_BYTES, BODY_TIMEOUT_S)
            if preauth.locked():
                return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
            async with preauth:
                request, hotkey = await authenticate(raw, RlLeaseForfeitBody, check_forfeit, signed=signed)
            try:
                lease = await asyncio.to_thread(book.forfeit, request.lease_id, hotkey)
            except LookupError:
                return _refusal("lease_closed", {"lease_id": request.lease_id})
            logger.info("rl lease %s forfeited by %s%s: %s", lease.lease_id[:12], hotkey[:12],
                        f" ({request.reason})" if request.reason else "", lease.state)
            quota = await asyncio.to_thread(book.quota_of, hotkey, float(clock()))
            return _answer({"lease_id": lease.lease_id, "state": lease.state, "quota": quota})
        except _Refused as refused:
            return refused.response
        except Exception as exc:
            logger.error("rl lease forfeit failed (%s)", type(exc).__name__)
            return _refusal("internal_error")

    ask_path = f"{prefix}/ask"

    def check_ask(request: RlAskBody, hotkey: str, signed: str) -> bool:
        return verify_ask(hotkey, at=request.at, environment=request.environment,
                          micro_alpha_per_mtoken=request.micro_alpha_per_mtoken, capacity=request.capacity,
                          signature=request.signature, validator_hotkey=audience, path=signed)

    @router.post(ask_path)
    async def ask(http: Request) -> JSONResponse:
        """A hotkey's offer on one env of a task priced by auction: it leases nothing on the env without one."""
        if book.auctions is None:
            return _refusal("not_auctioned", {})
        try:
            signed = route_of(http, ask_path)
            raw = await _read_within(http, MAX_BODY_BYTES, BODY_TIMEOUT_S)
            if preauth.locked():
                return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
            async with preauth:
                request, hotkey = await authenticate(raw, RlAskBody, check_ask, signed=signed)
            why = book.auctions.post_ask(request.environment, hotkey, request.micro_alpha_per_mtoken / 1e6,
                                         request.capacity)
            if why is not None:
                return _refusal("ask_invalid", {"why": why})
            view = await asyncio.to_thread(book.auctions.view, hotkey)
            return _answer({"accepted": True, "environment": request.environment,
                            "auction": view["environments"].get(request.environment, {})})
        except _Refused as refused:
            return refused.response
        except Exception as exc:
            logger.error("rl ask failed (%s)", type(exc).__name__)
            return _refusal("internal_error")

    def contract_priced() -> bool:
        return book.auctions is not None and getattr(book.auctions, "contracts", False)

    asks_path = f"{prefix}/asks"

    def check_standing_ask(request: RlStandingAskBody, hotkey: str, signed: str) -> bool:
        return verify_standing_ask(hotkey, at=request.at, environment=request.environment,
                                   micro_alpha_per_mtoken=request.micro_alpha_per_mtoken, capacity=request.capacity,
                                   signature=request.signature, validator_hotkey=audience, path=signed)

    @router.post(asks_path)
    async def standing_ask(http: Request) -> JSONResponse:
        """A hotkey's standing offer on an env's market (a task priced by contract): its bid in every contract
        window of the market it posts nothing in, on any RL task of the env."""
        if not contract_priced():
            return _refusal("not_contract_priced", {})
        try:
            signed = route_of(http, asks_path)
            raw = await _read_within(http, MAX_BODY_BYTES, BODY_TIMEOUT_S)
            if preauth.locked():
                return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
            async with preauth:
                request, hotkey = await authenticate(raw, RlStandingAskBody, check_standing_ask, signed=signed)
            alpha = request.micro_alpha_per_mtoken / 1e6
            # The coldkey read and the standing file's lock may block: off the event loop.
            why = await asyncio.to_thread(book.auctions.post_standing, request.environment, hotkey, alpha,
                                          request.capacity, request.at)
            if why is not None:
                # ``stale_ask``: not newer than the offer kept for the market (a replay or a late older post).
                return _refusal(why if why in LEASE_STATUS else "ask_invalid", {"why": why})
            return _answer({"accepted": True, "reason": "withdrawn" if request.capacity == 0 else "accepted",
                            "market": f"rl|{request.environment}", "price_alpha_per_mtoken": alpha,
                            "capacity": request.capacity})
        except _Refused as refused:
            return refused.response
        except Exception as exc:
            logger.error("rl standing ask failed (%s)", type(exc).__name__)
            return _refusal("internal_error")

    exit_path = f"{prefix}/exit"

    def check_exit(request: RlExitBody, hotkey: str, signed: str) -> bool:
        return verify_exit(hotkey, at=request.at, environment=request.environment, signature=request.signature,
                           validator_hotkey=audience, path=signed)

    @router.post(exit_path)
    async def exit_contract(http: Request) -> JSONResponse:
        """A hotkey leaves its contract on one env with notice: no new lease from now, its held ones finish."""
        if not contract_priced():
            return _refusal("not_contract_priced", {})
        try:
            signed = route_of(http, exit_path)
            raw = await _read_within(http, MAX_BODY_BYTES, BODY_TIMEOUT_S)
            if preauth.locked():
                return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
            async with preauth:
                request, hotkey = await authenticate(raw, RlExitBody, check_exit, signed=signed)
            why = await asyncio.to_thread(book.auctions.exit, request.environment, hotkey)
            if why is not None:
                return _refusal(why if why == "environment_not_served" else "exit_refused", {"why": why})
            view = await asyncio.to_thread(book.auctions.view, hotkey)
            return _answer({"accepted": True, "environment": request.environment,
                            "auction": view["environments"].get(request.environment, {})})
        except _Refused as refused:
            return refused.response
        except Exception as exc:
            logger.error("rl exit failed (%s)", type(exc).__name__)
            return _refusal("internal_error")

    @router.get(f"{prefix}/auction")
    async def auction(hotkey: str = "") -> JSONResponse:
        """Per env: the price of the moment, the ceiling, the budget, the leases out and the groups buffered; with
        ``hotkey``, its own allowance and debt. Never another hotkey's offer."""
        if book.auctions is None:
            return _refusal("not_auctioned", {})
        address = ss58_address(hotkey) if hotkey else None
        if hotkey and address is None:
            return _refusal("malformed_request", {"errors": [{"loc": ["hotkey"], "type": "ss58_address"}]})
        if contract_priced():
            # Unsigned: only whether the hotkey holds a contract and its state; its terms come with its signed calls.
            return _answer(await asyncio.to_thread(book.auctions.view, address, own=False))
        return _answer(await asyncio.to_thread(book.auctions.view, address))

    @router.get(f"{prefix}/lease/commitments")
    async def commitments() -> JSONResponse:
        return _answer(await asyncio.to_thread(book.commitments))

    @router.get(f"{prefix}/prompts/state")
    async def prompt_state(since: str = "0", environment: str | None = None) -> JSONResponse:
        if not (since.isascii() and since.isdigit()) or len(since) > 19:
            return _refusal("malformed_request", {"errors": [{"loc": ["since"], "type": "cursor"}]})
        return _answer(await asyncio.to_thread(book.prompt_state, int(since), environment=environment))

    if pay is not None:
        @router.get(f"{prefix}/pay")
        async def rl_pay(hotkey: str | None = None) -> JSONResponse:
            if hotkey is not None and ss58_address(hotkey) is None:
                return _refusal("malformed_request", {"errors": [{"loc": ["hotkey"], "type": "ss58_address"}]})
            now = float(clock())
            return _answer(await asyncio.to_thread(pay.board, now, hotkey))

    if submissions is None:
        return router
    submit_path = f"{prefix}/submit"

    def check_submit(request: RlSubmitRequestBody, hotkey: str, signed: str) -> bool:
        if sorted(r.index for r in request.rollouts) != list(range(submissions.config.rollouts)):
            raise _Refused(_refusal("malformed_request", {
                "why": f"rollout indices must be exactly 0..{submissions.config.rollouts - 1}"}))
        digest = rollouts_digest([(r.index, r.tokens, r.force_span, r.episode)
                                  for r in sorted(request.rollouts, key=lambda r: r.index)])
        return verify_submit(hotkey, at=request.at, lease_id=request.lease_id, rollouts_digest=digest,
                             signature=request.signature, validator_hotkey=audience, path=signed)

    body_cap = max(MAX_SUBMIT_BODY_BYTES, int(max_episode_body_bytes or 0))
    body_timeout = SUBMIT_BODY_TIMEOUT_S if max_episode_body_bytes is None else EPISODE_SUBMIT_BODY_TIMEOUT_S

    @router.post(submit_path)
    async def submit(http: Request) -> JSONResponse:
        try:
            signed = route_of(http, submit_path)
            # the hotkey (header) is checked registered before any byte of the body is read or inflated
            claimed = ss58_address(http.headers.get(HOTKEY_HEADER, "").strip())
            if claimed is None:
                return _refusal("hotkey_required", {"header": HOTKEY_HEADER})
            await registered(claimed)
            if reads.locked() or reading.get(claimed, 0) >= MAX_SUBMIT_READS_PER_HOTKEY:
                return _refusal("submit_busy", {"max_concurrent": MAX_SUBMIT_READS}, retry_s)
            reading[claimed] = reading.get(claimed, 0) + 1
            try:
                async with reads:
                    raw = await _read_within(http, body_cap, body_timeout)
                    arrived_at = float(clock())               # the lease is judged at arrival, not after grading
                    encoding = http.headers.get("content-encoding", "").strip().lower()
                    if encoding == GZIP:
                        try:
                            raw = await asyncio.to_thread(inflate_body, raw, cap=body_cap)
                        except OverflowError:
                            return _refusal("body_too_large", {"max_bytes": body_cap})
                        except ValueError as exc:
                            return _refusal("malformed_request", {"why": str(exc)})
                    elif encoding not in ("", "identity"):
                        return _refusal("malformed_request", {"why": f"unsupported content encoding {encoding!r}"})
            finally:
                reading[claimed] -= 1
                if not reading[claimed]:
                    del reading[claimed]
            if submit_preauth.locked():
                return _refusal("lease_busy", {"max_concurrent": MAX_PREAUTH}, retry_s)
            async with submit_preauth:
                request, hotkey = await authenticate(raw, RlSubmitRequestBody, check_submit, recent_submits,
                                                     SUBMIT_MAX_PER_MINUTE, signed=signed)
            if hotkey != claimed:
                return _refusal("malformed_request", {"why": f"{HOTKEY_HEADER} is not the body's miner_hotkey"})
            if observation_path:
                await observe(observation_path, "rl_receipt", task_id, hotkey, request.lease_id, int(arrived_at * 1000))
            if len(raw) > MAX_SUBMIT_BODY_BYTES and all(r.episode is None for r in request.rollouts):
                return _refusal("body_too_large", {"max_bytes": MAX_SUBMIT_BODY_BYTES})   # a single-turn group
            try:
                group = await asyncio.to_thread(submitted_rollouts, request, max_tokens=MAX_NEW_TOKENS_PROTOCOL_CAP,
                                                rollouts=submissions.config.rollouts)
            except ValueError as exc:
                return _refusal("malformed_request", {"why": str(exc)})
            held = False
            entry = graders.setdefault(hotkey, [asyncio.Semaphore(MAX_GRADING_PER_HOTKEY), 0])
            entry[1] += 1
            try:
                # the lease is the caller's and on time at arrival: held open (no sweep expiry) while it waits
                held = await asyncio.to_thread(submissions.hold, request.lease_id, hotkey, arrived_at)
                async with entry[0], grading:
                    answer = await asyncio.to_thread(submissions.submit, request.lease_id, hotkey, group,
                                                     arrived_at=arrived_at)
            except GraderInfrastructureError:
                return _refusal("grading_unavailable", {}, retry_s)
            except PermissionError as exc:
                return _refusal("lease_not_yours", {"why": str(exc)})
            except LookupError as exc:
                reason = "lease_unknown" if "unknown" in str(exc) else "lease_closed"
                return _refusal(reason, {"why": str(exc)})
            except ValueError as exc:
                return _refusal("malformed_request", {"why": str(exc)})
            finally:
                if held:
                    await asyncio.to_thread(submissions.release, request.lease_id)
                entry[1] -= 1
                if not entry[1]:
                    graders.pop(hotkey, None)
            if request.instance_id is not None:
                try:
                    await asyncio.to_thread(submissions.tag_instance, request.lease_id, hotkey, request.instance_id)
                except Exception as exc:                 # a census label: never fails the submission
                    logger.warning("rl submit: instance tag of %s not kept (%s)", request.lease_id[:12],
                                   type(exc).__name__)
            logger.info("rl submit: %s from %s: %s%s (k_generated=%s)", request.lease_id[:12], hotkey[:12],
                        answer["verdict"], " (resend)" if answer.get("resent") else "", request.k_generated)
            return _answer(answer)
        except _Refused as refused:
            return refused.response
        except Exception as exc:
            logger.error("rl submit failed (%s)", type(exc).__name__)
            return _refusal("internal_error")

    return router


__all__ = [
    "LEASE_MAX_PER_MINUTE", "LEASE_STATUS", "MINE_MAX_PER_MINUTE", "SUBMIT_MAX_PER_MINUTE", "RlLeaseRequestBody", "RlSubmitRequestBody",
    "FORWARDED_PREFIX_HEADER", "RlExitBody", "RlStandingAskBody", "build_rl_lease_router", "rl_lease_path", "signed_route", "submitted_rollouts",
]
