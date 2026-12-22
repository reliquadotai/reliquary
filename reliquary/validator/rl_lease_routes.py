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

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reliquary.protocol.rl_submit import GROUP_ROLLOUTS, MAX_EPISODE_SUBMIT_BODY_BYTES, MAX_SUBMIT_BODY_BYTES
from reliquary.validator.rl_leases import MAX_PROMPTS_PER_REQUEST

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


class RlLeaseRequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    miner_hotkey: str = Field(min_length=1, max_length=64)
    at: int = Field(ge=0, strict=True)
    environment: str = Field(min_length=1, max_length=128)
    checkpoint: int = Field(ge=0, strict=True)
    prompt_ids: list[int] = Field(min_length=1, max_length=MAX_PROMPTS_PER_REQUEST)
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


__all__ = ["LEASE_MAX_PER_MINUTE", "LEASE_STATUS", "MINE_MAX_PER_MINUTE", "SUBMIT_MAX_PER_MINUTE",
    "RlLeaseRequestBody", "RlSubmitRequestBody", "FORWARDED_PREFIX_HEADER", "RlExitBody", "RlStandingAskBody"]
