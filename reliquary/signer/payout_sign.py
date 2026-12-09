"""The payer's signatures for collector payouts: announce a batch, execute it, or withdraw it.

The payer is an account that holds a ``Transfer`` proxy with a delay on the collector's coldkey
(``docs/runbooks/collector-payouts.md``). Its key lives in a signing service of its own
(``reliquary.signer.payout_server``), apart from the signer that holds the validator hotkey.
``reliquary ledger pay`` sends destinations and amounts; the service composes the calls itself
from its configuration, signs, and returns the signature. It sends nothing to the chain.

- Three calls only: ``Proxy.announce`` of a batch's hash, ``Proxy.proxy_announced`` of a batch
  whose announcement it signed, and ``Proxy.remove_announcement``. Never ``Proxy.proxy``: no
  stake leaves without the delay.
- The subnet, the collector's coldkey and its hotkey are fixed by configuration. Every batch
  is a ``batch_all`` of ``transfer_stake`` from that hotkey, on that subnet.
- It announces and executes only while the chain shows that the payer holds one proxy on the
  collector's coldkey, of type ``Transfer``, with at least the configured delay.
- One call is announced once at a time: not while the chain lists it, nor while an earlier
  announcement of it may still be included, withdrawn since or not.
- A request asked again is answered with the signature it was given, never a new one, and only
  once the journal and the chain have been read again: not when its batch was withdrawn since,
  when the payer's proxy is no longer as required, when the chain lists the call more than
  once, or when the signature's era is over. An announcement the chain already lists is
  answered as announced: it is not to be sent again. A removal is given again as it is.
- Amounts are bounded per batch and per day of blocks; both are zero unless set. A batch
  counts from the moment it is recorded, before its announcement is signed, for a day of
  blocks, withdrawn or not: a removal signed may never be sent, and any account may execute
  an announcement once its delay has passed. The delay is never under that day, so what the
  chain executes was recorded more than a day before.
- What is still announced is bounded too (``MAX_OPEN``, twice the day's ceiling unless set):
  the batches of this journal the chain still lists, of whatever day, and those whose
  announcement may still be included. Days of announcements left unexecuted do not add up.
- It announces nothing while the chain lists, for the payer, an announcement its journal does
  not know: the key signed somewhere else, or another journal exists. A call listed more than
  once is one of these, and is not executed either: an execution removes only the
  announcements past their delay, and what it leaves is executable again.
- A signature is mortal: its era starts at a block the signer has seen final and lasts at
  most ``MAX_PAYOUT_ERA_PERIOD`` blocks.

What it cannot check is that the destinations are the miners the ledger owes: that is the
client's computation. A wrong or compromised client can announce up to the day's ceiling to
accounts of its choice. The ceiling and the delay bound it, and every announcement is kept
with its transfers for a reader to compare with its own computation
(``GET /v1/payout/sign/status``).

The mode is ``disabled`` unless the environment says otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import AsyncIterator, Mapping, Protocol, Sequence

from reliquary import payout_burn_account
from reliquary.ledger import watch_proof
from reliquary.signer.backend import _extrinsic_hash, _finalized_hash
from reliquary.signer.gamma_pay import format_gamma, parse_gamma
from reliquary.signer.journal import (
    JournalCeiling,
    JournalConflict,
    JournalInFlight,
    JournalOpen,
    JournalReplay,
    JournalUncertain,
    SignerJournal,
)
from reliquary.signer.protocol import (
    MAX_PAYOUT_TRANSFERS,
    PayoutSignRequest,
    PayoutSignResponse,
)

logger = logging.getLogger(__name__)

MODES = ("disabled", "live")
# The ceiling's window, and the delay the owner asked for: a day of blocks.
DAY_BLOCKS = 7200
# How far past its own finalized head the signer accepts an era's first block: a client that
# reads another node may be a few blocks ahead.
ERA_AHEAD_BLOCKS = 5
PROXY_TYPE = "Transfer"
SR25519 = 1
READ_TIMEOUT_SECONDS = 120.0
# A storage value as a node answers it: hex with its prefix, whole bytes. ``null`` says the item is not set.
_STORED_HEX = re.compile(r"0x(?:[0-9a-fA-F]{2})*")
_PREFIX = "RELIQUARY_PAYOUT_SIGNER_"
_SS58 = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{46,50}$")
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class PayoutRefused(Exception):
    """A signature the signer will not give. ``reason`` is safe to return to the caller."""

    def __init__(self, reason: str, status: int = 403) -> None:
        super().__init__(reason)
        self.reason, self.status = reason, int(status)


@dataclass(frozen=True)
class PayoutSignConfig:
    """What the payer may sign. Amounts are in alpha-rao."""

    netuid: int
    collector_coldkey: str
    collector_hotkey: str
    payer: str
    key_name: str
    min_delay_blocks: int
    max_per_day_rao: int
    max_per_batch_rao: int
    max_transfers: int
    mode: str = "live"
    # What may still be announced at once, of whatever day. None: twice the day's ceiling, the
    # batch of yesterday waiting for its delay and the one of today.
    max_open_rao: int | None = None

    def __post_init__(self) -> None:
        if self.min_delay_blocks < DAY_BLOCKS:
            raise ValueError(f"min_delay_blocks is at least the ceiling's window, {DAY_BLOCKS} blocks")
        if self.max_open_rao is None:
            object.__setattr__(self, "max_open_rao", 2 * self.max_per_day_rao)
        if self.max_open_rao < self.max_per_day_rao:
            raise ValueError("max_open_rao is at least max_per_day_rao: a day's batches are open for a day")

    def public(self) -> dict:
        return {
            "mode": self.mode,
            "netuid": self.netuid,
            "collector_coldkey": self.collector_coldkey,
            "collector_hotkey": self.collector_hotkey,
            "payer": self.payer,
            "min_delay_blocks": self.min_delay_blocks,
            "max_per_day": format_gamma(self.max_per_day_rao),
            "max_per_batch": format_gamma(self.max_per_batch_rao),
            "max_open": format_gamma(self.max_open_rao),
            "max_transfers": self.max_transfers,
        }


def payout_sign_config_from_env(env: Mapping[str, str]) -> PayoutSignConfig | None:
    """None when the payer is disabled, which is the default. Anything malformed stops the service.

    The ceilings are zero unless set: a live service with no ceiling signs no transfer.
    """

    def raw(name: str, default: str = "") -> str:
        value = str(env.get(_PREFIX + name) or "").strip()
        return value or default

    mode = raw("MODE", "disabled").lower()
    if mode not in MODES:
        raise RuntimeError(f"{_PREFIX}MODE must be one of {', '.join(MODES)}")
    if mode == "disabled":
        return None

    def required(name: str) -> str:
        value = raw(name)
        if not value:
            raise RuntimeError(f"{_PREFIX}{name} is required when the payer is not disabled")
        return value

    def address(name: str) -> str:
        value = required(name)
        if not _SS58.fullmatch(value):
            raise RuntimeError(f"{_PREFIX}{name} must be an ss58 address")
        return value

    def number(name: str, default: str, low: int, high: int) -> int:
        text = raw(name, default)
        if not text.isdigit() or not low <= int(text) <= high:
            raise RuntimeError(f"{_PREFIX}{name} must be a number from {low} to {high}")
        return int(text)

    netuid_text = required("NETUID")
    if not netuid_text.isdigit() or int(netuid_text) > 65535:
        raise RuntimeError(f"{_PREFIX}NETUID must be a subnet number")
    collector_coldkey, collector_hotkey = address("COLLECTOR_COLDKEY"), address("COLLECTOR_HOTKEY")
    payer = address("PAYER")
    if len({collector_coldkey, collector_hotkey, payer}) != 3:
        raise RuntimeError(
            f"{_PREFIX}PAYER, COLLECTOR_COLDKEY and COLLECTOR_HOTKEY are three different accounts"
        )
    key_name = required("KEY_NAME")
    if not _NAME.fullmatch(key_name):
        raise RuntimeError(f"{_PREFIX}KEY_NAME must be the name of a key file in the service's wallet")
    max_per_day = parse_gamma(raw("MAX_PER_DAY", "0"), _PREFIX + "MAX_PER_DAY")
    max_per_batch = (
        parse_gamma(raw("MAX_PER_BATCH"), _PREFIX + "MAX_PER_BATCH")
        if raw("MAX_PER_BATCH")
        else max_per_day
    )
    if max_per_batch > max_per_day:
        raise RuntimeError(f"{_PREFIX}MAX_PER_BATCH is at most {_PREFIX}MAX_PER_DAY")
    max_open = parse_gamma(raw("MAX_OPEN"), _PREFIX + "MAX_OPEN") if raw("MAX_OPEN") else 2 * max_per_day
    if max_open < max_per_day:
        raise RuntimeError(f"{_PREFIX}MAX_OPEN is at least {_PREFIX}MAX_PER_DAY")
    return PayoutSignConfig(
        mode=mode,
        netuid=int(netuid_text),
        collector_coldkey=collector_coldkey,
        collector_hotkey=collector_hotkey,
        payer=payer,
        key_name=key_name,
        # Never under the ceiling's window: an announcement the chain no longer lists, recorded
        # inside the window, can then only have never landed or been removed, not executed.
        min_delay_blocks=number("MIN_DELAY_BLOCKS", str(DAY_BLOCKS), DAY_BLOCKS, 10 * DAY_BLOCKS),
        max_per_day_rao=max_per_day,
        max_per_batch_rao=max_per_batch,
        max_transfers=number("MAX_TRANSFERS", "16", 1, MAX_PAYOUT_TRANSFERS),
        max_open_rao=max_open,
    )


@dataclass(frozen=True)
class PayoutChainView:
    """The finalized head and, read at it, the collector's proxies and the payer's announcements."""

    block_number: int
    # ``{"delegate", "proxy_type", "delay"}`` each, delegates as ss58.
    proxies: tuple[Mapping, ...]
    # ``{"real", "call_hash"}`` each: the account as ss58, the hash in lower-case hex.
    announcements: tuple[Mapping, ...] = ()


@dataclass(frozen=True)
class PayoutSignature:
    extrinsic_hash: str
    signature: bytes


class PayoutSession(Protocol):
    """One connection to the chain, for one request."""

    async def view(self) -> PayoutChainView: ...

    async def call_hash(self, transfers: Sequence[tuple[str, int]]) -> str:
        """The hash of the batch this runtime composes for ``transfers``. Nothing is signed."""
        ...

    async def sign(
        self,
        action: str,
        *,
        transfers: Sequence[tuple[str, int]],
        call_hash: str,
        nonce: int,
        era_block: int,
        era_period: int,
    ) -> PayoutSignature: ...


class PayoutBackend(Protocol):
    payer_address: str

    def payout_session(self) -> contextlib.AbstractAsyncContextManager[PayoutSession]: ...


class PayoutSigner:
    """Checks one request against the configuration, the chain and the journal, then signs."""

    def __init__(
        self, *, config: PayoutSignConfig, backend: PayoutBackend, journal: SignerJournal
    ) -> None:
        if backend.payer_address != config.payer:
            raise RuntimeError(f"the loaded payer key is not {_PREFIX}PAYER")
        self.config, self.backend, self.journal = config, backend, journal
        # One request at a time: the ceiling is read and written without another in between.
        self._lock = asyncio.Lock()
        # What the last request read of the payer's announcements on the chain; None before one.
        self._seen: dict | None = None
        self._listed: tuple[str, ...] = ()

    def status(self, limit: int = 10) -> dict:
        """The configuration and the latest announcements, each with what it would move.

        Everything here is on the chain or in the published receipts once the batch is paid,
        except that the chain shows an announcement's hash alone: these are the transfers the
        hash stands for, which a reader compares with its own computation of the day.
        """
        return {
            "config": self.config.public(),
            # As the last signing request read it at its finalized head, not read now: how many
            # announcements the chain listed for the payer, what of this journal was still open,
            # and the announcements this journal does not know (``{"real", "call_hash"}`` each,
            # with ``"listed"`` when the chain lists a call of the collector's more than once).
            "chain": self._seen,
            "room": self._room(),
            "recent": [
                {
                    "announcement_id": row.announcement_id,
                    "batch_id": row.batch_id,
                    "plan_digest": row.plan_digest,
                    "call_hash": row.call_hash,
                    "total": format_gamma(row.total_rao),
                    "total_rao": row.total_rao,
                    "transfers": [
                        {"coldkey": coldkey, "amount_rao": amount}
                        for coldkey, amount in row.transfers
                    ],
                    "block_number": row.block_number,
                    "expires_block": row.expires_block,
                    "state": row.state,
                }
                for row in self.journal.payout_recent(limit)
            ],
        }

    def _room(self) -> dict | None:
        """What one more announcement may still move under the ceilings, at the finalized head the last
        signing request read and with the journal as it stands now (the announcements recorded since
        included): the day's ceiling less what was recorded within a day of blocks of that head, the open
        ceiling less what may still be executed, and the ceiling per batch; ``left_rao``, the least of the
        three. None before a request has read the chain. A later head only lets older announcements out
        of the day and executions out of what is open: what is left there is at least this."""
        if self._seen is None:
            return None
        config, head = self.config, int(self._seen["block_number"])
        day_used = self.journal.payout_window_used_rao(after_block=head - DAY_BLOCKS)
        open_rao = self.journal.payout_open_rao(block_number=head, listed_calls=self._listed)
        day_left = max(0, config.max_per_day_rao - day_used)
        open_left = max(0, config.max_open_rao - open_rao)
        return {
            "block_number": head,
            "day_used_rao": day_used,
            "day_left_rao": day_left,
            "open_rao": open_rao,
            "open_left_rao": open_left,
            "max_per_batch_rao": config.max_per_batch_rao,
            "left_rao": min(day_left, open_left, config.max_per_batch_rao),
        }

    def _check_request(self, request: PayoutSignRequest) -> list[tuple[str, int]]:
        config = self.config
        if request.netuid != config.netuid:
            raise PayoutRefused("netuid_denied")
        transfers = [(t.coldkey, int(t.amount_rao)) for t in request.transfers]
        if len(transfers) > config.max_transfers:
            raise PayoutRefused("too_many_transfers")
        own = {config.collector_coldkey, config.collector_hotkey, config.payer}
        if any(coldkey in own for coldkey, _ in transfers):
            raise PayoutRefused("destination_denied")
        burn = payout_burn_account.PAYOUT_BURN_COLDKEY
        if burn is not None and len(transfers) > 1 and any(coldkey == burn for coldkey, _ in transfers):
            # The surplus moved to the burn account is a batch of its own: its announcement settles no
            # miner's obligation, and a reader tells it from a payment by its single destination.
            raise PayoutRefused("burn_transfer_not_alone")
        if sum(amount for _, amount in transfers) > config.max_per_batch_rao:
            raise PayoutRefused("batch_ceiling_exceeded")
        return transfers

    def _observe(self, view: PayoutChainView) -> tuple[list[str], list[dict]]:
        """(the calls the chain lists as announced by the payer for the collector, one per
        announcement; the payer's announcements this journal does not know: one for another
        account, one of a call no row names, or a call listed more than once, which this service
        never does). Only the payer's key puts an announcement there. Kept for ``status``."""
        collector = self.config.collector_coldkey
        listed = [a["call_hash"] for a in view.announcements if a.get("real") == collector]
        unknown = [dict(a) for a in view.announcements if a.get("real") != collector]
        copies = Counter(listed)
        strangers = set(self.journal.payout_unknown(list(copies)))
        for call, count in copies.items():
            if count > 1:
                unknown.append({"real": collector, "call_hash": call, "listed": count})
            elif call in strangers:
                unknown.append({"real": collector, "call_hash": call})
        open_rao = self.journal.payout_open_rao(block_number=view.block_number, listed_calls=listed)
        self._listed = tuple(listed)
        self._seen = {
            "block_number": view.block_number,
            "listed": len(view.announcements),
            "open": format_gamma(open_rao),
            "open_rao": open_rao,
            "unknown": unknown,
        }
        if unknown:
            logger.error(
                "the chain lists %d announcement(s) of the payer this journal does not know at block %d: %s",
                len(unknown), view.block_number,
                ", ".join(f"{a.get('call_hash')} for {a.get('real')}" for a in unknown),
            )
        return listed, unknown

    def _reserve(self, request: PayoutSignRequest) -> PayoutSignResponse | None:
        try:
            reservation = self.journal.reserve(
                operation_id=request.operation_id,
                kind="payout-sign",
                payload_digest=request.operation_id,
            )
        except (JournalReplay, JournalUncertain, JournalConflict) as exc:
            raise PayoutRefused("operation_conflict", 409) from exc
        if reservation.cached_response is None:
            return None
        cached = dict(reservation.cached_response)
        cached["cached"] = True
        return PayoutSignResponse.model_validate(cached)

    def _check_kept(self, request: PayoutSignRequest) -> None:
        """What the journal says of a request whose answer was kept: its batch was not withdrawn
        since. The removal of a batch is marked before it is signed so that nothing of the batch
        is signed after: a signature given before it is not handed out again either. Each is
        refused as the same request is when no answer was kept."""
        if request.action == "announce":
            if self.journal.payout_state(request.operation_id) != "signed":
                raise PayoutRefused("announcement_conflict", 409)
        elif self.journal.payout_signed(request.call_hash) is None:
            raise PayoutRefused("batch_not_announced_here", 409)

    def _check_proxy(self, view: PayoutChainView) -> None:
        config = self.config
        held = [proxy for proxy in view.proxies if proxy.get("delegate") == config.payer]
        delay = held[0].get("delay") if len(held) == 1 else None
        if (
            len(held) != 1
            or held[0].get("proxy_type") != PROXY_TYPE
            or isinstance(delay, bool) or not isinstance(delay, int)
            or delay < config.min_delay_blocks
        ):
            # One proxy and no other: the runtime runs a call under the first of a delegate's
            # proxies that fits, so a second one could let the payer's key skip the delay.
            raise PayoutRefused("payer_proxy_not_as_required", 409)

    @staticmethod
    def _check_era(request: PayoutSignRequest, view: PayoutChainView) -> None:
        if not view.block_number - request.era_period <= request.era_block <= (
            view.block_number + ERA_AHEAD_BLOCKS
        ):
            raise PayoutRefused("era_not_current", 409)

    def _check_chain(self, request: PayoutSignRequest, view: PayoutChainView) -> None:
        # A removal needs no proxy: the payer withdraws its own announcement, also after the
        # collector's coldkey took the proxy back.
        if request.action != "withdraw":
            self._check_proxy(view)
        if request.action == "announce" and any(
            announcement.get("real") == self.config.collector_coldkey
            and announcement.get("call_hash") == request.call_hash
            for announcement in view.announcements
        ):
            # A second announcement of a call is a second execution of it: an execution
            # removes only the announcements past their delay.
            raise PayoutRefused("already_announced", 409)
        self._check_era(request, view)

    async def _check_burn_watch(self, request: PayoutSignRequest, view: PayoutChainView,
                                transfers: Sequence[tuple[str, int]]) -> None:
        if request.action != "execute" or not any(
                coldkey == payout_burn_account.PAYOUT_BURN_COLDKEY for coldkey, _ in transfers):
            return
        heights = [a.get("height") for a in view.announcements
                   if a.get("real") == self.config.collector_coldkey and a.get("call_hash") == request.call_hash]
        if len(heights) != 1 or type(heights[0]) is not int:
            raise PayoutRefused("burn_announcement_unreadable", 409)
        reading = await watch_proof.read()
        verdict, _ = watch_proof.burn_transfer_verdict(
            reading, collector_coldkey=self.config.collector_coldkey, payer=self.config.payer,
            elapsed=watch_proof.elapsed_since(reading), wall_elapsed=watch_proof.wall_since(reading),
            earlier=None, call_hash=request.call_hash, announced_block=heights[0],
            amount_rao=transfers[0][1], head=view.block_number)
        if verdict != "approved":
            raise PayoutRefused("burn_watch_not_approved", 409)

    async def _give_again(
        self, request: PayoutSignRequest, kept: PayoutSignResponse, transfers: list[tuple[str, int]]
    ) -> PayoutSignResponse:
        """The answer kept for a request asked again: the same call, nonce and era, never a new
        signature, and only once the journal and the chain, read again at a finalized head,
        would still have it signed.

        A removal moves nothing and needs no proxy: it is given again as it is. An announcement
        or an execution is refused once its batch was withdrawn, while the payer's proxy is not
        as required, while the chain lists the call more than once, and once the signature's
        era is over. An announcement the chain already lists is not to be sent again: it is
        answered as ``announced``, whatever its era, so that the client reads the fate of that
        extrinsic from the chain and does not take the announcement for never sent.
        """
        if request.action == "withdraw":
            return kept
        self._check_kept(request)
        async with self.backend.payout_session() as session:
            view = await session.view()
            listed, unknown = self._observe(view)
            self._check_proxy(view)
            copies = listed.count(request.call_hash)
            if copies > 1:
                raise PayoutRefused("announced_more_than_once", 409)
            if request.action == "announce" and copies:
                return kept.model_copy(update={"announced": True})
            self._check_era(request, view)
            if request.action == "announce" and unknown:
                raise PayoutRefused("unknown_announcement_on_chain", 409)
            if await session.call_hash(transfers) != request.call_hash:
                raise PayoutRefused("call_hash_mismatch", 409)
            await self._check_burn_watch(request, view, transfers)
        return kept

    async def sign(self, request: PayoutSignRequest) -> PayoutSignResponse:
        transfers = self._check_request(request)
        async with self._lock:
            kept = self._reserve(request)
            if kept is not None:
                return await self._give_again(request, kept, transfers)
            announcement_id = None
            signed = False
            try:
                async with self.backend.payout_session() as session:
                    view = await session.view()
                    listed, unknown = self._observe(view)
                    self._check_chain(request, view)
                    if request.action != "withdraw":
                        composed = await session.call_hash(transfers)
                        if composed != request.call_hash:
                            # The client's runtime and the signer's compose different bytes.
                            raise PayoutRefused("call_hash_mismatch", 409)
                    if request.action == "announce":
                        if unknown:
                            # The key signed outside this service, or another journal exists:
                            # what is open cannot be counted. Executions and removals go on.
                            raise PayoutRefused("unknown_announcement_on_chain", 409)
                        try:
                            announcement_id = self.journal.payout_record(
                                operation_id=request.operation_id,
                                netuid=request.netuid,
                                call_hash=request.call_hash,
                                transfers=transfers,
                                block_number=view.block_number,
                                expires_block=request.era_block + request.era_period,
                                batch_id=str(request.batch_id),
                                plan_digest=str(request.plan_digest),
                                window_blocks=DAY_BLOCKS,
                                max_window_rao=self.config.max_per_day_rao,
                                listed_calls=listed,
                                max_open_rao=self.config.max_open_rao,
                            )
                        except JournalCeiling as exc:
                            raise PayoutRefused("day_ceiling_exceeded", 409) from exc
                        except JournalOpen as exc:
                            raise PayoutRefused("open_ceiling_exceeded", 409) from exc
                        except JournalInFlight as exc:
                            raise PayoutRefused("announcement_in_flight", 409) from exc
                        except JournalConflict as exc:
                            raise PayoutRefused("announcement_conflict", 409) from exc
                    elif request.action == "execute":
                        if self.journal.payout_signed(request.call_hash) is None:
                            raise PayoutRefused("batch_not_announced_here", 409)
                        if listed.count(request.call_hash) > 1:
                            # An execution now would leave the copies short of their delay on
                            # the chain, executable again. Its removal takes them all.
                            raise PayoutRefused("announced_more_than_once", 409)
                        await self._check_burn_watch(request, view, transfers)
                    elif self.journal.payout_withdraw(request.call_hash) == 0:
                        # Marked before the signature: once a removal may exist, no execution.
                        raise PayoutRefused("batch_not_announced_here", 409)
                    signature = await session.sign(
                        request.action,
                        transfers=transfers,
                        call_hash=request.call_hash,
                        nonce=request.nonce,
                        era_block=request.era_block,
                        era_period=request.era_period,
                    )
                    signed = True
                if announcement_id is not None:
                    self.journal.payout_mark(announcement_id, state="signed")
                response = PayoutSignResponse(
                    operation_id=request.operation_id,
                    payer=self.config.payer,
                    action=request.action,
                    call_hash=request.call_hash,
                    extrinsic_hash=signature.extrinsic_hash,
                    signature_hex=signature.signature.hex(),
                )
                self.journal.complete(request.operation_id, response.model_dump())
            except BaseException as exc:
                self.journal.fail_definite(request.operation_id, type(exc).__name__)
                if announcement_id is not None and not signed:
                    # Nothing was signed: the batch neither counts nor can be executed.
                    with contextlib.suppress(JournalConflict):
                        self.journal.payout_mark(announcement_id, state="unsigned")
                raise
        logger.info(
            "payout %s signed operation=%s batch=%s call=%s transfers=%d total=%s nonce=%d "
            "era=%d+%d",
            request.action, request.operation_id[:12], request.batch_id or "-",
            request.call_hash[:14], len(transfers),
            format_gamma(sum(amount for _, amount in transfers)), request.nonce,
            request.era_block, request.era_period,
        )
        return response


class _RecordingKey:
    """The payer's key, keeping the last signature it gave: the service returns it."""

    def __init__(self, keypair) -> None:
        self._keypair = keypair
        self.signature: bytes | None = None

    @property
    def ss58_address(self) -> str:
        return self._keypair.ss58_address

    @property
    def public_key(self) -> bytes:
        return self._keypair.public_key

    @property
    def crypto_type(self) -> int:
        return self._keypair.crypto_type

    def sign(self, data) -> bytes:
        self.signature = bytes(self._keypair.sign(data))
        return self.signature


def _address(value, ss58_format: int = 42):
    """A decoded AccountId as ss58: ss58 already, or its 32-byte public key."""
    from scalecodec.utils.ss58 import ss58_encode

    value = getattr(value, "value", value)
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, (list, tuple)) and len(value) == 32 and all(
            isinstance(b, int) and not isinstance(b, bool) and 0 <= b < 256 for b in value):
        value = bytes(value)
    if isinstance(value, (bytes, bytearray)) and len(value) == 32:
        return ss58_encode(bytes(value), ss58_format=ss58_format)
    if isinstance(value, str) and value.startswith("0x") and len(value) == 66:
        return ss58_encode(value, ss58_format=ss58_format)
    return value


def _hash32(value) -> str | None:
    """A decoded 32-byte hash as lower-case hex with its prefix; None when it is not one."""
    value = getattr(value, "value", value)
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, (list, tuple)) and len(value) == 32 and all(
            isinstance(b, int) and not isinstance(b, bool) and 0 <= b < 256 for b in value):
        value = bytes(value)
    if isinstance(value, (bytes, bytearray)) and len(value) == 32:
        return "0x" + bytes(value).hex()
    if isinstance(value, str) and re.fullmatch(r"0x[0-9a-fA-F]{64}", value):
        return value.lower()
    return None


class _ChainSession:
    """Composes the payer's calls and signs them with its key, over one connection.

    The calls are the ones ``reliquary.ledger.payout_chain.ProxySigner`` composes, written
    again here: the signer's image carries no ledger code. A test holds the two together.
    """

    def __init__(self, subtensor, keypair, config: PayoutSignConfig) -> None:
        self._subtensor, self._config = subtensor, config
        self._key = _RecordingKey(keypair)

    @staticmethod
    async def _read(coro):
        return await asyncio.wait_for(coro, timeout=READ_TIMEOUT_SECONDS)

    async def _stored(self, module: str, function: str, params: Sequence, block_hash: str):
        """The value of storage item ``module.function`` (keyed by ``params``) at ``block_hash``,
        decoded as the SDK's ``query`` decodes it.

        It is read with ``state_getStorage``. A node's JSON-RPC error (a state it pruned, a
        block it does not hold, a limit it applies) raises: ``query`` would decode it as the
        item's empty default, and the payer would read as announcing nothing, or the collector
        as having no proxy. The value must be an explicit ``null`` or a string of hex with its
        ``0x`` and whole bytes; anything else (a list, a number, hex without its prefix or of an
        odd length) raises too. Only an item the node answers is not set (``null``) reads as its
        default, as the runtime defines it.
        """
        from async_substrate_interface.errors import SubstrateRequestException

        substrate = self._subtensor.substrate
        try:
            runtime = await self._read(substrate.init_runtime(block_hash=block_hash))
            pallet = runtime.metadata.get_metadata_pallet(module)
            item = pallet.get_storage_function(function) if pallet else None
            if item is None:
                raise RuntimeError(f"the runtime at the finalized head has no storage {module}.{function}")
            key = await self._read(substrate.create_storage_key(
                module, function, list(params), block_hash=block_hash,
            ))
            answer = await self._read(substrate.rpc_request("state_getStorage", [key.to_hex(), block_hash]))
        except SubstrateRequestException as exc:
            raise RuntimeError(
                f"{module}.{function} could not be read at the finalized head: the node answered an "
                f"error ({exc})"
            ) from exc
        if not isinstance(answer, Mapping) or "result" not in answer or "error" in answer:
            raise RuntimeError(
                f"{module}.{function} could not be read at the finalized head: the node answered "
                f"{answer!r}"
            )
        raw, type_string = answer["result"], item.get_value_type_string()
        if raw is not None and not (isinstance(raw, str) and _STORED_HEX.fullmatch(raw)):
            raise RuntimeError(
                f"{module}.{function} could not be read at the finalized head: the node answered "
                f"{raw!r} as its value, not null or hex"
            )
        try:
            if raw is None:
                if item.value["modifier"] != "Default":
                    return None
                # The runtime's own default, from its metadata.
                default = item.value_object["default"].value_object
                data = bytes.fromhex(default[2:]) if isinstance(default, str) else bytes(default)
            else:
                data = bytes.fromhex(raw[2:])
            return await self._read(substrate.decode_scale(type_string, data, runtime=runtime))
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                f"{module}.{function} at the finalized head does not decode as {type_string}"
            ) from exc

    async def view(self) -> PayoutChainView:
        """The finalized head and, at that block, the proxies of the collector's coldkey and
        the payer's announcements.

        A value that is not ``(definitions, deposit)`` is refused, and so is a read the node
        answers with an error: it is not taken for no proxy or for no announcement.
        """
        substrate = self._subtensor.substrate
        # Anything but a block hash is refused before any read: with no hash, the reads would be
        # made at the node's best block.
        head = _finalized_hash(await self._read(substrate.get_chain_finalised_head()))
        number = await self._read(substrate.get_block_number(head))
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise RuntimeError("the finalized head has no block number")
        stored = await self._stored("Proxy", "Proxies", [self._config.collector_coldkey], head)
        value = getattr(stored, "value", stored)
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or not isinstance(value[0], (list, tuple))
        ):
            raise RuntimeError("the collector's proxies are unreadable")
        proxies = []
        for definition in value[0]:
            if not isinstance(definition, Mapping):
                raise RuntimeError("a proxy definition is unreadable")
            kind = definition.get("proxy_type")
            if isinstance(kind, Mapping) and len(kind) == 1:
                kind = next(iter(kind))
            proxies.append({
                "delegate": _address(definition.get("delegate")),
                "proxy_type": kind,
                "delay": definition.get("delay"),
            })
        stored = await self._stored("Proxy", "Announcements", [self._config.payer], head)
        value = getattr(stored, "value", stored)
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or not isinstance(value[0], (list, tuple))
        ):
            raise RuntimeError("the payer's announcements are unreadable")
        announcements = []
        for announcement in value[0]:
            real = _address(announcement.get("real")) if isinstance(announcement, Mapping) else None
            call_hash = _hash32(announcement.get("call_hash")) if real is not None else None
            if not isinstance(real, str) or call_hash is None:
                raise RuntimeError("an announcement is unreadable")
            height = announcement.get("height")
            announcements.append({"real": real, "call_hash": call_hash,
                                  **({"height": height} if type(height) is int and 0 < height <= number else {})})
        return PayoutChainView(
            block_number=int(number), proxies=tuple(proxies), announcements=tuple(announcements),
        )

    async def _batch(self, transfers: Sequence[tuple[str, int]]):
        config = self._config
        calls = [
            await self._subtensor.compose_call("SubtensorModule", "transfer_stake", {
                "destination_coldkey": coldkey, "hotkey": config.collector_hotkey,
                "origin_netuid": config.netuid, "destination_netuid": config.netuid,
                "alpha_amount": int(amount),
            })
            for coldkey, amount in transfers
        ]
        return await self._subtensor.compose_call("Utility", "batch_all", {"calls": calls})

    async def call_hash(self, transfers: Sequence[tuple[str, int]]) -> str:
        """BlakeTwo256 of the batch's encoding: the hash ``Proxy.announce`` names."""
        batch = await self._batch(transfers)
        data = getattr(getattr(batch, "data", None), "data", None)
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise RuntimeError("the batch's encoding could not be read")
        return "0x" + hashlib.blake2b(bytes(data), digest_size=32).hexdigest()

    async def sign(self, action: str, *, transfers, call_hash: str, nonce: int, era_block: int,
                   era_period: int) -> PayoutSignature:
        config, compose = self._config, self._subtensor.compose_call
        if action == "announce":
            call = await compose("Proxy", "announce", {
                "real": config.collector_coldkey, "call_hash": call_hash,
            })
        elif action == "execute":
            call = await compose("Proxy", "proxy_announced", {
                "delegate": config.payer, "real": config.collector_coldkey,
                "force_proxy_type": PROXY_TYPE, "call": await self._batch(transfers),
            })
        elif action == "withdraw":
            call = await compose("Proxy", "remove_announcement", {
                "real": config.collector_coldkey, "call_hash": call_hash,
            })
        else:  # pragma: no cover - the request model allows three actions
            raise RuntimeError(f"unknown payout action {action!r}")
        self._key.signature = None
        extrinsic = await self._read(self._subtensor.substrate.create_signed_extrinsic(
            call=call, keypair=self._key,
            era={"period": int(era_period), "current": int(era_block)}, nonce=int(nonce),
        ))
        if self._key.signature is None:
            raise RuntimeError("the chain library signed nothing with the payer's key")
        return PayoutSignature(
            extrinsic_hash=_extrinsic_hash(extrinsic), signature=self._key.signature,
        )


class BittensorPayoutBackend:
    """Loads the payer's key from the service's wallet folder and signs with it."""

    def __init__(
        self,
        *,
        wallet_name: str,
        wallet_path: str,
        network: str,
        config: PayoutSignConfig,
    ) -> None:
        import bittensor as bt

        self._bt = bt
        # A key file in the format of a hotkey (``reliquary.signer.payout_keygen`` writes it):
        # not encrypted, readable by the service alone.
        keypair = bt.Wallet(name=wallet_name, hotkey=config.key_name, path=wallet_path).hotkey
        self.payer_address = str(keypair.ss58_address)
        if self.payer_address != config.payer:
            raise RuntimeError(f"the loaded payer key is not {_PREFIX}PAYER")
        if int(getattr(keypair, "crypto_type", SR25519)) != SR25519:
            raise RuntimeError("the payer key must be an sr25519 key")
        self._keypair, self._config, self.network = keypair, config, network

    @contextlib.asynccontextmanager
    async def payout_session(self) -> AsyncIterator[PayoutSession]:
        subtensor = self._bt.AsyncSubtensor(network=self.network)
        await asyncio.wait_for(subtensor.initialize(), timeout=120.0)
        try:
            yield _ChainSession(subtensor, self._keypair, self._config)
        finally:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(subtensor.close(), timeout=5.0)


__all__ = [
    "BittensorPayoutBackend",
    "DAY_BLOCKS",
    "PayoutBackend",
    "PayoutChainView",
    "PayoutRefused",
    "PayoutSession",
    "PayoutSignConfig",
    "PayoutSignature",
    "PayoutSigner",
    "payout_sign_config_from_env",
]
