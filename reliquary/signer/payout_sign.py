"""The payer's signatures for collector payouts: announce a batch, execute it, or withdraw it.

The payer is an account that holds a ``Transfer`` proxy with a delay on the collector's coldkey
(``docs/runbooks/collector-payouts.md``). Its key lives in the signer. ``reliquary ledger pay``
sends destinations and amounts; the signer composes the calls itself from its configuration,
signs, and returns the signature. It sends nothing to the chain.

- Three calls only: ``Proxy.announce`` of a batch's hash, ``Proxy.proxy_announced`` of a batch
  whose announcement it signed, and ``Proxy.remove_announcement``. Never ``Proxy.proxy``: no
  stake leaves without the delay.
- The subnet, the collector's coldkey and its hotkey are fixed by configuration. Every batch
  is a ``batch_all`` of ``transfer_stake`` from that hotkey, on that subnet.
- It signs only while the chain shows the payer's ``Transfer`` proxy on the collector's
  coldkey with at least the configured delay.
- Amounts are bounded per batch and per day of blocks. A batch counts from the moment it is
  recorded, before its announcement is signed, until its withdrawal is signed.
- A signature is mortal: its era starts at a block the signer has seen final and lasts at
  most ``MAX_PAYOUT_ERA_PERIOD`` blocks.

What it cannot check is that the destinations are the miners the ledger owes: that is the
client's computation. The ceiling and the delay bound what a wrong client can do, and for how
long before the collector's coldkey rejects it.

The mode is ``disabled`` unless the environment says otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
from dataclasses import dataclass
from typing import AsyncIterator, Mapping, Protocol, Sequence

from reliquary.signer.backend import _extrinsic_hash
from reliquary.signer.gamma_pay import format_gamma, parse_gamma
from reliquary.signer.journal import (
    JournalCeiling,
    JournalConflict,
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
_PREFIX = "RELIQUARY_SIGNER_PAYOUT_"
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
            "max_transfers": self.max_transfers,
        }


def payout_sign_config_from_env(env: Mapping[str, str]) -> PayoutSignConfig | None:
    """None when the payer is disabled, which is the default. Anything malformed stops the signer."""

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
        raise RuntimeError(f"{_PREFIX}KEY_NAME must be the name of a key file in the signer's wallet")
    max_per_day = parse_gamma(required("MAX_PER_DAY"), _PREFIX + "MAX_PER_DAY")
    max_per_batch = (
        parse_gamma(raw("MAX_PER_BATCH"), _PREFIX + "MAX_PER_BATCH")
        if raw("MAX_PER_BATCH")
        else max_per_day
    )
    if not 0 < max_per_batch <= max_per_day:
        raise RuntimeError(f"{_PREFIX} limits must satisfy 0 < MAX_PER_BATCH <= MAX_PER_DAY")
    return PayoutSignConfig(
        mode=mode,
        netuid=int(netuid_text),
        collector_coldkey=collector_coldkey,
        collector_hotkey=collector_hotkey,
        payer=payer,
        key_name=key_name,
        min_delay_blocks=number("MIN_DELAY_BLOCKS", str(DAY_BLOCKS), 1, 10 * DAY_BLOCKS),
        max_per_day_rao=max_per_day,
        max_per_batch_rao=max_per_batch,
        max_transfers=number("MAX_TRANSFERS", "16", 1, MAX_PAYOUT_TRANSFERS),
    )


@dataclass(frozen=True)
class PayoutChainView:
    """The finalized head and the collector's proxies read at it."""

    block_number: int
    # ``{"delegate", "proxy_type", "delay"}`` each, delegates as ss58.
    proxies: tuple[Mapping, ...]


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

    def status(self) -> dict:
        return {
            "config": self.config.public(),
            "recent": [
                {
                    "announcement_id": row.announcement_id,
                    "call_hash": row.call_hash,
                    "total": format_gamma(row.total_rao),
                    "transfers": len(row.transfers),
                    "block_number": row.block_number,
                    "state": row.state,
                }
                for row in self.journal.payout_recent(10)
            ],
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
        if sum(amount for _, amount in transfers) > config.max_per_batch_rao:
            raise PayoutRefused("batch_ceiling_exceeded")
        return transfers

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

    def _check_chain(self, request: PayoutSignRequest, view: PayoutChainView) -> None:
        config = self.config
        held = [
            proxy for proxy in view.proxies
            if proxy.get("delegate") == config.payer and proxy.get("proxy_type") == PROXY_TYPE
        ]
        delays = [proxy.get("delay") for proxy in held]
        # A removal needs no proxy: the payer withdraws its own announcement, also after the
        # collector's coldkey took the proxy back.
        if request.action != "withdraw" and (not held or any(
            isinstance(delay, bool) or not isinstance(delay, int)
            or delay < config.min_delay_blocks
            for delay in delays
        )):
            # Every Transfer proxy the payer holds must carry the delay: the runtime would let
            # an execution through the shortest one.
            raise PayoutRefused("payer_proxy_missing_or_delay_too_short", 409)
        if not view.block_number - request.era_period <= request.era_block <= (
            view.block_number + ERA_AHEAD_BLOCKS
        ):
            raise PayoutRefused("era_not_current", 409)

    async def sign(self, request: PayoutSignRequest) -> PayoutSignResponse:
        transfers = self._check_request(request)
        async with self._lock:
            cached = self._reserve(request)
            if cached is not None:
                return cached
            announcement_id = None
            signed = False
            try:
                async with self.backend.payout_session() as session:
                    view = await session.view()
                    self._check_chain(request, view)
                    if request.action != "withdraw":
                        composed = await session.call_hash(transfers)
                        if composed != request.call_hash:
                            # The client's runtime and the signer's compose different bytes.
                            raise PayoutRefused("call_hash_mismatch", 409)
                    if request.action == "announce":
                        try:
                            announcement_id = self.journal.payout_record(
                                operation_id=request.operation_id,
                                netuid=request.netuid,
                                call_hash=request.call_hash,
                                transfers=transfers,
                                block_number=view.block_number,
                                window_blocks=DAY_BLOCKS,
                                max_window_rao=self.config.max_per_day_rao,
                            )
                        except JournalCeiling as exc:
                            raise PayoutRefused("day_ceiling_exceeded", 409) from exc
                        except JournalConflict as exc:
                            raise PayoutRefused("announcement_conflict", 409) from exc
                    elif request.action == "execute":
                        if self.journal.payout_signed(request.call_hash) is None:
                            raise PayoutRefused("batch_not_announced_here", 409)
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
            "payout %s signed operation=%s call=%s transfers=%d total=%s nonce=%d era=%d+%d",
            request.action, request.operation_id[:12], request.call_hash[:14], len(transfers),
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

    async def view(self) -> PayoutChainView:
        """The finalized head and, at that block, the proxies of the collector's coldkey.

        A value that is not ``(definitions, deposit)`` is refused. A node's error decodes as
        no proxy at all, which the caller refuses as well.
        """
        substrate = self._subtensor.substrate
        head = await self._read(substrate.get_chain_finalised_head())
        if not head:
            raise RuntimeError("the node gave no finalized head")
        number = await self._read(substrate.get_block_number(head))
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise RuntimeError("the finalized head has no block number")
        stored = await self._read(substrate.query(
            "Proxy", "Proxies", [self._config.collector_coldkey], block_hash=head,
        ))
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
        return PayoutChainView(block_number=int(number), proxies=tuple(proxies))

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
    """Loads the payer's key from the signer's wallet folder and signs with it."""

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
        # A key file beside the signer's hotkey, in the same format: not encrypted, readable
        # by the signer alone.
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
