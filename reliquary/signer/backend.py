"""Wallet-owning backend for the narrow signer service."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence


# The chain refills what a deposit's daily spend cap allows by the cap over this many blocks.
GAMMA_REFILL_BLOCKS = 7200
# A storage value as a node answers it: hex with its prefix, whole bytes. ``null`` says the item is not set.
_STORED_HEX = re.compile(r"0x(?:[0-9a-fA-F]{2})*")
# A block hash as a node answers it: 32 bytes of hex with their prefix.
_BLOCK_HASH = re.compile(r"0x[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class ChainResult:
    accepted: bool
    message: str


@dataclass(frozen=True)
class GammaChainState:
    """The signer hotkey's gamma on one subnet, read at one finalized block. Amounts in gamma-rao."""

    block_number: int
    block_hash: str
    # The url the chain holds for the service hotkey; None when it has no service on the subnet.
    service_url: str | None
    # None when the signer hotkey has no deposit on the subnet.
    balance_rao: int | None
    # None when the deposit has no daily spend cap; 0 pauses it.
    daily_spend_cap_rao: int | None
    # What that cap lets the hotkey spend at this block, where the chain refuses more; None
    # without a cap. It only grows until the next spend.
    spend_allowance_rao: int | None
    # Everything the signer hotkey has spent at the service so far. It only grows.
    spent_rao: int


def _plain(value):
    return getattr(value, "value", value)


def _amount(value, name: str) -> int:
    value = _plain(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"gamma {name} is unreadable")
    return int(value)


def _spend_cap(value, block_number: int) -> tuple[int | None, int | None]:
    """A deposit's daily spend cap and what it allows at ``block_number``; None twice without one.

    The chain keeps the cap with a bucket, ``{cap, bucket: (allowed, block)}``: what was allowed
    at that block, refilled by the cap every ``GAMMA_REFILL_BLOCKS``, up to the cap.
    """
    value = _plain(value)
    if value is None:
        return None, None
    bucket = _plain(value.get("bucket")) if isinstance(value, dict) else None
    if not isinstance(bucket, (list, tuple)) or len(bucket) != 2:
        raise RuntimeError("gamma daily spend cap is unreadable")
    cap = _amount(value.get("cap"), "daily spend cap")
    allowed = _amount(bucket[0], "daily spend cap")
    since = _amount(bucket[1], "daily spend cap")
    refill = cap * max(0, block_number - since) // GAMMA_REFILL_BLOCKS
    return cap, min(cap, allowed + refill)


def _service_url(value) -> str | None:
    value = _plain(value)
    if value is None:
        return None
    url = _plain(value.get("url")) if isinstance(value, dict) else None
    if isinstance(url, (bytes, bytearray)):
        url = bytes(url).decode("utf-8", "strict")
    elif isinstance(url, str) and url.startswith("0x"):
        url = bytes.fromhex(url[2:]).decode("utf-8", "strict")
    if not isinstance(url, str) or not url:
        raise RuntimeError("gamma service entry is unreadable")
    return url


def _finalized_hash(value) -> str:
    """The finalized head's hash as the node answered it, checked before anything is read at it.

    Anything but a block hash raises. Given no hash (``null``), the SDK reads the block number,
    the runtime and storage at the node's best block, which may not be finalized.
    """
    if not isinstance(value, str) or not _BLOCK_HASH.fullmatch(value):
        raise RuntimeError(f"the node gave no finalized head: it answered {value!r}")
    return value


async def _stored(substrate, runtime, module: str, function: str, params: Sequence, block_hash: str):
    """The value of storage item ``module.function`` (keyed by ``params``) at ``block_hash``,
    decoded with that block's ``runtime`` as the SDK's ``query`` decodes it.

    It is read with ``state_getStorage``. ``query`` decodes a node's JSON-RPC error (a limit it
    applies, a state it pruned) as the item's default: no deposit, nothing spent, no service.
    Here such an answer raises, and so does an answer that is not a mapping with a ``result``
    and no ``error``, or a value that is not an explicit ``null`` or a string of hex with its
    ``0x`` and whole bytes. Only an item the node answers is not set (``null``) reads as its
    default, as the runtime defines it, or as None for an item without one.
    """
    from async_substrate_interface.errors import SubstrateRequestException

    pallet = runtime.metadata.get_metadata_pallet(module)
    item = pallet.get_storage_function(function) if pallet else None
    if item is None:
        raise RuntimeError(f"the runtime at the finalized head has no storage {module}.{function}")
    try:
        key = await substrate.create_storage_key(module, function, list(params), block_hash=block_hash)
        answer = await substrate.rpc_request("state_getStorage", [key.to_hex(), block_hash])
    except SubstrateRequestException as exc:
        raise RuntimeError(
            f"gamma {function} could not be read at the finalized head: the node answered an error ({exc})"
        ) from exc
    if not isinstance(answer, Mapping) or "result" not in answer or "error" in answer:
        raise RuntimeError(
            f"gamma {function} could not be read at the finalized head: the node answered {answer!r}"
        )
    raw, type_string = answer["result"], item.get_value_type_string()
    if raw is not None and not (isinstance(raw, str) and _STORED_HEX.fullmatch(raw)):
        raise RuntimeError(
            f"gamma {function} could not be read at the finalized head: the node answered {raw!r} "
            f"as its value, not null or hex"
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
        return await substrate.decode_scale(type_string, data, runtime=runtime)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"gamma {function} at the finalized head does not decode as {type_string}") from exc


def _extrinsic_hash(extrinsic) -> str:
    digest = getattr(extrinsic, "extrinsic_hash", None)
    if isinstance(digest, (bytes, bytearray)) and len(digest) == 32:
        return "0x" + bytes(digest).hex()
    if isinstance(digest, str) and len(digest.removeprefix("0x")) == 64:
        return "0x" + digest.removeprefix("0x").lower()
    data = getattr(getattr(extrinsic, "data", None), "data", None)
    if not isinstance(data, (bytes, bytearray)):
        raise RuntimeError("signed extrinsic has no readable hash")
    return "0x" + hashlib.blake2b(bytes(data), digest_size=32).hexdigest()


async def weights_submission_wait_blocks(
    subtensor, netuid: int, hotkey: str, *, block: int | None = None,
) -> int:
    """Mirror the SDK's strict rate-limit gate before reserving a signer epoch."""
    if block is None:
        block = await asyncio.wait_for(
            subtensor.get_current_block(), timeout=30.0,
        )
    uid = await asyncio.wait_for(
        subtensor.get_uid_for_hotkey_on_subnet(hotkey, netuid, block=block),
        timeout=30.0,
    )
    if uid is None:
        raise RuntimeError("weight signer hotkey is not registered")
    elapsed, limit = await asyncio.wait_for(
        asyncio.gather(
            subtensor.blocks_since_last_update(netuid, uid, block=block),
            subtensor.weights_rate_limit(netuid, block=block),
        ),
        timeout=30.0,
    )
    if elapsed is None or limit is None:
        raise RuntimeError("weight rate-limit state is unavailable")
    return max(0, int(limit) + 1 - int(elapsed))


class SignerBackend(Protocol):
    hotkey_address: str

    def sign_checkpoint(self, payload: bytes) -> bytes: ...

    def sign_rl_index(self, payload: bytes) -> bytes: ...

    def sign_rl_observation(self, payload: bytes) -> bytes: ...

    def sign_gamma_link(self, payload: bytes) -> bytes: ...

    async def set_weights(
        self, *, netuid: int, uids: list[int], weights: list[float]
    ) -> ChainResult: ...

    async def serve_axon(self, *, netuid: int, ip: str, port: int) -> ChainResult: ...

    async def gamma_state(self, *, netuid: int, service: str) -> GammaChainState: ...

    async def gamma_spend(
        self,
        *,
        netuid: int,
        service: str,
        amount_rao: int,
        era_period: int,
        era_current: int,
        on_signed: Callable[[str], None],
    ) -> ChainResult: ...


class BittensorSignerBackend:
    """Loads one hotkey and constructs all chain calls inside signer-01."""

    def __init__(
        self,
        *,
        wallet_name: str,
        hotkey_name: str,
        wallet_path: str,
        network: str,
        expected_hotkey: str,
        chain_timeout_seconds: float = 240.0,
    ) -> None:
        import bittensor as bt

        self._bt = bt
        self.wallet = bt.Wallet(
            name=wallet_name,
            hotkey=hotkey_name,
            path=wallet_path,
        )
        self.hotkey_address = str(self.wallet.hotkey.ss58_address)
        if self.hotkey_address != expected_hotkey:
            raise RuntimeError(
                "loaded signer hotkey does not match RELIQUARY_SIGNER_EXPECTED_HOTKEY"
            )
        self.network = network
        self.chain_timeout_seconds = float(chain_timeout_seconds)

    def sign_checkpoint(self, payload: bytes) -> bytes:
        signature = bytes(self.wallet.hotkey.sign(payload))
        verifier = self._bt.Keypair(ss58_address=self.hotkey_address)
        if not verifier.verify(data=payload, signature=signature):
            raise RuntimeError(
                "signer produced a checkpoint signature it cannot verify"
            )
        return signature

    def sign_rl_index(self, payload: bytes) -> bytes:
        """The service hands only a validated index's ``index_signing_payload``."""
        return self.sign_checkpoint(payload)

    def sign_rl_observation(self, payload: bytes) -> bytes:
        """The service hands only a validated head's or page's ``document_signing_payload``."""
        return self.sign_checkpoint(payload)

    def sign_gamma_link(self, payload: bytes) -> bytes:
        """The service hands only the UTF-8 bytes of a link message it has checked."""
        return self.sign_checkpoint(payload)

    async def _subtensor(self):
        subtensor = self._bt.AsyncSubtensor(network=self.network)
        await asyncio.wait_for(subtensor.initialize(), timeout=120.0)
        return subtensor

    @staticmethod
    async def _close(subtensor) -> None:
        if subtensor is None:
            return
        try:
            await asyncio.wait_for(subtensor.close(), timeout=5.0)
        except Exception:
            pass

    async def set_weights(
        self, *, netuid: int, uids: list[int], weights: list[float]
    ) -> ChainResult:
        subtensor = await self._subtensor()
        try:
            wait_blocks = await weights_submission_wait_blocks(
                subtensor, netuid, self.hotkey_address,
            )
            if wait_blocks:
                return ChainResult(
                    accepted=False,
                    message=f"weights_rate_limited: retry_after_blocks={wait_blocks}",
                )
            response = await asyncio.wait_for(
                subtensor.set_weights(
                    wallet=self.wallet,
                    netuid=int(netuid),
                    uids=list(uids),
                    weights=list(weights),
                ),
                timeout=self.chain_timeout_seconds,
            )
            accepted = bool(getattr(response, "success", False))
            message = str(
                getattr(response, "message", None)
                or ("accepted" if accepted else "SDK rejected weights without a reason")
            )[:500]
            return ChainResult(accepted=accepted, message=message)
        finally:
            await self._close(subtensor)

    async def serve_axon(self, *, netuid: int, ip: str, port: int) -> ChainResult:
        subtensor = await self._subtensor()
        try:
            axon = self._bt.Axon(
                wallet=self.wallet,
                ip=ip,
                port=int(port),
                external_ip=ip,
                external_port=int(port),
            )
            response = await asyncio.wait_for(
                subtensor.serve_axon(
                    netuid=int(netuid),
                    axon=axon,
                    wait_for_inclusion=True,
                    wait_for_finalization=False,
                    raise_error=False,
                ),
                timeout=self.chain_timeout_seconds,
            )
            accepted_value = getattr(response, "success", None)
            if accepted_value is None:
                accepted_value = getattr(response, "is_success", False)
            message = str(getattr(response, "message", None) or "")[:500]
            return ChainResult(accepted=bool(accepted_value), message=message)
        finally:
            await self._close(subtensor)

    async def gamma_state(self, *, netuid: int, service: str) -> GammaChainState:
        """One consistent read at the finalized head: service entry, deposit, spent total.

        A finalized head that is not a block hash, a read the node answers with an error, or
        a value that is not null or hex raises before anything is decided: the pass stops there,
        an open payment stays as it is, and the next pass reads again.
        """
        subtensor = await self._subtensor()
        try:
            substrate = subtensor.substrate
            block_hash = _finalized_hash(await asyncio.wait_for(
                substrate.get_chain_finalised_head(), timeout=30.0,
            ))
            block_number = await asyncio.wait_for(
                substrate.get_block_number(block_hash), timeout=30.0,
            )
            runtime = await asyncio.wait_for(
                substrate.init_runtime(block_hash=block_hash), timeout=60.0,
            )
            deposit, spent, registered = await asyncio.wait_for(
                asyncio.gather(
                    _stored(
                        substrate, runtime, "SubtensorModule", "GammaDeposits",
                        [int(netuid), self.hotkey_address], block_hash,
                    ),
                    _stored(
                        substrate, runtime, "SubtensorModule", "GammaSpent",
                        [int(netuid), service, self.hotkey_address], block_hash,
                    ),
                    _stored(
                        substrate, runtime, "SubtensorModule", "Services",
                        [int(netuid), service], block_hash,
                    ),
                ),
                timeout=60.0,
            )
        finally:
            await self._close(subtensor)
        deposit = _plain(deposit)
        if deposit is not None and not isinstance(deposit, dict):
            raise RuntimeError("gamma deposit is unreadable")
        block_number = _amount(block_number, "block number")
        cap, allowance = _spend_cap(
            None if deposit is None else deposit.get("daily_spend_cap"), block_number,
        )
        spent = _plain(spent)
        return GammaChainState(
            block_number=block_number,
            block_hash=str(block_hash),
            service_url=_service_url(registered),
            balance_rao=None if deposit is None else _amount(deposit.get("balance"), "balance"),
            daily_spend_cap_rao=cap,
            spend_allowance_rao=allowance,
            spent_rao=0 if spent is None else _amount(spent, "spent total"),
        )

    async def gamma_spend(
        self,
        *,
        netuid: int,
        service: str,
        amount_rao: int,
        era_period: int,
        era_current: int,
        on_signed: Callable[[str], None],
    ) -> ChainResult:
        """Spend from the signer hotkey's own deposit at ``service``. The hotkey signs; no fee.

        The extrinsic is mortal: it cannot enter a block after ``era_current + era_period``.
        ``on_signed`` runs once it is signed and before it is sent, with its hash, so that the
        caller records that it may land. An error after that leaves the outcome unknown.
        """
        subtensor = await self._subtensor()
        try:
            substrate = subtensor.substrate
            call = await asyncio.wait_for(
                substrate.compose_call(
                    call_module="SubtensorModule",
                    call_function="spend_gamma",
                    call_params={
                        "service": service,
                        "netuid": int(netuid),
                        "amount": int(amount_rao),
                    },
                ),
                timeout=60.0,
            )
            extrinsic = await asyncio.wait_for(
                substrate.create_signed_extrinsic(
                    call=call,
                    keypair=self.wallet.hotkey,
                    era={"period": int(era_period), "current": int(era_current)},
                ),
                timeout=60.0,
            )
            on_signed(_extrinsic_hash(extrinsic))
            receipt = await asyncio.wait_for(
                substrate.submit_extrinsic(
                    extrinsic, wait_for_inclusion=True, wait_for_finalization=False,
                ),
                timeout=self.chain_timeout_seconds,
            )
            accepted = bool(await asyncio.wait_for(receipt.is_success, timeout=60.0))
            message = "included"
            if not accepted:
                message = str(
                    await asyncio.wait_for(receipt.error_message, timeout=60.0)
                    or "included without success"
                )[:500]
            return ChainResult(accepted=accepted, message=message)
        finally:
            await self._close(subtensor)
