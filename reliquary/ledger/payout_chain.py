"""The payer's chain, through the SDK: reads at given blocks, and the one write.

``SubtensorPayoutChain`` reads the collector's stake and nonce, a hotkey's
owner, the subnet's owner, block times and a block's extrinsics and events (an
archive node, for blocks days back), and sends a signed batch without waiting:
the payer reads what became of it from the chain (``payout.resolve_batch``).

Every read is made at an explicit block hash, and a value that cannot be right
raises ``ChainReadError`` instead of being returned. The SDK's storage reads
(``query``) do not check a node's JSON-RPC errors: they decode one as the
storage's empty default (a nonce of 0, no announcement, no proxy, no events).
A state the node has pruned answers with such an error. So the storage this
module reads is read with ``state_getStorage`` itself (``_stored``): an error
raises, a value that is not null or prefixed hex of whole bytes raises, and
only an item the node says is not set reads as its default. A
block number with no hash on the node answering, a block that cannot be
fetched, an account with no provider and a zero time are refused as well.

``WalletSigner`` signs one ``Utility.batch_all`` of
``SubtensorModule.transfer_stake`` calls with the collector's coldkey, at the
nonce and the mortal era it is given. ``ProxySigner`` signs the same batch
inside ``Proxy.proxy``, with the key of a payer that holds a ``Transfer`` proxy
on the collector's coldkey: the coldkey itself signs nothing. When that proxy
has a delay, it signs instead ``Proxy.announce`` of the batch's hash, later
``Proxy.proxy_announced`` of the batch, or ``Proxy.remove_announcement``. Only
``reliquary ledger pay --execute`` builds either.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Mapping, Sequence

from reliquary.ledger.payout import (
    PAYER_PROXY_TYPE,
    ChainRateLimited,
    ChainReadError,
    Inclusion,
    PayoutError,
    PoolRejected,
    SignedBatch,
    Transfer,
)

READ_TIMEOUT_SECONDS = 120.0
# To open the node a transaction is sent on, when it is not the one read.
SEND_OPEN_SECONDS = 60.0
# A storage value as a node answers it: hex with its prefix, whole bytes. ``null`` says the item is not set.
_STORED_HEX = re.compile(r"0x(?:[0-9a-fA-F]{2})*")
# A block hash as a node answers it: 32 bytes of hex with their prefix.
_BLOCK_HASH = re.compile(r"0x[0-9a-fA-F]{64}")
BLOCK_SECONDS = 12.0
# A submission the node refused into its pool, by the error message author_submitExtrinsic answers with
# (Substrate's author RPC: invalid, unknown validity, priority too low for a transaction of the same nonce,
# immediately dropped). None of them is imported or gossiped. Every other error leaves the fate to the chain.
POOL_REFUSALS = ("Invalid Transaction", "Unknown Transaction Validity", "Priority is too low", "Immediately Dropped")
# The most characters kept of each text a node gives with an error (its message, its reason): they go in receipts.
NODE_TEXT_CHARS = 200
# How a node that limits the history it serves refuses a read past its burst ("Historical work rate limit
# exceeded" on the public archive node), lower-cased.
RATE_LIMITED = "rate limit"
# The account every unset AccountId storage decodes to.
ZERO_ACCOUNT = "5C4hrfjw9DjXZTzV3MwzrrAr9P1MJhSrvWGWqi1eSuyUpnhM"


def _node_text(value) -> str:
    """What a node said, on one line of printable characters, NODE_TEXT_CHARS of them at most."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = "".join(c if c.isprintable() else "?" for c in " ".join(text.split()))
    return text if len(text) <= NODE_TEXT_CHARS else text[:NODE_TEXT_CHARS - 3] + "..."


def _hex(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        return "0x" + bytes(value).hex()
    text = str(value)
    return text.lower() if text.startswith("0x") else "0x" + text.lower()


def ss58(value, ss58_format: int = 42):
    """An account as SS58, from a decoded value: SS58 already, or its public key."""
    from scalecodec.utils.ss58 import ss58_encode

    if isinstance(value, (bytes, bytearray)) and len(value) == 32:
        return ss58_encode(bytes(value), ss58_format=ss58_format)
    if isinstance(value, str) and value.startswith("0x") and len(value) == 66:
        return ss58_encode(value, ss58_format=ss58_format)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return ss58(value[0], ss58_format)
    # A public key decoded as 32 bytes. Any 32 integers are not one: a subnet of 32 UIDs emits its 32 emission amounts
    # (``IncentiveAlphaEmittedToMiners``), which stay as they are.
    if (isinstance(value, (list, tuple)) and len(value) == 32
            and all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255 for b in value)):
        return ss58_encode(bytes(value), ss58_format=ss58_format)
    return value


def _named_accounts(call: Mapping) -> dict:
    """``delegate`` and ``real`` of a decoded call, as SS58: the accounts a Proxy call acts for. None for
    one the call does not name, or whose value is not an account (a MultiAddress of another kind)."""
    named: dict = {"delegate": None, "real": None}
    for argument in call.get("call_args") or []:
        if not isinstance(argument, Mapping) or argument.get("name") not in named:
            continue
        value = argument.get("value")
        if isinstance(value, Mapping) and set(value) == {"Id"}:
            value = value["Id"]
        account = ss58(value)
        named[argument["name"]] = account if isinstance(account, str) and account else None
    return named


# The attributes of an event that are 32-byte hashes, not accounts: their names where the event names its
# fields, and their positions where it comes as a list. An account and a hash decode alike.
_HASH_FIELDS = {("Proxy", "Announced"): {"call_hash": 2}}


def normalize_event(event: Mapping) -> dict:
    """``{"module", "event", "attributes"}`` of one decoded event, accounts as
    SS58. A value that is a hash (``_HASH_FIELDS``: the call an announcement
    names) stays one, in lower-case hex: a receipt shows it as the chain's
    ``Proxy.Announcements`` does."""
    data = event.get("event") if isinstance(event.get("event"), Mapping) else event
    hashes = _HASH_FIELDS.get((data.get("module_id"), data.get("event_id")), {})
    attributes = data.get("attributes")
    if isinstance(attributes, Mapping):
        attributes = {k: (hash_hex(v) or v) if k in hashes else ss58(v) for k, v in attributes.items()}
    elif isinstance(attributes, (list, tuple)):
        attributes = [(hash_hex(v) or v) if i in hashes.values() else ss58(v) for i, v in enumerate(attributes)]
    return {"module": data.get("module_id"), "event": data.get("event_id"), "attributes": attributes}


def outcome(events: Sequence[Mapping]) -> bool | None:
    """True with a ``System.ExtrinsicSuccess`` event, False with an
    ``ExtrinsicFailed`` one, None with neither (or both): unreadable."""
    names = {e.get("event") for e in events if e.get("module") == "System"}
    success, failed = "ExtrinsicSuccess" in names, "ExtrinsicFailed" in names
    if success == failed:
        return None
    return success


def hash_hex(value) -> str | None:
    """A decoded 32-byte hash as lower-case hex with ``0x``, from hex, bytes
    or a (nested) tuple of its bytes; None when it is not one."""
    value = getattr(value, "value", value)
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, (list, tuple)) and len(value) == 32 and all(
            isinstance(b, int) and not isinstance(b, bool) and 0 <= b < 256 for b in value):
        value = bytes(value)
    if isinstance(value, (bytes, bytearray)):
        return "0x" + bytes(value).hex() if len(value) == 32 else None
    if isinstance(value, str):
        digits = value[2:] if value.startswith(("0x", "0X")) else value
        if len(digits) == 64 and all(c in "0123456789abcdefABCDEF" for c in digits):
            return "0x" + digits.lower()
    return None


def _account(value) -> str | None:
    """A decoded AccountId as SS58; None when unset (the zero account)."""
    value = getattr(value, "value", value)
    value = ss58(value)
    if not isinstance(value, str) or not value or value == ZERO_ACCOUNT:
        return None
    return value


class SubtensorPayoutChain:
    """``payer``: the account that signs when it is not the collector's coldkey
    (its proxy). Its nonce is the one read, and its extrinsics the ones found
    by nonce; the stake read stays the collector's. ``send_on``: the network a
    transaction is sent on when it is not the node read (``submit``)."""

    def __init__(self, subtensor, *, netuid: int, collector_coldkey: str, collector_hotkey: str,
                 payer: str | None = None, retry_bad_proof: bool = False, send_on: str | None = None) -> None:
        self.subtensor, self.netuid = subtensor, int(netuid)
        self.collector_coldkey, self.collector_hotkey = collector_coldkey, collector_hotkey
        self.signing_account = payer or collector_coldkey
        self.retry_bad_proof, self.send_on = retry_bad_proof, send_on
        self._times: dict[int, float] = {}

    async def _read(self, coro):
        """``coro``'s answer, within READ_TIMEOUT_SECONDS. A node that refuses the read for its
        rate limit raises ``ChainRateLimited``: nothing was read, and the read may be asked again."""
        from async_substrate_interface.errors import SubstrateRequestException

        try:
            return await asyncio.wait_for(coro, timeout=READ_TIMEOUT_SECONDS)
        except asyncio.CancelledError as exc:
            # The substrate client shares one in-flight call between readers: a sibling's timeout cancels it for all.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            raise ChainReadError("a read shared with another was cancelled with it") from exc
        except SubstrateRequestException as exc:
            if RATE_LIMITED in str(exc).lower():
                raise ChainRateLimited(f"the node refused the read for its rate limit: {exc}") from exc
            raise

    async def _stored(self, module: str, function: str, params: Sequence, block: int):
        """The value of storage item ``module.function`` (keyed by ``params``)
        at block ``block``, decoded as the SDK's ``query`` decodes it. It is
        read with ``state_getStorage`` at the block's hash: a node's JSON-RPC
        error (a state it pruned, a block it does not hold) raises
        ``ChainReadError``, where ``query`` would decode it as the item's
        empty default. So does a value that is not an explicit ``null`` or a
        string of hex with its ``0x`` and whole bytes (a list, a number, hex
        without its prefix or of an odd length), and one the runtime does not
        decode. Only an item the node answers is not set (``null``) reads as
        its default, as the runtime defines it: no announcement, no proxy."""
        from async_substrate_interface.errors import SubstrateRequestException

        substrate = self.subtensor.substrate
        block_hash = await self._hash(block)
        try:
            runtime = await self._read(substrate.init_runtime(block_hash=block_hash))
            pallet = runtime.metadata.get_metadata_pallet(module)
            item = pallet.get_storage_function(function) if pallet else None
            if item is None:
                raise ChainReadError(f"the runtime at block {block} has no storage {module}.{function}")
            key = await self._read(substrate.create_storage_key(module, function, list(params),
                                                                block_hash=block_hash))
            answer = await self._read(substrate.rpc_request("state_getStorage", [key.to_hex(), block_hash]))
        except SubstrateRequestException as exc:
            raise ChainReadError(f"{module}.{function} could not be read at block {block}: the node answered "
                                 f"an error ({exc})") from exc
        if not isinstance(answer, Mapping) or "result" not in answer or "error" in answer:
            raise ChainReadError(f"{module}.{function} could not be read at block {block}: the node answered "
                                 f"{answer!r}")
        raw, type_string = answer["result"], item.get_value_type_string()
        if raw is not None and not (isinstance(raw, str) and _STORED_HEX.fullmatch(raw)):
            raise ChainReadError(f"{module}.{function} could not be read at block {block}: the node answered "
                                 f"{raw!r} as its value, not null or hex")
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
        except ChainReadError:
            raise
        except Exception as exc:  # noqa: BLE001 - the decoder's own errors are not ValueError
            raise ChainReadError(f"{module}.{function} at block {block} does not decode as {type_string}") from exc

    async def _hash(self, block: int) -> str:
        """The hash of block ``block``; refused when the node has none (it
        would read its own best state instead)."""
        value = await self._read(self.subtensor.substrate.get_block_hash(int(block)))
        if not value:
            raise ChainReadError(f"the node has no hash for block {block}")
        return str(value)

    async def finalized_block(self) -> int:
        substrate = self.subtensor.substrate
        head = await self._read(substrate.get_chain_finalised_head())
        if not isinstance(head, str) or not _BLOCK_HASH.fullmatch(head):
            # Given no hash, a node answers for its best block, which may not be finalized.
            raise ChainReadError(f"the node gave no finalized head: it answered {head!r}")
        number = await self._read(substrate.get_block_number(head))
        if number is None or int(number) <= 0:
            raise ChainReadError(f"the finalized head {head} has no block number")
        return int(number)

    async def collector_stake_rao(self, block: int) -> int:
        stake = await self._read(self.subtensor.get_stake(self.collector_coldkey, self.collector_hotkey, self.netuid,
                                                          block_hash=await self._hash(block)))
        return int(stake.rao)

    async def payer_nonce(self, block: int) -> int:
        """The nonce of the account that signs: the collector's coldkey, or its payer."""
        account = await self._stored("System", "Account", [self.signing_account], block)
        value = getattr(account, "value", account)
        nonce = value.get("nonce") if isinstance(value, Mapping) else None
        providers = value.get("providers") if isinstance(value, Mapping) else None
        if isinstance(nonce, bool) or not isinstance(nonce, int) or nonce < 0 or not isinstance(providers, int) \
                or providers < 1:
            # The empty default (nonce 0, no provider) is what a node's error decodes to; an account that pays
            # holds TAO for its fees, so it exists.
            raise ChainReadError(f"the signing account {self.signing_account} reads {value!r} at block {block}: "
                                 "not an existing account")
        return nonce

    async def account_nonce(self, account: str, block: int) -> int:
        """The nonce of ``account``: how many extrinsics it has signed. An account the node answers is
        not set (it holds no TAO yet) has signed none; ``_stored`` already refuses a node's error."""
        stored = await self._stored("System", "Account", [account], block)
        value = getattr(stored, "value", stored)
        nonce = value.get("nonce") if isinstance(value, Mapping) else None
        if isinstance(nonce, bool) or not isinstance(nonce, int) or nonce < 0:
            raise ChainReadError(f"the account {account} reads {value!r} at block {block}: no nonce")
        return nonce

    async def account_stake_rao(self, coldkey: str, block: int) -> int:
        """The α ``coldkey`` stakes on the collector's hotkey in its subnet, in rao."""
        stake = await self._read(self.subtensor.get_stake(coldkey, self.collector_hotkey, self.netuid,
                                                          block_hash=await self._hash(block)))
        return int(stake.rao)

    async def collector_proxies(self, block: int) -> list[dict]:
        """The proxies of the collector's coldkey (``Proxy.Proxies``: the
        definitions, then the deposit): ``{"delegate", "proxy_type", "delay"}``
        each, delegates as SS58. A value that is not that pair is refused: a
        node's error decodes as none at all."""
        stored = await self._stored("Proxy", "Proxies", [self.collector_coldkey], block)
        value = getattr(stored, "value", stored)
        if not isinstance(value, (list, tuple)) or len(value) != 2 or not isinstance(value[0], (list, tuple)):
            raise ChainReadError(f"the collector's proxies read {value!r} at block {block}: not (definitions, "
                                 "deposit)")
        found = []
        for definition in value[0]:
            if not isinstance(definition, Mapping):
                raise ChainReadError(f"a proxy definition reads {definition!r} at block {block}")
            kind = definition.get("proxy_type")
            if isinstance(kind, Mapping) and len(kind) == 1:
                kind = next(iter(kind))
            found.append({"delegate": _account(definition.get("delegate")), "proxy_type": kind,
                          "delay": definition.get("delay")})
        return found

    async def payer_announcements(self, block: int) -> list[dict]:
        """The calls the signing account has announced and that stand on the
        chain (``Proxy.Announcements``: the announcements, then the deposit):
        ``{"real", "call_hash", "height"}`` each, the account as SS58, the
        hash in lower-case hex. None at all is the storage's empty default:
        the node said the item is not set (``_stored``), and the account is
        read at the same block first, which refuses a default."""
        await self.payer_nonce(block)
        announcements, _ = await self._payer_announcement_storage(block)
        found = []
        for announcement in announcements:
            if not isinstance(announcement, Mapping):
                raise ChainReadError(f"an announcement reads {announcement!r} at block {block}")
            real, call_hash = _account(announcement.get("real")), hash_hex(announcement.get("call_hash"))
            height = announcement.get("height")
            if real is None or call_hash is None or isinstance(height, bool) or not isinstance(height, int) \
                    or not 0 < height <= int(block):
                raise ChainReadError(f"an announcement reads {announcement!r} at block {block}")
            found.append({"real": real, "call_hash": call_hash, "height": height})
        return found

    async def _payer_announcement_storage(self, block: int) -> tuple[Sequence[Mapping], int]:
        stored = await self._stored("Proxy", "Announcements", [self.signing_account], block)
        value = getattr(stored, "value", stored)
        if (not isinstance(value, (list, tuple)) or len(value) != 2 or not isinstance(value[0], (list, tuple))
                or type(value[1]) is not int or value[1] < 0):
            raise ChainReadError(f"the payer's announcements read {value!r} at block {block}: not (announcements, "
                                 "deposit)")
        return value[0], value[1]

    async def payer_announcement_funds(self, block: int, additional: int) -> tuple[int, int]:
        """Spendable TAO and the extra proxy deposit, in rao, with existing announcements still standing."""
        stored = await self._stored("System", "Account", [self.signing_account], block)
        account = getattr(stored, "value", stored)
        data = account.get("data") if isinstance(account, Mapping) else None
        fields = ("free", "reserved", "frozen")
        if not isinstance(data, Mapping) or any(type(data.get(k)) is not int or data[k] < 0 for k in fields):
            raise ChainReadError("the payer's account did not return its free, reserved and frozen balances")
        announcements, deposit = await self._payer_announcement_storage(block)
        block_hash = await self._hash(block)
        constants = []
        for pallet, name in (("Proxy", "AnnouncementDepositBase"), ("Proxy", "AnnouncementDepositFactor"),
                             ("Balances", "ExistentialDeposit")):
            constant = await self._read(self.subtensor.substrate.get_constant(pallet, name, block_hash=block_hash))
            value = getattr(constant, "value", constant)
            if type(value) is not int or value < 0:
                raise ChainReadError(f"the runtime did not return a balance for {pallet}.{name}")
            constants.append(value)
        base, factor, minimum = constants
        available = max(0, data["free"] - max(minimum, data["frozen"] - data["reserved"]))
        required = max(0, base + (len(announcements) + additional) * factor - deposit)
        return available, required

    async def hotkey_owner(self, hotkey: str, block: int) -> str | None:
        return await self._read(self.subtensor.get_hotkey_owner(hotkey, block_hash=await self._hash(block)))

    async def subnet_owner(self, block: int) -> tuple[str, str | None]:
        """(the subnet owner's coldkey, its owner hotkey or None when unset)."""
        coldkey = _account(await self._stored("SubtensorModule", "SubnetOwner", [self.netuid], block))
        hotkey = _account(await self._stored("SubtensorModule", "SubnetOwnerHotkey", [self.netuid], block))
        if coldkey is None:
            raise ChainReadError(f"subnet {self.netuid}'s owner reads unset at block {block}")
        return coldkey, hotkey

    async def _time(self, block: int) -> float:
        if block not in self._times:
            stamp = await self._read(self.subtensor.get_timestamp(block_hash=await self._hash(block)))
            moment = float(stamp.timestamp())
            if moment <= 0:
                raise ChainReadError(f"block {block}'s time reads {moment}")
            self._times[block] = moment
        return self._times[block]

    async def block_time(self, block: int) -> float:
        """The time block ``block`` was produced at; a zero time is refused."""
        return await self._time(int(block))

    async def block_at(self, at: float) -> int:
        """The last block whose time is at or before ``at``."""
        head = await self.finalized_block()
        if await self._time(head) <= at:
            return head
        guess = head - int((await self._time(head) - float(at)) / BLOCK_SECONDS)
        low, high = max(1, guess - 300), min(head, guess + 300)
        while low > 1 and await self._time(low) > at:
            low = max(1, low - 3000)
        while high < head and await self._time(high) <= at:
            high = min(head, high + 3000)
        while low < high:
            middle = (low + high + 1) // 2
            if await self._time(middle) <= at:
                low = middle
            else:
                high = middle - 1
        return low

    async def _block(self, number: int) -> Mapping:
        from reliquary.infrastructure.chain import read_block

        block = await self._read(read_block(self.subtensor.substrate, await self._hash(number)))
        if not block:
            raise ChainReadError(f"block {number} could not be fetched")
        return block

    async def _inclusion(self, number: int, block_hash: str, index: int, extrinsic_hash: str, *,
                         fee: bool = True) -> Inclusion:
        """What the extrinsic at ``index`` of a block did, from its events. ``fee``: read what it cost its
        signer too."""
        from async_substrate_interface.async_substrate import AsyncExtrinsicReceipt

        receipt = AsyncExtrinsicReceipt(self.subtensor.substrate, extrinsic_hash=extrinsic_hash,
                                        block_hash=block_hash, block_number=number, extrinsic_idx=index,
                                        finalized=True)
        events = tuple(normalize_event(e) for e in await self._read(receipt.triggered_events))
        success = outcome(events)
        paid = await self._read(receipt.total_fee_amount) if fee and success is not None else None
        error = str(await self._read(receipt.error_message)) if success is False else None
        return Inclusion(block_number=number, block_hash=str(block_hash), success=success, events=events,
                         fee_rao=None if paid is None else int(paid), error=error)

    async def find_extrinsic(self, extrinsic_hash: str, first_block: int, last_block: int) -> Inclusion | None:
        """Where the extrinsic of this hash landed in the blocks given, with its
        events; None if none of them holds it. A block that cannot be fetched
        raises: an extrinsic is never declared absent from a block not read."""
        want = _hex(extrinsic_hash)
        for number in range(int(first_block), int(last_block) + 1):
            block = await self._block(number)
            for index, extrinsic in enumerate(block.get("extrinsics") or []):
                got = getattr(extrinsic, "extrinsic_hash", None)
                if got is None or _hex(got) != want:
                    continue
                return await self._inclusion(number, block["header"]["hash"], index, want)
        return None

    async def extrinsics_holding(self, block: int, needles: Sequence[str]) -> list[dict]:
        """The extrinsics of block ``block`` whose bytes hold one of
        ``needles`` (hex), in the block's order: who signed each, its
        outermost call (``Module.function``) with the accounts that call
        names as its ``delegate`` and its ``real`` (None where it names
        none, or one that does not read as an account), its bytes in hex,
        and what it did (its events and outcome; no fee: it is another
        account's). The bytes are the ones the block holds, checked against
        the extrinsic's hash: one whose bytes do not hash to it is refused,
        not skipped."""
        wanted = []
        for needle in needles:
            try:
                wanted.append(bytes.fromhex(_hex(needle)[2:]))
            except ValueError as exc:
                raise ChainReadError(f"not hex: {str(needle)[:40]!r}") from exc
        if not wanted or not all(wanted):
            raise ChainReadError("no bytes to look for")
        data = await self._block(int(block))
        found = []
        for index, extrinsic in enumerate(data.get("extrinsics") or []):
            encoded = getattr(getattr(extrinsic, "data", None), "data", None)
            digest = getattr(extrinsic, "extrinsic_hash", None)
            if not isinstance(encoded, (bytes, bytearray)) or digest is None \
                    or "0x" + hashlib.blake2b(bytes(encoded), digest_size=32).hexdigest() != _hex(digest):
                raise ChainReadError(f"extrinsic {index} of block {block} does not read as the bytes its hash is of")
            if not any(needle in bytes(encoded) for needle in wanted):
                continue
            value = getattr(extrinsic, "value", None)
            call = value.get("call") if isinstance(value, Mapping) else None
            if not isinstance(call, Mapping) or not call.get("call_module") or not call.get("call_function"):
                raise ChainReadError(f"extrinsic {index} of block {block} has no call that can be read")
            signer = ss58(value.get("address"))
            block_hash = data["header"]["hash"]
            found.append({"extrinsic_hash": _hex(digest), "index": index,
                          "signer": signer if isinstance(signer, str) and signer else None,
                          "call": f"{call['call_module']}.{call['call_function']}",
                          **_named_accounts(call),
                          "bytes": "0x" + bytes(encoded).hex(),
                          "inclusion": await self._inclusion(int(block), block_hash, index, _hex(digest), fee=False)})
        return found

    async def block_read(self, block: int) -> dict:
        """Block ``block`` as a settlement scans it: every extrinsic, in the
        block's order, with its hash and its bytes in hex, as the node keeps
        them (``chain_getBlock``: nothing is decoded), and every event of the
        block with the index of the extrinsic it belongs to, None for one
        that belongs to none. A block that does not read as that block, with
        at least one extrinsic and one event, is refused: a node that has
        dropped a block's state answers with no events."""
        number = int(block)
        block_hash = await self._hash(number)
        own = hash_hex(block_hash)
        if own is None:
            raise ChainReadError(f"the node's hash for block {number} is not one: {block_hash!r}")
        substrate = self.subtensor.substrate
        answer, events = await asyncio.gather(self._read(substrate.rpc_request("chain_getBlock", [block_hash])),
                                              self._read(substrate.get_events(block_hash=block_hash)))
        body = answer.get("result") if isinstance(answer, Mapping) else None
        body = body.get("block") if isinstance(body, Mapping) else None
        header = body.get("header") if isinstance(body, Mapping) else None
        raw = body.get("extrinsics") if isinstance(body, Mapping) else None
        try:
            held = int(str(header.get("number")), 16) if isinstance(header, Mapping) else None
            encoded = [bytes.fromhex(str(x).removeprefix("0x")) for x in raw] if isinstance(raw, list) else []
        except ValueError as exc:
            raise ChainReadError(f"block {number} could not be read as the node keeps it") from exc
        if held != number or not encoded or not all(encoded):
            raise ChainReadError(f"block {number} could not be read as the node keeps it")
        if not isinstance(events, (list, tuple)) or not events:
            raise ChainReadError(f"the events of block {number} could not be read")
        found = []
        for event in events:
            if not isinstance(event, Mapping):
                raise ChainReadError(f"an event of block {number} reads {event!r}")
            index = event.get("extrinsic_idx")
            if index is not None and (isinstance(index, bool) or not isinstance(index, int)
                                      or not 0 <= index < len(encoded)):
                raise ChainReadError(f"an event of block {number} belongs to extrinsic {index!r}, which the block "
                                     "does not hold")
            found.append({"index": index, **normalize_event(event)})
        parent = hash_hex(header.get("parentHash"))
        if parent is None:
            raise ChainReadError(f"block {number}'s header names no parent hash that can be read")
        return {"hash": own, "parent_hash": parent,
                "extrinsics": [{"extrinsic_hash": "0x" + hashlib.blake2b(x, digest_size=32).hexdigest(),
                                "bytes": "0x" + x.hex()} for x in encoded],
                "events": found}

    async def block_hash(self, block: int) -> str:
        """The hash the node gives for block ``block``, in lower-case hex; refused when it has none."""
        given = await self._hash(int(block))
        found = hash_hex(given)
        if found is None:
            raise ChainReadError(f"the node's hash for block {block} is not one: {given!r}")
        return found

    async def proxy_calls(self, block: int, index: int) -> list[dict] | None:
        """The proxy calls of the extrinsic at ``index`` of block ``block``, as ``PayoutChain.proxy_calls`` says.
        The block is decoded by the SDK, and the extrinsic's bytes are checked against its hash. A call that
        nests another call and is not a proxy call or a batch of the ``Utility`` pallet (whose origin the scan
        cannot follow), or an inner call that this block's runtime does not encode back to bytes the extrinsic
        holds, makes the whole extrinsic one that cannot be attributed: None.

        The hash of each inner call is that of its bytes, encoded again by the block's runtime and found in the
        extrinsic. The ``call_hash`` the decoder gives a nested call is not used: it hashes the bytes from the call
        to the end of the extrinsic, which are the call's own only when nothing follows it (read on Finney,
        2026-12-05, on calls nested in ``Utility.force_batch``)."""
        data = await self._block(int(block))
        extrinsics = data.get("extrinsics") or []
        if not 0 <= int(index) < len(extrinsics):
            return None
        extrinsic = extrinsics[int(index)]
        encoded = getattr(getattr(extrinsic, "data", None), "data", None)
        digest = getattr(extrinsic, "extrinsic_hash", None)
        if not isinstance(encoded, (bytes, bytearray)) or digest is None \
                or "0x" + hashlib.blake2b(bytes(encoded), digest_size=32).hexdigest() != _hex(digest):
            raise ChainReadError(f"extrinsic {index} of block {block} does not read as the bytes its hash is of")
        value = getattr(extrinsic, "value", None)
        call = value.get("call") if isinstance(value, Mapping) else None
        signer = ss58(value.get("address")) if isinstance(value, Mapping) else None
        if not isinstance(call, Mapping):
            return None
        runtime = await self._read(self.subtensor.substrate.init_runtime(block_hash=data["header"]["hash"]))
        found: list[dict] = []

        def plain(value):
            """A decoded call as the runtime's encoder takes one: its module, its function and its arguments by
            name, and so for each call it nests. The decoder's own keys (its index, its hash, each argument's
            type) are left out: the encoder does not take a nested call that holds them."""
            if isinstance(value, Mapping) and "call_module" in value and "call_function" in value:
                return {"call_module": value.get("call_module"), "call_function": value.get("call_function"),
                        "call_args": {a.get("name"): plain(a.get("value")) for a in value.get("call_args") or []
                                      if isinstance(a, Mapping)}}
            if isinstance(value, list):
                return [plain(item) for item in value]
            return value

        def encode(inner: Mapping) -> bytes:
            scale = runtime.runtime_config.create_scale_object("Call", metadata=runtime.metadata)
            return bytes(scale.encode(plain(inner)).data)

        def walk(node: Mapping, origin) -> bool:
            name = f"{node.get('call_module')}.{node.get('call_function')}"
            arguments = {a.get("name"): a.get("value") for a in node.get("call_args") or [] if isinstance(a, Mapping)}
            if name in ("Proxy.proxy", "Proxy.proxy_announced"):
                inner, named = arguments.get("call"), _named_accounts(node)
                if not isinstance(inner, Mapping) or named["real"] is None:
                    return False
                if not walk(inner, named["real"]):
                    return False
                try:
                    raw = encode(inner)
                except Exception:  # noqa: BLE001 - a call the runtime does not encode back is not attributed
                    return False
                if not raw or raw not in bytes(encoded):
                    return False
                found.append({"call": name, "real": named["real"],
                              "delegate": origin if name == "Proxy.proxy" else named["delegate"],
                              "call_hash": "0x" + hashlib.blake2b(raw, digest_size=32).hexdigest()})
                return True
            if name in ("Utility.batch", "Utility.batch_all", "Utility.force_batch"):
                calls = arguments.get("calls")
                return isinstance(calls, list) and all(isinstance(c, Mapping) and walk(c, origin) for c in calls)
            # Any other call that nests one runs it with an origin the scan cannot follow.
            return not any(isinstance(v, Mapping) and "call_module" in v
                           or isinstance(v, list) and any(isinstance(c, Mapping) and "call_module" in c for c in v)
                           for v in arguments.values())

        try:
            readable = walk(call, signer if isinstance(signer, str) and signer else None)
        except (KeyError, TypeError, ValueError):
            return None
        return found if readable else None

    async def extrinsic_origin(self, extrinsic_hash: str, block: int) -> dict | None:
        """Who signed the extrinsic of this hash in block ``block``, and the
        call it carries (``Module.function``, the outermost one), with its
        nonce; None when the block does not hold it. One whose signer or call
        cannot be read is refused."""
        want = _hex(extrinsic_hash)
        data = await self._block(int(block))
        for extrinsic in data.get("extrinsics") or []:
            got = getattr(extrinsic, "extrinsic_hash", None)
            if got is None or _hex(got) != want:
                continue
            value = getattr(extrinsic, "value", None)
            call = value.get("call") if isinstance(value, Mapping) else None
            signer = ss58(value.get("address")) if isinstance(value, Mapping) else None
            if not isinstance(call, Mapping) or not call.get("call_module") or not call.get("call_function") \
                    or not isinstance(signer, str) or not signer:
                raise ChainReadError(f"extrinsic {want} in block {block} has no signer and call that can be read")
            return {"signer": signer, "call": f"{call['call_module']}.{call['call_function']}",
                    "nonce": value.get("nonce")}
        return None

    async def find_nonce(self, nonce: int, first_block: int, last_block: int) -> dict | None:
        """The extrinsic signed by the signing account (the collector's coldkey,
        or its payer) at ``nonce`` in the blocks given (read-only: what took a
        batch's nonce), or None."""
        for number in range(int(first_block), int(last_block) + 1):
            block = await self._block(number)
            for index, extrinsic in enumerate(block.get("extrinsics") or []):
                value = getattr(extrinsic, "value", None)
                if not isinstance(value, Mapping) or value.get("nonce") != int(nonce):
                    continue
                if ss58(value.get("address")) != self.signing_account:
                    continue
                call = value.get("call") if isinstance(value.get("call"), Mapping) else {}
                return {"block_number": number, "block_hash": str(block["header"]["hash"]), "index": index,
                        "extrinsic_hash": _hex(getattr(extrinsic, "extrinsic_hash", "") or ""),
                        "call": f"{call.get('call_module')}.{call.get('call_function')}"}
        return None

    async def alpha_price_rao(self, block: int) -> int:
        """The subnet's alpha price in TAO rao per alpha, as the chain prices a
        transfer's value against its minimum (``SwapRuntimeApi.current_alpha_price``)."""
        price = await self._read(self.subtensor.get_subnet_price(self.netuid, block_hash=await self._hash(block)))
        rao = int(getattr(price, "rao", 0) or 0)
        if rao <= 0:
            raise ChainReadError(f"subnet {self.netuid}'s alpha price reads {price!r} at block {block}")
        return rao

    async def max_extrinsic_weight(self) -> tuple[int, int | None] | None:
        """The runtime's most a Normal extrinsic may weigh (``System.BlockWeights``):
        (ref_time, proof_size), or None when the constant cannot be read."""
        constant = await self._read(self.subtensor.substrate.get_constant("System", "BlockWeights"))
        value = getattr(constant, "value", constant)
        try:
            most = value["per_class"]["normal"]["max_extrinsic"]
        except (KeyError, TypeError):
            return None
        if not isinstance(most, Mapping) or not most.get("ref_time"):
            return None
        return int(most["ref_time"]), None if most.get("proof_size") is None else int(most["proof_size"])

    async def submit(self, signed: SignedBatch) -> None:
        """Submit once, on ``send_on`` when it is set; on the node read otherwise, with a fresh Finney check after a
        definitive bad-proof refusal from archive."""
        extrinsic = str(signed.payload.data)
        if self.send_on is not None:
            await self._send_through(self.send_on, extrinsic)
            return
        try:
            await self._submit_on(self.subtensor.substrate, extrinsic)
        except PoolRejected as rejected:
            if not self.retry_bad_proof or str(rejected) != "Invalid Transaction: Transaction has a bad signature":
                raise
            await self._retry_on_finney(extrinsic, signed, rejected)

    async def _send_through(self, network: str, extrinsic: str) -> None:
        """Submit once, on a connection to ``network`` of its own."""
        from bittensor import AsyncSubtensor
        from reliquary.infrastructure.chain import close_subtensor

        node = AsyncSubtensor(network=network)
        try:
            try:
                await asyncio.wait_for(node.initialize(), timeout=SEND_OPEN_SECONDS)
            except Exception as exc:  # noqa: BLE001 - nothing was sent
                raise PoolRejected(f"{network}, which it is sent on, could not be opened "
                                   f"({type(exc).__name__})") from None
            # From here the node may have taken it: an error that is not its refusal is the journal's to settle.
            await self._submit_on(node.substrate, extrinsic)
        finally:
            await close_subtensor(node)

    async def _retry_on_finney(self, extrinsic: str, signed: SignedBatch, rejected: PoolRejected) -> None:
        from bittensor import AsyncSubtensor
        from reliquary.infrastructure.chain import close_subtensor

        backup = AsyncSubtensor(network="finney")
        try:
            async def ready() -> bool:
                await backup.initialize()
                substrate = backup.substrate
                birth = hash_hex(await self._hash(signed.era_block))
                if birth is None or birth != hash_hex(await substrate.get_block_hash(signed.era_block)):
                    return False
                head = hash_hex((await substrate.rpc_request("chain_getFinalizedHead", [])).get("result"))
                if head is None:
                    return False
                # TransactionSource::External, the exact SCALE extrinsic, then the block hash.
                checked = await substrate.rpc_request("state_call", [
                    "TaggedTransactionQueue_validate_transaction", "0x02" + extrinsic[2:] + head[2:], head,
                ])
                result = checked.get("result")
                return isinstance(result, str) and result.startswith("0x00")

            try:
                valid = await asyncio.wait_for(ready(), timeout=30.0)
            except Exception as exc:  # noqa: BLE001 - no retry was submitted
                raise PoolRejected(f"{rejected}. Finney preflight could not be read ({type(exc).__name__})") from None
            if not valid:
                raise PoolRejected(f"{rejected}. Finney could not validate the same signed transaction")
            # A transport error from this submission is ambiguous and must reach the journal's recovery.
            await self._submit_on(backup.substrate, extrinsic)
        finally:
            await close_subtensor(backup)

    @staticmethod
    async def _submit_on(substrate, extrinsic: str) -> None:
        """Preserve the node's refusal reason and let transport errors reach journal recovery. A refusal says that the
        transaction was never taken only on the connection that first carried it: once that one is cut, the SDK sends
        again what had no answer, and a node that took the first one refuses the second."""
        from async_substrate_interface.errors import SubstrateRequestException

        request = substrate.make_payload("submit", "author_submitExtrinsic", [extrinsic])
        async with substrate.ws as connection:
            carrier = connection.ws
            # Not a read: whatever the node answers is the submission's own fate, and is judged here.
            answers = await asyncio.wait_for(substrate._make_rpc_request([request]), timeout=READ_TIMEOUT_SECONDS)
            sent_again = connection.ws is not carrier
        answer = answers["submit"][0]
        error = answer.get("error")
        if error is None and "result" in answer:
            return
        if not isinstance(error, Mapping) or not isinstance(error.get("message"), str):
            raise SubstrateRequestException(f"the node's answer to the submission reads {_node_text(answer)}")
        message, reason = error["message"], error.get("data")
        said = _node_text(message) + ("" if reason in (None, "") else f": {_node_text(reason)}")
        if sent_again:
            raise SubstrateRequestException(f"{said} (sent again after its connection was cut)")
        if any(message.startswith(refusal) for refusal in POOL_REFUSALS):
            raise PoolRejected(said)
        raise SubstrateRequestException(said)


class WalletSigner:
    """Signs with the collector's coldkey (a bittensor wallet, unlocked by its
    owner when the key is first used)."""

    def __init__(self, subtensor, wallet, *, netuid: int, collector_hotkey: str) -> None:
        self.subtensor, self.wallet = subtensor, wallet
        self.netuid, self.collector_hotkey = int(netuid), collector_hotkey
        # The coldkey whose stake moves, and the account whose key signs: here the same.
        self.coldkey = self.account = str(wallet.coldkeypub.ss58_address)

    async def _batch(self, transfers: Sequence[Transfer]):
        calls = [await self.subtensor.compose_call("SubtensorModule", "transfer_stake", {
            "destination_coldkey": t.coldkey, "hotkey": self.collector_hotkey, "origin_netuid": self.netuid,
            "destination_netuid": self.netuid, "alpha_amount": int(t.amount_rao)}) for t in transfers]
        return await self.subtensor.compose_call("Utility", "batch_all", {"calls": calls})

    async def _call(self, transfers: Sequence[Transfer]):
        """The call that is signed: the batch itself."""
        return await self._batch(transfers)

    async def _weigh(self, call, *, nonce: int, era_block: int, era_period: int) -> tuple[int, int | None]:
        """A call's declared weight, (ref_time, proof_size), from the node's
        fee query of it unsigned: the public key only, nothing is signed."""
        info = await self.subtensor.substrate.get_payment_info(
            call=call, keypair=self.wallet.coldkeypub,
            era={"period": int(era_period), "current": int(era_block)}, nonce=int(nonce))
        weight = info.get("weight") if isinstance(info, Mapping) else None
        if isinstance(weight, Mapping) and weight.get("ref_time"):
            return int(weight["ref_time"]), None if weight.get("proof_size") is None else int(weight["proof_size"])
        if isinstance(weight, int) and weight > 0:
            return weight, None
        raise ChainReadError(f"the node's fee query gave no weight for the batch: {info!r}")

    async def _sign(self, call, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        extrinsic = await self.subtensor.substrate.create_signed_extrinsic(
            call=call, keypair=self.wallet.coldkey, era={"period": int(era_period), "current": int(era_block)},
            nonce=int(nonce))
        return SignedBatch(extrinsic_hash=_hex(extrinsic.extrinsic_hash), nonce=int(nonce), era_block=int(era_block),
                           era_period=int(era_period), payload=extrinsic)

    async def declared_weight(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                              era_period: int) -> tuple[int, int | None]:
        """The batch's declared weight, as the extrinsic that pays it carries it."""
        return await self._weigh(await self._call(transfers), nonce=nonce, era_block=era_block,
                                 era_period=era_period)

    async def sign_burn(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        """One ``SubtensorModule.burn_alpha`` of the collector's stake on its
        hotkey, signed by the collector's coldkey: the only key that can."""
        call = await self.subtensor.compose_call("SubtensorModule", "burn_alpha", {
            "hotkey": self.collector_hotkey, "amount": int(amount_rao), "netuid": self.netuid})
        return await self._sign(call, nonce=nonce, era_block=era_block, era_period=era_period)


    async def sign(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                   era_period: int) -> SignedBatch:
        return await self._sign(await self._call(transfers), nonce=nonce, era_block=era_block, era_period=era_period)


class ProxySigner(WalletSigner):
    """Signs with a payer's key: the wallet of an account that holds a
    ``Transfer`` proxy on the collector's coldkey. What it signs is
    ``Proxy.proxy(real: the collector's coldkey, force_proxy_type: Transfer,
    call: the batch)``: the runtime runs the batch as the collector's coldkey,
    under that proxy's filter alone (another proxy the payer may hold is not
    used), and charges the fee and the nonce to the payer."""

    def __init__(self, subtensor, wallet, *, netuid: int, collector_coldkey: str, collector_hotkey: str) -> None:
        super().__init__(subtensor, wallet, netuid=netuid, collector_hotkey=collector_hotkey)
        if self.account == collector_coldkey:
            raise PayoutError("this wallet is the collector's coldkey itself: it signs directly, not as its proxy")
        self.coldkey = collector_coldkey
        # The ``Proxy.announce`` of each call hash composed ahead of its signature (``prepare_announcement``).
        self._announces: dict[str, object] = {}

    async def _call(self, transfers: Sequence[Transfer]):
        return await self.subtensor.compose_call("Proxy", "proxy", {
            "real": self.coldkey, "force_proxy_type": PAYER_PROXY_TYPE, "call": await self._batch(transfers)})

    async def sign_burn(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        raise PayoutError("a payer cannot burn: burn_alpha is not allowed under a Transfer proxy, and would burn "
                          "the payer's own stake. The collector's coldkey signs a burn")

    # -- a proxy with a delay: the batch is announced by its hash, then executed, or its announcement removed

    async def inner_call(self, transfers: Sequence[Transfer]) -> tuple[str, str]:
        """(the batch's ``batch_all`` SCALE-encoded, its BlakeTwo256), in
        lower-case hex: the bytes ``Proxy.proxy_announced`` carries, and the
        hash the runtime computes of them (``CallHasher``), which
        ``Proxy.announce`` names. Nothing is signed."""
        batch = await self._batch(transfers)
        data = getattr(getattr(batch, "data", None), "data", None)
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise PayoutError(f"the batch's encoding could not be read: {data!r}")
        digest = hashlib.blake2b(bytes(data), digest_size=32).digest()
        known = getattr(batch, "call_hash", None)
        if isinstance(known, (bytes, bytearray)) and bytes(known) != digest:
            raise PayoutError("the batch's hash is not the SDK's own of the same call: nothing is announced")
        return "0x" + bytes(data).hex(), "0x" + digest.hex()

    async def _announced(self, transfers: Sequence[Transfer]):
        return await self.subtensor.compose_call("Proxy", "proxy_announced", {
            "delegate": self.account, "real": self.coldkey, "force_proxy_type": PAYER_PROXY_TYPE,
            "call": await self._batch(transfers)})

    async def announced_weight(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                               era_period: int) -> tuple[int, int | None]:
        """The declared weight of the batch's execution once announced."""
        return await self._weigh(await self._announced(transfers), nonce=nonce, era_block=era_block,
                                 era_period=era_period)

    async def _announce(self, call_hash: str):
        """``Proxy.announce(real: the collector's coldkey, call_hash)``: the one composed ahead for this hash
        (``prepare_announcement``), which is then spent, or a new one."""
        call = self._announces.pop(str(call_hash).lower(), None)
        if call is None:
            call = await self.subtensor.compose_call("Proxy", "announce",
                                                     {"real": self.coldkey, "call_hash": call_hash})
        return call

    async def prepare_announcement(self, call_hash: str) -> None:
        """Compose the announcement of ``call_hash`` ahead of its signature. Composing asks the node; a pass
        does it before its last look at the announcement watch, so that ``sign_announcement`` asks for the
        signature at once. Nothing is signed."""
        self._announces[str(call_hash).lower()] = await self.subtensor.compose_call(
            "Proxy", "announce", {"real": self.coldkey, "call_hash": call_hash})

    async def sign_announcement(self, call_hash: str, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        """``Proxy.announce(real: the collector's coldkey, call_hash)``."""
        return await self._sign(await self._announce(call_hash), nonce=nonce, era_block=era_block,
                                era_period=era_period)

    async def sign_announced(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                             era_period: int) -> SignedBatch:
        """``Proxy.proxy_announced(delegate: the payer, real: the collector's
        coldkey, force_proxy_type: Transfer, call: the batch)``."""
        return await self._sign(await self._announced(transfers), nonce=nonce, era_block=era_block,
                                era_period=era_period)

    async def sign_withdrawal(self, call_hash: str, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        """``Proxy.remove_announcement(real: the collector's coldkey, call_hash)``."""
        call = await self.subtensor.compose_call("Proxy", "remove_announcement",
                                                 {"real": self.coldkey, "call_hash": call_hash})
        return await self._sign(call, nonce=nonce, era_block=era_block, era_period=era_period)


__all__ = ["POOL_REFUSALS", "ProxySigner", "SubtensorPayoutChain", "WalletSigner", "ZERO_ACCOUNT", "hash_hex",
           "normalize_event", "outcome", "ss58"]
