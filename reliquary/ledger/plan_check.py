"""The watch's own plan: what each announced batch must pay, recomputed from the archives, compared at the rao.

The payer publishes, for each batch it announces, its transfers: a destination coldkey, an amount in alpha rao,
and the obligations it pays (``reliquary.ledger.receipts``). The announcement watch (``reliquary.ledger.watch``)
checks that they compose to the announced call. This module checks that they are what the J+2 rules owe, from what
the watch reads itself, never from what the payer wrote of its plan (``planned_transfers``, ``plan_digest``, its
counts):

- the period archives and the task registry, read-only from the bucket (``reliquary.ledger.sources``), turned into
  obligations by the ledger's own code (``build_ledger``), at the frozen rate only, as the pass values them;
- the chain, at an archive node: each obligation's hotkey's owner at the end of its work period (the payer's rule
  for a destination), the subnet owner's coldkey, the finalized head's time, each standing announcement's block
  time, the subnet's alpha price;
- the published receipts, for the transfers of each batch; and which obligations a batch already paid, counted only
  once the chain bears its execution out (``executions_on_chain``): its extrinsic in the finalized block the
  receipt names, successful, the execution of the batch's own announcement (``Proxy.proxy_announced`` by the
  payer's proxy of the collector's coldkey, of the batch's transfers in their order, to the rao, whose hash,
  composed with the runtime that executed it, is the one the receipt announced), the announcement it consumed
  found on the chain, its proxied call run, with one ``StakeTransferred`` from the collector per transfer; and
  once the plan bears out what it says it paid (``settled``): the same rules as a standing batch, due at the time
  of the announcement it consumed. One extrinsic settles one batch. A receipt that says paid is the payer's word.

A transfer is what the rules owe when each of its obligations is (``check_batch``):

1. known: listed by the recomputed ledger;
2. on the collector rail: its task on the collector rail in the registry, from the rail's first period on, its
   archive marked no other rail, and, for a contract order, its closing read and valid: until then the pass
   holds all of the order's pay, by the same rule (``obligations.contract_holds``), and its debts are then
   taken from it (its pay is net of them, as the ledger computes it);
3. valued at its frozen rate;
4. due when the batch was announced: at the time of its announcement's block, read on the chain (the approved
   terms announce nothing ahead of its due time, ``announce_lead_hours`` 0);
5. owed to the transfer's coldkey: its hotkey's owner at the end of its work period;

and the transfer itself:

6. pays the sum of its obligations' amounts, to the rao;
7. goes neither to the subnet owner's coldkey nor to the collector's;
8. pays each obligation once: in no other transfer of the batch, no other standing batch, no batch the chain shows
   paid;
9. names at least one obligation, and a positive amount.

Any difference is an alert: the collector's coldkey rejects the announcement before it can be executed.

Owed and not paid (``late``): an obligation due for ``late_seconds`` that no batch paid or announces is an alert
of its own, never a reason to reject anything. One the pass holds for a person (its hotkey had no owner, the
subnet owner's coldkey) or that waits under the floor is a note.

A contract order's closing (``closing_crosscheck``) is set against the debt balance its archives last observed
before it, coldkey by coldkey: one that takes less than a coldkey owed is a difference to check, an alert that does
not block (a submission accepted after the observation takes from the debt); one that takes more, or names a hotkey
no coldkey owed, is a note (the order's end can add debt). A figure that is not a time, not an amount or not a price
leaves the closing not cross-checked, a note: the plan is still given.

A plan that leaves a collector-rail debt unknown is not given (``recompute`` raises, the watch cannot read): an
archive of a collector-rail task, from its first period on, that is invalid or that no ceiling values.

What this does not see: an error in the ledger's own code (``obligations``), which the pass and this check share;
and archives that do not say what the work was, which is the settler's and the audits' to answer.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from fractions import Fraction

from reliquary.ledger import archive_node
from reliquary.ledger.obligations import (
    CLOSING_UNREADABLE,
    DUE,
    MAX_TASK_SHARE,
    RAO_PER_ALPHA,
    RATE_FROZEN,
    ArchiveRef,
    Ceiling,
    Closing,
    Obligation,
    PayTerms,
    RatePolicy,
    amount_rao,
    archive_parts,
    day_start,
    state_at,
    valued_under,
)
from reliquary.ledger.payout import (
    DEFAULT_PRICE_MARGIN,
    KIND_BURN,
    KIND_BURN_TRANSFER,
    PAID,
    ChainRateLimited,
    ChainReadError,
    proxy_results,
    reconcile_events,
    transfer_floor,
)
from reliquary.ledger.payout_chain import BLOCK_SECONDS, ZERO_ACCOUNT, SubtensorPayoutChain, hash_hex, ss58
from reliquary.ledger.receipts import receipt_batches
from reliquary.ledger.report import DEBT_OBSERVED_AT, OUTSTANDING_DEBTS

# How long a due obligation may stay in no batch before it is late: the day's first passes (every hour from 12:10
# UTC) and room after them.
LATE_SECONDS = 6 * 3600
# Days of other tasks' work read back, as the pass reads them; collector-rail tasks are read whole.
HISTORY_DAYS = 16
COLLECTOR_RAIL = "collector"
# What the ledger could not value, on a collector-rail task, leaves what the collector owes unknown.
UNKNOWN_DEBT = ("invalid_archive", "unvalued")
# The only call that executes a payer's announcement: the payer's proxy (``delegate``) of the collector's coldkey
# (``real``) runs the call it announced.
EXECUTION = ("Proxy", "proxy_announced")
# Hotkeys whose owners are asked for in one request.
OWNERS_ASKED = 200
# An archive node limits historical reads: a period's owners it refuses for that are asked again after a pause (the
# read holds its slot meanwhile, so the reads slow down), up to OWNERS_RATE_LIMIT_REFUSALS refusals in a row.
OWNERS_RATE_LIMIT_PAUSE_SECONDS, OWNERS_RATE_LIMIT_REFUSALS = 15.0, 40
# Blocks read where the last time read says the one looked for is, before the search halves what is left.
BLOCK_GUESSES = 5
# An account as a node answers it: 32 bytes of hex with their prefix.
_ACCOUNT_HEX = re.compile(r"0x[0-9a-fA-F]{64}")
# What an error from the bucket can carry that is not published: its endpoint names the storage account.
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")
_ENDPOINT = re.compile(r"[A-Za-z0-9.-]*\.r2\.cloudflarestorage\.com(?::\d+)?", re.IGNORECASE)
# The variables that name a storage account: the one the archives are read in, and the one the payer's receipts
# are published to when it is another (``cli.PUBLISH_ACCOUNT_VARIABLE``).
ACCOUNT_VARIABLES = ("R2_ACCOUNT_ID", "RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID")


def redact(text: str) -> str:
    """An error's text as the watch may publish it: without a storage account (``ACCOUNT_VARIABLES``), in any
    case, any URL, the second archive node's key (``archive_node.masked``), the bucket's endpoint or the host
    R2_ENDPOINT_URL names. The watch's report is a public issue, and its run's log is public."""
    text = _ENDPOINT.sub("<endpoint>", _URL.sub("<url>", archive_node.masked(text)))
    host = _endpoint_host()
    if len(host) >= 4:
        text = re.sub(re.escape(host), "<endpoint>", text, flags=re.IGNORECASE)
    for name in ACCOUNT_VARIABLES:
        account = (os.environ.get(name) or "").strip()
        if len(account) >= 6:
            text = re.sub(re.escape(account), "<account>", text, flags=re.IGNORECASE)
    return text


def names_storage(text: str) -> bool:
    """Whether ``text`` names what ``redact`` takes out of it for the bucket: a storage account
    (``ACCOUNT_VARIABLES``) or the host R2_ENDPOINT_URL names, in any case, or the bucket's endpoint."""
    lowered = text.lower()
    named = [(os.environ.get(name) or "").strip().lower() for name in ACCOUNT_VARIABLES]
    host = _endpoint_host()
    return (any(len(value) >= 6 and value in lowered for value in named) or (len(host) >= 4 and host in lowered)
            or _ENDPOINT.search(text) is not None)


def _endpoint_host() -> str:
    """The host R2_ENDPOINT_URL names, in lower case; empty when it names none."""
    from urllib.parse import urlsplit

    value = (os.environ.get("R2_ENDPOINT_URL") or "").strip()
    try:
        return (urlsplit(value).hostname or "") if value else ""
    except ValueError:
        return ""
# Obligation ids named in one alert or note, the rest counted.
NAMED = 5


@dataclass
class Plan:
    """What the watch recomputed at one finalized head."""

    # Every obligation the ledger lists, by id, whatever its state.
    obligations: dict[str, Obligation]
    # Each collector-rail task's first work period on the rail.
    rails: dict[str, int]
    # Obligation id -> its hotkey's owner at the end of its work period (None: no owner then). Read for the
    # obligations a batch names and for those due and in no batch.
    owners: dict[str, str | None]
    subnet_owner: str | None
    head: int
    head_time: float
    # Each contract order with no valid closing read at the head -> why the pass holds all its pay
    # (``Ledger.contract_holds``).
    contract_holds: dict[str, str] = field(default_factory=dict)
    # The pass's floor per destination at the head's price (None: the price could not be read).
    floor_rao: int | None = None
    # Obligation id -> the extrinsic that paid it, as the chain bears it out (``paid_on_chain``).
    paid: dict[str, str] = field(default_factory=dict)
    # The block of a standing announcement, or of one an execution consumed -> its time, read on the chain.
    announced_at: dict[int, float] = field(default_factory=dict)
    # Receipts that say paid what the chain or the plan does not bear out, or that claim one execution for several
    # batches.
    alerts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Closings that take less from a coldkey than its order's archives last observed it owed
    # (``closing_crosscheck``): alerts that do not block new announcements.
    closing_alerts: list[str] = field(default_factory=list)
    # Read independently for a standing move, at this head. None when its surplus is unknown.
    burn_surplus_rao: int | None = None
    burn_unread: str | None = None


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _alpha(rao: int) -> str:
    return f"{rao / 10**9:.9f}".rstrip("0").rstrip(".") + " alpha"


def _ids(ids: Iterable[str]) -> str:
    ids = sorted(ids)
    shown = ", ".join(ids[:NAMED])
    return shown + (f" and {len(ids) - NAMED} more" if len(ids) > NAMED else "")


def paid_obligations(receipts: Mapping[str, Mapping]) -> dict[str, str]:
    """Obligation id -> the extrinsic (or batch) that paid it, from every batch a receipt shows paid: what the payer
    says, which ``paid_on_chain`` checks."""
    paid: dict[str, str] = {}
    for key, receipt in receipts.items():
        for batch in receipt_batches(receipt):
            if batch.get("state") not in PAID:
                continue
            by = str(batch.get("extrinsic_hash") or f"batch {batch.get('batch_id')} of {key}")
            for transfer in batch.get("transfers") or []:
                for obligation_id in transfer.get("obligation_ids") or []:
                    paid.setdefault(str(obligation_id), by)
    return paid


def named_obligations(batch: Mapping) -> set[str]:
    """Every obligation a published batch's transfers name."""
    return {str(oid) for t in batch.get("transfers") or [] for oid in t.get("obligation_ids") or []}


def _int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def decoded_call(value) -> dict | None:
    """A decoded call as ``{"module", "function", "args"}``, its arguments by name and the calls among them decoded
    the same way: from a node's decoding of a block (``call_args`` a list of ``{"name", "value"}``) or a composed
    call (a mapping by name). None: it is not a call."""
    value = getattr(value, "value", value)
    if not isinstance(value, Mapping):
        return None
    module, function, given = value.get("call_module"), value.get("call_function"), value.get("call_args")
    if not isinstance(module, str) or not isinstance(function, str):
        return None
    if isinstance(given, Mapping):
        pairs = list(given.items())
    elif isinstance(given, (list, tuple)) and all(isinstance(a, Mapping) and isinstance(a.get("name"), str)
                                                  for a in given):
        pairs = [(a["name"], a.get("value")) for a in given]
    else:
        return None
    return {"module": module, "function": function, "args": {name: _argument(arg) for name, arg in pairs}}


def _argument(value):
    call = decoded_call(value)
    if call is not None:
        return call
    if isinstance(value, (list, tuple)):
        return [_argument(item) for item in value]
    return value


def _account(value) -> str | None:
    """An account argument as SS58: SS58 already, its public key, or a ``MultiAddress`` ``{"Id": ...}``."""
    value = getattr(value, "value", value)
    if isinstance(value, Mapping) and set(value) == {"Id"}:
        value = value["Id"]
    value = ss58(value)
    return value if isinstance(value, str) else None


def _number(value) -> int | None:
    value = getattr(value, "value", value)
    return value if _int(value) else None


def _name(call) -> str:
    return f"{call['module']}.{call['function']}" if isinstance(call, Mapping) else "a call that cannot be read"


def execution_differs(call: Mapping | None, transfers: Sequence[Mapping], *, payer: str, collector_coldkey: str,
                      collector_hotkey: str, netuid: int) -> str | None:
    """Why ``call``, an extrinsic's decoded call (``decoded_call``), is not the execution of the announcement of a
    batch with these transfers; None: it is. The execution is ``Proxy.proxy_announced`` of the payer's announcement
    (``delegate``: the payer), as the collector's coldkey (``real``), of the call recomposed from the batch's
    transfers: ``Utility.batch_all`` of one ``SubtensorModule.transfer_stake`` per transfer, in its order, from the
    collector's hotkey on ``netuid`` to its coldkey, of its amount in alpha rao. Who signed the extrinsic is not
    asked: once the delay has passed, any account may execute an announcement."""
    if call is None:
        return "carries no call that can be read"
    if (call.get("module"), call.get("function")) != EXECUTION:
        return f"is {_name(call)}, not {'.'.join(EXECUTION)}: no execution of an announcement"
    args = call.get("args") or {}
    delegate, real = _account(args.get("delegate")), _account(args.get("real"))
    if delegate != payer:
        return f"executes an announcement of {delegate}, not of the payer {payer}"
    if real != collector_coldkey:
        return f"runs its call as {real}, not as the collector's coldkey"
    inner = args.get("call")
    if not isinstance(inner, Mapping) or (inner.get("module"), inner.get("function")) != ("Utility", "batch_all"):
        return f"runs {_name(inner)}, not the batch's Utility.batch_all"
    calls = (inner.get("args") or {}).get("calls")
    if not isinstance(calls, list) or len(calls) != len(transfers):
        count = len(calls) if isinstance(calls, list) else "unreadable"
        return f"runs {count} call(s) for the batch's {len(transfers)} transfer(s)"
    for n, (made, transfer) in enumerate(zip(calls, transfers), 1):
        if not isinstance(made, Mapping) or (made.get("module"), made.get("function")) != (
                "SubtensorModule", "transfer_stake"):
            return f"runs {_name(made)} as its call {n}, not SubtensorModule.transfer_stake"
        given = made.get("args") or {}
        got = {"destination_coldkey": _account(given.get("destination_coldkey")),
               "hotkey": _account(given.get("hotkey")), "origin_netuid": _number(given.get("origin_netuid")),
               "destination_netuid": _number(given.get("destination_netuid")),
               "alpha_amount": _number(given.get("alpha_amount"))}
        want = {"destination_coldkey": transfer["coldkey"], "hotkey": collector_hotkey, "origin_netuid": int(netuid),
                "destination_netuid": int(netuid), "alpha_amount": transfer["amount_rao"]}
        if got != want:
            said = ", ".join(f"{name} {got[name]} where the batch's transfer {n} has {want[name]}"
                             for name in want if got[name] != want[name])
            return f"runs a call {n} that is not the batch's: {said}"
    return None


def _owners_in(answer, keys: Mapping[str, str], *, block: int, block_hash: str) -> dict[str, str | None]:
    """The owner of each hotkey of ``keys`` (storage key -> hotkey) in a node's answer to ``state_queryStorageAt`` at
    ``block_hash``: None where the item is not set, or is the zero account. Raises unless the answer is for that block
    alone and holds each key asked once, and no other."""
    sets = answer.get("result") if isinstance(answer, Mapping) else None
    found = sets[0] if isinstance(sets, list) and len(sets) == 1 and isinstance(sets[0], Mapping) else {}
    at, changes = hash_hex(found.get("block")), found.get("changes")
    changes = changes if isinstance(changes, list) else []
    values = {change[0].lower(): change[1] for change in changes
              if isinstance(change, (list, tuple)) and len(change) == 2 and isinstance(change[0], str)}
    if at is None or at != hash_hex(block_hash) or len(changes) != len(keys) or set(values) != set(keys):
        raise ChainReadError(f"the owners of {len(keys)} hotkey(s) could not be read at block {block}: the node's "
                             "answer is not one value for each of them at that block")
    owners: dict[str, str | None] = {}
    for key, hotkey in keys.items():
        value = values[key]
        if value is not None and not (isinstance(value, str) and _ACCOUNT_HEX.fullmatch(value)):
            raise ChainReadError(f"hotkey {hotkey}'s owner could not be read at block {block}: the node answered "
                                 f"{str(value)[:80]!r}, not an account or null")
        owner = None if value is None else ss58(bytes.fromhex(value[2:]))
        owners[hotkey] = None if owner == ZERO_ACCOUNT else owner
    return owners


class ArchiveChain(SubtensorPayoutChain):
    """The payer's chain reads on an archive node, and the call an extrinsic carries."""

    async def extrinsic_call(self, extrinsic_hash: str, block: int) -> dict | None:
        """The decoded call (``decoded_call``) of the extrinsic of this hash in block ``block``; None when the
        block does not hold it. A block that cannot be fetched, or a call that cannot be read, raises."""
        want = hash_hex(extrinsic_hash)
        if want is None:
            raise ValueError(f"{extrinsic_hash!r} is not an extrinsic's hash")
        data = await self._block(int(block))
        for extrinsic in data.get("extrinsics") or []:
            if hash_hex(getattr(extrinsic, "extrinsic_hash", None)) != want:
                continue
            value = getattr(extrinsic, "value", None)
            call = decoded_call(value.get("call") if isinstance(value, Mapping) else None)
            if call is None:
                raise ChainReadError(f"extrinsic {want} in block {block} carries a call that cannot be read")
            return call
        return None

    async def block_at(self, at: float) -> int:
        """The last block whose time is at or before ``at``, as ``SubtensorPayoutChain.block_at`` finds it, in fewer
        reads. It starts from the nearest blocks whose times were read, and each time says how many blocks away ``at``
        is, one every ``BLOCK_SECONDS``. Past ``BLOCK_GUESSES`` of them (blocks were skipped), it halves what is left.
        It ends on two neighbours, both read: one at or before ``at``, the next one after."""
        before = [block for block, moment in self._times.items() if moment <= at]
        after = [block for block, moment in self._times.items() if moment > at]
        if not after:
            head = await self.finalized_block()
            if await self._time(head) <= at:
                return head
            after = [head]
        low, high, guesses = max(before, default=1), min(after), 0
        near = low if before and at - self._times[low] < self._times[high] - at else high
        while high - low > 1:
            if guesses < BLOCK_GUESSES:
                near += math.floor((float(at) - await self._time(near)) / BLOCK_SECONDS)
            else:
                near = (low + high) // 2
            near, guesses = min(max(near, low + 1), high - 1), guesses + 1
            if await self._time(near) <= at:
                low = near
            else:
                high = near
        return low

    async def hotkey_owners(self, hotkeys: Iterable[str], block: int) -> dict[str, str | None]:
        """Each hotkey's owner at block ``block``, None for one that had none: what ``hotkey_owner`` says of each,
        with one request for up to ``OWNERS_ASKED`` of them. An error the node answers raises, and so does an answer
        that is not, at that block and for each hotkey asked, one whole account or null (``_owners_in``)."""
        asked = sorted({str(hotkey) for hotkey in hotkeys})
        if not asked:
            return {}
        substrate, block_hash, owners = self.subtensor.substrate, await self._hash(int(block)), {}
        for start in range(0, len(asked), OWNERS_ASKED):
            keys = {}
            for hotkey in asked[start:start + OWNERS_ASKED]:
                key = await self._read(substrate.create_storage_key("SubtensorModule", "Owner", [hotkey],
                                                                    block_hash=block_hash))
                keys[key.to_hex().lower()] = hotkey
            answer = await self._read(substrate.rpc_request("state_queryStorageAt", [list(keys), block_hash]))
            owners.update(_owners_in(answer, keys, block=int(block), block_hash=block_hash))
        return owners

    async def batch_hash_at(self, transfers: Sequence[tuple[str, int]], block: int) -> str:
        """The hash (BlakeTwo256, the one ``Proxy.announce`` names) of ``Utility.batch_all`` of one
        ``transfer_stake`` per ``(coldkey, alpha rao)``, composed with the metadata of the runtime that executed
        block ``block``: the one in its parent's state. What an execution in that block hashed, whatever runtime
        the chain runs now. ``compose_call`` is given block ``block``'s own hash: given a block's hash, the SDK
        (async-substrate-interface 2.2.1, ``init_runtime``) reads the runtime version and the metadata at that
        block's parent."""
        executed_in = await self._hash(int(block))
        substrate = self.subtensor.substrate
        calls = [await self._read(substrate.compose_call("SubtensorModule", "transfer_stake", {
            "destination_coldkey": coldkey, "hotkey": self.collector_hotkey, "origin_netuid": self.netuid,
            "destination_netuid": self.netuid, "alpha_amount": int(amount)}, block_hash=executed_in))
            for coldkey, amount in transfers]
        batch = await self._read(substrate.compose_call("Utility", "batch_all", {"calls": calls},
                                                        block_hash=executed_in))
        data = getattr(getattr(batch, "data", None), "data", None)
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ChainReadError(f"the batch composed for block {block} could not be encoded: {data!r}")
        return "0x" + hashlib.blake2b(bytes(data), digest_size=32).hexdigest()


def _claim(batch: Mapping) -> tuple:
    """What a published batch says it paid: two publications that say the same are one batch."""
    return (str(batch.get("batch_id")),
            tuple((repr(t.get("coldkey")), repr(t.get("amount_rao")),
                   tuple(sorted(str(o) for o in t.get("obligation_ids") or [])))
                  if isinstance(t, Mapping) else repr(t) for t in batch.get("transfers") or []))


def _proxy_type(value) -> str | None:
    value = getattr(value, "value", value)
    if isinstance(value, Mapping) and len(value) == 1:
        value = next(iter(value))
    return value if isinstance(value, str) else None


async def executions_on_chain(receipts: Mapping[str, Mapping], *, head: int, chain, payer: str,
                              collector_coldkey: str, collector_hotkey: str, netuid: int,
                              concurrency: int = 8) -> tuple[list[tuple[str, Mapping, int]], list[str]]:
    """(executed, alerts): each batch of transfers a receipt shows paid whose execution the chain bears out, as
    (receipt key, batch, the block of the announcement it consumed), and alerts on the others. Borne out is:

    - its extrinsic in the block the receipt names, at or before the finalized ``head``, successful;
    - the execution of an announcement (``execution_differs``): ``Proxy.proxy_announced`` of the payer's
      announcement, as the collector's coldkey, of the call recomposed from its transfers, compared to the rao;
    - that call's hash, composed with the metadata of the runtime that executed its block
      (``chain.batch_hash_at``), the ``announcement.call_hash`` its receipt published;
    - the announcement it consumed, found on the chain: among the payer's announcements standing at the end of the
      block before, one of the collector's coldkey and of that hash, standing for at least the payer proxy's delay
      then (the runtime consumes each such announcement, and only those), and gone at the end of the execution's
      block. Its block is the one the receipt names: ``consumed_blocks``, every block of those it consumed, for a
      batch settled on an execution read on the chain (an older copy's included), else ``announced_block``. A batch
      whose receipt names no announcement (paid at once, without a delay) is never borne out;
    - its proxied call run (one ``Proxy.ProxyExecuted``, ``Ok``), with one ``StakeTransferred`` from the
      collector, on its hotkey and subnet, to each of its transfers' coldkeys (``payout.reconcile_events``).

    One extrinsic settles one batch: the same batch published again, identical, is counted once; several batches
    that claim one extrinsic are all alerts. A batch the chain does not bear out is an alert: what it names stays
    owed. A burn pays no obligation and is not read. A block that cannot be read raises. What the batch says it
    paid is not checked here: ``settled`` checks it against the plan, due at the consumed announcement's time."""
    gate = asyncio.Semaphore(concurrency)

    async def borne_out(batch: Mapping) -> tuple[str | None, int | None]:
        """(why the chain does not bear this paid batch out, None; or None, the block of the announcement its
        execution consumed)."""
        extrinsic, block = batch["extrinsic_hash"], batch["block_number"]
        transfers = batch.get("transfers") or []
        announcement = batch.get("announcement")
        announced = hash_hex(announcement.get("call_hash")) if isinstance(announcement, Mapping) else None
        named = announcement.get("announced_block") if isinstance(announcement, Mapping) else None
        listed = announcement.get("consumed_blocks") if isinstance(announcement, Mapping) else None
        if block > head:
            return f"its block {block} is past the finalized head {head}", None
        if not transfers or not all(isinstance(t, Mapping) and isinstance(t.get("coldkey"), str)
                                    and _int(t.get("amount_rao")) for t in transfers):
            return "its transfers are not readable", None
        if announced is None or not _int(named):
            return ("its receipt names no announcement and its block: a batch paid at once, without the proxy's "
                    "delay, is not one this watch counts"), None
        if listed is not None and (not isinstance(listed, list) or not listed or not all(_int(b) for b in listed)):
            return (f"its receipt names the announcements its execution consumed as {listed!r}, not one block or "
                    "more"), None
        pairs = [(t["coldkey"], t["amount_rao"]) for t in transfers]
        async with gate:
            inclusion = await chain.find_extrinsic(extrinsic, block, block)
            call = None if inclusion is None else await chain.extrinsic_call(extrinsic, block)
        where = f"extrinsic {extrinsic} in block {block}"
        if inclusion is None:
            return f"extrinsic {extrinsic} is not in block {block}", None
        if inclusion.success is not True:
            return f"{where} did not succeed", None
        differs = execution_differs(call, transfers, payer=payer, collector_coldkey=collector_coldkey,
                                    collector_hotkey=collector_hotkey, netuid=netuid)
        if differs:
            return f"{where} {differs}", None
        async with gate:
            executed = hash_hex(await chain.batch_hash_at(pairs, block))
            proxies = await chain.collector_proxies(block - 1)
            before = await chain.payer_announcements(block - 1)
            after = await chain.payer_announcements(block)
        if executed != announced:
            return (f"{where} executes the call of hash {executed}, not the one its receipt says the batch announced "
                    f"({announced})"), None
        force = _proxy_type(call["args"].get("force_proxy_type"))
        held = [p for p in proxies if p.get("delegate") == payer and (force is None or p.get("proxy_type") == force)]
        delay = held[0].get("delay") if held else None
        if not _int(delay):
            return f"{where}: the payer held no proxy of the collector's coldkey at block {block - 1}", None
        mine = [a for a in before if a.get("real") == collector_coldkey and a.get("call_hash") == executed]
        consumed = [a for a in mine if block - a["height"] >= delay]
        if not consumed:
            standing = ", ".join(f"block {a['height']}" for a in mine) or "none"
            return (f"{where}: no announcement of its call ({executed}) stood for the proxy's delay of {delay} blocks "
                    f"at the end of block {block - 1} (announced in: {standing}): it consumed none"), None
        left = [a for a in consumed if any(b.get("real") == a["real"] and b.get("call_hash") == a["call_hash"]
                                           and b.get("height") == a["height"] for b in after)]
        if left:
            return (f"{where}: the announcement of block {left[0]['height']} still stands at the end of block {block}: "
                    "this execution did not consume it"), None
        heights = sorted(a["height"] for a in consumed)
        if listed is None and named not in heights:
            return (f"{where}: its receipt says the batch was announced in block {named}, the announcement it "
                    f"consumed stood from block {', '.join(map(str, heights))}"), None
        if listed is not None and sorted(listed) != heights:
            return (f"{where}: its receipt says its execution consumed the announcement(s) of block(s) "
                    f"{', '.join(map(str, sorted(listed)))}, the chain shows it consumed those of block(s) "
                    f"{', '.join(map(str, heights))}"), None
        ran = [ok for ok, _ in proxy_results(inclusion.events)]
        if ran != [True]:
            return f"{where} did not run the batch: its Proxy.ProxyExecuted results read {ran}", None
        matched, said = reconcile_events(transfers, inclusion, collector_coldkey=collector_coldkey,
                                         collector_hotkey=collector_hotkey, netuid=netuid)
        return (None, heights[0]) if matched else (f"{where}: {said}", None)

    # Each extrinsic a paid batch names, with every distinct batch that claims it.
    claims: dict[tuple, dict[tuple, tuple[str, Mapping]]] = defaultdict(dict)
    alerts: list[str] = []
    for key, receipt in sorted(receipts.items()):
        for batch in receipt_batches(receipt):
            if batch.get("state") not in PAID or batch.get("kind") == KIND_BURN:
                continue
            extrinsic, block = hash_hex(batch.get("extrinsic_hash")), batch.get("block_number")
            if extrinsic is None or not _int(block):
                alerts.append(f"{key}, batch {batch.get('batch_id')}, shown {batch.get('state')}: the chain does not "
                              "bear it out (it names no extrinsic and block). Its obligations are not counted paid")
                continue
            claims[(extrinsic, block)].setdefault(_claim(batch), (key, {**batch, "extrinsic_hash": extrinsic}))
    single = []
    for (extrinsic, block), batches in sorted(claims.items()):
        if len(batches) == 1:
            single.append(next(iter(batches.values())))
            continue
        named = "; ".join(f"{key}, batch {batch.get('batch_id')}" for key, batch in batches.values())
        alerts.append(f"{len(batches)} different batches claim extrinsic {extrinsic} in block {block} ({named}): one "
                      "execution settles one batch. None of their obligations is counted paid")
    verdicts = await asyncio.gather(*(borne_out(batch) for _, batch in single))
    executed: list[tuple[str, Mapping, int]] = []
    for (key, batch), (why, height) in zip(single, verdicts):
        if why is not None:
            alerts.append(f"{key}, batch {batch.get('batch_id')}, shown {batch.get('state')}: the chain does not bear "
                          f"it out ({why}). Its obligations are not counted paid")
        else:
            executed.append((key, batch, height))
    return executed, alerts


def settled(executed: Sequence[tuple[str, Mapping, int]], *, plan: Plan,
            collector_coldkey: str) -> tuple[dict[str, str], list[str]]:
    """(paid, alerts): obligation id -> the extrinsic that paid it, from the executions the chain bears out
    (``executions_on_chain``) whose transfers pay what the recomputed plan owes. Each is held to the rules of a
    standing batch (``check_batch``, rules 1 to 9), due at the time of the block of the announcement it consumed,
    after its payment as before: every obligation it names known to the plan, payable on the collector rail, due
    when it was announced, owed to the transfer's coldkey (its hotkey's owner at the end of its work period), and
    each transfer's amount the exact sum of its obligations. A batch the plan does not bear out settles nothing and
    is an alert, at every pass: what it names stays owed. An obligation that two executions both settled is an
    alert."""
    paid: dict[str, str] = {}
    alerts: list[str] = []
    twice: dict[str, set[str]] = defaultdict(set)
    for key, batch, height in executed:
        extrinsic, block = batch["extrinsic_hash"], batch["block_number"]
        wrong = batch_alerts(batch, plan=plan, announced_block=height, collector_coldkey=collector_coldkey,
                             paid={}, elsewhere={})
        if wrong:
            more = f"; and {len(wrong) - NAMED} more" if len(wrong) > NAMED else ""
            alerts.append(f"{key}, batch {batch.get('batch_id')}, shown {batch.get('state')}: extrinsic {extrinsic} "
                          f"in block {block} executed its announcement of block {height}, but the plan does not bear "
                          f"out what it says it paid ({'; '.join(wrong[:NAMED])}{more}). Its obligations are not "
                          "counted paid")
            continue
        for oid in sorted(named_obligations(batch)):
            if oid in paid and paid[oid] != extrinsic:
                twice[oid] |= {paid[oid], extrinsic}
            paid.setdefault(oid, extrinsic)
    for oid, extrinsics in sorted(twice.items()):
        alerts.append(f"obligation {oid} is paid by {len(extrinsics)} executions the chain bears out: "
                      f"{', '.join(sorted(extrinsics))}")
    return paid, alerts


def _payable_reason(o: Obligation, plan: Plan) -> str | None:
    """Why the rules never let the collector pay this obligation, or None (rules 2 and 3)."""
    first = plan.rails.get(o.task_id)
    if first is None:
        return f"its task {o.task_id} is not on the collector rail: the weights pay it"
    if o.work_period < first:
        return (f"its work period {o.work_period} is before {o.task_id}'s first on the collector rail ({first}): "
                "the weights paid it")
    if o.archived_rail not in (None, COLLECTOR_RAIL):
        return f"its archive is marked for the {o.archived_rail!r} rail"
    held = plan.contract_holds.get(o.task_id)
    if held is not None:
        return (f"{o.task_id} is an order under contract "
                + ("whose closing cannot be parsed" if held == CLOSING_UNREADABLE else "with no closing read yet")
                + ": the pass holds all its pay until a valid closing takes its debts")
    if o.rate_source != RATE_FROZEN:
        return f"it is valued at {o.rate_source!r}, not at its order's frozen rate"
    return None


def check_batch(transfers: Sequence[Mapping], *, plan: Plan, announced_block: int, collector_coldkey: str,
                paid: Mapping[str, str], elsewhere: Mapping[str, str]) -> list[str]:
    """Alerts on a batch's published transfers against the recomputed plan (rules 1 to 9); none: it pays what the
    rules owe. ``announced_block``: the block its announcement stands in on the chain; ``paid``: obligation id ->
    the extrinsic the chain shows paid it; ``elsewhere``: obligation id -> the other standing batch that names
    it."""
    alerts: list[str] = []
    announced_at = plan.announced_at.get(int(announced_block))
    if announced_at is None:
        alerts.append(f"the time of its announcement's block {announced_block} was not read: when its obligations "
                      "were due is not checked")
    seen: dict[str, int] = {}
    for n, transfer in enumerate(transfers, 1):
        coldkey, amount = transfer.get("coldkey"), transfer.get("amount_rao")
        ids = [str(oid) for oid in transfer.get("obligation_ids") or []]
        name = f"transfer {n} ({coldkey}, {amount} rao)"
        if not ids or isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            alerts.append(f"{name} names no obligation or no positive amount: nothing the rules owe")
            continue
        if coldkey == collector_coldkey:
            alerts.append(f"{name} goes to the collector's own coldkey")
        elif plan.subnet_owner and coldkey == plan.subnet_owner:
            alerts.append(f"{name} goes to the subnet owner's coldkey, which the pass holds for a person")
        owed = 0
        for oid in ids:
            if oid in seen:
                alerts.append(f"{name} pays obligation {oid}, which transfer {seen[oid]} of the same batch pays too")
                continue
            seen[oid] = n
            if oid in paid:
                alerts.append(f"{name} pays obligation {oid} again: {paid[oid]} paid it")
            if oid in elsewhere:
                alerts.append(f"{name} pays obligation {oid}, which {elsewhere[oid]} names too")
            o = plan.obligations.get(oid)
            if o is None:
                alerts.append(f"{name} pays obligation {oid}, which the archives do not give: unknown to the "
                              "recomputed ledger")
                continue
            owed += o.amount_rao
            why = _payable_reason(o, plan)
            if why:
                alerts.append(f"{name} pays obligation {oid}, which the collector never pays: {why}")
            if announced_at is not None and o.due_at > announced_at:
                alerts.append(f"{name} pays obligation {oid} before it is due: due {_utc(o.due_at)}, announced in "
                              f"block {announced_block} at {_utc(announced_at)}. The terms announce nothing ahead "
                              "of its due time, and its dispute window would be cut short")
            if oid not in plan.owners:
                alerts.append(f"{name} pays obligation {oid}, whose hotkey's owner was not read")
            elif plan.owners[oid] is None:
                alerts.append(f"{name} pays obligation {oid}, whose hotkey {o.hotkey} had no owner at the end of "
                              "its work period: the pass holds it")
            elif plan.owners[oid] != coldkey:
                alerts.append(f"{name} pays obligation {oid} to {coldkey}, but its hotkey {o.hotkey} was owned by "
                              f"{plan.owners[oid]} at the end of its work period: the destination the rules name")
        if owed and owed != amount:
            alerts.append(f"{name} pays {amount} rao for obligations the archives value at {owed} rao "
                          f"({'+' if amount > owed else ''}{amount - owed} rao): {_ids(ids)}")
    return alerts


def check_burn_transfer(transfers: Sequence[Mapping], *, burn_account: str | None,
                        surplus_rao: int | None = None) -> list[str]:
    """Alerts on a move of the collector's surplus to the burn account (a ``burn-transfer`` batch); none: it is one
    the rules allow: one transfer, alone in its batch, of a positive amount, to the burn account this release pins
    (``constants.PAYOUT_BURN_COLDKEY``), naming no obligation. A standing move's amount is also checked
    when the watch knows the surplus at its finalized head."""
    if burn_account is None:
        return ["it moves stake to a burn account, and this release pins none: no such move is one the rules allow"]
    if len(transfers) != 1:
        return [f"it holds {len(transfers)} transfer(s): a move to the burn account is one, alone in its batch"]
    transfer = transfers[0] if isinstance(transfers[0], Mapping) else {}
    coldkey, amount = transfer.get("coldkey"), transfer.get("amount_rao")
    alerts = []
    if coldkey != burn_account:
        alerts.append(f"it goes to {coldkey}, not to the burn account this release pins ({burn_account})")
    if transfer.get("obligation_ids"):
        alerts.append("it names obligations: a move to the burn account pays none")
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        alerts.append(f"its amount is {amount!r}, not a positive number of rao")
    elif surplus_rao is not None and amount > surplus_rao:
        alerts.append(f"it moves {amount} rao, above the independently computed surplus of {surplus_rao} rao")
    return alerts


def batch_alerts(batch: Mapping, *, plan: Plan, announced_block: int, collector_coldkey: str,
                 paid: Mapping[str, str], elsewhere: Mapping[str, str]) -> list[str]:
    """``check_batch`` for a batch of payments, ``check_burn_transfer`` for a move to the burn account."""
    if batch.get("kind") == KIND_BURN_TRANSFER:
        from reliquary import constants

        return check_burn_transfer(batch.get("transfers") or [], burn_account=constants.PAYOUT_BURN_COLDKEY)
    return check_batch(batch.get("transfers") or [], plan=plan, announced_block=announced_block,
                       collector_coldkey=collector_coldkey, paid=paid, elsewhere=elsewhere)


def due_unpaid(plan: Plan, *, covered: Iterable[str]) -> list[Obligation]:
    """Obligations due at the head's time, payable by the rules, that no paid or standing batch names."""
    covered = set(covered)
    return [o for oid, o in plan.obligations.items()
            if oid not in covered and state_at(o, plan.head_time) == DUE and _payable_reason(o, plan) is None]


def late(plan: Plan, *, covered: Iterable[str], late_seconds: float = LATE_SECONDS) -> tuple[list[str], list[str]]:
    """(alerts, notes) on what is owed and in no batch, ``late_seconds`` after it was due."""
    by_reason: dict[str, list[Obligation]] = defaultdict(list)
    overdue = [o for o in due_unpaid(plan, covered=covered) if plan.head_time - o.due_at >= late_seconds]
    by_destination: dict[str, list[Obligation]] = defaultdict(list)
    for o in overdue:
        owner = plan.owners.get(o.obligation_id, "unread")
        if owner == "unread":
            by_reason["its hotkey's owner was not read"].append(o)
        elif owner is None:
            by_reason["held: its hotkey had no owner at the end of its work period"].append(o)
        elif plan.subnet_owner and owner == plan.subnet_owner:
            by_reason["held for a person: the subnet owner's coldkey"].append(o)
        else:
            by_destination[owner].append(o)
    alerts: list[str] = []
    for owner, group in sorted(by_destination.items()):
        total = sum(o.amount_rao for o in group)
        if plan.floor_rao is not None and total < plan.floor_rao:
            by_reason[f"waits under the floor ({_alpha(plan.floor_rao)} a destination)"].extend(group)
            continue
        since = min(o.due_at for o in group)
        alerts.append(f"owed and in no batch: {_alpha(total)} to {owner}, due since {_utc(since)}, "
                      f"{len(group)} obligation(s) ({_ids(o.obligation_id for o in group)}). The passes have not paid "
                      "it: check that they run and that the collector holds the alpha")
    notes = [f"{len(group)} due obligation(s), {_alpha(sum(o.amount_rao for o in group))}, not paid: {reason} "
             f"({_ids(o.obligation_id for o in group)})" for reason, group in sorted(by_reason.items())]
    return alerts, notes


# The bounds of what the check reads as a time and as an amount: a time a UTC date can show (up to the end of year
# 9999), and an amount the chain can hold (it keeps every balance in a u64 of rao). Past them a figure is not one.
LATEST_TIME = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp()
MAX_RAO = 2**64 - 1


def _nonnegative(value) -> bool:
    """A finite number >= 0. An int is compared as it is: made a float, one past the float range would raise."""
    if type(value) is int:
        return value >= 0
    return type(value) is float and math.isfinite(value) and value >= 0


def _time(value) -> bool:
    return _nonnegative(value) and value <= LATEST_TIME


def _amount(share, rate: float) -> int | None:
    """``share`` (pool share) in rao at ``rate``; None when it is not a finite number >= 0 or past ``MAX_RAO``."""
    if not _nonnegative(share):
        return None
    rao = amount_rao(Fraction(share), rate)  # as a Fraction: an int is never made a float
    return rao if rao <= MAX_RAO else None


def _balance(balance, rate: float) -> dict[str, tuple[tuple[str, ...], int]] | None:
    """An archive's ``outstanding_debts_by_coldkey`` as each coldkey's hotkeys and what it owed, in rao at ``rate``
    (a row in alpha as it is, one in pool share at ``rate``); None when it is not one: a row that is not an object, no
    list of hotkeys, a hotkey under two coldkeys, or not exactly one amount that is a finite number >= 0 and at most
    ``MAX_RAO``."""
    if not isinstance(balance, Mapping):
        return None
    rows: dict[str, tuple[tuple[str, ...], int]] = {}
    owners: set[str] = set()
    for coldkey, row in balance.items():
        if not isinstance(row, Mapping):
            return None
        hotkeys = row.get("hotkeys")
        if (not isinstance(hotkeys, list) or not all(isinstance(h, str) and h for h in hotkeys)
                or len(set(hotkeys)) != len(hotkeys) or owners & set(hotkeys)):
            return None
        owners |= set(hotkeys)
        if "alpha" in row and "share" not in row and _nonnegative(row["alpha"]):
            owed = math.floor(Fraction(row["alpha"]) * RAO_PER_ALPHA)
        elif "alpha" not in row and row.get("unit") == "pool_share":
            owed = _amount(row.get("share"), rate)
        else:
            return None
        if owed is None or owed > MAX_RAO:
            return None
        rows[str(coldkey)] = (tuple(hotkeys), owed)
    return rows


def _shown(value) -> str:
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def closing_crosscheck(refs: Iterable[ArchiveRef], closings: Mapping[str, Closing], *,
                       ceilings: Mapping[str, Sequence[Ceiling]], rails: Iterable[str]) -> tuple[list[str], list[str]]:
    """Each collector-rail order's closing set against the debt balance its archives last observed before it.

    The closing gives each hotkey's residual debt, in pool share; an archive of a contract order gives the balance
    by coldkey, each with its hotkeys (``outstanding_debts_by_coldkey``), observed at ``outstanding_debts_observed_at``.
    The balance read is the latest observed by the closing time among the order's archives written by then (as the
    ledger takes debts only from those): an observation later than the closing is not read, whether or not its
    archive's time is known. Each coldkey's hotkeys' residuals are summed and set against its balance, in rao at the
    rate that archive is valued at, one rao of slack for each figure rounded.

    Between that observation and the closing a debt can grow (the order's end resolves the exit claims still open,
    and a lease that lapses adds its penalty) and shrink (a submission accepted after the observation takes from it).
    A closing that takes less from a coldkey than it owed is a difference to check, said as an alert: a person checks
    what was taken from that debt since the observation before the pass pays the order. One that takes more, or that
    names a hotkey no coldkey owed, is a note with both figures: the end can add it, and the pass takes at most
    ``MAX_TASK_SHARE`` of what each hotkey earned on the order.

    A closing with no balance to read against is a note, not cross-checked, and nothing raises: none observed by
    then; an observation time of the order's archives written by then that is not a time (``LATEST_TIME``); two
    different balances at the latest time; a balance that cannot be read, or an amount in it or in the closing that
    is not one (``MAX_RAO``); an archive no ceiling values, or that gives a price that is not one; a closing time that
    is not a time. Any other figure the check cannot read leaves that order's closing not cross-checked, a note
    naming the error's type: no archive or closing stops the plan. Returns (alerts, notes)."""
    refs = list(refs)
    alerts: list[str] = []
    notes: list[str] = []
    for task in sorted(set(closings) & {str(t) for t in rails}):
        try:
            found = _crosscheck_order(task, closings[task], refs, ceilings.get(task, ()))
        except (ArithmeticError, TypeError, ValueError) as error:
            found = [], [f"contract order {task}: its closing is not cross-checked: a figure in it or in the order's "
                         f"archives cannot be read ({type(error).__name__})"]
        alerts += found[0]
        notes += found[1]
    return alerts, notes


def _crosscheck_order(task: str, closing: Closing, refs: Sequence[ArchiveRef],
                      ceilings: Sequence[Ceiling]) -> tuple[list[str], list[str]]:
    """``closing_crosscheck`` for one order: (alerts, notes)."""
    alerts: list[str] = []
    notes: list[str] = []
    closed_at = closing.closed_at
    if not _time(closed_at):
        notes.append(f"contract order {task}: its closing is not cross-checked: its time ({_shown(closed_at)}) "
                     "is not a time")
        return alerts, notes
    said = f"contract order {task}: its closing ({_utc(closed_at)})"
    observed: dict[float, list[ArchiveRef]] = defaultdict(list)
    not_times = []
    for ref in refs:
        doc = ref.document
        if (str(ref.task_id) != task or OUTSTANDING_DEBTS not in doc or doc.get(DEBT_OBSERVED_AT) is None
                or (ref.settled_at is not None and float(ref.settled_at) > closed_at)):
            continue
        seen = doc[DEBT_OBSERVED_AT]
        if not _time(seen):
            not_times.append(seen)
        elif seen <= closed_at:
            observed[float(seen)].append(ref)
    if not_times:
        notes.append(f"{said} is not cross-checked: an archive of the order written by then gives its debt "
                     f"balance an observation time that is not a time ({_shown(not_times[0])})")
        return alerts, notes
    if not observed:
        notes.append(f"{said} is not cross-checked: none of the order's archives written by then observed "
                     "its debt balance by then")
        return alerts, notes
    at = max(observed)
    last = observed[at]
    if len({json.dumps(ref.document[OUTSTANDING_DEBTS], sort_keys=True, default=repr) for ref in last}) > 1:
        notes.append(f"{said} is not cross-checked: the order's archives observed two different debt balances "
                     f"at {_utc(at)}")
        return alerts, notes
    try:
        rate, _, _ = valued_under(last[0].document, ceilings, RatePolicy(mode=RATE_FROZEN))
    except (ArithmeticError, TypeError, ValueError):
        # The ledger values no archive without rewards; one may have none and still observe the balance.
        notes.append(f"{said} is not cross-checked against the debt balance observed at {_utc(at)}: the archive "
                     "that observed it gives a price that is not one")
        return alerts, notes
    rows = None if rate is None else _balance(last[0].document[OUTSTANDING_DEBTS], rate)
    if rows is None:
        why = ("no ceiling of the order values the archive that observed it" if rate is None
               else "it cannot be read, or an amount in it is not one")
        notes.append(f"{said} is not cross-checked against the debt balance observed at {_utc(at)}: {why}")
        return alerts, notes
    if not all(_amount(share, rate) is not None for share in closing.residual.values()):
        notes.append(f"{said} is not cross-checked: a residual debt in it is not an amount")
        return alerts, notes
    residual = {str(h): Fraction(share) for h, share in closing.residual.items() if share > 0}
    named = {h for hotkeys, _ in rows.values() for h in hotkeys}
    for coldkey, (hotkeys, owed) in sorted(rows.items()):
        taken = amount_rao(sum((residual[h] for h in hotkeys if h in residual), Fraction(0)), rate)
        slack = len(hotkeys) + 1
        if taken + slack < owed:
            alerts.append(f"{said} takes {_alpha(taken)} from coldkey {coldkey}'s hotkeys ({_ids(hotkeys)}), "
                          f"{_alpha(owed - taken)} less than the {_alpha(owed)} the order's archives last "
                          f"observed it owed ({_utc(at)}). A difference to check: a submission accepted after "
                          "that observation takes from the debt. Check what was taken from this coldkey's debt "
                          "since then before the pass pays this order")
        elif taken > owed + slack:
            notes.append(f"{said} takes {_alpha(taken)} from coldkey {coldkey}'s hotkeys, {_alpha(taken - owed)} "
                         f"more than the {_alpha(owed)} the order's archives last observed it owed "
                         f"({_utc(at)}): the order's end resolves its open exit claims, and a lapsed lease adds "
                         f"its penalty. The pass takes at most {MAX_TASK_SHARE:.0%} of what each hotkey earned "
                         "on the order")
    unowed = sorted(set(residual) - named)
    if unowed:
        extra = amount_rao(sum((residual[h] for h in unowed), Fraction(0)), rate)
        notes.append(f"{said} takes {_alpha(extra)} from hotkey(s) {_ids(unowed)}, which no coldkey owed in "
                     f"the debt balance the order's archives last observed ({_utc(at)}): the order's end can "
                     f"add that debt. The pass takes at most {MAX_TASK_SHARE:.0%} of what each hotkey earned "
                     "on the order")
    return alerts, notes


async def recompute(*, head: int, wanted: Iterable[str], covered: Iterable[str], archives,
                    registry: Callable[[], Awaitable], chain, payer: str, collector_coldkey: str,
                    collector_hotkey: str, netuid: int, receipts: Mapping[str, Mapping] | None = None,
                    heights: Iterable[int] = (), terms: PayTerms | None = None, history_days: int = HISTORY_DAYS,
                    concurrency: int = 8, check_surplus: bool = False) -> Plan:
    """The plan at ``head``, as the pass computes it, from the watch's own reads.

    ``archives``: the period archives (``refs``) and contract tasks' closing documents (``closings``);
    ``registry``: the task registry's view (``sources.read_registry_ceilings``); ``chain``: an archive node's reads (``block_time``, ``block_at``,
    ``hotkey_owners``, ``subnet_owner``, ``alpha_price_rao``, ``find_extrinsic``, ``extrinsic_call``: an
    ``ArchiveChain``, with ``batch_hash_at``, ``payer_announcements`` and ``collector_proxies``). ``receipts``: the
    batches they show paid are checked on the chain against the ``payer``'s announcements (``executions_on_chain``),
    then against the plan (``settled``); ``heights``: the standing announcements' blocks, whose
    times are read. Owners are read for the obligations in ``wanted`` (those the standing batches name), for those the
    executions name, and for those due and in no ``covered`` batch nor settled. Whatever cannot be read raises, and
    so does a collector-rail debt the ledger cannot value: the plan is whole or not given."""
    from reliquary.ledger.obligations import RatePolicy, build_ledger
    from reliquary.ledger.sources import contract_tasks_of
    from reliquary.ledger.surplus import drain_evidence
    from reliquary.validator import corpus_periods as cp

    terms = terms or PayTerms()
    head_time = float(await chain.block_time(head))
    view = await registry()
    if not view.present:
        raise LookupError("the task registry is not in the bucket: which tasks the collector pays is not known")
    rails = {str(task): int(first) for task, first in dict(view.collector_from).items()}
    first_work = cp.period_of(day_start(datetime.fromtimestamp(head_time, tz=timezone.utc).date()
                                        - timedelta(days=history_days)))
    evidence, burn_unread = None, None
    if check_surplus:
        try:
            evidence = await drain_evidence(archives, view, rails, now=head_time)
        except Exception as exc:  # noqa: BLE001 - a missing burn check does not change the payment plan
            burn_unread = f"{type(exc).__name__}: {redact(str(exc))}"
    listed = await archives.refs(work_from=first_work, full_tasks=rails)
    refs = [ref for ref in listed if ref.settled_at is None or ref.settled_at <= head_time]
    # Closed by the head's time, as the archives are written by it: the pass reads them at its own.
    contracts = contract_tasks_of(refs, view.contract_tasks)
    closings = await archives.closings(contracts, as_of=head_time)
    ledger = build_ledger(refs, ceilings=view.ceilings, rates=RatePolicy(mode=RATE_FROZEN), terms=terms,
                          pay_ceilings=view.pay_ceilings, closings=closings.found, rails=rails, contracts=contracts,
                          unreadable=closings.unreadable)
    # An archive of the collector's that cannot be turned into obligations hides what it owes: from the late check
    # too, which only sees obligations.
    unknown = sorted({(str(a.get("task_id")), a.get("work_period"), str(a.get("kind"))) for a in ledger.anomalies
                      if a.get("kind") in UNKNOWN_DEBT and str(a.get("task_id")) in rails
                      and isinstance(a.get("work_period"), int) and a["work_period"] >= rails[str(a["task_id"])]})
    if unknown:
        said = ", ".join(f"{task} period {period} ({kind})" for task, period, kind in unknown[:NAMED])
        more = f" and {len(unknown) - NAMED} more" if len(unknown) > NAMED else ""
        raise LookupError(f"{len(unknown)} collector-rail archive(s) cannot be valued: {said}{more}. What the "
                          "collector owes is not known")
    plan = Plan(obligations={o.obligation_id: o for o in ledger.obligations}, rails=rails, owners={},
                subnet_owner=None, head=head, head_time=head_time, contract_holds=dict(ledger.contract_holds))
    # Each closing read, against the debt balance its order's archives last observed before it.
    plan.closing_alerts, plan.notes = closing_crosscheck(refs, closings.found, ceilings=view.ceilings, rails=rails)
    plan.subnet_owner = (await chain.subnet_owner(head))[0]
    plan.announced_at = {height: float(await chain.block_time(height)) for height in sorted({int(h) for h in heights})}
    executed, plan.alerts = await executions_on_chain(
        receipts or {}, head=head, chain=chain, payer=payer, collector_coldkey=collector_coldkey,
        collector_hotkey=collector_hotkey, netuid=netuid, concurrency=concurrency)
    for height in sorted({height for _, _, height in executed} - set(plan.announced_at)):
        plan.announced_at[height] = float(await chain.block_time(height))
    try:
        price = int(await chain.alpha_price_rao(head))
        plan.floor_rao = transfer_floor(None, price, DEFAULT_PRICE_MARGIN)["alpha_rao"] if price > 0 else None
    except Exception as exc:  # noqa: BLE001 - only what waits under the floor is told apart without it
        plan.notes.append(f"the subnet's alpha price could not be read ({type(exc).__name__}: {redact(str(exc))}): "
                          "what waits under the floor is counted late")
    # The owners the checks need, each (hotkey, work period's end) read once, a period's together: those the standing
    # batches and the executions name; then, once what the executions settled is known, those due and in no batch.
    owners: dict[float, dict[str, str | None]] = defaultdict(dict)
    gate = asyncio.Semaphore(concurrency)

    async def read_period(earn_at: float, hotkeys: set[str]) -> None:
        async with gate:
            for refused in range(1, OWNERS_RATE_LIMIT_REFUSALS + 1):
                try:
                    owners[earn_at].update(await chain.hotkey_owners(hotkeys, int(await chain.block_at(earn_at))))
                    return
                except ChainRateLimited:
                    if refused == OWNERS_RATE_LIMIT_REFUSALS:
                        raise
                    await asyncio.sleep(OWNERS_RATE_LIMIT_PAUSE_SECONDS)

    async def read_owners(ids: Iterable[str]) -> None:
        named = [plan.obligations[oid] for oid in set(ids) if oid in plan.obligations and oid not in plan.owners]
        periods: dict[float, set[str]] = defaultdict(set)
        for o in named:
            if o.hotkey not in owners[o.earn_at]:
                periods[o.earn_at].add(o.hotkey)
        await asyncio.gather(*(read_period(at, hotkeys) for at, hotkeys in sorted(periods.items())))
        plan.owners.update({o.obligation_id: owners[o.earn_at][o.hotkey] for o in named})

    await read_owners(set(wanted) | {oid for _, batch, _ in executed for oid in named_obligations(batch)})
    # What the executions paid, checked against the plan recomputed above, which nothing a receipt says entered.
    plan.paid, settle_alerts = settled(executed, plan=plan, collector_coldkey=collector_coldkey)
    plan.alerts += settle_alerts
    await read_owners(o.obligation_id for o in due_unpaid(plan, covered=set(covered) | set(plan.paid)))
    plan.burn_unread = burn_unread
    if evidence is not None:
        try:
            plan.burn_surplus_rao = await read_burn_surplus(plan, ledger, view, listed, refs, evidence,
                                                           chain=chain, registry=registry)
        except Exception as exc:  # noqa: BLE001 - the payment checks still count
            plan.burn_unread = f"{type(exc).__name__}: {redact(str(exc))}"
    return plan


async def read_burn_surplus(plan: Plan, ledger, view, listed, refs, evidence, *, chain, registry) -> int:
    """Reconcile the finalized position against all earned debts, even those with a standing announcement.

    The registry is read again after the balance: it moves all day (a cap sized again, an order that starts or ends).
    Each collector-rail task keeps the larger of its two reserves, one declared in between its own; a change of what
    the past work is owed raises (``sources.terms_changed``)."""
    from reliquary.ledger.payout import BURN_BUFFER_RAO
    from reliquary.ledger.sources import terms_changed
    from reliquary.ledger.surplus import DEFAULT_AHEAD_DAYS, DEFAULT_UNSETTLED_DAYS
    from reliquary.validator import corpus_periods as cp

    if any(a.get("kind") in (*UNKNOWN_DEBT, "task_id_mismatch", "valued_by_fallback")
           and a.get("task_id") in plan.rails for a in ledger.anomalies):
        raise LookupError("a collector archive could not be valued for the surplus")
    closings, jobs = evidence
    now = plan.head_time
    settled_periods: dict[str, set[int]] = defaultdict(set)
    for ref in refs:
        settled_periods[ref.task_id].add(ref.work_period)
    archived_verdicts: dict[str, int] = defaultdict(int)
    for ref, _ in archive_parts(listed):
        count = ref.document.get("verdicts")
        if type(count) is int and count >= 0:
            archived_verdicts[ref.task_id] += count
    late = set()
    for ref in listed:
        closing = closings.found.get(ref.task_id)
        if ref.settled_at is not None and ref.settled_at > (closing.closed_at if closing else now):
            late.add(ref.task_id)

    audit_seconds = DEFAULT_UNSETTLED_DAYS * 86_400
    first, current = cp.period_of(now - audit_seconds), cp.period_of(now)
    last_ahead = cp.period_of(now + DEFAULT_AHEAD_DAYS * 86_400)
    recent: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    owed = 0
    for obligation in plan.obligations.values():
        task, period = obligation.task_id, obligation.work_period
        if task not in plan.rails or period < plan.rails[task] or obligation.earned_at > now:
            continue
        if obligation.obligation_id not in plan.paid:
            owed += obligation.amount_rao
        if first <= period <= current:
            recent[task][period] += obligation.amount_rao

    def reserve(found, task: str, starts: int) -> int:
        """What ``task`` keeps, as the registry view ``found`` reads, for its work awaiting audit and to come."""
        rates = found.ceilings.get(task)
        cap = found.period_ceilings.get(task)
        if not rates or cap is None:
            raise LookupError("a collector-rail task has no bound for its work")
        period_cap = amount_rao(cap, max(rate.miner_alpha_per_period for rate in rates))
        ended = task in found.ended_tasks or task in closings.found
        # A job retired since the first read has no status here: it is not known to have drained.
        undrained = task in found.retired_jobs and task not in view.retired_jobs
        done, _, settled_count = jobs.get(task, (not undrained, None, None))
        proven = task not in late and (task in closings.found or (
            done and settled_count is not None and archived_verdicts[task] >= settled_count))
        # What a task declared since the first read is owed is not in ``owed``: each of its periods is kept whole.
        audited = settled_periods[task] if task in plan.rails else set()
        last = max((p for p in audited if p >= starts), default=starts - 1)
        aged_out = done and now >= cp.period_end(last) + audit_seconds
        kept = 0
        if not (ended and (proven or aged_out)):
            missing = set(range(max(starts, first), current + 1)) - audited
            kept += len(missing) * period_cap
        if not ended:
            future = max(0, last_ahead - max(current + 1, starts) + 1)
            kept += future * min(period_cap + 1, max(recent[task].values(), default=period_cap + 1))
        return kept

    reserved = {task: reserve(view, task, starts) for task, starts in plan.rails.items()}
    stake = await chain.collector_stake_rao(plan.head)
    latest = await registry()
    why = terms_changed(view, latest, ledger.cut_tasks)
    if why is not None:
        raise LookupError(f"the task registry changed while the balance was read: {why}")
    for task, starts in latest.collector_from.items():
        if task not in plan.rails and starts < first:
            raise LookupError(f"task {task} was declared with work periods before the audit window")
        reserved[task] = max(reserved.get(task, 0), reserve(latest, task, int(starts)))
    return max(0, stake - owed - sum(reserved.values()) - BURN_BUFFER_RAO)


__all__ = ["ArchiveChain", "Plan", "batch_alerts", "check_batch", "check_burn_transfer", "decoded_call", "due_unpaid",
           "execution_differs", "executions_on_chain", "late", "named_obligations", "paid_obligations", "recompute",
           "settled"]
