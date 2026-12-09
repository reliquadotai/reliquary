"""The burner: burns, with the burn account's own key, what each transfer of the collector's surplus credited.

(docs/runbooks/collector-payouts.md, "Automatic burn".)

The payer's pass moves the collector's surplus to the burn account (``reliquary.payout_burn_account``) with one
announced ``transfer_stake`` from the collector's hotkey, alone in its batch, and publishes its receipt. The burner
runs on the signing host, under a system user of its own, from a timer; the burn account's key is an sr25519 key
created there and given to it as a credential. One run:

1. Settles the burn it signed last, if any. Final, with one ``AlphaBurned`` of the amount it asked, by the burn
   account, on the collector's hotkey and subnet: ``burned``. Final otherwise: ``failed`` or ``mismatch``, and it
   stops. Not found once its era is over, the nonce unused: its credit is burned again by a new signature
   (``expired``); while the era is open, it waits.
2. Reads the burn account's nonce: one signature per burn this journal sent and saw land. Any other signature of
   the key stops it.
3. Reads the credits: the burn transfers the published receipts show final (``RECEIPTS_URL``), and those a person
   names (``run --credit BLOCK:EXTRINSIC``). Each one is read on the chain, never taken from a receipt: a finalized
   extrinsic that is ``Proxy.proxy_announced`` for the collector's coldkey, whose proxy call ran (``ProxyExecuted``
   Ok), with one ``StakeTransferred`` (from the collector to the burn account, on the collector's hotkey and subnet),
   one ``StakeRemoved`` of the collector and one ``StakeAdded`` of the burn account, of the same α. That α is the
   credit. Anything else is kept as not a credit (``refused``) and stops it.
4. Reconciles the credits not burned yet with the burn account's finalized position: at least their total less one
   rao each (``transfer_stake`` moves a share that can round down by a rao, move_stake.rs), at most their total and
   the residue earlier burns may leave. A gap either way stops it. With no credit known, stake past the residue is a
   transfer whose receipt is not published yet, or one no transfer explains: it waits, and the watch alerts once
   that has lasted.
5. Burns the oldest credit: ``burn_alpha`` of that credit (of the position, when it reads a rao short), never of
   the balance. The fee is estimated just before the signature; the account's free TAO must cover it twice and the
   existential deposit, or nothing is signed (the runtime could take the fee in α) and it stops until the account
   is funded. The signature is written to the journal before it is sent: a restart finds it and settles it, and
   never signs a second one beside it.

It signs nothing but ``SubtensorModule.burn_alpha`` on the collector's hotkey and subnet, with the burn account's
key. One run at a time (a lock): another finds it busy and exits 4. Exit 3: stopped, a person reads why
(``status``) and decides (``resolve``). The mode is ``disabled`` unless the environment says otherwise, and the
burner refuses to run while no burn account is pinned or the key it loads is not that account's.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import logging
import os
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from reliquary import payout_burn_account
from reliquary.payout_era import birth_block

logger = logging.getLogger(__name__)

MODES = ("disabled", "live")
_PREFIX = "RELIQUARY_PAYOUT_BURNER_"
_SS58 = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{46,50}$")
_HASH = re.compile(r"^0x[0-9a-f]{64}$")
READ_TIMEOUT_SECONDS = 120.0
# A burn's signature lives this many blocks: a restart that finds it unsent signs again once they have passed.
ERA_PERIOD = 64
# The chain's existential deposit, in TAO rao: an account under it is reaped, and its nonce starts again.
EXISTENTIAL_DEPOSIT_RAO = 500
# What may stay on the burn account once its credits are burned: a read back of its position can leave a few rao
# (the payer's pass holds the next transfer past the same residue, ``reliquary.ledger.payout.BURN_RESIDUE_RAO``).
RESIDUE_RAO = 1_000
# How many days of published receipts are read for credits.
RECEIPT_DAYS = 21
RECEIPTS_PREFIX = "reliquary/public/payouts/"
FETCH_TIMEOUT_SECONDS = 30.0
EXIT_OK, EXIT_STOPPED, EXIT_BUSY = 0, 3, 4
KEY_CREDENTIAL = "payout-burn-key"

FOUND, SIGNED, BURNED = "found", "signed", "burned"
FAILED, MISMATCH, REFUSED, DISMISSED = "failed", "mismatch", "refused", "dismissed"
# A credit in one of these waits on a person (``resolve``): nothing more is signed meanwhile.
STOPS = (FAILED, MISMATCH, REFUSED)


class BurnerStopped(Exception):
    """Nothing more is signed this run: a person reads why."""


class BurnerBusy(Exception):
    """Another run holds the burner's lock."""


@dataclass(frozen=True)
class BurnConfig:
    netuid: int
    collector_coldkey: str
    collector_hotkey: str
    account: str
    network: str
    key_file: str
    state_dir: str
    payer: str
    receipts_url: str | None = None
    receipt_days: int = RECEIPT_DAYS
    residue_rao: int = RESIDUE_RAO
    era_period: int = ERA_PERIOD

    def __post_init__(self) -> None:
        if len({self.collector_coldkey, self.collector_hotkey, self.account, self.payer}) != 4:
            raise RuntimeError("the burn account is an account of its own, distinct from the collector and payer")


def burn_config_from_env(env: Mapping[str, str]) -> BurnConfig | None:
    """None when the burner is disabled, which is the default. Anything malformed stops it, and so does a release
    that pins no burn account (``reliquary.payout_burn_account``)."""

    def raw(name: str, default: str = "") -> str:
        value = str(env.get(_PREFIX + name) or "").strip()
        return value or default

    mode = raw("MODE", "disabled").lower()
    if mode not in MODES:
        raise RuntimeError(f"{_PREFIX}MODE must be one of {', '.join(MODES)}")
    if mode == "disabled":
        return None
    account = payout_burn_account.PAYOUT_BURN_COLDKEY
    if account is None:
        raise RuntimeError("this release pins no burn account (reliquary/payout_burn_account.py): the burner does "
                           "not run")

    def required(name: str) -> str:
        value = raw(name)
        if not value:
            raise RuntimeError(f"{_PREFIX}{name} is required when the burner is not disabled")
        return value

    def address(name: str) -> str:
        value = required(name)
        if not _SS58.fullmatch(value):
            raise RuntimeError(f"{_PREFIX}{name} must be an ss58 address")
        return value

    netuid = required("NETUID")
    if not netuid.isdigit() or int(netuid) > 65535:
        raise RuntimeError(f"{_PREFIX}NETUID must be a subnet number")
    days = raw("RECEIPT_DAYS", str(RECEIPT_DAYS))
    if not days.isdigit() or not 1 <= int(days) <= 366:
        raise RuntimeError(f"{_PREFIX}RECEIPT_DAYS must be a number of days from 1 to 366")
    receipts = raw("RECEIPTS_URL") or None
    if receipts is not None and urllib.parse.urlsplit(receipts).scheme != "https":
        raise RuntimeError(f"{_PREFIX}RECEIPTS_URL must be an https address")
    credentials = str(env.get("CREDENTIALS_DIRECTORY") or "").strip()
    key_file = raw("KEY_FILE", str(Path(credentials) / KEY_CREDENTIAL) if credentials else "")
    if not key_file:
        raise RuntimeError(f"{_PREFIX}KEY_FILE is required when no credential directory is given")
    return BurnConfig(netuid=int(netuid), collector_coldkey=address("COLLECTOR_COLDKEY"),
                      collector_hotkey=address("COLLECTOR_HOTKEY"), account=account, network=required("NETWORK"),
                      payer=address("PAYER"),
                      key_file=key_file, state_dir=raw("STATE_DIR", "/var/lib/reliquary-payout-burner"),
                      receipts_url=receipts, receipt_days=int(days))


# -- the journal ------------------------------------------------------------------------------------------------------


class BurnJournal:
    """The burner's own record, in its state folder (0700): every credit it read, what it signed for each, and the
    decisions of a person. ``nonce``: the burn account's next nonce, as this journal knows it."""

    SCHEMA = (
        "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS credits(transfer_hash TEXT PRIMARY KEY, transfer_block INTEGER NOT NULL, "
        "batch_id TEXT, credit_rao INTEGER, state TEXT NOT NULL, detail TEXT, burn_hash TEXT, nonce INTEGER, "
        "era_block INTEGER, era_period INTEGER, burn_rao INTEGER, burned_rao INTEGER, burn_block INTEGER, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL)",
        "CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, "
        "kind TEXT NOT NULL, subject TEXT NOT NULL, decision TEXT NOT NULL, evidence TEXT NOT NULL)",
    )

    def __init__(self, path: str | Path, *, clock=time.time) -> None:
        self.path, self.clock = Path(path), clock
        self.db = sqlite3.connect(str(self.path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        for statement in self.SCHEMA:
            self.db.execute(statement)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)

    @contextlib.contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def nonce(self) -> int | None:
        row = self.db.execute("SELECT value FROM meta WHERE key='nonce'").fetchone()
        return None if row is None else int(row[0])

    def set_nonce(self, value: int, *, kind: str, evidence: str) -> None:
        with self._transaction() as db:
            db.execute("INSERT INTO meta(key, value) VALUES('nonce', ?) "
                       "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(int(value)),))
            self._decide(db, kind, "nonce", str(int(value)), evidence)

    def _decide(self, db, kind: str, subject: str, decision: str, evidence: str) -> None:
        db.execute("INSERT INTO decisions(at, kind, subject, decision, evidence) VALUES(?,?,?,?,?)",
                   (self.clock(), kind, subject, decision, evidence))

    def credits(self, *states: str) -> list[dict]:
        if states:
            marks = ",".join("?" * len(states))
            rows = self.db.execute(f"SELECT * FROM credits WHERE state IN ({marks}) ORDER BY transfer_block, "
                                   "transfer_hash", states)
        else:
            rows = self.db.execute("SELECT * FROM credits ORDER BY transfer_block, transfer_hash")
        return [dict(row) for row in rows]

    def credit(self, transfer_hash: str) -> dict | None:
        row = self.db.execute("SELECT * FROM credits WHERE transfer_hash=?", (transfer_hash,)).fetchone()
        return None if row is None else dict(row)

    def decisions(self) -> list[dict]:
        return [dict(row) for row in self.db.execute("SELECT * FROM decisions ORDER BY id")]

    def add(self, transfer_hash: str, block: int, *, batch_id: str | None, credit_rao: int | None, state: str,
            detail: str) -> None:
        now = self.clock()
        self.db.execute("INSERT INTO credits(transfer_hash, transfer_block, batch_id, credit_rao, state, detail, "
                        "created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
                        (transfer_hash, int(block), batch_id, credit_rao, state, detail, now, now))

    def mark_signed(self, transfer_hash: str, *, burn_hash: str, nonce: int, era_block: int, era_period: int,
                    burn_rao: int) -> None:
        """Written before the signature is sent: a restart settles it, never signs another beside it."""
        with self._transaction() as db:
            if db.execute("SELECT COUNT(*) FROM credits WHERE state=?", (SIGNED,)).fetchone()[0]:
                raise BurnerStopped("a burn is already signed and not settled: one at a time")
            done = db.execute("UPDATE credits SET state=?, burn_hash=?, nonce=?, era_block=?, era_period=?, "
                              "burn_rao=?, detail=NULL, updated_at=? WHERE transfer_hash=? AND state=?",
                              (SIGNED, burn_hash, int(nonce), int(era_block), int(era_period), int(burn_rao),
                               self.clock(), transfer_hash, FOUND)).rowcount
            if done != 1:
                raise BurnerStopped(f"credit {transfer_hash} is not one to burn")

    def settle(self, transfer_hash: str, state: str, *, detail: str, burned_rao: int | None = None,
               burn_block: int | None = None, spent: bool) -> None:
        """A signed burn's fate. ``spent``: its nonce was used (it landed), so the next signature takes the next."""
        with self._transaction() as db:
            db.execute("UPDATE credits SET state=?, detail=?, burned_rao=?, burn_block=?, updated_at=? "
                       "WHERE transfer_hash=? AND state=?",
                       (state, detail, burned_rao, burn_block, self.clock(), transfer_hash, SIGNED))
            if spent:
                db.execute("UPDATE meta SET value=CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key='nonce'")

    def expire(self, transfer_hash: str, *, detail: str) -> None:
        """A signature whose era ended unused: never included, never includable. Its credit is to burn again."""
        with self._transaction() as db:
            db.execute("UPDATE credits SET state=?, burn_hash=NULL, nonce=NULL, era_block=NULL, era_period=NULL, "
                       "burn_rao=NULL, detail=?, updated_at=? WHERE transfer_hash=? AND state=?",
                       (FOUND, detail, self.clock(), transfer_hash, SIGNED))
            self._decide(db, "expired", transfer_hash, FOUND, detail)

    def resolve(self, transfer_hash: str, state: str, *, evidence: str) -> None:
        """A person's decision on a credit that stopped the burner: ``found``, burn it (again); ``burned``, it is
        burned (read on the chain); ``dismissed``, it is not a credit to burn."""
        if state not in (FOUND, BURNED, DISMISSED):
            raise ValueError(f"a credit is resolved as {FOUND}, {BURNED} or {DISMISSED}, not {state!r}")
        if not str(evidence).strip():
            raise ValueError("say what was read on the chain, and where")
        with self._transaction() as db:
            marks = ",".join("?" * len(STOPS))
            done = db.execute(f"UPDATE credits SET state=?, detail=?, updated_at=? WHERE transfer_hash=? AND state IN "
                              f"({marks})", (state, f"resolved by a person: {evidence}", self.clock(), transfer_hash,
                                             *STOPS)).rowcount
            if done != 1:
                raise ValueError(f"credit {transfer_hash} does not wait on a person")
            self._decide(db, "resolve", transfer_hash, state, evidence)


# -- the chain ------------------------------------------------------------------------------------------------------


class BurnChain(Protocol):
    """What the burner reads of the chain, signs and sends. Every read raises rather than return a value it cannot
    trust."""

    async def finalized_block(self) -> int: ...

    async def account(self, account: str, block: int) -> Mapping:
        """``{"nonce", "free_rao"}`` of ``account`` at ``block`` (System.Account)."""
        ...

    async def stake_rao(self, coldkey: str, block: int) -> int:
        """The α ``coldkey`` stakes on the collector's hotkey in its subnet."""
        ...

    async def extrinsic_at(self, block: int, extrinsic_hash: str) -> Mapping | None:
        """The extrinsic of this hash in block ``block``: ``{"block", "index", "call", "real", "success",
        "events"}`` (``call`` as ``Module.function``, ``real`` the account a proxy call names, events as
        ``{"module", "event", "attributes"}`` with accounts as ss58); None when the block does not hold it."""
        ...

    async def find_extrinsic(self, extrinsic_hash: str, first_block: int, last_block: int) -> Mapping | None:
        """``extrinsic_at`` in the first of these blocks that holds it; None when none does."""
        ...

    async def burn_fee_rao(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> int: ...

    async def sign_burn(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> tuple[str, object]:
        """(the extrinsic's hash, the extrinsic): ``burn_alpha`` of ``amount_rao`` on the collector's hotkey and
        subnet, signed with the burn account's key. Nothing is sent."""
        ...

    async def submit(self, extrinsic: object) -> None: ...


def _fields(event: Mapping, names: Sequence[str]) -> list | None:
    attributes = event.get("attributes")
    if isinstance(attributes, Mapping):
        return [attributes.get(name) for name in names]
    if isinstance(attributes, (list, tuple)) and len(attributes) >= len(names):
        return list(attributes[:len(names)])
    return None


def _whole(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ok(result) -> bool | None:
    if isinstance(result, Mapping) and len(result) == 1:
        return {"Ok": True, "Err": False}.get(next(iter(result)))
    if isinstance(result, (list, tuple)) and result and isinstance(result[0], str):
        return {"Ok": True, "Err": False}.get(result[0])
    if isinstance(result, str):
        return {"Ok": True, "Err": False}.get(result)
    return None


def _named(events: Sequence[Mapping], module: str, name: str) -> list[Mapping]:
    return [e for e in events if e.get("module") == module and e.get("event") == name]


def read_credit(found: Mapping | None, config: BurnConfig) -> tuple[int | None, str]:
    """(the α a transfer credited to the burn account, or None: it is not a credit; why). ``found``: the extrinsic
    as ``BurnChain.extrinsic_at`` reads it."""
    if found is None:
        return None, "the block does not hold this extrinsic"
    if found.get("call") != "Proxy.proxy_announced" or found.get("real") != config.collector_coldkey:
        return None, (f"it is {found.get('call')} for {found.get('real')}, not Proxy.proxy_announced for the "
                      "collector's coldkey")
    if found.get("signer") != config.payer:
        return None, "the configured payer did not sign this execution"
    if found.get("success") is not True:
        return None, "it did not succeed"
    events = list(found.get("events") or [])
    results = [_ok((_fields(e, ("result",)) or [None])[0]) for e in _named(events, "Proxy", "ProxyExecuted")]
    if results != [True]:
        return None, f"its proxy call did not run once and succeed: {results!r}"
    sent = _named(events, "SubtensorModule", "StakeTransferred")
    removed = _named(events, "SubtensorModule", "StakeRemoved")
    added = _named(events, "SubtensorModule", "StakeAdded")
    if len(sent) != 1 or len(removed) != 1 or len(added) != 1:
        return None, (f"{len(sent)} StakeTransferred, {len(removed)} StakeRemoved and {len(added)} StakeAdded: one "
                      "transfer of the collector's stake, alone in its batch, has one of each")
    netuid = config.netuid
    origin, destination, hotkey, from_net, to_net = _fields(sent[0], (
        "origin_coldkey", "destination_coldkey", "hotkey", "origin_netuid", "destination_netuid")) or [None] * 5
    if (origin, destination, hotkey) != (config.collector_coldkey, config.account, config.collector_hotkey) \
            or (_whole(from_net), _whole(to_net)) != (netuid, netuid):
        return None, (f"its StakeTransferred moves {origin} -> {destination} on {hotkey}, subnets {from_net} -> "
                      f"{to_net}: not the collector's stake to the burn account on its hotkey and subnet")
    names = ("coldkey", "hotkey", "tao", "alpha", "netuid")
    out = _fields(removed[0], names) or [None] * 5
    into = _fields(added[0], names) or [None] * 5
    alpha_out, alpha_in = _whole(out[3]), _whole(into[3])
    if (out[0], out[1], _whole(out[4])) != (config.collector_coldkey, config.collector_hotkey, netuid):
        return None, f"its StakeRemoved is not the collector's on its hotkey and subnet: {out!r}"
    if (into[0], into[1], _whole(into[4])) != (config.account, config.collector_hotkey, netuid):
        return None, f"its StakeAdded is not the burn account's on the collector's hotkey and subnet: {into!r}"
    if alpha_in is None or alpha_in <= 0 or alpha_in != alpha_out:
        return None, f"it added {into[3]!r} α to the burn account for {out[3]!r} removed from the collector"
    return alpha_in, f"credited {alpha_in} rao of α in block {found.get('block')}"


def read_burn(found: Mapping, config: BurnConfig, asked: int) -> tuple[str, int | None, str]:
    """(``burned``, ``failed`` or ``mismatch``; the α burned; why) of a burn this journal signed, once final."""
    events = list(found.get("events") or [])
    burned = _named(events, "SubtensorModule", "AlphaBurned")
    if found.get("success") is False:
        return FAILED, None, f"the chain refused it in block {found.get('block')}"
    if found.get("success") is not True or len(burned) != 1:
        return MISMATCH, None, f"{len(burned)} AlphaBurned event(s) in block {found.get('block')}, one expected"
    coldkey, hotkey, amount, netuid = _fields(burned[0], ("coldkey", "hotkey", "amount", "netuid")) or [None] * 4
    amount = _whole(amount)
    if (coldkey, hotkey, _whole(netuid)) != (config.account, config.collector_hotkey, config.netuid) or amount != asked:
        return MISMATCH, amount, (f"AlphaBurned {amount!r} by {coldkey} on {hotkey}, subnet {netuid}: not the {asked} "
                                  "rao asked of the burn account on the collector's hotkey and subnet")
    return BURNED, amount, f"AlphaBurned {amount} rao in block {found.get('block')}"


# -- the credits a run looks for ----------------------------------------------------------------------------------


def fetch_json(url: str, *, timeout: float = FETCH_TIMEOUT_SECONDS):
    request = urllib.request.Request(url, headers={"User-Agent": "reliquary-payout-burner"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https only, checked at start
        return json.loads(response.read())


def _public(base_url: str, key: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith(RECEIPTS_PREFIX.rstrip("/")):
        return f"{base}/{key[len(RECEIPTS_PREFIX):]}"
    return f"{base}/{key}"


def published_credits(base_url: str, *, days: int, now: float, fetch=fetch_json) -> list[dict]:
    """The burn transfers the published receipts of the last ``days`` days show landed: ``{"block",
    "extrinsic_hash", "batch_id", "amount_rao"}`` each, each once. Every credit is checked on the chain."""
    index = fetch(_public(base_url, f"{RECEIPTS_PREFIX}index.json"))
    since = time.strftime("%Y-%m-%d", time.gmtime(now - days * 86_400))
    found: dict[str, dict] = {}
    for line in (index.get("receipts") if isinstance(index, Mapping) else None) or []:
        key = line.get("key") if isinstance(line, Mapping) else None
        day = line.get("pass_day") if isinstance(line, Mapping) else None
        if not isinstance(key, str) or not key.startswith(f"{RECEIPTS_PREFIX}transfers/") or ".." in key \
                or not isinstance(day, str) or day < since:
            continue
        receipt = fetch(_public(base_url, key))
        for name in ("unreported", "recovered", "batches"):
            for batch in (receipt.get(name) if isinstance(receipt, Mapping) else None) or []:
                if not isinstance(batch, Mapping) or batch.get("kind") != "burn-transfer" \
                        or batch.get("state") not in ("finalized", "mismatch"):
                    continue
                digest, block = str(batch.get("extrinsic_hash") or "").lower(), batch.get("block_number")
                if _HASH.fullmatch(digest) and type(block) is int and block > 0:
                    amount = batch.get("burn_rao")
                    entry = found.setdefault(digest, {"block": block, "extrinsic_hash": digest, "batch_id": None,
                                                      "amount_rao": amount})
                    entry["batch_id"] = entry["batch_id"] or str(batch.get("batch_id") or "") or None
                    if batch.get("state") == "mismatch" or type(amount) is not int or amount <= 0 \
                            or (block, amount) != (entry["block"], entry["amount_rao"]):
                        entry["mismatch"] = True
    return sorted(found.values(), key=lambda c: (c["block"], c["extrinsic_hash"]))


def parse_credit(text: str) -> dict:
    """``BLOCK:EXTRINSIC_HASH``, as a person names a credit."""
    block, _, digest = str(text).partition(":")
    digest = digest.strip().lower()
    if not block.strip().isdigit() or int(block) <= 0 or not _HASH.fullmatch(digest):
        raise ValueError(f"a credit is BLOCK:0xEXTRINSIC_HASH, got {text!r}")
    return {"block": int(block), "extrinsic_hash": digest, "batch_id": None}


# -- one run --------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def burner_lock(state_dir: str | Path):
    """The burner's lock, held for the run: ``BurnerBusy`` when another run holds it."""
    folder = Path(state_dir)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    handle = open(folder / "burner.lock", "a+")  # noqa: SIM115 - held for the run
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BurnerBusy("another run of the burner holds its lock") from exc
        yield
    finally:
        handle.close()


async def _settle(journal: BurnJournal, chain: BurnChain, config: BurnConfig, row: Mapping, head: int,
                  report: dict) -> bool:
    """Settle the burn signed for ``row``; whether it is settled (False: its era is open and it waits)."""
    spent = int((await chain.account(config.account, head))["nonce"])
    nonce, era_block = int(row["nonce"]), int(row["era_block"])
    last = era_block + int(row["era_period"])
    if spent < nonce:
        raise BurnerStopped(f"the burn account's nonce is {spent} at finalized block {head}, below the "
                            f"signed burn's nonce {nonce}")
    if spent == nonce:
        if head > last:
            journal.expire(row["transfer_hash"], detail=f"burn {row['burn_hash']} unused at finalized block {head}, "
                                                        f"past its era ({last}): signed again")
            report["expired"].append(row["burn_hash"])
            return True
        report["waiting"] = f"burn {row['burn_hash']} not final at block {head}; its era is open until {last}"
        return False
    found = await chain.find_extrinsic(str(row["burn_hash"]), era_block, min(head, last))
    if found is None:
        raise BurnerStopped(f"the burn account's nonce {nonce} was spent at or before block {head} by an extrinsic "
                            f"other than the burn {row['burn_hash']} this journal signed: its key signed something "
                            "else")
    state, amount, why = read_burn(found, config, int(row["burn_rao"]))
    journal.settle(row["transfer_hash"], state, detail=why, burned_rao=amount, burn_block=found.get("block"),
                   spent=True)
    report["settled"].append({"transfer_hash": row["transfer_hash"], "burn_hash": row["burn_hash"], "state": state,
                              "burned_rao": amount, "detail": why})
    if state != BURNED:
        raise BurnerStopped(f"the burn of credit {row['transfer_hash']}: {why}")
    return True


async def run_once(journal: BurnJournal, chain: BurnChain, config: BurnConfig, *, hints: Sequence[Mapping] = (),
                   wait_seconds: float = 900.0, poll_seconds: float = 12.0, clock=time.monotonic,
                   sleep=asyncio.sleep) -> dict:
    """One run, as the module says. Returns its report; ``BurnerStopped`` when a person is to read why."""
    report: dict = {"account": config.account, "settled": [], "expired": [], "credits": [], "waiting": None,
                    "signed": None}
    head = await chain.finalized_block()
    report["finalized_block"] = head
    stopped = journal.credits(*STOPS)
    if stopped:
        raise BurnerStopped(f"credit {stopped[0]['transfer_hash']} is {stopped[0]['state']}: "
                            f"{stopped[0]['detail']}. A person reads it and resolves it")
    for row in journal.credits(SIGNED):
        if not await _settle(journal, chain, config, row, head, report):
            return report
    account = await chain.account(config.account, head)
    expected = journal.nonce()
    if expected is None:
        if int(account["nonce"]) != 0:
            raise BurnerStopped(f"the burn account has signed {account['nonce']} extrinsic(s) before this journal "
                                "existed: a person reads them, then sets the nonce (resolve --nonce)")
        journal.set_nonce(0, kind="start", evidence=f"nonce 0 read at finalized block {head}")
        expected = 0
    if int(account["nonce"]) != expected:
        raise BurnerStopped(f"the burn account's nonce is {account['nonce']} at block {head}; this journal expects "
                            f"{expected}: its key signed something this journal did not")
    for hint in hints:
        digest, block = str(hint["extrinsic_hash"]).lower(), int(hint["block"])
        if journal.credit(digest) is not None or block > head:
            continue
        if hint.get("mismatch"):
            credit, why = None, "its published receipt reports a transfer mismatch"
        else:
            credit, why = read_credit(await chain.extrinsic_at(block, digest), config)
            expected_credit = hint.get("amount_rao")
            if credit is not None and expected_credit is not None and abs(credit - expected_credit) > 1:
                credit, why = None, f"the chain credited {credit} rao for a published move of {expected_credit} rao"
        journal.add(digest, block, batch_id=hint.get("batch_id"), credit_rao=credit,
                    state=FOUND if credit is not None else REFUSED,
                    detail=why if credit is not None else f"not a credit to burn: {why}")
        report["credits"].append({"transfer_hash": digest, "block": block, "credit_rao": credit, "detail": why})
        if credit is None:
            raise BurnerStopped(f"extrinsic {digest} of block {block} was named as a burn transfer and {why}")
    pending = journal.credits(FOUND)
    position = await chain.stake_rao(config.account, head)
    owed = sum(int(row["credit_rao"]) for row in pending)
    report.update({"position_rao": position, "to_burn_rao": owed, "to_burn": len(pending)})
    if not pending:
        if position > config.residue_rao:
            report["waiting"] = (f"the burn account holds {position} rao at block {head}, past the residue of "
                                 f"{config.residue_rao}, and no credit read explains it yet")
        return report
    if not owed - len(pending) <= position <= owed + config.residue_rao:
        raise BurnerStopped(f"the burn account holds {position} rao at block {head}, for {len(pending)} credit(s) of "
                            f"{owed} rao not burned yet: outside {owed - len(pending)} to {owed + config.residue_rao}")
    row = pending[0]
    amount = min(int(row["credit_rao"]), position)
    era_block = birth_block(head, config.era_period)
    fee = await chain.burn_fee_rao(amount, nonce=expected, era_block=era_block, era_period=config.era_period)
    needed = 2 * int(fee) + EXISTENTIAL_DEPOSIT_RAO
    report["fee_rao"], report["free_rao"] = int(fee), int(account["free_rao"])
    if int(account["free_rao"]) < needed:
        raise BurnerStopped(f"the burn account holds {account['free_rao']} rao of free TAO at block {head}, under the "
                            f"{needed} a burn needs (its fee, {fee} rao, twice, and the existential deposit): nothing "
                            "is signed until it is funded")
    burn_hash, extrinsic = await chain.sign_burn(amount, nonce=expected, era_block=era_block,
                                                era_period=config.era_period)
    journal.mark_signed(row["transfer_hash"], burn_hash=str(burn_hash).lower(), nonce=expected, era_block=era_block,
                        era_period=config.era_period, burn_rao=amount)
    report["signed"] = {"transfer_hash": row["transfer_hash"], "burn_hash": str(burn_hash).lower(),
                        "burn_rao": amount, "nonce": expected}
    try:
        await chain.submit(extrinsic)
    except Exception as exc:  # noqa: BLE001 - sent or not, its era decides: a later run settles it
        logger.warning("the burn %s may not have been sent: %r", burn_hash, exc)
        report["submit_error"] = str(exc)
    deadline = clock() + wait_seconds
    while True:
        head = await chain.finalized_block()
        row = journal.credit(row["transfer_hash"])
        if row["state"] != SIGNED or await _settle(journal, chain, config, row, head, report):
            report["waiting"] = None
            return report
        if clock() >= deadline:
            return report
        await sleep(poll_seconds)


def status(journal: BurnJournal) -> dict:
    return {"nonce": journal.nonce(), "credits": journal.credits(), "decisions": journal.decisions()}


# -- the chain, on the signing host -------------------------------------------------------------------------------


def load_key(path: str):
    """The burn account's key: the credential holds its seed, ``0x`` and 64 hex digits, and nothing else."""
    from bittensor_wallet import Keypair

    seed = Path(path).read_text().strip()
    if not re.fullmatch(r"0x[0-9a-fA-F]{64}", seed):
        raise RuntimeError("the burn account's credential is not a seed (0x and 64 hex digits)")
    return Keypair.create_from_seed(seed)


class SubtensorBurnChain:
    """``BurnChain`` over one connection. Pass no key to read receipts."""

    def __init__(self, subtensor, keypair, config: BurnConfig) -> None:
        self._subtensor, self._key, self._config = subtensor, keypair, config
        if keypair is not None and str(keypair.ss58_address) != config.account:
            raise RuntimeError("the key loaded is not the burn account's")

    @staticmethod
    async def _read(coro):
        return await asyncio.wait_for(coro, timeout=READ_TIMEOUT_SECONDS)

    from reliquary.signer.payout_sign import _ChainSession as _Session

    _stored = _Session._stored
    del _Session

    async def _hash(self, block: int) -> str:
        value = await self._read(self._subtensor.substrate.get_block_hash(int(block)))
        if not value:
            raise RuntimeError(f"the node has no hash for block {block}")
        return str(value)

    async def finalized_block(self) -> int:
        from reliquary.signer.backend import _finalized_hash

        substrate = self._subtensor.substrate
        head = _finalized_hash(await self._read(substrate.get_chain_finalised_head()))
        number = await self._read(substrate.get_block_number(head))
        if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
            raise RuntimeError("the finalized head has no block number")
        return number

    async def account(self, account: str, block: int) -> dict:
        stored = await self._stored("System", "Account", [account], await self._hash(block))
        value = getattr(stored, "value", stored)
        nonce = value.get("nonce") if isinstance(value, Mapping) else None
        data = value.get("data") if isinstance(value, Mapping) else None
        free = data.get("free") if isinstance(data, Mapping) else None
        if _whole(nonce) is None or nonce < 0 or _whole(free) is None or free < 0:
            raise RuntimeError(f"the account {account} reads {value!r} at block {block}")
        return {"nonce": int(nonce), "free_rao": int(free)}

    async def stake_rao(self, coldkey: str, block: int) -> int:
        stake = await self._read(self._subtensor.get_stake(coldkey, self._config.collector_hotkey,
                                                           self._config.netuid, block_hash=await self._hash(block)))
        return int(stake.rao)

    async def extrinsic_at(self, block: int, extrinsic_hash: str) -> dict | None:
        from async_substrate_interface.async_substrate import AsyncExtrinsicReceipt

        from reliquary.signer.payout_sign import _address

        data = await self._read(self._subtensor.substrate.get_block(block_number=int(block)))
        if not data:
            raise RuntimeError(f"block {block} could not be fetched")
        for index, extrinsic in enumerate(data.get("extrinsics") or []):
            digest = getattr(extrinsic, "extrinsic_hash", None)
            digest = digest.hex() if isinstance(digest, (bytes, bytearray)) else str(digest or "")
            if "0x" + digest.lower().removeprefix("0x") != extrinsic_hash.lower():
                continue
            value = getattr(extrinsic, "value", None)
            call = value.get("call") if isinstance(value, Mapping) else None
            if not isinstance(call, Mapping):
                raise RuntimeError(f"extrinsic {index} of block {block} has no call that can be read")
            real = None
            for argument in call.get("call_args") or []:
                if isinstance(argument, Mapping) and argument.get("name") == "real":
                    named = argument.get("value")
                    named = named["Id"] if isinstance(named, Mapping) and set(named) == {"Id"} else named
                    real = _address(named)
            receipt = AsyncExtrinsicReceipt(self._subtensor.substrate, extrinsic_hash=extrinsic_hash,
                                            block_hash=data["header"]["hash"], block_number=int(block),
                                            extrinsic_idx=index, finalized=True)
            events = []
            for event in await self._read(receipt.triggered_events):
                body = event.get("event") if isinstance(event.get("event"), Mapping) else event
                attributes = body.get("attributes")
                if isinstance(attributes, Mapping):
                    attributes = {k: _address(v) for k, v in attributes.items()}
                elif isinstance(attributes, (list, tuple)):
                    attributes = [_address(v) for v in attributes]
                events.append({"module": body.get("module_id"), "event": body.get("event_id"),
                               "attributes": attributes})
            names = {e["event"] for e in events if e["module"] == "System"}
            success = None if ("ExtrinsicSuccess" in names) == ("ExtrinsicFailed" in names) \
                else "ExtrinsicSuccess" in names
            return {"block": int(block), "index": index, "signer": _address(value.get("address")),
                    "call": f"{call.get('call_module')}.{call.get('call_function')}", "real": real if isinstance(real, str) else None, "success": success, "events": events}
        return None

    async def find_extrinsic(self, extrinsic_hash: str, first_block: int, last_block: int) -> dict | None:
        for block in range(int(first_block), int(last_block) + 1):
            found = await self.extrinsic_at(block, extrinsic_hash)
            if found is not None:
                return found
        return None

    async def _burn_call(self, amount_rao: int):
        return await self._subtensor.compose_call("SubtensorModule", "burn_alpha", {
            "hotkey": self._config.collector_hotkey, "amount": int(amount_rao), "netuid": self._config.netuid})

    async def burn_fee_rao(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> int:
        if self._key is None:
            raise RuntimeError("a read-only burn connection cannot estimate signing fees")
        info = await self._read(self._subtensor.substrate.get_payment_info(
            call=await self._burn_call(amount_rao), keypair=self._key,
            era={"period": int(era_period), "current": int(era_block)}, nonce=int(nonce)))
        fee = info.get("partial_fee") if isinstance(info, Mapping) else None
        if _whole(fee) is None or int(fee) <= 0:
            raise RuntimeError(f"the node's fee query gave no fee for the burn: {info!r}")
        return int(fee)

    async def sign_burn(self, amount_rao: int, *, nonce: int, era_block: int, era_period: int) -> tuple[str, object]:
        from reliquary.signer.backend import _extrinsic_hash

        if self._key is None:
            raise RuntimeError("a read-only burn connection cannot sign")
        extrinsic = await self._read(self._subtensor.substrate.create_signed_extrinsic(
            call=await self._burn_call(amount_rao), keypair=self._key,
            era={"period": int(era_period), "current": int(era_block)}, nonce=int(nonce)))
        return _extrinsic_hash(extrinsic), extrinsic

    async def submit(self, extrinsic: object) -> None:
        if self._key is None:
            raise RuntimeError("a read-only burn connection cannot submit")
        await self._read(self._subtensor.substrate.submit_extrinsic(
            extrinsic, wait_for_inclusion=False, wait_for_finalization=False))


# -- the command line --------------------------------------------------------------------------------------------------


USAGE = """usage: python -m reliquary.signer.payout_burn COMMAND

  run [--credit BLOCK:0xHASH ...]   one run (exit 0; 3: stopped, a person reads why; 4: another run holds the lock)
  status                            the journal: credits, burns, decisions
  address                           the address of the key the burner loads
  keygen                            a new seed on standard output, for the credential (never to a terminal); its
                                    address on standard error
  resolve 0xTRANSFER found|burned|dismissed --evidence TEXT
                                    a person's decision on a credit that stopped the burner
  resolve --nonce N --evidence TEXT a person sets the burn account's next nonce, its signatures read on the chain
"""


def _option(args: list[str], name: str) -> str | None:
    if name not in args:
        return None
    at = args.index(name)
    if at + 1 >= len(args):
        raise SystemExit(f"{name} needs a value")
    value = args[at + 1]
    del args[at:at + 2]
    return value


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if env is None else env
    command = args.pop(0) if args else ""
    if command == "keygen":
        if sys.stdout.isatty():
            raise SystemExit("keygen writes a seed: pipe it into systemd-creds encrypt, never to a terminal")
        from bittensor_wallet import Keypair

        seed = "0x" + os.urandom(32).hex()
        print(Keypair.create_from_seed(seed).ss58_address, file=sys.stderr)
        sys.stdout.write(seed)
        return EXIT_OK
    try:
        config = burn_config_from_env(env)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    if config is None:
        print(json.dumps({"mode": "disabled"}))
        return EXIT_OK
    if command == "address":
        print(load_key(config.key_file).ss58_address)
        return EXIT_OK
    try:
        return _command(command, args, config)
    except BurnerBusy as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_BUSY


def _command(command: str, args: list[str], config: BurnConfig) -> int:
    with burner_lock(config.state_dir) if command in ("run", "resolve") else contextlib.nullcontext():
        journal = BurnJournal(Path(config.state_dir) / "burner.sqlite3")
        if command == "status":
            print(json.dumps(status(journal), indent=2, sort_keys=True))
            return EXIT_OK
        if command == "resolve":
            evidence = _option(args, "--evidence") or ""
            nonce = _option(args, "--nonce")
            if nonce is not None:
                if not nonce.isdigit() or not evidence.strip():
                    raise SystemExit("resolve --nonce N --evidence TEXT")
                journal.set_nonce(int(nonce), kind="resolve-nonce", evidence=evidence)
            elif len(args) == 2:
                try:
                    journal.resolve(args[0].lower(), args[1], evidence=evidence)
                except ValueError as exc:
                    raise SystemExit(str(exc)) from exc
            else:
                raise SystemExit(USAGE)
            print(json.dumps(status(journal), indent=2, sort_keys=True))
            return EXIT_OK
        if command != "run":
            raise SystemExit(USAGE)
        hints = []
        while (text := _option(args, "--credit")) is not None:
            try:
                hints.append(parse_credit(text))
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        if args:
            raise SystemExit(USAGE)
        return asyncio.run(_run(journal, config, hints))


async def _run(journal: BurnJournal, config: BurnConfig, hints: list[dict]) -> int:
    import bittensor as bt

    if config.receipts_url:
        hints = [*published_credits(config.receipts_url, days=config.receipt_days, now=time.time()), *hints]
    subtensor = bt.AsyncSubtensor(network=config.network)
    await asyncio.wait_for(subtensor.initialize(), timeout=READ_TIMEOUT_SECONDS)
    try:
        chain = SubtensorBurnChain(subtensor, load_key(config.key_file), config)
        try:
            report = await run_once(journal, chain, config, hints=hints)
        except BurnerStopped as exc:
            print(json.dumps({"stopped": str(exc)}, sort_keys=True))
            return EXIT_STOPPED
        print(json.dumps(report, sort_keys=True, default=str))
        return EXIT_OK
    finally:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(subtensor.close(), timeout=5.0)


def cli() -> None:
    sys.exit(main())


__all__ = [
    "BURNED",
    "BurnChain",
    "BurnConfig",
    "BurnJournal",
    "BurnerBusy",
    "BurnerStopped",
    "DISMISSED",
    "EXIT_BUSY",
    "EXIT_OK",
    "EXIT_STOPPED",
    "FAILED",
    "FOUND",
    "MISMATCH",
    "REFUSED",
    "SIGNED",
    "SubtensorBurnChain",
    "burn_config_from_env",
    "burner_lock",
    "main",
    "parse_credit",
    "published_credits",
    "read_burn",
    "read_credit",
    "run_once",
    "status",
]


if __name__ == "__main__":
    cli()
