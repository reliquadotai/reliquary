"""The audit of a base market's eval and batch orders: which delivered sequences are audited, the leases the base's
audit executors claim, and what a verdict does.

* **Decision** (``corpus.audit_policy.decision``, the miner's state from the order's miners document, its probation
  shared across the base's orders through ``trust_id``): an eval or batch sequence is
  audited at 100 % in probation or suspect, else drawn at the order's q from the drand round after its receipt
  (``randomness``), else held ``hold_seconds`` and paid unaudited (looked at again then: a sequence its miner's
  confirmed failure forfeits, or of a banned miner, is unpaid; a miner back in probation or suspect is audited).
  A hotkey's recent receipts (the slow-hotkey rule) count over every order of the base, and its forfeit is shared
  with them through the same document (``BASE_TRUST_FIELDS``): a miner spreads its flow over the base's orders.
* **Leases** (``claim``): the oldest queued sequence's adapter, then every queued sequence of that adapter up to a
  lease's item and token bounds; each item carries ``adapter: {sha256, url}`` (a signed URL) and, on a replay base,
  the miner's ``routing``. A load test (one per ``validating`` adapter, ``load_tests``) goes out first, alone in its
  lease; the executor reports it to the admin itself, its result here is not read.
* **Customers first**: their sequences are leased before the base task's, but for one that has waited ``HOLD_S``. What
  is left of the cards' time goes to customers' held sequences (``_spare``): audited now, they need not wait out the
  hold. They come after all the rest and ask for no card.
* **Replay base**: an audited sequence asks its routing reveal (``RevealBook``) and waits for it; a missed or invalid
  reveal is unpaid and uncharged here (the reveal book's windows strike on their own).
* **Verdicts** (``result``): ``corpus.eval_draw.judge`` over the item's diagnostics, written in the corpus verdict
  shape. A pass becomes the market ledger's paid document for that sequence (``TinkerLedger.intake`` with its
  ``doc``: the one pay writer, the document grading reads); a refusal is written here, unpaid. A charged refusal
  (``penalty``) is a confirmed failure in the order's miners document and resets the trust ramp; every refusal
  re-issues its slot (``on_verdict``, told whether it was charged: only a charged miner is refused the slot).
* **State**: the items and what was decided are saved to ``state_path`` (``save``, at each sweep); the leases are
  not (a restart puts their items back in the queue). An item the ledger holds a verdict for at a restart is
  finished from it (its documents and miner state are idempotent per submission), never audited again. Each item
  keeps its ledger delivery: a pass after the ledger pruned it is paid from that (``TinkerLedger.pay_pruned``). ``reconcile`` adds what an order's source awaits and the saved
  state missed.
* **Episodes** (``deliver_episode``, an agentic order's played episode; ``on_unrecorded_turns``, one that was not
  submitted): one item over the episode's final tokens, one span per turn with its own draw (the turn's draw
  offset) and miner. Decided as a sequence, on its turns' miners' states. On a replay base each turn's reveal is
  asked and each turn is replayed on its own miner's whole reveal (its context included): consecutive turns share
  one item while each reveal extends the previous one byte for byte, the item replayed on its last turn's reveal;
  a turn without a valid reveal is unpaid and uncharged. Only an executor tagging its claim ``AUDIT_SPAN_DRAWS`` is
  leased an episode's items. An episode past ``EPISODE_WINDOW_TOKENS`` new tokens goes out as several items (turn
  groups, each with its whole prefix), all scored before the verdict. Each span is judged on its own: a passed turn
  is paid to its miner (its own document, ledger row by board job), a failed one is refused and, charged, its
  miner takes the confirmed failure (before any pass is paid, so that miner's other turns of the episode are
  forfeited wherever they stand). The episode's verdict document (``passed`` = every turn passed, ``token_count``
  0: the turns carry the pay) is written under its submission id and the source re-runs a failed slot with the
  charged miners refused. An unrecorded episode has no verdict document and no slot to re-run; its turns are judged
  and settled the same way.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import inspect
import json
import logging
import math
import secrets
import sqlite3
import threading
import time
from array import array
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from reliquary.base_market.draw import audit_spec
from reliquary.corpus.audit_policy import (
    AuditParams,
    after_confirmed_failure,
    after_pass,
    decision,
    effective_state,
    forfeits,
)
from reliquary.infrastructure.corpus_record_store import TURN_PAY
from reliquary.validator.corpus_audit_protocol import (
    AUDIT_PROTOCOL_V3,
    AUDIT_IMAGES,
    AUDIT_SPAN_DRAWS,
    MAX_ITEM_SPANS,
    MAX_LEASE_ITEMS,
    MAX_LEASE_TOKENS,
    AuditLease,
    AuditResult,
    ClaimRequest,
    draw_protocol,
)

logger = logging.getLogger(__name__)

VERDICT_SCHEMA = "reliquary/corpus-verdict/v1"
AUDIT_LEASE_S = 300.0
ADAPTER_URL_TTL_S = 3600
MAX_ITEM_ERRORS = 3              # executor errors on one item before it is refused, uncharged
LOAD_TEST_RETRY_S = 600.0        # a validating adapter is handed again after this
LOAD_TEST_TOKENS = tuple(range(1, 17))
DONE_KEPT = 65_536               # decided submission ids remembered (a replayed delivery is not audited twice)
PROBATION_SUBMISSIONS = 20
HOLD_S = 600.0
SPARE_S = 60.0                   # the cards' time that held sequences may fill when nothing else does
BATCH_Q = 0.2
AUDIT_STATES = ("reveal", "queued", "leased")
_CHUNK_TOKENS, _TOPK = 32, 128   # a drawn lease's unread proof fields
EPISODE_WINDOW_TOKENS = 61_440   # an episode item's new tokens: past it, the next turns go in another item
STATE_PIECE = 1000               # items written to the state file at a time
STATE_MAX_AGE_S = 5.0            # a verdict's ban check reads the miners document at most this often (own writes at once)


class LeaseRefused(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def market_audit_params(audit_params: Mapping, kind: str) -> AuditParams:
    """A market order's audit: its registry parameters, the market's probation and hold. An eval is audited as a
    batch, at the market's q (its registry audit_q 1.0 is the corpus path's)."""
    base = AuditParams.from_params(audit_params)
    q = BATCH_Q if kind == "eval" else float(audit_params.get("audit_q", BATCH_Q))
    return replace(base, q=q, probation_submissions=PROBATION_SUBMISSIONS, hold_seconds=HOLD_S)


REVEAL_BATCH, DECIDE_BATCH = 256, 256        # items a sweep takes between two turns of the loop
_HEAVY = ("tokens", "routing", "images")   # an item's fields kept in the payload store, not in the state file


class _Payloads:
    """Each item's tokens and routing, written once beside the audit state (``<state>.payloads.sqlite3``): the state
    file keeps the rest, so a save writes a few hundred bytes per item instead of its sequence (at ~10k queued items
    the whole file ran to 5 GB, re-encoded on the loop at every save). Writes wait for ``flush`` (``save``)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute(f"PRAGMA journal_size_limit={256 << 20}")     # a burst's write-ahead file, cut back once copied
        self.db.execute("CREATE TABLE IF NOT EXISTS payloads (sid TEXT PRIMARY KEY, tokens BLOB NOT NULL, routing TEXT)")
        if "images" not in {row[1] for row in self.db.execute("PRAGMA table_info(payloads)")}:
            self.db.execute("ALTER TABLE payloads ADD COLUMN images TEXT")     # a store from before images
        self._put: dict[str, tuple[bytes, str | None, str | None]] = {}
        self._gone: set[str] = set()

    def put(self, item: dict) -> None:
        images = item.get("images")
        self._put[item["sid"]] = (array("I", item["tokens"]).tobytes(), item.get("routing"),
                                  json.dumps(images) if images else None)
        self._gone.discard(item["sid"])

    def drop(self, sid: str) -> None:
        self._put.pop(sid, None)
        self._gone.add(sid)

    def load(self, sid: str) -> tuple[list[int], str | None, list[str] | None] | None:
        row = self.db.execute("SELECT tokens, routing, images FROM payloads WHERE sid = ?", (sid,)).fetchone()
        return None if row is None else (array("I", row[0]).tolist(), row[1], json.loads(row[2]) if row[2] else None)

    def take(self) -> tuple[dict, set] | None:
        """What waits, for ``write``: from now on the caller's to write."""
        if not self._put and not self._gone:
            return None
        out, self._put, self._gone = (self._put, self._gone), {}, set()
        return out

    def flush(self) -> None:
        if (taken := self.take()) is not None:
            self.write(*taken)

    def write(self, put: dict, gone: set) -> None:
        self.db.execute("BEGIN")
        try:
            self.db.executemany("INSERT OR REPLACE INTO payloads (sid, tokens, routing, images) VALUES (?, ?, ?, ?)",
                                [(sid, t, r, i) for sid, (t, r, i) in put.items()])
            self.db.executemany("DELETE FROM payloads WHERE sid = ?", [(sid,) for sid in gone])
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise


class _Item(dict):
    """An item that knows whether it changed since its JSON was last made (``saved_json``): a save encodes only those
    that did. Encoding all of 157,000 held the market's loop for more than a second, at every save (2026-12-30). An
    episode's lists change in place, so it is encoded every time."""

    __slots__ = ("_json",)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._json: str | None = None

    def _changing(name):  # noqa: N805 - builds the methods below
        change = getattr(dict, name)

        def method(self, *args, **kwargs):
            self._json = None
            return change(self, *args, **kwargs)
        return method

    __setitem__, __delitem__, __ior__ = _changing("__setitem__"), _changing("__delitem__"), _changing("__ior__")
    pop, popitem, update = _changing("pop"), _changing("popitem"), _changing("update")
    setdefault, clear = _changing("setdefault"), _changing("clear")
    del _changing

    def saved(self) -> dict:
        """What the state file keeps of it: a lease does not outlive the process."""
        item = {k: v for k, v in self.items() if k != "lease" and k not in _HEAVY}
        if item["state"] == "leased":
            item["state"] = "queued"
        if item.get("parts"):
            item["parts"] = [{**{k: v for k, v in p.items() if k != "lease"},
                              "state": "queued" if p["state"] == "leased" else p["state"]} for p in item["parts"]]
        return item

    def saved_json(self) -> str:
        if self._json is not None:
            return self._json
        text = json.dumps(self.saved())
        if not self.get("episode"):
            self._json = text
        return text


def image_runs(tokens, pad: int) -> int:
    """How many runs of the image placeholder ``pad`` ``tokens`` holds (one per image shown)."""
    return sum(1 for k, t in enumerate(tokens) if t == pad and (k == 0 or tokens[k - 1] != pad))


def trust_doc_id(base: str) -> str:
    """The miners document holding each hotkey's probation progress on this base (a record store job id:
    lowercase, at most 63 characters)."""
    return "miner-trust-base-" + hashlib.sha256(base.encode()).hexdigest()[:24]


def _finite(value):
    """JSON-safe: a diagnostic can be inf (a token outside the warp's support)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


class AuditCoordinator:
    def __init__(self, *, base: str, model_id: str, model_revision: str,
                 records_of: Callable[[str], Any], params_of: Callable[[str], AuditParams],
                 judge_of: Callable[[str], Any], randomness: Callable[[float], Any], ledger,
                 on_verdict: Callable[[str, str, bool, bool], None], trust=None,
                 adapter_url: Callable[[str], str] | None = None, reveals=None,
                 commitment_of: Callable[[str, int], Any] | None = None,
                 load_tests: Callable[[], Iterable[str]] | None = None,
                 clock: Callable[[], float] = time.time, state_path: str | Path,
                 on_routing_stats: Callable[[str, str, int, int, int, int], object] | None = None,
                 replay_floor: float | None = None, base_floor: float | None = None,
                 base_gap: float | None = None, base_far_rate: float = 0.0,
                 lease_s: float = AUDIT_LEASE_S, token_budget: int = MAX_LEASE_TOKENS, pool=None,
                 customers: Callable[[str], bool] = lambda order: True) -> None:
        self.base, self.model_id, self.model_revision = base, model_id, model_revision
        self.pool = pool                                 # ``audit_pool.AuditPool``: the cards seen, their speed
        self.records_of, self.params_of, self.judge_of, self.randomness = records_of, params_of, judge_of, randomness
        self.ledger, self.on_verdict, self.trust, self.adapter_url = ledger, on_verdict, trust, adapter_url
        self.reveals, self.commitment_of, self.load_tests = reveals, commitment_of, load_tests
        self.clock, self.state_path = clock, Path(state_path)
        self.on_routing_stats, self.replay_floor = on_routing_stats, replay_floor
        self.base_floor, self.base_gap, self.base_far_rate = base_floor, base_gap, float(base_far_rate)
        self.lease_s, self.token_budget = float(lease_s), int(token_budget)
        self.customers = customers                       # whether an order is a customer's, not the base task
        self._verdict_s = HOLD_S                         # from a customer's delivery to its verdict, the slow ones more
        self.trust_id = trust_doc_id(base)
        self._items: dict[str, dict] = {}
        self._payloads = _Payloads(self.state_path.with_name(self.state_path.stem + ".payloads.sqlite3"))
        self._done: dict[str, None] = {}                 # ordered: oldest first
        self._seen: dict[str, list[float]] = {}          # hotkey -> its receipts inside the hold, every order
        self._jobs: dict[str, str] = {}                  # order -> its corpus job id
        self._load_tested: dict[str, float] = {}
        self._leases: dict[str, dict] = {}
        self._states: dict[str, Any] = {}
        self._finishing: set[str] = set()
        self._state_locks: dict[str, asyncio.Lock] = {}
        self._locks_loop = None
        self._dirty = False
        self._to_write: list[tuple[dict, set]] = []       # payloads, the oldest first
        self._state_due: tuple[int, tuple[list[str], str]] | None = None   # the last state, once they are written; and its number
        self._noted = self.saved = 0                     # the last state's number; the last one's on the disk
        self._noting, self._saving = threading.Lock(), threading.Lock()
        self.restore()

    # ---- intake ----------------------------------------------------------------------------------------------
    def on_delivered(self, runtime, job, result, sids: list[str]) -> None:
        """``BaseMarket``'s hook: each delivered sequence of an order job, in the job's order."""
        order, job_id = runtime.task.task_id, runtime.task.job_id
        kind = runtime.source.job.kind
        prompt = [int(t) for t in job.prompt_tokens]
        for k, sid in enumerate(sids):
            seq = result.sequences[k]
            slot = int(job.rollout_start) + k
            self.deliver(order, sid, {
                "job_id": job_id, "board_job": job.job_id, "seq": k, "slot": slot,
                "tokens": prompt + [int(t) for t in seq["tokens"]], "prompt_len": len(prompt),
                "draw": self._spec(order, job.nonce, slot, job.draw, job.temperature, job.draw_offset),
                "adapter": job.adapter.sha256 if job.adapter is not None else None, "hotkey": result.miner,
                "received_at": float(result.finished), "kind": kind,
                "routing": seq.get("routing") if isinstance(seq.get("routing"), str) else None,
                "delivered": self.ledger.delivery(job.job_id, k)})

    def _spec(self, order: str, nonce: str, slot: int, draw, temperature: float, offset: int = 0) -> dict:
        spec = audit_spec(nonce, slot, draw, temperature, offset)
        judge = self.judge_of(order)
        if judge is not None:
            spec = replace(spec, edge_margin=float(judge.edge_margin))
        return spec.to_wire()

    def deliver(self, order_id: str, sid: str, item: dict) -> None:
        """One sequence to decide (``sweep``). A submission already known or decided is ignored."""
        if sid in self._items or sid in self._done:
            return
        self._items[sid] = _Item(item, sid=sid, order=order_id, state="undecided", errors=0)
        self._payloads.put(self._items[sid])
        self._jobs[order_id] = item["job_id"]
        self._seen.setdefault(item["hotkey"], []).append(float(item["received_at"]))
        self._dirty = True

    def holds(self, sid: str) -> bool:
        """Whether a submission is held here or already decided."""
        return sid in self._items or sid in self._done

    def holds_order(self, order_id: str) -> bool:
        """Whether anything of an order is still to be judged or settled here."""
        return any(item["order"] == order_id for item in self._items.values())

    def deliver_episode(self, order_id: str, sid: str, item: dict) -> None:
        """An episode to decide (``EpisodeSource.audit_item``'s shape). A submission already known is ignored."""
        if self.holds(sid):
            return
        nonce, slot, draw, t = item["nonce"], int(item["slot"]), item["draw"], float(item["temperature"])
        received = float(item["received_at"])
        spans = [{"start": int(s["start"]), "end": int(s["end"]), "miner": s["miner"], "board_job": s["board_job"],
                  "draw": self._spec(order_id, nonce, slot, draw, t, int(s["draw_offset"])),
                  "sid": hashlib.sha256(f"{sid}|{s['board_job']}".encode()).hexdigest(),
                  "delivered": self.ledger.delivery(s["board_job"], 0)} for s in item["spans"]]
        entry = {"sid": sid, "order": order_id, "job_id": item["job_id"], "episode": True,
                 "unrecorded": bool(item.get("unrecorded")), "hotkey": item["hotkey"], "received_at": received,
                 "kind": item["kind"], "adapter": item.get("adapter"), "tokens": [int(x) for x in item["tokens"]],
                 "prompt_len": int(item["prompt_len"]), "spans": spans, "skipped": [None] * len(spans),
                 "unplaced": list(item.get("unplaced") or ()), "routing": None, "parts": None,
                 **({"images": list(item["images"]), "image_pad": int(item["image_pad"])} if item.get("images")
                    else {}),
                 "draw": spans[0]["draw"] if spans else self._spec(order_id, nonce, slot, draw, t),
                 "state": "undecided", "errors": 0}
        if not spans:                    # no turn found in its tokens: nothing to judge
            entry["state"], entry["outcome"] = "verdict", {"passed": False, "audited": False, "reason": "unplaced",
                                                           "charge": False, "spans": []}
        entry = self._items[sid] = _Item(entry)
        self._payloads.put(entry)
        self._jobs[order_id] = item["job_id"]
        for miner in {s["miner"] for s in spans}:
            self._seen.setdefault(miner, []).append(received)
        self._dirty = True

    def on_unrecorded_turns(self, order_id: str, episode_id: str, item: dict) -> None:
        """An episode that was not submitted (``EpisodeSource.unrecorded_item``): its turns judged and settled.
        Saved at once: the source forgets them when this returns."""
        from reliquary.base_market.episodes import episode_sid

        self.deliver_episode(order_id, episode_sid(order_id, episode_id), {**item, "unrecorded": True})
        self.save()

    def reconcile(self, order_id: str, job_id: str, source) -> int:
        """The sequences ``source`` awaits a verdict for that this coordinator does not hold (delivered after its
        last save): rebuilt from the source's records. Returns how many were added."""
        added = 0
        for sid, (p, _s, _hk) in source.awaiting().items():
            if sid in self._items or sid in self._done:
                continue
            record = source.record(sid)
            if record is None:
                logger.error("base market audit: order %s submission %s awaits a verdict but has no record here",
                             order_id, sid[:12])
                continue
            m = record["market"]
            prompt = [int(t) for t in source.job.prompts[p]]
            self.deliver(order_id, sid, {
                "job_id": job_id, "board_job": m["job_id"], "seq": int(m["sequence"]), "slot": int(m["index"]),
                "tokens": prompt + [int(t) for t in record["completions"][0]["tokens"]], "prompt_len": len(prompt),
                "draw": self._spec(order_id, m["nonce"], int(m["index"]), m["draw"], float(m["draw"]["t"]),
                                   int(m.get("draw_offset") or 0)),
                "adapter": m.get("adapter_sha256"), "hotkey": record["hotkey"],
                "received_at": float(record["received_at"]), "kind": source.job.kind, "routing": None,
                "delivered": self.ledger.delivery(m["job_id"], int(m["sequence"]))})
            added += 1
        return added

    # ---- the executors' side ---------------------------------------------------------------------------------
    def claim(self, req: ClaimRequest) -> AuditLease | None:
        build = self._claim(req)
        return None if build is None else build()

    async def claim_json(self, req: ClaimRequest) -> bytes | None:
        """``claim`` for the executors' route: items picked on the loop, the lease built in a thread (its routings
        encoded, its JSON), so a large lease never stalls the market's other routes."""
        build = self._claim(req)
        if build is None:
            return None
        return await asyncio.to_thread(lambda: build().model_dump_json(by_alias=True).encode())

    def _claim(self, req: ClaimRequest) -> Callable[[], AuditLease] | None:
        """The lease's items picked and marked leased; what builds it, or None (nothing to lease)."""
        if (req.model_id, req.model_revision) != (self.model_id, self.model_revision):
            raise LeaseRefused(409, "wrong_model")
        if req.dtypes and "bfloat16" not in req.dtypes:
            return None
        now = self.clock()
        if self.pool is not None:
            self.pool.seen(req.executor_id)
            if self.pool.draining(req.executor_id):      # to be released: no new lease
                return None
        if AUDIT_PROTOCOL_V3 in req.protocols:
            lease = self._load_test_lease(req.executor_id, now)
            if lease is not None:
                return lambda: lease
        spans_ok = AUDIT_SPAN_DRAWS in req.protocols     # an older executor never gets an episode's item
        images_ok = AUDIT_IMAGES in req.protocols        # nor one without the vision tower an item with images
        queued = sorted((i for i in self._items.values() if i["state"] == "queued" and self._open_parts(i)
                         and (spans_ok or not i.get("episode")) and (images_ok or not i.get("images"))
                         and draw_protocol(i["draw"]) in req.protocols), key=lambda i: self._turn(i, now))
        if not queued:
            return None
        adapter, protocol = queued[0]["adapter"], draw_protocol(queued[0]["draw"])
        url = self.adapter_url(adapter) if adapter is not None and self.adapter_url is not None else None
        if adapter is not None and url is None:
            logger.error("base market audit: no adapter URL for %s; its items wait", adapter[:12])
            return None
        picked, tokens, full = [], 0, False          # (item, its part or None)
        for item in queued:
            if full:
                break
            if (item["adapter"], draw_protocol(item["draw"])) != (adapter, protocol):
                continue
            for part in self._open_parts(item):
                size = len(item["tokens"]) if part is None else item["parts"][part]["end"]
                if picked and (len(picked) >= MAX_LEASE_ITEMS or tokens + size > self.token_budget):
                    full = True
                    break
                picked.append((item, part))
                tokens += size
        lease_id = secrets.token_hex(16)
        expires = now + self.lease_s
        for item, part in picked:
            held = item if part is None else item["parts"][part]
            held["state"], held["lease"] = "leased", lease_id
        spare = sum(len(i["tokens"]) if part is None else i["parts"][part]["end"]
                    for i, part in picked if i.get("spare"))
        self._leases[lease_id] = {"executor": req.executor_id, "refs": [[i["sid"], part] for i, part in picked],
                                  "expires": expires, "claimed": now, "units": tokens, "spare": spare}
        self._dirty = True
        wired = {"adapter": {"sha256": adapter, "url": url}} if adapter is not None else {}
        specs = [({"tokens": i["tokens"], "prompt_len": i["prompt_len"], "proofs": [], "draw": i["draw"],
                   **wired, **({"routing": i["routing"]} if i.get("routing") is not None else {}),
                   **({"images": i["images"]} if i.get("images") else {})},
                  (i["board_job"], i["seq"], None) if i.get("revealed") else None)
                 if part is None else self._part_spec(i, part, wired) for i, part in picked]

        def build() -> AuditLease:                   # reads only the snapshot and the reveal book (thread-safe)
            return AuditLease(protocol=protocol, lease_id=lease_id, model_id=self.model_id,
                              model_revision=self.model_revision, chunk_tokens=_CHUNK_TOKENS, topk=_TOPK,
                              expires_at=expires, dtype="bfloat16",
                              items=[self._with_routing(wire, ref) for wire, ref in specs])
        return build

    def _turn(self, item: dict, now: float) -> tuple:
        """A queued item's place in line."""
        base = not self.customers(item["order"]) and now - item["received_at"] < HOLD_S
        return bool(item.get("spare")), base, item["received_at"]

    @staticmethod
    def _open_parts(item: dict) -> list:
        """What of a queued item a lease can take: the sequence (None), or an episode's queued parts."""
        if not item.get("episode"):
            return [None]
        return [k for k, p in enumerate(item["parts"] or ()) if p["state"] == "queued"]

    def _part_spec(self, item: dict, k: int, wired: dict) -> tuple[dict, tuple[str, int, int | None] | None]:
        """One part of an episode as a lease item: the tokens to its last turn, its spans and their draws; and
        its last turn's reveal to add (``_with_routing``): its board job, sequence and byte length."""
        part = item["parts"][k]
        spans = [item["spans"][j] for j in part["spans"]]
        wire = {"tokens": item["tokens"][:part["end"]], "prompt_len": item["prompt_len"], "proofs": [],
                "spans": [[s["start"], s["end"]] for s in spans], "draw": spans[0]["draw"],
                "span_draws": [s["draw"] for s in spans], **wired}
        if item.get("images"):           # the images its prefix shows: one placeholder run each, in order
            shown = image_runs(wire["tokens"], item["image_pad"])
            if shown:
                wire["images"] = item["images"][:shown]
        if part.get("routed_by") is None:
            return wire, None
        return wire, (part["routed_by"], 0, (part["end"] - 1) * item["routing_rb"])

    def _with_routing(self, wire: dict, ref: tuple[str, int, int | None] | None) -> dict:
        """An item's wire with its reveal (a part's: its last turn's, whole), read from the book and encoded."""
        from reliquary.moe.routing import encode_routing

        if ref is None:
            return wire
        routed_by, seq, size = ref
        raw = self.reveals.routing(routed_by, seq) if self.reveals is not None else None
        if raw is not None and size in (None, len(raw)):
            return {**wire, "routing": encode_routing(bytes(raw))}
        # the executor refuses it: an audit error, uncharged
        logger.error("base market audit: reveal of %s gone; its item goes without routing", routed_by)
        return wire

    def _load_test_lease(self, executor_id: str, now: float) -> AuditLease | None:
        if self.load_tests is None or self.adapter_url is None:
            return None
        try:
            shas = list(self.load_tests())
        except Exception:  # noqa: BLE001 - load tests wait for the next claim
            logger.exception("base market audit: validating adapters not listed")
            return None
        for sha in shas:
            if now - self._load_tested.get(sha, -math.inf) < LOAD_TEST_RETRY_S:
                continue
            self._load_tested[sha] = now
            lease_id = secrets.token_hex(16)
            self._leases[lease_id] = {"executor": executor_id, "refs": [], "expires": now + self.lease_s,
                                      "load_test": sha}
            tokens = list(LOAD_TEST_TOKENS)
            return AuditLease(protocol=AUDIT_PROTOCOL_V3, lease_id=lease_id, model_id=self.model_id,
                              model_revision=self.model_revision, chunk_tokens=_CHUNK_TOKENS, topk=_TOPK,
                              expires_at=now + self.lease_s, dtype="bfloat16", items=[{
                                  "tokens": tokens, "prompt_len": len(tokens) - 1, "proofs": [],
                                  "draw": audit_spec("0" * 32, 0, None, 1.0).to_wire(),
                                  "adapter": {"sha256": sha, "url": self.adapter_url(sha)}, "load_test": True}])
        return None

    def heartbeat(self, executor_id: str, held: Iterable[str] | None = None) -> None:
        """The executor is alive: the leases it names (all of its own when it names none) run on."""
        now = self.clock()
        if self.pool is not None:
            self.pool.seen(executor_id)
        names = None if held is None else set(held)
        for lease_id, lease in self._leases.items():
            if lease["executor"] == executor_id and (names is None or lease_id in names):
                lease["expires"] = max(lease["expires"], now + self.lease_s)

    async def result(self, lease_id: str, result: AuditResult) -> dict:
        lease = self._leases.pop(lease_id, None)
        if lease is None:
            raise LeaseRefused(409, "unknown_lease")
        if self.pool is not None and "claimed" in lease:
            self.pool.scored(lease["executor"], float(lease.get("units", 0)), self.clock() - lease["claimed"],
                             spare=float(lease.get("spare", 0)))
        if lease.get("load_test"):
            return {"load_test": lease["load_test"]}
        refs = [(self._items.get(sid), part) for sid, part in lease["refs"]]
        mine = [self._leased_by(item, part, lease_id) for item, part in refs]
        if len(result.scores) != len(refs):
            for (item, part), held in zip(refs, mine):
                if held:
                    self._requeue(item, part)
            raise LeaseRefused(400, "scores_do_not_match_items")
        from reliquary.corpus.draw_audit import diagnostics_from_wire
        from reliquary.corpus.eval_draw import REASON_DRAW_MISMATCH, judge

        counts = {"passed": 0, "refused": 0, "requeued": 0}
        decided = []
        replay = self.reveals is not None
        for (item, part), held, score in zip(refs, mine, result.scores):
            if not held:
                continue
            if part is not None:
                got = self._part_scored(item, part, score, replay)
                if got in counts:
                    counts[got] += 1
                if item["state"] == "verdict":
                    decided.append(item)
                continue
            item.pop("lease", None)
            if score.status != "ok" or score.draw is None or (replay and score.routing is None):
                item["errors"] += 1
                if item["errors"] < MAX_ITEM_ERRORS:
                    item["state"] = "queued"
                    counts["requeued"] += 1
                    continue
                outcome = {"passed": False, "audited": False, "reason": "audit_error", "charge": False}
            else:
                if replay and self.on_routing_stats is not None:
                    try:
                        self.on_routing_stats(item["hotkey"], item["board_job"], item["seq"],
                                              score.routing.cells_over, score.routing.cells, item["prompt_len"] - 1)
                    except Exception:  # noqa: BLE001 - the verdict does not wait on the group window
                        logger.exception("base market audit: routing statistic not recorded")
                ok, detail = judge([diagnostics_from_wire(score.draw)],
                                   self._policy(item["order"], replay, item.get("adapter")))
                outcome = {"passed": ok, "audited": True, "reason": None if ok else REASON_DRAW_MISMATCH,
                           "forced_draw": detail, "charge": not ok and bool(detail.get("penalty", True))}
            counts["passed" if outcome["passed"] else "refused"] += 1
            item["state"], item["outcome"] = "verdict", outcome
            decided.append(item)
        self._dirty = True
        self._log_scored(lease["executor"], counts, decided)
        await self._finish_all(decided)
        return counts

    @staticmethod
    def _log_scored(executor_id: str, counts: Mapping[str, int], decided: list[dict]) -> None:
        """One line per lease scored: two cards' verdicts compared, whatever audit env each booted."""
        draws = [o["forced_draw"] for i in decided for o in i["outcome"].get("spans") or [i["outcome"]]
                 if o.get("forced_draw")]
        logger.info("base market audit: card %s: %d passed, %d refused, %d requeued; %d misses in %d positions",
                    executor_id, counts["passed"], counts["refused"], counts["requeued"],
                    sum(d["misses"] for d in draws), sum(d["positions"] for d in draws))

    @staticmethod
    def _leased_by(item: dict | None, part: int | None, lease_id: str) -> bool:
        if item is None:
            return False
        if part is None:
            return item["state"] == "leased" and item.get("lease") == lease_id
        held = item["parts"][part]
        return item["state"] == "queued" and held["state"] == "leased" and held.get("lease") == lease_id

    @staticmethod
    def _requeue(item: dict, part: int | None) -> None:
        held = item if part is None else item["parts"][part]
        held["state"] = "queued"
        held.pop("lease", None)

    def _part_scored(self, item: dict, k: int, score, replay: bool) -> str | None:
        """An episode part's scores: kept until every part is in, then the episode judged. What it counts."""
        part = item["parts"][k]
        part.pop("lease", None)
        n = len(part["spans"])
        if score.status != "ok" or score.span_draws is None or len(score.span_draws) != n or (
                replay and (score.span_routing is None or len(score.span_routing) != n)):
            item["errors"] += 1
            if item["errors"] < MAX_ITEM_ERRORS:
                part["state"] = "queued"
                return "requeued"
            # the spans other parts already scored are judged; only the unscored ones are an audit error
            item["state"], item["outcome"] = "verdict", self._judge_episode(item, replay)
            return "refused"
        part["state"] = "scored"
        part["scores"] = [{"draw": d, "routing": [r.cells_over, r.cells] if replay else None}
                          for d, r in zip(score.span_draws, score.span_routing or [None] * n)]
        if any(p["state"] != "scored" for p in item["parts"]):
            return None
        item["state"], item["outcome"] = "verdict", self._judge_episode(item, replay)
        return "passed" if item["outcome"]["passed"] else "refused"

    def _judge_episode(self, item: dict, replay: bool) -> dict:
        """Each judged span on its own draw (and its own routing statistic on a replay base); a span no part
        scored is an audit error."""
        from reliquary.corpus.draw_audit import diagnostics_from_wire
        from reliquary.corpus.eval_draw import REASON_DRAW_MISMATCH, judge

        policy = self._policy(item["order"], replay, item.get("adapter"))
        outs = [None if o is None else dict(o) for o in item["skipped"]]
        for part in item["parts"]:
            if part["state"] != "scored":
                continue
            for j, scored in zip(part["spans"], part["scores"]):
                span = item["spans"][j]
                if scored["routing"] is not None and self.on_routing_stats is not None:
                    try:
                        self.on_routing_stats(span["miner"], span["board_job"], 0, *scored["routing"],
                                              span["start"] - 1)
                    except Exception:  # noqa: BLE001 - the verdict does not wait on the group window
                        logger.exception("base market audit: routing statistic not recorded")
                ok, detail = judge([diagnostics_from_wire(scored["draw"])], policy)
                outs[j] = {"passed": ok, "audited": True, "reason": None if ok else REASON_DRAW_MISMATCH,
                           "forced_draw": detail, "charge": not ok and bool(detail.get("penalty", True))}
        return self._episode_outcome([o or {"passed": False, "audited": False, "reason": "audit_error",
                                            "charge": False} for o in outs])

    @staticmethod
    def _episode_outcome(outs: list[dict]) -> dict:
        failed = [o for o in outs if not o["passed"]]
        return {"passed": bool(outs) and not failed, "audited": any(o["audited"] for o in outs),
                "reason": failed[0]["reason"] if failed else None, "charge": any(o.get("charge") for o in outs),
                "spans": outs}

    def _policy(self, order: str, replay: bool, adapter: str | None = None):
        """The order's judge; on a replay base its match floor is the family's, and a sequence served without an
        adapter takes the family's base judge (``MoeAudit.base_draw_floor``, ``base_gap_tolerance``,
        ``base_far_rate``)."""
        policy = self.judge_of(order)
        if not replay or self.replay_floor is None:
            return policy
        floor, gap, far_rate = self.replay_floor, None, 0.0
        if adapter is None:
            floor, gap = self.base_floor if self.base_floor is not None else floor, self.base_gap
            far_rate = self.base_far_rate
        if policy is not None:
            return dataclasses.replace(policy, floor_rate=floor, far_rate=far_rate,
                                       gap_tolerance=policy.gap_tolerance if gap is None else gap)
        from reliquary.corpus import eval_draw
        from reliquary.corpus.job import DrawJudge

        return DrawJudge(floor_rate=floor, grace=eval_draw.EVAL_MATCH_GRACE,
                         gap_tolerance=eval_draw.EVAL_GAP_TOLERANCE if gap is None else gap,
                         terminal_gap=eval_draw.EVAL_TERMINAL_GAP, far_rate=far_rate)

    # ---- upkeep ----------------------------------------------------------------------------------------------
    async def sweep(self, *, finish: bool = True) -> None:
        """Expired leases back to the queue, decisions, reveals, held sequences due, verdicts to retry; saved.
        ``finish`` False leaves the decided verdicts to ``finish_pending`` (the market runs it on its own task)."""
        now = self.clock()
        for lease_id in [k for k, v in self._leases.items() if v["expires"] <= now]:
            for sid, part in self._leases.pop(lease_id).get("refs", ()):
                item = self._items.get(sid)
                if self._leased_by(item, part, lease_id):
                    self._requeue(item, part)
            self._dirty = True
        for key in list(self._seen):
            kept = [t for t in self._seen[key] if now - t <= HOLD_S]
            if kept:
                self._seen[key] = kept
            else:
                del self._seen[key]
        await self._decide(now)
        self._spare(now)
        await self._reveal_step()
        if finish:
            await self.finish_pending()
        await self.save_beside()

    def _spare(self, now: float) -> None:
        """Customers' held sequences to the audit, the oldest first, up to ``SPARE_S`` of the live cards' time with what
        already waits for them. One still queued at the end of its hold is held no longer: decided as the others. One
        whose routing can no longer be asked for stays held: it was not drawn, and is not refused for that."""
        waiting = 0
        for item in self._items.values():
            if (item.get("spare") and item["state"] == "queued" and now >= item["payable_at"]
                    and all(p["state"] == "queued" for p in item.get("parts") or ())):
                item["state"], self._dirty = "held", True
                del item["spare"]
            elif item["state"] in AUDIT_STATES:
                waiting += self._units(item)
        if self.pool is None or not (cards := sum(not self.pool.draining(e) for e in self.pool.live())):
            return
        room = cards * self.pool.card_units_s() * SPARE_S - waiting
        if room <= 0:
            return
        for item in sorted((i for i in self._items.values() if i["state"] == "held" and now < i["payable_at"]
                            and self.customers(i["order"]) and self._revealable(i)), key=lambda i: i["received_at"]):
            room -= self._units(item)
            if room < 0:
                break
            item["spare"] = True
            self._to_audit(item)
            self._dirty = True

    def _revealable(self, item: dict) -> bool:
        """Its audit needs no routing reveal, or can ask for it."""
        if self.reveals is None or item.get("routing") is not None:
            return True
        return self.commitment_of is not None and all(
            self.commitment_of(job, seq) is not None
            for job, seq in ([(s["board_job"], 0) for s in item["spans"]] if item.get("episode")
                             else [(item["board_job"], item["seq"])]))

    async def finish_pending(self) -> None:
        """Every decided verdict not being finished: applied (miner state, documents, ledger, source)."""
        await self._finish_all([i for i in self._items.values() if i["state"] == "verdict"])

    async def _decide(self, now: float) -> None:
        due: dict[str, list[dict]] = {}
        for item in self._items.values():
            if item["state"] == "undecided" or (item["state"] == "held" and now >= item["payable_at"]):
                due.setdefault(item["order"], []).append(item)
        for order, items in due.items():
            try:
                params = self.params_of(order)
                hotkeys = set()
                for i in items:
                    hotkeys |= {s["miner"] for s in i["spans"]} if i.get("episode") else {i["hotkey"]}
                states = await self._miner_states(order).get_many(hotkeys)
            except Exception:  # noqa: BLE001 - decided at the next sweep
                logger.exception("base market audit: order %s miner states unavailable", order)
                continue
            for k, item in enumerate(items):
                if k % DECIDE_BATCH == DECIDE_BATCH - 1:
                    await asyncio.sleep(0)           # the market's routes go on during a burst's decisions
                if item.get("episode"):
                    choice = await self._episode_choice(item, states, params, now)
                    if choice is not None:
                        self._apply(item, choice, params)
                    continue
                state = states[item["hotkey"]]
                if item["state"] == "held":           # not drawn: paid now, unless its miner was caught meanwhile
                    status = effective_state(state, now, params)
                    choice = ("forfeited" if forfeits(state, item["received_at"]) else "void_banned"
                              if status == "banned" else "audit" if status in ("probation", "suspect")
                              else "pass_unaudited")
                else:
                    known, randomness = await self._randomness(item)
                    if not known:
                        continue
                    recent = len(self._seen.get(item["hotkey"], ()))
                    choice = decision(state, params=params, now=now, received_at=item["received_at"],
                                      recent_submissions=recent, randomness_hex=randomness,
                                      submission_id=item["sid"])
                self._apply(item, choice, params)

    async def _episode_choice(self, item: dict, states: Mapping, params: AuditParams, now: float) -> str | None:
        """An episode's decision over its turns' miners: audited when any of them would be (a banned one's turn
        is voided at the verdict), held while any is held, else paid unaudited. None: its round is not out."""
        order, miners = item["order"], sorted({s["miner"] for s in item["spans"]})
        if item["state"] == "held":                  # the turns of a caught or banned miner are voided at the verdict
            audit = any(effective_state(states[m], now, params) in ("probation", "suspect") for m in miners)
            return "audit" if audit else "pass_unaudited"
        known, randomness = await self._randomness(item)
        if not known:
            return None
        choices = {decision(states[m], params=params, now=now, received_at=item["received_at"],
                            recent_submissions=len(self._seen.get(m, ())), randomness_hex=randomness,
                            submission_id=item["sid"]) for m in miners}
        if choices & {"audit", "void_banned"}:
            return "audit"
        return "wait" if "wait" in choices else "pass_unaudited"

    async def _randomness(self, item: dict) -> tuple[bool, str | None]:
        """(known, hex): not known while the round after the receipt is not out; None hex audits."""
        try:
            value = self.randomness(item["received_at"])
            if inspect.isawaitable(value):
                value = await value
        except LookupError:
            return False, None
        except Exception:  # noqa: BLE001 - no draw: audited
            logger.warning("base market audit: no randomness for %s; audited", item["sid"][:12], exc_info=True)
            return True, None
        return True, value

    def _apply(self, item: dict, choice: str, params: AuditParams) -> None:
        self._dirty = True
        if choice == "audit":
            self._to_audit(item)
        elif choice == "wait":
            item["state"], item["payable_at"] = "held", item["received_at"] + params.hold_seconds
        elif choice == "pass_unaudited":
            item["state"], item["outcome"] = "verdict", {"passed": True, "audited": False, "reason": None,
                                                         "charge": False}
        else:
            reason = "forfeited" if choice == "forfeited" else "banned"
            item["state"], item["outcome"] = "verdict", {"passed": False, "audited": False, "reason": reason,
                                                         "charge": False}

    def _ready(self, item: dict) -> None:
        """A card can take the item from now on."""
        item["state"], item["ready_at"] = "queued", self.clock()

    def _to_audit(self, item: dict) -> None:
        if item.get("episode"):
            self._episode_to_audit(item)
            return
        if self.reveals is None or item.get("routing") is not None:
            self._ready(item)
            return
        commitment = self.commitment_of(item["board_job"], item["seq"]) if self.commitment_of else None
        if commitment is None:
            item["state"], item["outcome"] = "verdict", {"passed": False, "audited": False,
                                                         "reason": "routing_missed", "charge": False}
            return
        self.reveals.request(item["board_job"], item["seq"], commitment)
        item["state"] = "reveal"

    def _episode_to_audit(self, item: dict) -> None:
        if self.reveals is None:
            self._queue_episode(item)
            return
        item["reveal"] = []
        for span in item["spans"]:
            commitment = self.commitment_of(span["board_job"], 0) if self.commitment_of else None
            if commitment is None:
                item["reveal"].append("missed")
            else:
                self.reveals.request(span["board_job"], 0, commitment)
                item["reveal"].append("requested")
        item["state"] = "reveal"

    def _compose_routing(self, item: dict, states: list) -> None:
        """Each turn replayed on its own miner's whole reveal: consecutive turns share a part while each reveal
        extends the previous one byte for byte, the part routed by its last turn's reveal (``routed_by``). A turn
        without a valid reveal is unpaid, uncharged."""
        spans, canon, rb = item["spans"], [], None
        for k, (span, state) in enumerate(zip(spans, states)):
            raw = self.reveals.routing(span["board_job"], 0) if state == "revealed" else None
            rows = span["end"] - 1
            if raw and len(raw) % rows == 0 and rb in (None, len(raw) // rows):
                rb = len(raw) // rows
                canon.append(bytes(raw))
                continue
            canon.append(None)
            item["skipped"][k] = {"passed": False, "audited": False, "charge": False,
                                  "reason": "routing_invalid" if raw else f"routing_{state or 'missed'}"}
        judged = [k for k, o in enumerate(item["skipped"]) if o is None]
        if not judged:
            item["state"], item["outcome"] = "verdict", self._episode_outcome(item["skipped"])
            return
        item["routing_rb"] = rb
        groups, base, current = [], 0, []
        for k in judged:
            end = spans[k]["end"]
            if current and (canon[k][:len(canon[current[-1]])] != canon[current[-1]]
                            or end - base > EPISODE_WINDOW_TOKENS or len(current) >= MAX_ITEM_SPANS):
                groups.append(current)
                base, current = spans[current[-1]]["end"], []
            current.append(k)
        groups.append(current)
        item["parts"] = [{"end": spans[g[-1]]["end"], "spans": g, "state": "queued",
                          "routed_by": spans[g[-1]]["board_job"]} for g in groups]
        self._ready(item)

    def _queue_episode(self, item: dict) -> None:
        """The episode's judged turns in parts of at most ``EPISODE_WINDOW_TOKENS`` new tokens (and
        ``MAX_ITEM_SPANS`` turns), each to its last turn's end."""
        judged = [k for k, o in enumerate(item["skipped"]) if o is None]
        if not judged:
            item["state"], item["outcome"] = "verdict", self._episode_outcome(item["skipped"])
            return
        groups, base, current = [], 0, []
        for k in judged:
            end = item["spans"][k]["end"]
            if current and (end - base > EPISODE_WINDOW_TOKENS or len(current) >= MAX_ITEM_SPANS):
                groups.append(current)
                base, current = item["spans"][current[-1]]["end"], []
            current.append(k)
        groups.append(current)
        item["parts"] = [{"end": item["spans"][g[-1]]["end"], "spans": g, "state": "queued"} for g in groups]
        self._ready(item)

    async def _reveal_step(self) -> None:
        """What each item waiting for its miner's routing becomes once that is known. The routing stays in the book
        and is read when a card takes the item: 54,000 waiting ones copied here would have been 25 GB of memory, and as
        much disk (2026-12-30)."""
        waiting = [i for i in self._items.values() if i["state"] == "reveal"]
        for k, item in enumerate(waiting):
            if k % REVEAL_BATCH == REVEAL_BATCH - 1:
                await asyncio.sleep(0)               # the market's routes go on during a burst
            if self._items.get(item["sid"]) is not item or item["state"] != "reveal":
                continue                             # decided meanwhile
            if item.get("episode"):
                states = [mark if mark == "missed" else self.reveals.state(s["board_job"], 0)
                          for mark, s in zip(item["reveal"], item["spans"])]
                if "pending" not in states:
                    self._dirty = True
                    self._compose_routing(item, states)
                continue
            state = self.reveals.state(item["board_job"], item["seq"])
            if state == "pending":
                continue
            if state != "revealed":
                self._no_routing(item, state)
                continue
            self._dirty = item["revealed"] = True
            self._ready(item)

    def needed_routings(self) -> tuple[set[tuple[str, int]], int]:
        """The reveals an audit may still read, and the save (``saved``) from which no other is read again, even
        after a restart."""
        needed: set[tuple[str, int]] = set()
        for item in self._items.values():
            if item["state"] == "verdict":
                continue
            if item.get("episode"):
                needed.update((s["board_job"], 0) for s in item["spans"])
            elif item.get("routing") is None:
                needed.add((item["board_job"], item["seq"]))
        return needed, self._noted + 1

    def _no_routing(self, item: dict, state: str | None) -> None:
        self._dirty = True
        item["state"], item["outcome"] = "verdict", {"passed": False, "audited": False,
                                                     "reason": f"routing_{state or 'missed'}", "charge": False}

    # ---- verdicts --------------------------------------------------------------------------------------------
    def _miner_states(self, order: str):
        states = self._states.get(order)
        if states is None:
            from reliquary.validator.corpus_miner_states import BASE_TRUST_FIELDS, MinerStates

            states = self._states[order] = MinerStates(
                self.records_of(order), self._jobs[order], trust_id=self.trust_id,
                trust_cap=self.params_of(order).probation_submissions, clock=self.clock,
                trust_fields=BASE_TRUST_FIELDS)
        return states

    async def _update_states(self, order: str, changes) -> None:
        """Several miners' state changes in one write, under the order's lock (``_update_state``)."""
        loop = asyncio.get_running_loop()
        if self._locks_loop is not loop:
            self._state_locks, self._locks_loop = {}, loop
        lock = self._state_locks.setdefault(order, asyncio.Lock())
        async with lock:
            await self._miner_states(order).update_many(changes)

    async def _update_state(self, order: str, hotkey: str, change) -> None:
        """One miner state change, one at a time per order: a result and the sweep finish verdicts of the same
        batch at once, and two writers of the order's miners document conflict on every write."""
        loop = asyncio.get_running_loop()
        if self._locks_loop is not loop:
            self._state_locks, self._locks_loop = {}, loop
        lock = self._state_locks.setdefault(order, asyncio.Lock())
        async with lock:
            await self._miner_states(order).update(hotkey, change)

    async def _state(self, order: str, hotkey: str):
        """``hotkey``'s state from a miners document at most ``STATE_MAX_AGE_S`` old (this process's own writes
        at once), not one bucket read per verdict."""
        state, _ = await self._miner_states(order).state_at_most(hotkey, STATE_MAX_AGE_S)
        return state

    async def _finish_all(self, items: list[dict]) -> None:
        await self._count_passes(items)
        for item in items:
            # A result and a sweep on the same verdict; or one finished while the passes were counted.
            if item["sid"] in self._finishing or self._items.get(item["sid"]) is not item:
                continue
            self._finishing.add(item["sid"])
            try:
                await self._finish(item)
            except Exception:  # noqa: BLE001 - the verdict stays to retry at the next sweep
                logger.exception("base market audit: verdict on %s not recorded; retried", item["sid"][:12])
            finally:
                self._finishing.discard(item["sid"])

    async def _count_passes(self, items: list[dict]) -> None:
        """The audited passes of a batch counted in their miners' states with one write per order, not one read and
        write per verdict (2026-12-23: ~0.7 s each, a thousand verdicts left decided for two hours). The ban and
        forfeit checks of ``_finish`` apply to each pass the same way."""
        by_order: dict[str, list[dict]] = {}
        for item in items:
            outcome = item.get("outcome") or {}
            if (not item.get("episode") and not item.get("counted") and outcome.get("passed")
                    and outcome.get("audited") and item["sid"] not in self._finishing):
                by_order.setdefault(item["order"], []).append(item)
        now = self.clock()
        for order, passes in by_order.items():
            params = self.params_of(order)
            per_hotkey: dict[str, list[dict]] = {}
            for item in passes:
                per_hotkey.setdefault(item["hotkey"], []).append(item)

            def change_for(owned: list[dict]):
                def change(m):
                    for item in owned:
                        if effective_state(m, now, params) == "banned" or forfeits(m, item["received_at"]):
                            continue
                        m = after_pass(m, params, 0.0, item["sid"])
                    return m
                return change

            try:
                await self._update_states(order, {hk: change_for(owned) for hk, owned in per_hotkey.items()})
            except Exception:  # noqa: BLE001 - each verdict counts its own pass in _finish
                logger.exception("base market audit: passes of %s not counted together", order)
                continue
            for item in passes:
                item["counted"] = True
            self._dirty = True

    async def _finish(self, item: dict) -> None:
        """Apply a decided outcome: miner state, verdict document, ledger, trust, the source. Each step is
        idempotent per submission, so a retry after a failure in between counts nothing twice."""
        if item.get("episode"):
            await self._finish_episode(item)
            return
        now = self.clock()
        order, sid, hotkey = item["order"], item["sid"], item["hotkey"]
        params = self.params_of(order)
        outcome = dict(item["outcome"])
        if outcome["passed"]:
            state = await self._state(order, hotkey)
            if effective_state(state, now, params) == "banned":
                outcome = {"passed": False, "audited": False, "reason": "banned", "charge": False}
            elif forfeits(state, item["received_at"]):
                outcome = {"passed": False, "audited": outcome["audited"], "reason": "forfeited", "charge": False}
        if outcome["passed"] and outcome["audited"] and not item.get("counted"):
            await self._update_state(order, hotkey, lambda m: after_pass(m, params, 0.0, sid))
        if outcome.get("charge"):
            await self._update_state(order, hotkey,
                                     lambda m: after_confirmed_failure(m, params, now, sid, item["received_at"]))
        verdict = self._verdict(item, outcome, now)
        meta = {"job_id": item["board_job"], "index": item["seq"]}
        if outcome["passed"]:
            counts, _ = self.ledger.intake([{"meta": meta, "admitted": True, "paid": True, "submission_id": sid,
                                             "doc": verdict}], debit=lambda hk, value: 0.0, pay_admitted=True,
                                           order_id=order)
            if counts["ignored"] and not self.ledger.has_verdict(item["board_job"], item["seq"]):
                if item.get("delivered"):          # pruned from the ledger: paid from the delivery kept here
                    self.ledger.pay_pruned(item["board_job"], item["seq"], item["delivered"], sid=sid, doc=verdict,
                                           debit=lambda hk, value: 0.0)
                else:
                    logger.warning("base market audit: %s passed, its delivery unknown; unpaid", sid[:12])
                    await self.records_of(order).write_verdict(item["job_id"], sid, {**verdict, "token_count": 0})
        else:
            await self.records_of(order).write_verdict(item["job_id"], sid, verdict)
            self.ledger.intake([{"meta": meta, "admitted": False}], order_id=order)
        if self.trust is not None:
            if outcome.get("charge"):
                self.trust.failed(hotkey)
            elif outcome["passed"] and outcome["audited"]:
                self.trust.verified(hotkey)
        self.on_verdict(order, sid, bool(outcome["passed"]), bool(outcome.get("charge")))
        self._decided(sid)

    def verdict_s(self) -> float:
        """How long a customer's sequence waits for its verdict, nearer the slow ones than the mean."""
        return self._verdict_s

    def _decided(self, sid: str) -> None:
        item = self._items.pop(sid, None)
        if item is not None and self.customers(item["order"]):
            more = min(HOLD_S, max(0.0, self.clock() - item["received_at"])) - self._verdict_s
            self._verdict_s += more * (0.2 if more > 0 else 0.02)
        self._payloads.drop(sid)
        self._done[sid] = None
        while len(self._done) > DONE_KEPT:
            self._done.pop(next(iter(self._done)))
        self._dirty = True

    async def _finish_episode(self, item: dict) -> None:
        """Each turn settled on its own (miner state, its ledger row: paid or refused), then the episode's verdict
        document and the source. Idempotent per turn (its own submission id) and per episode."""
        now = self.clock()
        order, sid = item["order"], item["sid"]
        params = self.params_of(order)
        states = self._miner_states(order)
        base = {k: v for k, v in item["outcome"].items() if k != "spans"}
        outs = [dict(o) for o in item["outcome"].get("spans") or [base] * len(item["spans"])]
        for span, out in zip(item["spans"], outs):          # restored refusals: charged if their miner took it
            if out.get("charge") is None:
                out["charge"] = not out["passed"] and span["sid"] in (await states.get(span["miner"])).failure_ids
        for span, out in zip(item["spans"], outs):          # the charges first: a struck miner's turns forfeit
            if out.get("charge"):                              # wherever they stand in the episode
                await self._update_state(order, span["miner"], lambda m, s=span["sid"]: after_confirmed_failure(
                    m, params, now, s, item["received_at"]))
        for span, out in zip(item["spans"], outs):
            miner, span_sid = span["miner"], span["sid"]
            if out["passed"]:
                state = await self._state(order, miner)
                if effective_state(state, now, params) == "banned":
                    out.update(passed=False, audited=False, reason="banned", charge=False)
                elif forfeits(state, item["received_at"]):
                    out.update(passed=False, reason="forfeited", charge=False)
            if out["passed"] and out["audited"]:
                await self._update_state(order, miner, lambda m, s=span_sid: after_pass(m, params, 0.0, s))
            self._settle_turn(item, span, out, now)
        for gone in item["unplaced"]:            # not in the tokens judged: refused, uncharged
            self.ledger.intake([{"meta": {"job_id": gone["board_job"], "index": 0}, "admitted": False}],
                               order_id=order)
        passed = bool(outs) and all(o["passed"] for o in outs) and not item["unplaced"] and bool(base["passed"])
        charged = list(dict.fromkeys(s["miner"] for s, o in zip(item["spans"], outs) if o.get("charge")))
        if not item["unrecorded"]:
            await self.records_of(order).write_verdict(item["job_id"], sid,
                                                       self._episode_verdict(item, outs, passed, now,
                                                                             base.get("reason")))
        if self.trust is not None:
            for span, out in zip(item["spans"], outs):
                if out.get("charge"):
                    self.trust.failed(span["miner"])
                elif out["passed"] and out["audited"]:
                    self.trust.verified(span["miner"])
        if not item["unrecorded"]:
            self.on_verdict(order, sid, passed, bool(charged), refuse=tuple(charged))
        self._decided(sid)

    def _settle_turn(self, item: dict, span: dict, out: dict, now: float) -> None:
        """A turn's ledger row: a pass paid under its own document (by board job: once), else refused."""
        meta = {"job_id": span["board_job"], "index": 0}
        if not out["passed"]:
            self.ledger.intake([{"meta": meta, "admitted": False}], order_id=item["order"])
            return
        doc = {**self._verdict({"sid": span["sid"], "hotkey": span["miner"], "tokens": (), "prompt_len": 0,
                                "received_at": item["received_at"], "adapter": item.get("adapter")}, out, now),
               "token_count": span["end"] - span["start"], TURN_PAY: item["sid"]}
        counts, _ = self.ledger.intake([{"meta": meta, "admitted": True, "paid": True, "submission_id": span["sid"],
                                         "doc": doc}], debit=lambda hk, value: 0.0, pay_admitted=True,
                                       order_id=item["order"])
        if counts["ignored"] and not self.ledger.has_verdict(span["board_job"], 0):
            if span.get("delivered"):          # pruned from the ledger: paid from the delivery kept here
                self.ledger.pay_pruned(span["board_job"], 0, span["delivered"], sid=span["sid"], doc=doc,
                                       debit=lambda hk, value: 0.0)
            else:
                logger.warning("base market audit: turn %s passed, its delivery unknown; unpaid", span["board_job"])

    def _episode_verdict(self, item: dict, outs: list[dict], passed: bool, now: float,
                         reason: str | None = None) -> dict:
        """The episode submission's verdict: its turns' outcomes; ``token_count`` 0, each turn's miner is paid
        under the turn's own document."""
        failed = [o for o in outs if not o["passed"]]
        verdict = {"schema": VERDICT_SCHEMA, "submission_id": item["sid"], "hotkey": item["hotkey"],
                   "token_count": 0, "audited_at": now, "passed": passed,
                   "audited": any(o["audited"] for o in outs), "received_at": float(item["received_at"]),
                   "reason": None if passed else failed[0]["reason"] if failed else reason or "unplaced",
                   "turns": [{"job_id": s["board_job"], "miner": s["miner"], "passed": bool(o["passed"]),
                              "audited": bool(o["audited"]), "reason": o.get("reason"),
                              **({"forced_draw": o["forced_draw"]} if o.get("forced_draw") is not None else {})}
                             for s, o in zip(item["spans"], outs)]}
        if not passed and verdict["audited"] and not any(o.get("charge") for o in outs):
            verdict["penalty"] = False
        if item.get("adapter"):
            verdict["adapter_sha256"] = item["adapter"]
        return _finite(verdict)

    def _verdict(self, item: dict, outcome: dict, now: float) -> dict:
        verdict = {"schema": VERDICT_SCHEMA, "submission_id": item["sid"], "hotkey": item["hotkey"],
                   "token_count": len(item["tokens"]) - int(item["prompt_len"]), "audited_at": now,
                   "passed": bool(outcome["passed"]), "audited": bool(outcome["audited"]),
                   "reason": outcome.get("reason"), "received_at": float(item["received_at"])}
        if outcome.get("forced_draw") is not None:
            verdict["forced_draw"] = outcome["forced_draw"]
        if not outcome["passed"] and outcome["audited"] and not outcome.get("charge"):
            verdict["penalty"] = False        # refused, its slot re-issued, the miner not charged
        if item.get("adapter"):
            verdict["adapter_sha256"] = item["adapter"]
        return _finite(verdict)

    # ---- signals and state -----------------------------------------------------------------------------------
    def leased_by(self) -> set[str]:
        """The executors holding a lease now."""
        return {lease["executor"] for lease in self._leases.values()}

    def backlog(self) -> dict:
        """What waits for an audit: sequences, their tokens (the audit's work), the oldest one's age. Not those that
        only fill the cards' spare time."""
        now = self.clock()
        waiting = [i for i in self._items.values()
                   if i["state"] in AUDIT_STATES and not i.get("spare")]
        # What a card can take now: an item waiting for its miner's routing reveal is no card's work.
        ready = [i for i in waiting if i["state"] != "reveal"]
        return {"items": len(waiting), "units": float(sum(self._units(i) for i in waiting)),
                "oldest_s": max((now - i["received_at"] for i in waiting), default=0.0),
                "card_units": float(sum(self._units(i) for i in ready)),
                "card_oldest_s": max((now - i.get("ready_at", i["received_at"]) for i in ready), default=0.0)}

    @staticmethod
    def _units(item: dict) -> int:
        """The tokens an item's audit still forwards: an episode's unscored parts, each with its whole prefix."""
        if item.get("episode") and item.get("parts"):
            return sum(p["end"] for p in item["parts"] if p["state"] != "scored")
        return len(item["tokens"])

    def snapshot(self) -> dict:
        return {"items": [item.saved() for item in self._items.values()], **self._rest()}

    def _rest(self) -> dict:
        return {"done": list(self._done), "seen": self._seen, "jobs": self._jobs, "load_tested": self._load_tested}

    def _snapshot_json(self) -> tuple[list[str], str]:
        """``snapshot`` as JSON: each item's, and the rest's (``_state_text`` puts them together)."""
        return [item.saved_json() for item in self._items.values()], json.dumps(self._rest())

    def restore(self) -> None:
        try:
            doc = json.loads(self.state_path.read_text())
        except FileNotFoundError:
            return
        self._items = {}
        for item in map(_Item, doc.get("items") or ()):
            if "tokens" in item:                 # a state saved before the payload store: moved into it
                self._payloads.put(item)
            else:
                payload = self._payloads.load(item["sid"])
                if payload is None:
                    logger.error("base market audit: item %s has no saved tokens; dropped", item["sid"][:12])
                    continue
                item["tokens"], item["routing"], images = payload
                if images:
                    item["images"] = images
            self._items[item["sid"]] = item
        self._payloads.flush()
        for item in self._items.values():
            if item.get("episode"):
                self._restore_episode(item)
                continue
            admitted = None if item["state"] == "verdict" else self.ledger.verdict_of(item["board_job"], item["seq"])
            if admitted is not None:             # decided after the save: finished, not audited again
                item["state"], item["outcome"] = "verdict", {"passed": admitted, "audited": True,
                                                             "reason": None if admitted else "refused",
                                                             "charge": False}
        self._done = dict.fromkeys(doc.get("done") or ())
        # Keys written before 2026-12-21 were "order|hotkey": counted per hotkey from now on.
        seen: dict[str, list[float]] = {}
        for key, times in (doc.get("seen") or {}).items():
            seen.setdefault(key.rsplit("|", 1)[-1], []).extend(float(t) for t in times)
        self._seen = seen
        self._jobs = dict(doc.get("jobs") or {})
        self._load_tested = {k: float(v) for k, v in (doc.get("load_tested") or {}).items()}

    def _restore_episode(self, item: dict) -> None:
        """An episode whose every turn the ledger decided after the save: finished from those rows. A refused
        turn's charge is read back from its miner's state (``_finish_episode``): its confirmed failure is written
        before any turn is settled."""
        if item["state"] == "verdict" or not item["spans"]:
            return
        found = [self.ledger.verdict_of(s["board_job"], 0) for s in item["spans"]]
        if all(v is not None for v in found):
            item["state"], item["outcome"] = "verdict", self._episode_outcome(
                [{"passed": v, "audited": True, "reason": None if v else "refused", "charge": False if v else None}
                 for v in found])

    def save(self) -> None:
        self._note_save()
        self._write_saves()

    async def save_beside(self) -> None:
        """``save``, its writes in a thread: a burst's payloads held the market's loop up to 0.8 s at a time."""
        self._note_save()
        if self._state_due is not None:
            await asyncio.to_thread(self._write_saves)

    def _note_save(self) -> None:
        if not self._dirty:
            if self._state_due is None:
                self._noted += 1
                self.saved = self._noted
            return
        state = self._snapshot_json()
        with self._noting:
            if (payloads := self._payloads.take()) is not None:
                self._to_write.append(payloads)
            self._noted += 1
            self._state_due = (self._noted, state)
        self._dirty = False

    def _write_saves(self) -> None:
        """The payloads that wait, in order, before the last state, which names them. What fails is written at the
        next save."""
        with self._saving:
            with self._noting:
                payloads, due = list(self._to_write), self._state_due
            if due is None:
                return
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            for batch in payloads:
                self._payloads.write(*batch)
                with self._noting:
                    self._to_write.pop(0)
            tmp = self.state_path.with_suffix(".tmp")
            with tmp.open("w") as out:
                out.writelines(_state_text(*due[1]))
            tmp.replace(self.state_path)
            with self._noting:
                self.saved = due[0]
                if self._state_due is due:
                    self._state_due = None


def _state_text(items: list[str], rest: str) -> Iterable[str]:
    """The state file's text in short pieces: one join of it all would hold the interpreter's lock."""
    yield '{"items": ['
    for k in range(0, len(items), STATE_PIECE):
        yield (", " if k else "") + ", ".join(items[k:k + STATE_PIECE])
    yield "], " + rest[1:]


def _customers(market, order: str) -> bool:
    runtime = market.orders.get(order) or market.detached.get(order)
    return runtime is None or not runtime.background


def for_market(market, *, records_of: Callable[[str], Any], params_of: Callable[[str], AuditParams],
               judge_of: Callable[[str], Any], randomness: Callable[[float], Any],
               adapter_url: Callable[[str], str] | None = None,
               load_tests: Callable[[], Iterable[str]] | None = None) -> AuditCoordinator:
    """The coordinator of a ``BaseMarket``'s orders, on its ledger, trust ramp, reveals and board; set as
    ``market.audit``."""
    moe = market.family.moe_audit if market.reveals is not None and market.family is not None else None
    coordinator = AuditCoordinator(
        base=f"{market.model_id}@{market.revision}", model_id=market.model_id, model_revision=market.revision,
        records_of=records_of, params_of=params_of, judge_of=judge_of, randomness=randomness,
        ledger=market.ledger, on_verdict=market.on_order_verdict, trust=market.admission.trust,
        adapter_url=adapter_url, reveals=market.reveals, commitment_of=market.board.commitment,
        load_tests=load_tests, clock=market.clock, state_path=market.state / "audit.json", pool=market.audit_pool,
        customers=lambda order: _customers(market, order),
        on_routing_stats=market.on_routing_stats if market.reveals is not None else None,
        replay_floor=moe.draw_floor if moe is not None else None,
        base_floor=moe.base_draw_floor if moe is not None else None,
        base_gap=moe.base_gap_tolerance if moe is not None else None,
        base_far_rate=moe.base_far_rate if moe is not None else 0.0)
    market.audit = coordinator
    return coordinator


def validating_lister(registry, family_id: str, *, clock: Callable[[], float] = time.time,
                      every_s: float = 60.0) -> Callable[[], list[str]]:
    """``load_tests``: the registry's ``validating`` adapters of this family, listed at most every ``every_s``, in a
    thread: one read of the bucket per adapter, which held the market's loop. Until a listing ends, the last one."""
    cache: dict[str, Any] = {"at": -math.inf, "shas": [], "reading": None}

    def read() -> None:
        try:
            cache["shas"] = [e.sha256 for e in registry.list("validating") if e.family_id == family_id]
        except Exception:  # noqa: BLE001 - the last listing stays, read again after ``every_s``
            logger.exception("base market audit: validating adapters not listed")

    def shas() -> list[str]:
        now, reading = clock(), cache["reading"]
        if now - cache["at"] >= every_s and (reading is None or not reading.is_alive()):
            cache["at"] = now
            cache["reading"] = threading.Thread(target=read, name="load-tests", daemon=True)
            cache["reading"].start()
        return list(cache["shas"])

    shas.wait = lambda: cache["reading"] and cache["reading"].join()      # the tests'

    return shas
