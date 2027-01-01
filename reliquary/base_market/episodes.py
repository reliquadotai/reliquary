"""The orchestrator source: an agentic (signed-sandbox) eval order of a base market, played by us, each model turn a
job on the base's board (``turns.MarketGenerate``).

* **Slots:** one (prompt, sample) slot per episode, as ``orders.OrderSource`` keeps them (attempts, failed
  verdicts, refused miners, the job's slot ledger). Each attempt is a new episode with a fresh id, so its turn jobs
  have their own board and ledger ids.
* **Starts:** each upkeep tops the running episodes up to ``min(max_live, per-order cap, our running + free
  sessions)``, and only while the base's pressed queue is under one batch (``START_BATCH_S``) of the fleet's
  measured rate: episodes in progress are finished first. After a gateway could not open an episode, one is started
  at a time, the slot refused longest ago first, until one opens on any order of the base.
* **Episode:** a session opened under the orchestrator's key (``open_session``), ``EpisodeRunner.run`` with the
  market-backed generate, then the session settled. A played episode is one trajectory submission record in the
  order's record store (the corpus path's v2 shape: tokens, ``turns[start, end]``, final diff, stop, transcript
  without the token's signature, the validator's prompt tokens); each turn carries ``market`` (its board job,
  miner, nonce, draw, draw offset, adapter). It is handed to the audit (``deliver_episode``).
* **Failures:** an episode that did not play (no session, a run error, an ungraded final) is not written; its slot
  is tried again. A refusal no retry changes counts (``PERMANENT_REFUSALS``, ``task_unavailable`` from its
  ``UNAVAILABLE_COUNTED``-th), another does not, but a slot refused ``MAX_REFUSALS`` times in a row (capacity
  refusals aside, ``CAPACITY_REFUSALS``) or for ``REFUSED_SPEND_S`` is spent. A gateway that cannot open the episode
  is one of those times only if another episode opened since the slot's first refusal: when none opens, the machines
  are down, not the task. Its delivered turns go to the audit (``on_unrecorded_turns``), judged and paid
  there per turn without a record; a turn job is paid only through a verdict, never twice.
* **Unsettled episodes:** an unrecorded episode whose turn job a miner still holds (its wait cancelled: the wall
  budget, a stop) waits for it, and that delivery joins its turns; a queued one is withdrawn. Each running or
  unsettled episode's turns, last context and pending job are kept on disk (``BaseMarket.episode_dir``), written
  before each turn job is queued and after each is recorded.
* **Stop and restart:** an episode cannot resume (its session token dies with the process): a stop releases its
  slot uncounted and keeps its turns unsettled; after a crash the restore does the same from its file, the
  release counted once the same slot was restored ``RESTORES_COUNTED`` times in a row (an episode that crashes the
  process). Its slot is played again as a new episode; the market drops turn jobs of episodes it no longer knows.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reliquary.base_market.draw import order_nonce
from reliquary.base_market.orders import (
    DELIVERED, ISSUED, MAX_ATTEMPTS, SPENT, TODO, CorpusJobView, OrderSource,
)
from reliquary.base_market.turns import MarketGenerate, TurnRecord, token_digest
from reliquary.tinker_market.jobs import Adapter

logger = logging.getLogger(__name__)

RECORD_SCHEMA_V2 = "reliquary/corpus-submission-record/v2"
SUBMITTED = "submitted"      # a session settled as paid (``sessions.SUBMITTED``)
# Refusals no retry can change: the attempt counts, so the slot is spent in the end.
PERMANENT_REFUSALS = frozenset({"prompt_mismatch", "job_not_served", "engagement_kind_unsupported",
                                "task_unplaceable"})
UNAVAILABLE_COUNTED = 3      # ``task_unavailable`` counts from its 3rd refusal in a row on a slot
MAX_REFUSALS = 20            # uncounted refusals in a row that spend a slot (capacity ones aside)
# Our fleet's capacity or rate: only ``REFUSED_SPEND_S`` spends a slot they refuse.
CAPACITY_REFUSALS = frozenset({"sandbox_capacity", "sandbox_saturated", "open_queue_full", "environment_unserved",
                               "live_cap", "job_live_cap", "prompt_live_cap", "aborted_cap", "open_rate_cap",
                               "open_refused_rate", "session_busy"})
GATEWAY_UNAVAILABLE = "gateway_unavailable"   # a session granted, its machine could not open the episode
GATEWAY_HOLD_S = 60.0        # no new episode for this long after a gateway could not open one
PROBE_WAIT_S = 300.0         # while the gateways are down, an episode still opening holds the next start this long
REFUSED_SPEND_S = 6 * 3600.0  # or refused this long since the first of them
RESTORES_COUNTED = 2         # restores in a row of one slot from which the release counts
START_BATCH_S = 10.0         # new episodes wait while the pressed queue holds more than this many seconds of work
TURN_MARGIN_S = 60.0


@dataclass(frozen=True)
class EpisodeConfig:
    """What an episode of the order plays under (its manifest's ``episode``)."""
    max_turns: int
    max_tokens_per_turn: int
    max_total_tokens: int
    bridged: bool = False                     # the gateway signs the env's result: no state to submit
    model_closed: Callable[[Any, Any], bool] = lambda status, reason: False   # a budget close scored 0


def episode_job_view(spec, *, audit_q: float) -> tuple[CorpusJobView, EpisodeConfig]:
    """A signed-sandbox market order's view (``corpus.job.JobSpec`` with ``episode`` and ``market``)."""
    from reliquary.corpus.job import is_signed_sandbox, model_closed
    from reliquary.eval.prompt_source import is_eval_job_id

    market, s, episode = spec.market, spec.sampling, spec.episode
    if market is None or episode is None or not is_signed_sandbox(spec):
        raise ValueError(f"job {spec.job_id} is not a signed-sandbox market order")
    if s.draw is None or s.top_k == 1:
        raise ValueError(f"job {spec.job_id}: a market order needs a forced draw, greedy refused")
    prompts = {p: () for p in range(spec.prompt_start, spec.prompt_start + spec.prompt_count) if spec.owns(p)}
    view = CorpusJobView(
        job_id=spec.job_id, prompts=prompts, samples_per_prompt=int(spec.slots_per_prompt),
        max_new_tokens=int(episode.max_total_tokens),
        draw={"kind": str(s.draw), "t": float(s.temperature), "top_k": int(s.top_k), "top_p": float(s.top_p),
              "min_p": float(s.min_p)},
        seed=spec.seed, eos_ids=(int(spec.eos_token_id),), kind="eval" if is_eval_job_id(spec.job_id) else "gen",
        audit_q=float(audit_q), prompt_start=int(spec.prompt_start), prompt_count=int(spec.prompt_count),
        deadline_at=float(market["deadline_at"]), adapter=market["adapter"], judge=spec.judge)
    config = EpisodeConfig(max_turns=int(episode.max_turns), max_tokens_per_turn=int(episode.max_tokens_per_turn),
                           max_total_tokens=int(episode.max_total_tokens), bridged=bool(episode.is_bridged),
                           model_closed=lambda status, reason: model_closed(episode, status, reason))
    return view, config


def episode_sid(order_id: str, episode_id: str) -> str:
    """An episode's submission id (its record's, or its unrecorded audit item's)."""
    return hashlib.sha256(f"{order_id}|episode|{episode_id}".encode()).hexdigest()


@dataclass
class Unsettled:
    """An episode's delivered turns, its last context and the turn job still out (``pending``: its job id, prompt,
    draw offset and images), for the audit once that job is settled; ``images``: the last context's."""
    prompt: int
    slot: int
    turns: list = field(default_factory=list)
    sequence: list = field(default_factory=list)
    pending: dict | None = None
    images: list = field(default_factory=list)
    image_pad: int | None = None

    @classmethod
    def of(cls, gen: MarketGenerate, prompt: int) -> "Unsettled":
        job = gen.pending
        pending = None if job is None else {"job_id": job.job_id, "prompt": [int(t) for t in job.prompt_tokens],
                                            "draw_offset": int(job.draw_offset),
                                            **({"images": list(job.images)} if job.images else {})}
        return cls(prompt, gen.slot, list(gen.turns), list(gen.sequence), pending, list(gen.images),
                   getattr(gen, "image_pad", None))

    def add(self, result) -> None:
        """The pending job's delivery as the next turn."""
        [seq] = result.sequences
        prompt, completion = list(self.pending["prompt"]), [int(t) for t in seq["tokens"]]
        self.sequence = prompt + completion
        self.turns.append(TurnRecord(self.pending["job_id"], result.miner, len(prompt), len(completion),
                                     int(self.pending["draw_offset"]), token_digest(self.sequence)))
        self.images = list(self.pending.get("images") or ())
        self.pending = None

    def doc(self) -> dict:
        return {"prompt": self.prompt, "slot": self.slot, "turns": [list(t) for t in self.turns],
                "sequence": self.sequence, "pending": self.pending,
                **({"images": self.images, "image_pad": self.image_pad} if self.images else {})}

    @classmethod
    def from_doc(cls, doc: Mapping) -> "Unsettled":
        return cls(int(doc["prompt"]), int(doc["slot"]), [TurnRecord(*row) for row in doc.get("turns") or ()],
                   [int(t) for t in doc.get("sequence") or ()], doc.get("pending"), list(doc.get("images") or ()),
                   doc.get("image_pad"))


def _refusal(grant) -> str | None:
    """Why a session was not granted (a ``sessions.Refusal`` or an exception's text), None for a grant."""
    if getattr(grant, "token", None) is not None:
        return None
    return str(getattr(grant, "reason", None) or grant)


def _gateway_fault(exc: Exception) -> bool:
    """Whether an episode could not open because of its machine (its image gone, no box, unreachable), as when the
    sandbox provider is down: an attempt the slot does not pay."""
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status == 409 or status >= 500
    import httpx

    return isinstance(exc, httpx.TransportError)


class EpisodeSource(OrderSource):
    """``open_session``: ``sessions.OrchestratorSessions`` (``open``, ``close``, ``free``, ``per_order``, ``hotkey``).
    ``runner_factory(grant, keep_renderer)``: an ``agentic.runner.EpisodeRunner`` on the grant's gateway, whose
    renderer factory hands each episode's renderer to ``keep_renderer``. ``prompt_of(index)``: the task prompt
    (None: a native episode starts from record 0). ``grader``: the job's ``SignedEpisodeGrader``, run beside the
    source; each record it writes is handed to it (its rescan finds any other, e.g. after a restart)."""

    episodic = True

    def __init__(self, job: CorpusJobView, *, market, open_session, runner_factory, records, clock,
                 max_live: int, config: EpisodeConfig, adapter: Adapter | None = None,
                 mint_url: Callable[[str], str] | None = None, prompt_of: Callable[[int], str | None] | None = None,
                 ledgers=None, order_id: str | None = None, turn_timeout_s: float | None = None,
                 grader=None) -> None:
        super().__init__(job, records=records, adapter=adapter, factors=None, clock=clock, window_jobs=0,
                         ledgers=ledgers, mint_url=mint_url, order_id=order_id)
        self.market, self.open_session, self.runner_factory = market, open_session, runner_factory
        self.max_live, self.config, self.prompt_of = int(max_live), config, prompt_of
        board = market.board
        from reliquary.base_market.schedule import AFFINITY_S

        # A queued turn waits through the board's whole attempt budget (a leased one is always awaited).
        self.turn_timeout_s = float(turn_timeout_s if turn_timeout_s is not None else
                                    board.max_attempts * (board.lease_s + AFFINITY_S) + TURN_MARGIN_S)
        self._running: dict[str, tuple[int, int]] = {}          # episode id -> (prompt, slot)
        self._tasks: dict[str, asyncio.Task] = {}
        self._hold_until = 0.0                                  # a refused session: no start before this
        self._opening: set[str] = set()                         # started, session not answered yet
        self.grader = grader                                    # grades each written record from its transcript
        self._grading: asyncio.Task | None = None
        self._gens: dict[str, MarketGenerate] = {}              # running episode -> its generate, once it has one
        self._unsettled: dict[str, Unsettled] = {}              # ended, a turn job still out (or not handed yet)
        # slot -> [uncounted refusals, since (its first refused attempt's start), unavailable, last at]
        self._refusals: dict[tuple[int, int], list] = {}
        self._opened_at = 0.0                                   # the last episode that opened
        self._fault_at = 0.0                                    # the last one its gateway could not open
        self._started_at = 0.0                                  # the last start
        self._last_refusal: dict | None = None                  # the last episode that did not open: reason, at
        self._restores: dict[tuple[int, int], int] = {}         # slot -> restores in a row
        self._stale: set[str] = set()                           # episode files to remove after the next save

    # ---- the board path of OrderSource: unused (turn jobs are awaited by their episode) -------------------------
    def pending_jobs(self, limit: int) -> list:
        return []

    def outstanding(self) -> set[str]:
        return set()

    def running(self) -> set[str]:
        """The episodes whose turn jobs the market keeps: running or unsettled."""
        return set(self._running) | set(self._unsettled)

    def quiet(self) -> bool:
        """And no episode running or unsettled: its delivered turns are still to be judged and paid."""
        return super().quiet() and not self.running()

    def live(self) -> int:
        return len(self._running)

    def opening(self) -> int:
        return len(self._opening)

    def unopened(self) -> int:
        """The live episodes not open yet: waiting for their session or for their gateway."""
        return sum(1 for e in self._running if e not in self._gens)

    def opened_at(self) -> float:
        """When an episode last opened in this process (0: none did)."""
        return self._opened_at

    def last_refusal(self) -> dict | None:
        """The last episode that did not open: ``{"reason", "at"}``, the reason a code, never an error's text."""
        return self._last_refusal

    def _opened_anywhere(self) -> float:
        """When an episode of any order of the market last opened."""
        orders = getattr(self.market, "orders", None) or {}
        return max([self._opened_at, *(o.source.opened_at() for o in orders.values()
                                       if getattr(o.source, "episodic", False))])

    def _gateways_down(self) -> bool:
        """No episode of the market opened since a gateway could not open one of ours."""
        return self._fault_at > self._opened_anywhere()

    def _opening_everywhere(self) -> int:
        """Episodes of every order of the market still waiting for their session (not in ``free()`` yet)."""
        orders = getattr(self.market, "orders", None)
        if not orders:
            return len(self._opening)
        return sum(o.source.opening() for o in orders.values() if getattr(o.source, "episodic", False))

    # ---- starts --------------------------------------------------------------------------------------------------
    def _pressed_ok(self) -> bool:
        m = self.market
        pressed = m._queued_by_class().get("pressed", 0.0)
        return pressed <= m._fleet() * START_BATCH_S

    def _todo(self) -> Iterable[tuple[int, int]]:
        for p in sorted(self.job.prompts):
            for s in range(self.job.samples_per_prompt):
                if self._slot(p, s).status == TODO:
                    yield p, s

    def _probe(self) -> list[tuple[int, int]]:
        """The one slot to start while the gateways are down: never refused, else refused longest ago, so that a task
        no gateway can open does not keep the others from being tried. None while an episode is still opening, for
        ``PROBE_WAIT_S`` (an open that hangs is not waited for longer)."""
        if self.unopened() and self.clock() - self._started_at < PROBE_WAIT_S:
            return []
        slot = min(self._todo(), key=lambda ps: self._refusals[ps][3] if ps in self._refusals else 0.0, default=None)
        return [] if slot is None else [slot]

    async def upkeep(self) -> int:
        """Settle what it can of the unsettled episodes, then start episodes up to the caps (see the module doc);
        the episodes started."""
        self.settle()
        if self.clock() < self._hold_until or not self._pressed_ok():
            return 0
        sessions = self.open_session
        target = min(self.max_live, int(sessions.per_order),
                     len(self._running) + int(sessions.free()) - self._opening_everywhere())
        started = 0
        for p, s in self._probe() if self._gateways_down() else self._todo():
            if len(self._running) >= target:
                break
            self._start(p, s)
            started += 1
        if started:
            self._save()
        return started

    def _start(self, p: int, s: int) -> str:
        slot = self._slot(p, s)
        slot.status, slot.attempts = ISSUED, slot.attempts + 1
        episode_id = uuid.uuid4().hex                     # fresh per attempt: its turn jobs are new ids
        self._started_at = float(self.clock())
        self._running[episode_id] = (p, s)
        self._opening.add(episode_id)
        self._tasks[episode_id] = asyncio.create_task(
            self._play(episode_id, p, s, frozenset(slot.refused), self._started_at))
        return episode_id

    def _release(self, episode_id: str, *, counted: bool, spend: bool = False) -> None:
        """An episode that produced no record: its slot is tried again (spent past its attempts, or ``spend``)."""
        found = self._running.pop(episode_id, None)
        self._gens.pop(episode_id, None)
        if found is None:
            return
        self._restores.pop(found, None)           # it ended in this process: no crash streak
        slot = self._slot(*found)
        if slot.status != ISSUED:
            return
        if not counted:
            slot.attempts = max(0, slot.attempts - 1)
        slot.status = SPENT if spend or slot.attempts >= MAX_ATTEMPTS else TODO

    def _save(self) -> None:
        # In full: the journal holds the verdicts only, so a market killed before its next full write would play its
        # delivered episodes again and never hand over the turns of those it was running.
        self.market.save_source(self.order_id, force=True)
        for episode_id in list(self._stale):      # after the save: a restore never reads a file it still names
            if episode_id not in self._running and episode_id not in self._unsettled:
                path = self._episode_path(episode_id)
                if path is not None:
                    path.unlink(missing_ok=True)
            self._stale.discard(episode_id)

    # ---- episode files and unsettled episodes ----------------------------------------------------------------
    def _episode_path(self, episode_id: str):
        where = getattr(self.market, "episode_dir", None)
        return None if where is None else where(self.order_id) / f"{episode_id}.json"

    def _write_episode(self, episode_id: str, state: Unsettled) -> None:
        path = self._episode_path(episode_id)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state.doc()))
        tmp.replace(path)

    def _read_episode(self, episode_id: str) -> Unsettled | None:
        path = self._episode_path(episode_id)
        try:
            return None if path is None else Unsettled.from_doc(json.loads(path.read_text()))
        except FileNotFoundError:
            return None                           # no turn job was ever queued
        except Exception:  # noqa: BLE001 - its turns are lost to the audit; named for the operator
            logger.exception("base market: order %s episode %s: its file is unreadable", self.order_id, episode_id)
            return None

    def _keep_unsettled(self, episode_id: str, state: Unsettled) -> None:
        self._unsettled[episode_id] = state
        self._write_episode(episode_id, state)

    def settle(self) -> int:
        """Each unsettled episode whose turn job no miner holds any more: that job's delivery added (a queued one
        withdrawn), its turns handed to the audit. Returns how many were handed."""
        handed = 0
        for episode_id, state in list(self._unsettled.items()):
            if state.pending is not None:
                out = self.market.turn_outcome(self.order_id, state.pending["job_id"])
                if out == "leased":
                    continue                      # its miner is generating it: settled once delivered
                if out is not None:
                    state.add(out)
                state.pending = None
            try:
                self._unrecorded(episode_id, state)
            except Exception:  # noqa: BLE001 - kept unsettled, handed again at the next upkeep
                logger.exception("base market: order %s episode %s: its delivered turns not handed to the audit",
                                 self.order_id, episode_id)
                self._write_episode(episode_id, state)
                continue
            del self._unsettled[episode_id]
            self._stale.add(episode_id)
            handed += 1
        if handed:
            self._save()
        return handed

    # ---- one episode ---------------------------------------------------------------------------------------------
    async def _play(self, episode_id: str, p: int, s: int, refused: frozenset[str], began: float) -> None:
        cancelled = False
        try:
            await self._episode(episode_id, p, s, refused, began)
        except asyncio.CancelledError:
            cancelled = True                     # shutdown: released by ``stop`` (or the restart)
            raise
        except Exception:  # noqa: BLE001 - the slot is tried again, its delivered turns kept
            logger.exception("base market: order %s episode %s failed", self.order_id, episode_id)
            gen = self._gens.get(episode_id)
            self._release(episode_id, counted=True)
            if gen is not None:
                self._keep_unsettled(episode_id, Unsettled.of(gen, p))
        finally:
            self._tasks.pop(episode_id, None)
            self._opening.discard(episode_id)
            if not cancelled:
                self._save()

    async def _episode(self, episode_id: str, p: int, s: int, refused: frozenset[str], began: float) -> None:
        try:
            grant = await self.open_session.open(self.job.job_id, p, episode_id)
        except Exception as exc:  # noqa: BLE001 - counted: a slot never retries forever
            grant = exc
        finally:
            self._opening.discard(episode_id)
        why = _refusal(grant)
        if why is not None:
            reason = getattr(grant, "reason", None)
            counted, spend = self._refused(p, s, reason, began)
            logger.info("base market: order %s: no session for prompt %d (%s)%s", self.order_id, p, why,
                        "; its slot spent" if spend else "")
            self._hold_until = self.clock() + float(getattr(grant, "retry_after", None) or 10)
            self._release(episode_id, counted=counted, spend=spend)
            return
        holder: dict[str, MarketGenerate] = {}
        adapter = self._adapter()
        nonce = order_nonce(self.job.job_id, p, self.job.seed)

        def keep_renderer(renderer) -> None:
            self._refusals.pop((p, s), None)             # it opened: the slot's refusals in a row end
            self._opened_at = float(self.clock())
            gen = holder["gen"] = self._gens[episode_id] = MarketGenerate(
                self.market, order_id=self.order_id, renderer=renderer, episode_id=episode_id, prompt_index=p,
                slot=s, nonce=nonce, draw=self.job.draw, max_tokens_per_turn=self.config.max_tokens_per_turn,
                max_total_tokens=self.config.max_total_tokens, adapter=adapter, timeout_s=self.turn_timeout_s,
                refused=refused)
            gen.on_change = lambda: self._write_episode(episode_id, Unsettled.of(gen, p))

        async def generate(prompt_ids, bridged_from):
            return await holder["gen"](prompt_ids, bridged_from)

        result, record, state, unopened = None, None, None, False
        try:
            runner = self.runner_factory(grant, keep_renderer)
            prompt = self.prompt_of(p) if self.prompt_of is not None else None
            result = await runner.run(token=grant.token, prompt=prompt, generate=generate)
            record = self._record(episode_id, p, s, result, holder.get("gen"), nonce, adapter)
        except Exception as exc:  # noqa: BLE001 - the episode is not submitted; its turns are kept below
            unopened = "gen" not in holder and _gateway_fault(exc)
            logger.exception("base market: order %s episode %s failed", self.order_id, episode_id)
        finally:
            transcript = getattr(result, "transcript", None)
            try:
                state = await self.open_session.close(grant.session_id, transcript, kept=record is not None)
            except Exception:  # noqa: BLE001 - the session lapses on its own; the episode is not delivered
                logger.exception("base market: order %s session %s not settled", self.order_id, grant.session_id)
        if record is None or state != SUBMITTED:
            if record is not None:
                logger.warning("base market: order %s episode %s: its session ended %s, not submitted",
                               self.order_id, episode_id, state)
            gen = holder.get("gen")
            counted, spend = self._refused(p, s, GATEWAY_UNAVAILABLE, began) if unopened else (True, False)
            if unopened:
                if not self._gateways_down():
                    logger.warning("base market: order %s: a gateway could not open an episode; one is started at a "
                                   "time until one opens", self.order_id)
                self._fault_at = float(self.clock())
                self._hold_until = self._fault_at + GATEWAY_HOLD_S
            self._release(episode_id, counted=counted, spend=spend)
            if gen is not None:
                self._keep_unsettled(episode_id, Unsettled.of(gen, p))
                self.settle()
            return
        self._deliver(episode_id, p, s, record)

    def _refused(self, p: int, s: int, reason, began: float) -> tuple[bool, bool]:
        """An attempt of slot (p, s), started at ``began``, whose episode did not open: whether the attempt counts,
        and whether the slot is spent."""
        now = float(self.clock())
        self._last_refusal = {"reason": str(reason or "session_error"), "at": now}
        if reason is None or reason in PERMANENT_REFUSALS:
            return True, False
        seen = self._refusals.setdefault((p, s), [0, began, 0, now])
        seen[3] = now
        if reason == GATEWAY_UNAVAILABLE:
            seen[0] += self._opened_anywhere() > seen[1]     # none opened: the machines are down, not this task
        elif reason not in CAPACITY_REFUSALS:
            seen[0] += 1
        if reason == "task_unavailable":
            seen[2] += 1
        spend = seen[0] >= MAX_REFUSALS or now - float(seen[1]) >= REFUSED_SPEND_S
        return seen[2] >= UNAVAILABLE_COUNTED, spend

    def _unrecorded(self, episode_id: str, state: Unsettled) -> None:
        """Turns miners delivered for an episode that is not submitted: handed to the audit to judge and settle
        (saved there at once)."""
        if not state.turns:
            return
        audit = getattr(self.market, "audit", None)
        hook = getattr(audit, "on_unrecorded_turns", None)
        if hook is not None:
            hook(self.order_id, episode_id, self.unrecorded_item(episode_id, state))
            return
        logger.warning("base market: order %s episode %s not submitted; its delivered turns: %s", self.order_id,
                       episode_id, ", ".join(f"{t.job_id}@{t.miner}" for t in state.turns))

    def unrecorded_item(self, episode_id: str, gen: Unsettled) -> dict:
        """An unsubmitted episode for the audit (``audit_item``'s shape, no record): its last context, one span
        per turn found in it (its prompt and completion a prefix of that context); the other turns ``unplaced``."""
        tokens = [int(t) for t in gen.sequence]
        placed, unplaced = [], []
        for t in gen.turns:
            end = t.prompt_len + t.completion_len
            if t.context_sha and end <= len(tokens) and token_digest(tokens[:end]) == t.context_sha:
                placed.append(t)
            else:
                unplaced.append({"board_job": t.job_id, "miner": t.miner})
        adapter, draw, nonce = self.adapter, self.job.draw, self._nonce(gen.prompt)
        return {"job_id": self.job.job_id, "episode_id": episode_id, "slot": gen.slot, "tokens": tokens,
                "prompt_len": placed[0].prompt_len if placed else 0, "nonce": nonce, "draw": dict(draw),
                "temperature": float(draw["t"]), "adapter": adapter.sha256 if adapter is not None else None,
                "hotkey": self.open_session.hotkey, "received_at": float(self.clock()), "kind": self.job.kind,
                "spans": [{"start": t.prompt_len, "end": t.prompt_len + t.completion_len, "miner": t.miner,
                           "board_job": t.job_id, "draw_offset": int(t.draw_offset)} for t in placed],
                "unplaced": unplaced, "unrecorded": True,
                **({"images": list(gen.images), "image_pad": gen.image_pad} if gen.images else {})}

    def _record(self, episode_id: str, p: int, s: int, result, gen: MarketGenerate | None, nonce: str,
                adapter: Adapter | None) -> dict | None:
        """The episode's submission record, or None when it is not one to submit."""
        from reliquary.corpus.trajectory import GeneratedTurn, TrajectoryUnbuildable, build_trajectory

        final = (result.final or {}).get("body") or {}
        status, reason = final.get("status"), final.get("reason")
        closed = self.config.model_closed(status, reason) and status == "budget_exhausted"
        if result.error or not (status == "graded" or (closed and result.stop == "episode_closed")):
            logger.info("base market: order %s episode %s not submitted: %s", self.order_id, episode_id,
                        result.error or f"final {status} ({reason})")
            return None
        turns = list(gen.turns) if gen is not None else []
        if len(turns) != len(result.turns):
            logger.error("base market: order %s episode %s: %d turns played, %d turn jobs", self.order_id,
                         episode_id, len(result.turns), len(turns))
            return None
        final_diff = ""
        if not self.config.bridged:
            try:
                final_diff = (result.state or b"").decode("utf-8")
            except UnicodeDecodeError:
                logger.info("base market: order %s episode %s: the graded state is not UTF-8", self.order_id,
                            episode_id)
                return None
        try:
            built = build_trajectory([GeneratedTurn(tuple(t.prompt_ids), tuple(t.completion_ids), ())
                                      for t in result.turns], final_diff=final_diff, stop=str(result.stop),
                                     closed=closed, drawn=True)
        except TrajectoryUnbuildable as exc:
            logger.info("base market: order %s episode %s not submittable: %s", self.order_id, episode_id, exc)
            return None
        transcript = copy.deepcopy(result.transcript)
        token = transcript.get("token") if isinstance(transcript, dict) else None
        if isinstance(token, dict):
            token.pop("signature", None)        # a bearer secret: never written
        trajectory = replace(built, transcript=transcript).wire()
        draw = dict(self.job.draw)
        sha = adapter.sha256 if adapter is not None else None
        for wire, turn in zip(trajectory["turns"], turns):
            wire["market"] = {"job_id": turn.job_id, "miner": turn.miner, "nonce": nonce, "draw": draw,
                              "draw_offset": turn.draw_offset, "adapter_sha256": sha}
        trajectory["prompt_tokens"] = list(built.prompt_ids)
        sid = episode_sid(self.order_id, episode_id)
        images = ({"images": list(gen.images), "image_pad": gen.image_pad} if gen is not None and gen.images
                  else {})
        return {"schema": RECORD_SCHEMA_V2, "submission_id": sid, "job_id": self.job.job_id,
                "hotkey": self.open_session.hotkey, "cursor": s, "prompt_index": p, "rendered_prompt": "",
                "received_at": float(self.clock()), "token_count": sum(e - b for b, e in built.spans),
                "completions": [trajectory],
                "market": {"episode_id": episode_id, "index": s, "nonce": nonce, "draw": draw,
                           "adapter_sha256": sha, **images}}

    def _deliver(self, episode_id: str, p: int, s: int, record: dict) -> None:
        self._running.pop(episode_id, None)
        self._gens.pop(episode_id, None)
        self._restores.pop((p, s), None)
        self._stale.add(episode_id)
        sid = record["submission_id"]
        slot = self._slot(p, s)
        slot.status = DELIVERED
        self._consumed[p] = self._consumed.get(p, 0) + 1
        self._sids[sid] = (p, s, record["hotkey"])
        self._outbox[sid] = record
        audit = getattr(self.market, "audit", None)
        if audit is not None:            # before the save: a replay of the hand-off is deduplicated by sid
            self.hand_to_audit(audit, sid, record)

    async def flush(self) -> int:
        """The queued records written (``OrderSource.flush``), each then handed to the grader."""
        queued = list(self._outbox)
        written = await super().flush()
        if self.grader is not None:
            if self._grading is None or self._grading.done():
                self._grading = asyncio.create_task(self.grader.run())
            for sid in queued:
                if sid not in self._outbox:
                    self.grader.enqueue(sid)
        return written

    # ---- the audit ---------------------------------------------------------------------------------------------
    def audit_item(self, record: Mapping) -> dict:
        """One episode for the audit: its final tokens and one span per turn (absolute positions in ``tokens``)
        with that turn's board job, miner and draw offset."""
        trajectory = record["completions"][0]
        prompt = [int(t) for t in trajectory["prompt_tokens"]]
        n = len(prompt)
        m = record["market"]
        return {"job_id": self.job.job_id, "episode_id": m["episode_id"], "slot": int(record["cursor"]),
                "tokens": prompt + [int(t) for t in trajectory["tokens"]], "prompt_len": n,
                "nonce": m["nonce"], "draw": dict(m["draw"]), "temperature": float(m["draw"]["t"]),
                "adapter": m["adapter_sha256"], "hotkey": record["hotkey"],
                "received_at": float(record["received_at"]), "kind": self.job.kind,
                "spans": [{"start": n + int(t["start"]), "end": n + int(t["end"]), "miner": t["market"]["miner"],
                           "board_job": t["market"]["job_id"], "draw_offset": int(t["market"]["draw_offset"])}
                          for t in trajectory["turns"]],
                **({"images": list(m["images"]), "image_pad": m["image_pad"]} if m.get("images") else {})}

    def hand_to_audit(self, audit, sid: str, record: Mapping) -> None:
        deliver = getattr(audit, "deliver_episode", None)
        if deliver is None:              # an audit without episode items yet: the verdict waits for one
            logger.warning("base market: order %s episode %s: the audit takes no episodes yet", self.order_id,
                           sid[:12])
            return
        deliver(self.order_id, sid, self.audit_item(record))

    def reconcile_audit(self, audit) -> None:
        """After a restart: every episode awaiting its verdict whose record is still here, handed again (the
        coordinator ignores one it holds or decided)."""
        holds = getattr(audit, "holds", None)
        for sid in list(self._sids):
            if holds is not None and holds(sid):
                continue
            record = self.record(sid)
            if record is None:
                logger.error("base market audit: order %s episode submission %s awaits a verdict but has no record "
                             "here", self.order_id, sid[:12])
                continue
            self.hand_to_audit(audit, sid, record)

    # ---- verdicts and progress ---------------------------------------------------------------------------------
    def on_verdict(self, sid: str, passed: bool, *, charged: bool = True, refuse: Iterable[str] = ()) -> None:
        """A failed episode reopens its slot as a new episode; ``refuse``: the miners refused for its jobs (the
        failing turn's)."""
        found = self._sids.get(sid)
        super().on_verdict(sid, passed, charged=False)
        if found is not None and not passed and charged:
            self._slot(found[0], found[1]).refused |= set(refuse)

    def _slot_units(self, p: int) -> float:
        return float(self.config.max_total_tokens)

    # ---- state ---------------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {**super().snapshot(), "running": {e: [p, s] for e, (p, s) in self._running.items()},
                "unsettled": sorted(self._unsettled),
                "refusals": {f"{p}:{s}": list(v) for (p, s), v in self._refusals.items()},
                "restores": {f"{p}:{s}": n for (p, s), n in self._restores.items()}}

    def restore(self, doc: Mapping) -> None:
        """A running episode cannot resume: its slot is released for a new episode (uncounted, unless the slot was
        restored ``RESTORES_COUNTED`` times in a row) and its turns kept unsettled (``settle``)."""
        super().restore(doc)
        self._running, self._gens, self._unsettled = {}, {}, {}
        # ``v[3]`` is absent from a state saved before it was kept: its first refusal stands for its last.
        self._refusals = {tuple(int(x) for x in k.split(":")): [int(v[0]), float(v[1]), int(v[2]),
                                                                float(v[3] if len(v) > 3 else v[1])]
                          for k, v in (doc.get("refusals") or {}).items()}
        self._restores = {tuple(int(x) for x in k.split(":")): int(n) for k, n in (doc.get("restores") or {}).items()}
        for episode_id in doc.get("unsettled") or ():
            state = self._read_episode(episode_id)
            if state is not None:
                self._unsettled[episode_id] = state
        for episode_id, (p, s) in (doc.get("running") or {}).items():
            p, s = int(p), int(s)
            slot = self._slot(p, s)
            if slot.status == ISSUED:
                restores = self._restores[(p, s)] = self._restores.get((p, s), 0) + 1
                if restores < RESTORES_COUNTED:
                    slot.attempts = max(0, slot.attempts - 1)
                slot.status = SPENT if slot.attempts >= MAX_ATTEMPTS else TODO
            state = self._read_episode(episode_id)
            if state is not None:
                self._unsettled[episode_id] = state
        self._remove_unnamed_files()

    def _remove_unnamed_files(self) -> None:
        """Episode files of no unsettled episode (a removal a crash cut off): deleted."""
        where = getattr(self.market, "episode_dir", None)
        folder = None if where is None else where(self.order_id)
        if folder is None or not folder.is_dir():
            return
        for path in folder.iterdir():
            if path.stem not in self._unsettled:
                path.unlink(missing_ok=True)

    async def stop(self) -> None:
        """Cancel the running episodes (shutdown) and the grader. Each running episode's slot is released,
        uncounted, and its turns kept unsettled: handed to the audit now unless a miner still holds its turn job
        (then after the restart, once delivered)."""
        tasks = list(self._tasks.values()) + ([self._grading] if self._grading is not None else [])
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        for episode_id, (p, _s) in list(self._running.items()):
            gen = self._gens.get(episode_id)
            self._release(episode_id, counted=False)
            if gen is not None:
                self._keep_unsettled(episode_id, Unsettled.of(gen, p))
        self.settle()
        self._save()


__all__ = ["CAPACITY_REFUSALS", "EpisodeConfig", "EpisodeSource", "START_BATCH_S", "Unsettled", "episode_job_view", "episode_sid"]
