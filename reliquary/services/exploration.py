"""Exploration pay (first scan only, 15 % of a training group, per-env 10 % cap) and its sampled audit.

Ledger and log methods write without committing; the caller wraps them in ``with db:``. The three
module functions at the bottom (``record_exploration``, ``apply_exploration_verdict``,
``finalize_exploration``) are the entry points a runtime should use: each is atomic on the
connection shared by the log and the ledger and keeps the first-scan table consistent with the money.

Rules a reader of the public log can rely on:

* An entitlement is one whole unit. Every entitlement of a (window, env) has the same nominal
  price; ``payable`` therefore returns integer counts and settlement multiplies.
* Probation: a group is forced to audit while its hotkey has fewer than ``new_hotkey_audit_groups``
  groups whose audit PASSED (same order, any window, any env, still entitled). Forfeited, unaudited
  and not-drawn groups never count, so a hotkey whose forced groups are never audited stays forced.
  Re-probation (R31): after an audit failure of ANY class the hotkey is in probation again until it has
  ``SERVICE_REPROBATION_PASSES`` passed audits concluded after its last failure (same counting rule); a
  hotkey whose deterministic ban expired therefore comes back in probation. Both are derived from the
  persisted rows and the audit log, so they survive a reopen.
* Graded sanction (R31): every failed audit forfeits the hotkey's entitlements of the window in every
  env not yet finalized (unchanged). A ``deterministic`` failure also bans; a ``statistical`` one does
  not, unless more than ``SERVICE_STATISTICAL_FAIL_MAX`` of the hotkey's last
  ``SERVICE_STATISTICAL_FAIL_WINDOW`` NON-FORCED concluded audits (drawn at the base rate, not forced by
  probation; the flag the draw used is copied into the audit log) failed statistically.
  ``AUDIT_FAILURE_CLASS_BY_STAGE`` maps the proof stage that rejected to the class; the batcher grades
  by the strongest failure (a second pass with the statistical gates off).
* Audit horizon (per hotkey): when a (window, env) is finalized, every group still waiting for its
  draw or for its audit becomes ``unaudited``. If a hotkey has at least one DRAWN group, not
  forfeited, left unaudited, every ``not_drawn`` group OF THAT HOTKEY in that (window, env) whose
  draw round is >= the smallest draw round among its drawn-unaudited groups becomes ``unaudited`` as
  well. Another hotkey's groups are never affected, and a forfeited group sets no horizon (its
  hotkey already lost the window). A group is paid without an audit only if every audit drawn for
  its own hotkey up to its round was actually performed. ``unaudited`` is unpaid and never
  sanctioned; nobody is banned by the horizon.
* Unaudited reason (R25): the ledger records why a row ended ``unaudited``. ``validator_lost`` (the
  validator lost the audit inputs or could not run audits) is unpaid and unsanctioned and sets NO
  horizon; only ``unaudited`` (audits could run, the drain bound was reached) does. The public event
  says ``unaudited`` for both.
* What the runtime owes: audits of hotkeys past probation run before audits of hotkeys still in
  probation, and at seal the queued audits are drained (bounded wait, and up to 2 drand rounds for
  pending draws) BEFORE ``finalize_exploration`` is called. The audit load is bounded by the cap.
* First scans: an entitlement that ends unpaid for any reason (refused at admission, forfeited by
  a failed audit, ``unaudited`` at finalize, horizon included, ``trained``, aborted window) gives its
  first scan back through ``RunObservationLog.release_first_scan``, the one place that decides what
  the prompt becomes: still scanned if a counting training observation of it exists in the run,
  else free, so it can be paid to a later observation. A prompt with a training observation is
  scanned: an exploration observation of it is refused ``already_scanned``.
* Trained in the same window (R17): at finalize of a (window, env), every entitlement still
  ``reserved`` whose prompt has a training-lane observation recorded in that window (any hotkey,
  before or after) becomes ``trained``: unpaid, never sanctioned, no ban, no probation lost. R17
  voids the PAY only, never the audit: a drawn row on a trained prompt stays in the audit queue,
  can still fail (ban and forfeit, as any failure), and if it is left unaudited it sets its
  hotkey's audit horizon like any other drawn unaudited row. Training a prompt is no way out of
  an audit.
* Once a (window, env) is finalized its rows never change: no reservation, no draw, no forfeit, no
  release. A failed audit that arrives late bans once (only for a group that was drawn) and forfeits
  the hotkey's entitlements in the envs of that window not yet finalized (R3). Two transitions
  are allowed after finalize, both only towards unpaid: ``aborted=True`` (an aborted window pays no
  exploration: every row still ``reserved`` becomes ``unpaid``) and R17 for a training observation
  recorded after the env was finalized (``trained``). Each gives its first scan back.
* Probation cap: a hotkey still in probation holds at most ``PROBATION_PENDING_LIMIT`` reserved rows
  whose audit has not passed per WINDOW, all envs together; beyond that it is refused
  (``probation_limit``).
* Audit draw (R18): keyed with the secret run salt, so a miner cannot tell which of its rows are
  drawn (``audit_selected``).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import logging


if TYPE_CHECKING:  # pragma: no cover
    pass

AUDIT_DRAW_ROUND_OFFSET = 2
_AUDIT_DOMAIN = b"reliquary-exploration-audit/v2"
_EPS = 1e-12

STATUS_PENDING = "exploration_pending"
STATUS_UNPAID = "exploration_unpaid"
STATUS_FORFEITED = "exploration_forfeited"
# Why a row ended ``unaudited`` (R25). The ledger keeps the difference; the public event says ``unaudited``
# for both. ``validator_lost``: the validator lost the audit inputs or could not run audits (restart,
# recovery, plan unavailable, checkpoint swapped): unpaid, unsanctioned, NO horizon. ``unaudited``: audits
# could run and the drain bound was reached: unpaid, unsanctioned, and the R15 horizon applies.
UNAUDITED_HORIZON = "unaudited"
UNAUDITED_VALIDATOR_LOST = "validator_lost"
UNAUDITED_REASONS = (UNAUDITED_HORIZON, UNAUDITED_VALIDATOR_LOST)
REFUSAL_REASONS = ("already_scanned", "banned", "finalized", "zero_price", "probation_limit", "cap")
# A refusal that is about the hotkey's or the env's room, not about the group: when the same submission
# comes back and room exists it is a new attempt (never a replay of the stale refusal).
RETRYABLE_REFUSALS = ("cap", "probation_limit")
MAX_AMOUNT = 1e12  # a pool, price or cap above this is not money; it also keeps every product finite

logger = logging.getLogger(__name__)

# Graded audit sanction (R31). THE table: proof stage that rejected an exploration audit -> failure class.
# ``deterministic``: forgery evidence that an honest miner cannot produce (24 h ban + window forfeit).
# ``statistical``: a threshold check an honest miner can fail by bad luck (window forfeit + re-probation;
# ban only on recidivism). A stage not listed here is ``statistical`` (the lenient class), logged at warning.
# ``forced_seed`` carries its scope: the hard CDF mismatch is deterministic, the agreement floors are not.
# ``service_contract`` / ``service_proof_capability`` / ``episode_replay_binding`` never reach it (inconclusive:
# no verdict), nor does ``service_length`` (an audit raises it: the row's horizon, no verdict). The batcher
# grades by the STRONGEST failure: a statistical rejection is re-proven with the statistical gates off.
AUDIT_FAILURE_DETERMINISTIC = "deterministic"
AUDIT_FAILURE_STATISTICAL = "statistical"
AUDIT_FAILURE_CLASSES = (AUDIT_FAILURE_DETERMINISTIC, AUDIT_FAILURE_STATISTICAL)
AUDIT_FAILURE_CLASS_BY_STAGE = {
    "grail": AUDIT_FAILURE_DETERMINISTIC,                         # proof sketch mismatch
    "toploc": AUDIT_FAILURE_DETERMINISTIC,                        # TOPLOC proof mismatch
    "termination": AUDIT_FAILURE_DETERMINISTIC,                   # EOS padding / forced terminal pick mismatch
    "forged_termination": AUDIT_FAILURE_DETERMINISTIC,            # R26: proof-found cap where admission saw EOS
    "force_span": AUDIT_FAILURE_DETERMINISTIC,                    # BFT force span not byte-exact
    "service_seed_coverage": AUDIT_FAILURE_DETERMINISTIC,         # seed positions differ from sampled positions
    "token_authenticity": AUDIT_FAILURE_DETERMINISTIC,            # token authenticity
    "all_token_authenticity": AUDIT_FAILURE_DETERMINISTIC,        # token authenticity over every token
    "forced_seed/cdf_hard_mismatch": AUDIT_FAILURE_DETERMINISTIC, # forced-seed hard CDF mismatch
    "forced_seed/group": AUDIT_FAILURE_STATISTICAL,               # forced-seed agreement below the group floor
    "forced_seed/rollout": AUDIT_FAILURE_STATISTICAL,             # forced-seed agreement below the rollout floor
    "forced_seed": AUDIT_FAILURE_STATISTICAL,                     # forced-seed without a scope
    "logprob": AUDIT_FAILURE_STATISTICAL,                         # logprob deviation threshold
    "distribution": AUDIT_FAILURE_STATISTICAL,                    # token distribution threshold
    "boxed_answer": AUDIT_FAILURE_STATISTICAL,                    # boxed-answer probability threshold
    "code_semantic_auth": AUDIT_FAILURE_STATISTICAL,              # semantic token heuristic (positive reward)
}
# ``episode_replay_binding`` (replay spans missing: admission-side state, not proof evidence) is no verdict
# at all: the batcher treats it as inconclusive (validator_lost: no forfeit, no sanction).


def training_group_price(pool: float, *, picks_target: int, batch_slots: int) -> float:
    if picks_target < 1 or batch_slots < 1:
        raise ValueError("training slots must be positive")
    return float(pool) / (picks_target * batch_slots)


def exploration_price(pool: float, *, picks_target: int, batch_slots: int, price_bps: int) -> float:
    return training_group_price(pool, picks_target=picks_target, batch_slots=batch_slots) * price_bps / 10000


def exploration_cap(pool: float, *, cap_bps: int) -> float:
    return float(pool) * cap_bps / 10000


def exploration_within_cap(count: int, *, price: float, cap: float) -> bool:
    """THE cap test: ``count`` whole entitlements at the nominal ``price`` fit under ``cap``.

    The ledger (at reservation) and settlement (settle and validate) all call this with the values
    of ``exploration_price`` / ``exploration_cap``, so what the ledger admits always validates.
    """
    return count * price <= cap + _EPS


def finite_amount(value, bound: float = MAX_AMOUNT) -> bool:
    """True for an int/float in ``[0, bound]``. Never raises: a 400-digit int is just "too big"
    (``math.isfinite`` raises OverflowError on it)."""
    if type(value) is int:
        return 0 <= value <= bound
    return type(value) is float and math.isfinite(value) and 0 <= value <= bound
