"""Attacks on the RL session quota, the open queue, the capacity attribution, the allocation route and envs added
to the running run: each runs against the real ledger, quota, queue and issuer (fakes only for the fleet and the
machines)."""
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.sandbox.fleet import Placement  # noqa: E402
from reliquary.sandbox.rl_yield import held_seconds  # noqa: E402
from reliquary.sandbox.sessions import LAPSED, LIVE, SUBMITTED
from tests.unit.sandbox_fixtures import ADDRESS, MACHINE  # noqa: E402
from tests.unit.test_rl_engagements import POLICY  # noqa: E402
from tests.unit.test_rl_episode_wiring import _record  # noqa: E402

M = POLICY.pool_seeds // 2
POOL = POLICY.pool_seeds
WASTED_ROUNDS = -(-200 // POOL)                      # enough wasted precommits to fill a 200-session yield
# The split-invariance stack has its own pool of 32 seeds, independent of the fixture's:
P32 = 32
CAPACITY = 2_160                                     # N = 216, L = 64 (the production constants)


def sha(n):
    return f"{n:064x}"


def settle(ledger, book, quota, precommit, records, *, now, used=False, aborted=False):
    for record in records:
        book.add(record)
        ledger.note_opened(record)
        quota.opened(record)
    rows = [(r.session_id, r.state, r.closed_status, getattr(r, "fault", None), held_seconds(r, now))
            for r in book.of_precommit(precommit)]
    ledger.decide(precommit, rows, used=used, aborted=aborted, now=now)
    ledger.flush(now)


def abandoned(hotkey, precommit, n, *, now):
    return [_record(f"{hotkey}-{precommit[-6:]}-{seed}", sha=precommit, hotkey=hotkey, state=LAPSED, seed=seed,
                    issued_at=now - 7 * 3600, expires_at=now - 6 * 3600) for seed in range(n)]


def live(hotkey, precommit, n, *, now):
    return [_record(f"{hotkey}-live-{seed}", sha=precommit, hotkey=hotkey, state=LIVE, seed=seed,
                    issued_at=now - 60, expires_at=now + 600) for seed in range(n)]


def trained(ledger, book, quota, hotkey, rounds, *, first, now, pool_seeds):
    """``rounds`` precommits of ``hotkey`` whose groups were trained: every session useful."""
    for n in range(first, first + rounds):
        records = [_record(f"{hotkey}-t{n}-{seed}", sha=sha(n), hotkey=hotkey, state=SUBMITTED, seed=seed,
                           issued_at=now - 3600, expires_at=now - 3000) for seed in range(pool_seeds)]
        for record in records:
            record.closed_at = now - 30                     # held 3 570 s each: the weight is exact
        settle(ledger, book, quota, sha(n), records, now=now, used=True)


def want(quota, hotkey, n, first, *, now, pool_seeds):
    """``hotkey`` asks for ``n`` sessions now: its current demand (the allocation is recomputed after)."""
    for i in range(n):
        quota.refusal(hotkey, now, precommit_sha256=sha(first + i // pool_seeds), seed_index=i % pool_seeds)
    quota._alloc_key = None


def take(quota, hotkey, first, *, now, pool_seeds):
    """Open sessions one at a time (``pool_seeds`` per precommit) until the quota refuses; how many it holds."""
    held = 0
    quota._refresh_s = float("inf")                  # the allocation held still while it opens
    for n in range(first, first + 10_000):
        for seed in range(pool_seeds):
            if quota.admit_locked(hotkey, now, precommit_sha256=sha(n), seed_index=seed) is not None:
                return held
            quota.opened(_record(f"{hotkey}-l{n}-{seed}", sha=sha(n), hotkey=hotkey, state=LIVE, seed=seed,
                                 issued_at=now - 30, expires_at=now + 600))
            held += 1
    return held


def test_a_real_gateway_receipt_is_verified_by_the_fleet(tmp_path):
    """The pinned reliquary-sandbox verifies a receipt its gateway signs: a real signature, a real verifier."""
    from tests.unit.test_sandbox_fleet import make

    fleet, machine, _served, _clock = make(tmp_path)
    document = {"kind": "open_refusal", "machine_id": MACHINE, "key_id": machine.key_id, "session_id": "s-1",
                "token_sha256": "a" * 64, "reason": "no_free_resources", "at": int(fleet._clock())}
    receipt = {"document": document, "signature": machine.sign(attest.OPEN_REFUSAL_DOMAIN, document)}
    at = document["at"]
    record = _record("s-1", sha=sha(7), issued_at=at - 60, expires_at=at + 600)   # signed while the token was valid
    record.machine_id, record.token_sha256 = MACHINE, "a" * 64
    assert fleet.open_refusal_valid(receipt, record)
    edited = {**receipt, "document": {**document, "reason": "open_failed"}}     # the signature no longer covers it
    assert not fleet.open_refusal_valid(edited, record)
    record.token_sha256 = "b" * 64
    assert not fleet.open_refusal_valid(receipt, record)


# --- a capacity verdict needs others' saturation, sessions that ran and a group that could not form


# --- the reference miner's rule against the real quota, production regime, an idle fleet -----------------------


# --- the reference miner's rule against the real quota, under CONTENTION ---------------------------------------
# A fleet smaller than what the miners would run: every MAIN key's ceiling is above its weighted share. The quota and
# the miner's rule (``groups_to_run``) are the real ones; the ledger is a fixed snapshot (the standings do not move in
# an hour). A group that has not started sends one seed at a time until its first grant, then the rest at once
# (the reference miner); a refused seed is asked again every ``retry_s``.


CONTENDED = {"5B": (300.0, 40), "5C": (150.0, 40)}         # ceilings of 1 280 sessions each, far above any share
NEWCOMERS = {f"5N{n}": (None, 2) for n in range(3)}        # fresh keys at their member maximum (2 groups)


# --- the signed allocation route: replay, a foreign hotkey, the rate ---------------------------------------------


# --- the miner's manifest-digest refusal, on an env added to the running run -------------------------------------


# --- add-request integrity: a refused add leaves every byte of the run as it was ----------------------


# --- the automatic switch-off of an added env: its revision can never be pre-empted -------------------


# --- snapshots that may lack an added env: the optional set opens no other hole -------------------------


# --- set_active_envs: a restart never counts an inactive env's machines in the fleet ----------------


# --- capacity attribution by operator: another hotkey of the same operator is the same miner ------------


# --- the open queue's per-key share: a key-full refusal is the key's own overrun --------------------------------


# --- a graded session the miner withdraws keeps its machine's final for the capacity verdict --------------------


def test_a_withdrawal_never_makes_a_session_graded_that_was_not():
    from reliquary.sandbox.rl_yield import judged_status

    def record(closed_status, ended_status):
        return SimpleNamespace(closed_status=closed_status, ended_status=ended_status)

    assert judged_status(record("withdrawn", "graded")) == "graded"
    assert judged_status(record("withdrawn", "expired")) == "expired"
    assert judged_status(record("withdrawn", None)) == "withdrawn"          # no machine final (corpus, older records)
    assert judged_status(record("handed_back", "graded")) == "handed_back"  # every other status is kept
    assert judged_status(record("graded", "graded")) == "graded"
