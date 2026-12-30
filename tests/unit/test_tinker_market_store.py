import asyncio

import pytest

from reliquary.tinker_market.jobs import DOWNTIME_GAP_S, GATEWAY_QUIET_S, Adapter, JobBoard, JobError, SampleJob
from reliquary.tinker_market.store import JobStore


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _job(job_id, n=2):
    return SampleJob(job_id=job_id, prompt_tokens=(1, 2, 3), num_samples=n, max_tokens=4, temperature=1.0,
                     stop=(7,), adapter=Adapter("a" * 64, "https://r2/a", 16), nonce="ab" * 16)


def _seqs(n=2):
    return [{"tokens": [5, 6], "logprobs": [-0.1, -0.2], "stop_reason": "stop"} for _ in range(n)]


def _board(path, clock, **kw):
    return JobBoard(vocab_size=100, lease_s=10, clock=clock, store=JobStore(path), **kw)


def test_jobs_leases_and_unread_results_outlive_a_restart(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock)
    for job_id in ("j1", "j2", "j3"):
        board.submit(_job(job_id))
    [leased] = board.lease("m1", max_jobs=1)
    board.lease("m2", max_jobs=1)
    board.submit_result("m2", "j2", _seqs())
    board.cancel("j3")

    again = _board(tmp_path / "jobs.sqlite3", clock)
    assert again.stats() == {"queued": 0, "leased": 1, "results_waiting": 1}
    job = again._jobs["j1"]
    assert (job.leased_by, job.lease_expires, job.adapter.rank, job.stop) == ("m1", leased["lease_expires"], 16, (7,))
    assert asyncio.run(again.result("j2", 0.1)).miner == "m2"
    assert asyncio.run(again.result("j3", 0.1)) == "cancelled"
    third = _board(tmp_path / "jobs.sqlite3", clock)
    assert third.stats()["results_waiting"] == 0           # read once, gone from disk too
    third.submit_result("m1", "j1", _seqs())               # the lease still holds after two restarts


def test_our_downtime_extends_the_open_leases_and_their_expiry_is_free(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock)
    board.note_alive()
    board.submit(_job("j1"))
    [lease] = board.lease("m1", max_jobs=1)
    gap = DOWNTIME_GAP_S + 100
    clock.t += gap
    again = _board(tmp_path / "jobs.sqlite3", clock)
    assert again.note_alive() == gap
    assert again._jobs["j1"].lease_expires == lease["lease_expires"] + gap
    clock.t = again._jobs["j1"].lease_expires + 1
    again.sweep()
    job = again._jobs["j1"]
    assert job.leased_by is None and "m1" not in job.refused_by and job.attempts == 0
    assert [j["job_id"] for j in again.lease("m1", max_jobs=1)] == ["j1"]   # offered to it again
    assert len(JobStore(tmp_path / "jobs.sqlite3").downtimes()) == 1


def test_a_short_pause_is_not_a_downtime_and_a_normal_expiry_still_refuses(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock)
    board.note_alive()
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1)
    clock.t += DOWNTIME_GAP_S / 2
    assert board.note_alive() == 0.0
    while clock.t <= board._jobs["j1"].lease_expires:   # up until the lease ends
        clock.t += DOWNTIME_GAP_S / 2
        assert board.note_alive() == 0.0
    board.sweep()
    assert "m1" in board._jobs["j1"].refused_by


def test_the_gateways_silence_is_an_outage(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock)
    assert not board.outage()                              # never heard: no outage
    board.note_gateway()
    clock.t += GATEWAY_QUIET_S - 1
    assert not board.outage()
    clock.t += 2
    assert board.outage()


# ---- routing commitments -----------------------------------------------------------------------------------------
from reliquary.moe.routing import RoutingShape  # noqa: E402
from reliquary.tinker_market.store import Commitment  # noqa: E402

SHAPE = RoutingShape(layers=2, top_k=2, experts=8)


def _committed(n=2):
    return [s | {"routing_sha256": f"{i:064x}"} for i, s in enumerate(_seqs(n))]


def test_the_commitment_outlives_the_result_read(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock, routing_shape=SHAPE)
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1)
    board.submit_result("m1", "j1", _committed())
    assert asyncio.run(board.result("j1", 0.1)).sequences[1]["routing_sha256"] == f"{1:064x}"
    again = _board(tmp_path / "jobs.sqlite3", clock, routing_shape=SHAPE)
    assert again.stats()["results_waiting"] == 0
    store = again._store
    assert store.commitment("j1", 1) == Commitment("m1", f"{1:064x}", 3, 2, clock.t)
    assert store.commitment("j1", 2) is None and store.commitment("j9", 0) is None


def test_a_plain_base_records_no_commitment(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock)
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1)
    board.submit_result("m1", "j1", _committed())
    assert board._store.commitment("j1", 0) is None


def test_commitments_follow_the_bases_retention(tmp_path):
    clock = Clock()
    board = _board(tmp_path / "jobs.sqlite3", clock, routing_shape=SHAPE, commitment_ttl_s=5000)
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1)
    board.submit_result("m1", "j1", _committed())
    clock.t += 4999
    board.sweep()
    assert board._store.commitment("j1", 0) is not None       # past the result's ttl, inside the base's retention
    clock.t += 2
    board.lease("m1", max_jobs=1)
    assert board._store.commitment("j1", 0) is not None and board.commitment("j1", 0) is None, \
        "past its time it is no use; the write waits, not one at every miner's call"
    clock.t += 10
    board.lease("m1", max_jobs=1)
    assert board._store.commitment("j1", 0) is None


def test_store_round_trips_new_fields_and_reads_old_rows(tmp_path):
    import json
    import sqlite3

    from reliquary.tinker_market.store import _job_body, _job_of

    job = _job("j1")
    job.order_id, job.job_class, job.episode_id, job.turn = "o1", "elastic", "e1", 3
    job.prev_miner, job.prev_context_len, job.units = "m0", 1234, 99.5
    back = _job_of("j1", _job_body(job), 1.0)
    assert (back.order_id, back.job_class, back.episode_id, back.turn, back.prev_miner, back.prev_context_len,
            back.units) == ("o1", "elastic", "e1", 3, "m0", 1234, 99.5)
    old = json.loads(_job_body(_job("j2")))
    for k in ("order_id", "job_class", "episode_id", "turn", "prev_miner", "prev_context_len", "units"):
        old.pop(k, None)
    legacy = _job_of("j2", json.dumps(old), 1.0)
    assert (legacy.order_id, legacy.job_class, legacy.turn, legacy.units) == ("", "pressed", 0, 0.0)


def test_a_gateway_reads_a_result_again_after_a_lost_reply(tmp_path):
    from reliquary.tinker_market.jobs import REREAD_S

    async def run():
        clock = Clock()
        board = _board(tmp_path / "jobs.sqlite3", clock)
        board.submit(_job("j1"))
        # The reply of a dropped long poll is lost: the retried one, waiting at the same time, gets the result too.
        polls = [asyncio.create_task(board.result("j1", 5, reread=True)) for _ in range(2)]
        await asyncio.sleep(0)
        board.lease("m1", max_jobs=1)
        board.submit_result("m1", "j1", _seqs())
        assert [(await p).miner for p in polls] == ["m1", "m1"]
        board.submit(_job("j1"))                               # a retried submit queues nothing
        assert board.stats() == {"queued": 0, "leased": 0, "results_waiting": 0}
        again = _board(tmp_path / "jobs.sqlite3", clock)       # and through a restart
        assert (await again.result("j1", 0.1, reread=True)).miner == "m1"
        clock.t += REREAD_S + 1
        again.sweep()
        with pytest.raises(JobError):
            await again.result("j1", 0.01, reread=True)
        assert _board(tmp_path / "jobs.sqlite3", clock).stats()["results_waiting"] == 0
    asyncio.run(run())
