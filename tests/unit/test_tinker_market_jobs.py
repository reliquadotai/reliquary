import asyncio

import pytest

from reliquary.tinker_market.jobs import Adapter, JobBoard, JobError, SampleJob


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _job(job_id="j1", adapter="a" * 64, n=2, nonce="ab" * 16, temperature=1.0):
    return SampleJob(job_id=job_id, prompt_tokens=(1, 2, 3), num_samples=n, max_tokens=4, temperature=temperature,
                     stop=(), adapter=None if adapter is None else Adapter(adapter, f"https://r2/{adapter}"),
                     nonce=nonce)


def _seqs(n=2, tokens=(5, 6)):
    return [{"tokens": list(tokens), "logprobs": [-0.1] * len(tokens), "stop_reason": "stop"} for _ in range(n)]


def _board(**kw):
    clock = Clock()
    return JobBoard(vocab_size=100, lease_s=10, clock=clock, **kw), clock


def test_a_job_round_trip():
    async def run():
        board, _ = _board()
        board.submit(_job())
        [lease] = board.lease("m1", max_jobs=4)
        assert lease["job_id"] == "j1" and lease["nonce"] == "ab" * 16 and lease["prompt_tokens"] == [1, 2, 3]
        board.submit_result("m1", "j1", _seqs())
        result = await board.result("j1", timeout_s=1)
        assert result.miner == "m1" and result.sequences[0]["tokens"] == [5, 6]
        assert board.stats() == {"queued": 0, "leased": 0, "results_waiting": 0}
    asyncio.run(run())


def test_the_gateway_wait_wakes_on_the_result():
    async def run():
        board, _ = _board()
        board.submit(_job())
        waiting = asyncio.create_task(board.result("j1", timeout_s=5))
        await asyncio.sleep(0)
        board.lease("m1", max_jobs=1)
        board.submit_result("m1", "j1", _seqs())
        assert (await waiting).miner == "m1"
    asyncio.run(run())


def test_jobs_on_held_adapters_come_first():
    board, clock = _board()
    board.submit(_job("old", adapter="b" * 64))
    clock.t += 1
    board.submit(_job("warm", adapter="c" * 64))
    leases = board.lease("m1", max_jobs=1, adapters_held=["c" * 64])
    assert [l["job_id"] for l in leases] == ["warm"]
    assert [l["job_id"] for l in board.lease("m2", max_jobs=5)] == ["old"]


def test_an_expired_lease_goes_to_another_miner_with_the_same_nonce():
    board, clock = _board()
    board.submit(_job())
    first = board.lease("m1", max_jobs=1)[0]
    clock.t += 11
    assert board.lease("m1", max_jobs=1) == [], "the miner that let it expire does not get it back"
    second = board.lease("m2", max_jobs=1)[0]
    assert second["nonce"] == first["nonce"]
    with pytest.raises(JobError, match="no such lease"):
        board.submit_result("m1", "j1", _seqs())


def test_a_job_nobody_completes_fails():
    async def run():
        board, clock = _board(max_attempts=2)
        board.submit(_job())
        for miner in ("m1", "m2"):
            board.lease(miner, max_jobs=1)
            clock.t += 11
        board.sweep()
        assert await board.result("j1", timeout_s=0.1) == "no miner completed the job"
    asyncio.run(run())


@pytest.mark.parametrize("seqs, match", [
    (_seqs(n=1), "sequences expected"),
    (_seqs(tokens=(5, 6, 7, 8, 9)), "max_tokens"),
    (_seqs(tokens=(5, 100)), "vocabulary"),
    ([{"tokens": [5], "logprobs": [], "stop_reason": "stop"}] * 2, "one logprob"),
    ([{"tokens": [5], "logprobs": [0.0], "stop_reason": "eos"}] * 2, "stop_reason"),
])
def test_malformed_submissions_are_refused_and_the_lease_kept(seqs, match):
    board, _ = _board()
    board.submit(_job())
    board.lease("m1", max_jobs=1)
    with pytest.raises(JobError, match=match):
        board.submit_result("m1", "j1", seqs)
    board.submit_result("m1", "j1", _seqs())


def test_a_late_submission_is_refused():
    board, clock = _board()
    board.submit(_job())
    board.lease("m1", max_jobs=1)
    clock.t += 11
    with pytest.raises(JobError, match="expired"):
        board.submit_result("m1", "j1", _seqs())


@pytest.mark.parametrize("job, match", [
    (_job(nonce="XYZ"), "nonce"), (_job(n=0), "num_samples"), (_job(temperature=0.0), "temperature")])
def test_bad_jobs_are_refused(job, match):
    board, _ = _board()
    with pytest.raises(JobError, match=match):
        board.submit(job)


def test_cancel_settles_the_wait():
    async def run():
        board, _ = _board()
        board.submit(_job())
        board.cancel("j1")
        assert await board.result("j1", timeout_s=1) == "cancelled"
        assert board.lease("m1", max_jobs=1) == []
    asyncio.run(run())


def test_a_long_generation_gets_a_longer_lease():
    from dataclasses import replace

    from reliquary.tinker_market.jobs import LEASE_TOKENS_PER_S

    board, clock = _board()
    board.submit(replace(_job("short"), max_tokens=4))
    board.submit(replace(_job("long"), max_tokens=8192))
    leases = {j["job_id"]: j["lease_expires"] for j in board.lease("m", max_jobs=2)}
    assert leases["long"] - leases["short"] == pytest.approx((8192 - 4) / LEASE_TOKENS_PER_S)


def test_a_lease_holds_one_batch_of_sequences_whatever_max_jobs_asks():
    from dataclasses import replace

    from reliquary.tinker_market.jobs import LEASE_MAX_SAMPLES

    board, _ = _board()
    for i in range(40):
        board.submit(replace(_job(f"j{i}"), num_samples=16))
    first = board.lease("m", max_jobs=32)
    assert len(first) == LEASE_MAX_SAMPLES // 16
    assert [j["job_id"] for j in first] == [f"j{i}" for i in range(LEASE_MAX_SAMPLES // 16)]   # oldest first
    assert len(board.lease("m2", max_jobs=32)) == LEASE_MAX_SAMPLES // 16


# ---- routing commitments on a replay base ------------------------------------------------------------------------
import numpy as np  # noqa: E402

from reliquary.moe.routing import (RoutingShape, canonical_routing, encode_routing, routing_rows,  # noqa: E402
                                   routing_sha256)

SHAPE = RoutingShape(layers=2, top_k=2, experts=8)


def _routed(prompt_len=3, completion_len=2, seed=0):
    rows = routing_rows(prompt_len, completion_len)
    rng = np.random.default_rng(seed)
    routed = np.stack([np.stack([rng.choice(SHAPE.experts, SHAPE.top_k, replace=False)
                                 for _ in range(SHAPE.layers)]) for _ in range(rows)])
    return canonical_routing(routed, SHAPE, rows)


def _routed_seqs(n=2, *, upload=False, canonical=None):
    out = []
    for i, seq in enumerate(_seqs(n)):
        canon = canonical if canonical is not None else _routed(seed=i)
        seq["routing_sha256"] = routing_sha256(canon)
        if upload:
            seq["routing"] = encode_routing(canon)
        out.append(seq)
    return out


def _replay_job(mode=None, **kw):
    job = _job(**kw)
    job.routing_mode = mode
    return job


def test_a_replay_base_refuses_a_sequence_without_commitment():
    board, _ = _board(routing_shape=SHAPE)
    board.submit(_replay_job())
    [lease] = board.lease("m1", max_jobs=1)
    assert lease["routing"] == "commit"
    with pytest.raises(JobError, match="routing_sha256"):
        board.submit_result("m1", "j1", _seqs())
    with pytest.raises(JobError, match="routing_sha256"):
        board.submit_result("m1", "j1", [s | {"routing_sha256": "AB" * 32} for s in _seqs()])
    result = board.submit_result("m1", "j1", _routed_seqs())
    assert [s["routing_sha256"] for s in result.sequences] == [routing_sha256(_routed(seed=i)) for i in range(2)]
    assert all("routing" not in s for s in result.sequences)


def test_an_upload_job_refuses_routing_that_does_not_match_its_commitment():
    board, _ = _board(routing_shape=SHAPE)
    board.submit(_replay_job("upload"))
    [lease] = board.lease("m1", max_jobs=1)
    assert lease["routing"] == "upload"
    with pytest.raises(JobError, match="routing"):
        board.submit_result("m1", "j1", _routed_seqs())                     # no routing on an upload job
    bad = _routed_seqs(upload=True)
    bad[1]["routing"] = bad[0]["routing"]
    with pytest.raises(JobError, match="commitment"):
        board.submit_result("m1", "j1", bad)
    result = board.submit_result("m1", "j1", _routed_seqs(upload=True))
    assert result.sequences[0]["routing"] == encode_routing(_routed(seed=0))


def test_an_upload_job_refuses_routing_with_the_wrong_row_count():
    board, _ = _board(routing_shape=SHAPE)
    board.submit(_replay_job("upload"))
    board.lease("m1", max_jobs=1)
    short = _routed(completion_len=1)                                        # one row short of 3 + 2 - 1
    with pytest.raises(JobError, match="rows"):
        board.submit_result("m1", "j1", _routed_seqs(upload=True, canonical=short))


def test_a_plain_base_ignores_routing_fields():
    board, _ = _board()
    job = _replay_job("upload")
    board.submit(job)
    assert job.routing_mode is None
    [lease] = board.lease("m1", max_jobs=1)
    assert "routing" not in lease
    result = board.submit_result("m1", "j1", _seqs())
    assert result.sequences == _seqs()
    board.submit(_job("j2"))
    board.lease("m1", max_jobs=1)
    extra = [s | {"routing_sha256": "zz", "routing": "??"} for s in _seqs()]
    assert board.submit_result("m1", "j2", extra).sequences == _seqs()


def test_a_replay_job_takes_only_commit_or_upload():
    board, _ = _board(routing_shape=SHAPE)
    with pytest.raises(JobError, match="routing"):
        board.submit(_replay_job("reveal"))


# ---- LoRA market phase 1: classes, orders, free-space leasing, liveness ----------------------------------------

def _sized(job_id, prompt_len, max_tokens, n=1):
    return SampleJob(job_id=job_id, prompt_tokens=tuple(range(1, prompt_len + 1)), num_samples=n,
                     max_tokens=max_tokens, temperature=1.0, stop=(), adapter=None, nonce="ab" * 16)


def test_lease_fits_free_tokens():
    board, _ = _board()
    board.submit(_sized("big", 20, 10_000))        # 10 020
    board.submit(_sized("huge", 20, 30_000))       # 30 020
    board.submit(_sized("small", 20, 5_000))       # 5 020
    got = [j["job_id"] for j in board.lease("m1", max_jobs=8, free_tokens=16_000)]
    assert got == ["big", "small"]


def test_lease_skips_jobs_over_max_context():
    board, _ = _board()
    board.submit(_sized("long", 20, 9_000))
    board.submit(_sized("short", 20, 1_000))
    assert [j["job_id"] for j in board.lease("m1", max_jobs=8, max_context=4_096)] == ["short"]


def test_old_lease_call_keeps_max_samples_rule():
    board, _ = _board()
    for i in range(3):
        board.submit(_job(f"j{i}", n=128))
    assert len(board.lease("m1", max_jobs=8)) == 2


def test_free_tokens_lifts_the_max_samples_rule():
    board, _ = _board()
    for i in range(3):
        board.submit(_job(f"j{i}", n=128))
    assert len(board.lease("m1", max_jobs=8, free_tokens=10_000_000)) == 3


def test_silent_miner_leases_requeue_after_60s():
    board, clock = _board()
    board.lease_s = 10_000
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1, free_tokens=100_000)
    clock.t += 59
    board.sweep()
    assert board.stats()["leased"] == 1
    clock.t += 2
    board.sweep()
    assert board.stats() == {"queued": 1, "leased": 0, "results_waiting": 0}
    assert board.lease("m1", max_jobs=1, free_tokens=100_000) == []      # refused to it from now on
    assert board.lease("m2", max_jobs=1, free_tokens=100_000)[0]["job_id"] == "j1"


def test_a_silent_miner_lease_requeues_on_the_first_sweep_at_an_epoch_clock():
    """At an epoch clock a sub-ULP nudge is lost: the sweep that finds the miner down must still requeue."""
    board, clock = _board()
    clock.t = 1_797_648_630.5210376
    board.lease_s = 10_000
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1, free_tokens=100_000)
    clock.t += 61
    board.sweep()
    assert board.stats() == {"queued": 1, "leased": 0, "results_waiting": 0}


def test_contact_keeps_a_busy_miner_alive():
    board, clock = _board()
    board.lease_s = 10_000
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1, free_tokens=100_000)
    for _ in range(5):
        clock.t += 30
        board.note_contact("m1")
    board.sweep()
    assert board.stats()["leased"] == 1


def test_old_miner_without_heartbeat_keeps_per_lease_expiry():
    board, clock = _board()
    board.lease_s = 10_000
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1)
    clock.t += 120
    board.sweep()
    assert board.stats()["leased"] == 1


def test_silence_during_our_downtime_is_free():
    board, clock = _board()
    board.lease_s = 10_000
    board.note_alive()
    board.submit(_job("j1"))
    board.lease("m1", max_jobs=1, free_tokens=100_000)
    clock.t += 300                                   # the market itself was down
    board.note_alive()
    clock.t += 30
    board.sweep()
    assert board.stats()["leased"] == 1


def test_submit_rejects_unknown_class():
    board, _ = _board()
    job = _job()
    job.job_class = "urgent"
    with pytest.raises(JobError, match="class"):
        board.submit(job)


def test_board_sets_expected_units_from_its_factor_table():
    from reliquary.models.spec import MarketFactors

    board, _ = _board(factors=MarketFactors((8192,), (1.0, 2.0), 0.1))
    board.submit(_sized("j1", 100, 1000, n=2))
    [lease] = board.lease("m1", max_jobs=1, free_tokens=100_000)
    assert board.job("j1").units == 2 * 1000 + 100 * 0.1


def test_lease_view_carries_order_and_class():
    board, _ = _board()
    job = _job()
    job.order_id, job.job_class, job.episode_id, job.turn = "o1", "elastic", "e1", 2
    board.submit(job)
    [lease] = board.lease("m1", max_jobs=1)
    assert (lease["order_id"], lease["job_class"], lease["episode_id"], lease["turn"]) == ("o1", "elastic", "e1", 2)


def test_rank_hook_orders_the_free_jobs():
    calls = []

    def rank(free, miner, held, free_tokens):
        calls.append((miner, free_tokens))
        return sorted(free, key=lambda j: j.job_id, reverse=True)

    board, _ = _board(rank=rank)
    board.submit(_job("a"))
    board.submit(_job("b"))
    assert [j["job_id"] for j in board.lease("m1", max_jobs=2, free_tokens=1000)] == ["b", "a"]
    assert calls == [("m1", 1000)]


_DRAW = {"kind": "inverse_cdf", "t": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.0}


def test_job_draw_round_trips_store_and_lease_view(tmp_path):
    from reliquary.tinker_market.store import JobStore

    path = tmp_path / "jobs.sqlite3"
    board = JobBoard(vocab_size=100, lease_s=10, store=JobStore(path))
    job = _job()
    job.draw, job.draw_offset = dict(_DRAW), 7
    board.submit(job)
    again = JobBoard(vocab_size=100, lease_s=10, store=JobStore(path))
    [lease] = again.lease("m1", max_jobs=1)
    assert lease["draw"] == _DRAW and lease["draw_offset"] == 7
    plain = _job("j2")
    assert "draw" not in plain.lease_view() and "draw_offset" not in plain.lease_view()


def test_submit_refuses_inverse_cdf_with_min_p():
    board, _ = _board()
    job = _job()
    job.draw = {**_DRAW, "min_p": 0.1}
    with pytest.raises(JobError, match="min_p"):
        board.submit(job)
    job = _job("j2")
    job.draw = {**_DRAW, "kind": "greedy"}
    with pytest.raises(JobError, match="draw"):
        board.submit(job)


def test_job_rollout_start_round_trips_store_and_lease_view(tmp_path):
    from reliquary.tinker_market.store import JobStore

    path = tmp_path / "jobs.sqlite3"
    board = JobBoard(vocab_size=100, lease_s=10, store=JobStore(path))
    job = _job()
    job.rollout_start = 3
    board.submit(job)
    [lease] = JobBoard(vocab_size=100, lease_s=10, store=JobStore(path)).lease("m1", max_jobs=1)
    assert lease["rollout_start"] == 3
    assert "rollout_start" not in _job("j2").lease_view()


def test_free_tokens_counts_the_expected_length_once_lengths_are_known():
    from reliquary.tinker_market.jobs import EXPECTED_MIN_SEEN

    board, _ = _board()
    board.submit(_sized("held", 5, 10))
    board.lease("m1", max_jobs=1, free_tokens=100_000)      # not idle: its space is checked
    board.submit(_sized("early", 20, 500, 2))
    assert board.lease("m1", max_jobs=1, free_tokens=900) == [], "nothing known: max_tokens"
    board.cancel("early")
    for i in range(EXPECTED_MIN_SEEN):                      # every sequence stops at 50 of 500
        board.submit(_sized(f"d{i}", 20, 500, 2))
        board.lease("m2", max_jobs=1, free_tokens=100_000)
        board.submit_result("m2", f"d{i}", _seqs(2, tokens=(7,) * 50))
    board.submit(_sized("first", 20, 500, 2))
    assert board.expected_tokens(board.job("first")) == 50
    assert [j["job_id"] for j in board.lease("m1", max_jobs=1, free_tokens=900)] == ["first"]
    assert board.job("first").lease_expires - board.job("first").leased_at >= 500 / 8.0, \
        "the lease keeps max_tokens' time"


def _deliver_lengths(board, order, lengths, *, max_tokens=100):
    for i, n in enumerate(lengths):
        job = _sized(f"{order}{i}", 5, max_tokens)
        job.order_id = order
        board.submit(job)
        board.lease("m1", max_jobs=1, free_tokens=100_000)
        board.submit_result("m1", job.job_id, _seqs(1, tokens=(7,) * n))


def _of(board, order, job_id="next", *, max_tokens=1_000, samples=1, job_class="pressed"):
    job = _sized(job_id, 5, max_tokens, samples)
    job.order_id, job.job_class = order, job_class
    board.submit(job)
    return job


def test_an_expected_length_comes_from_the_orders_own_deliveries():
    from reliquary.tinker_market.jobs import EXPECTED_MIN_SEEN

    board, _ = _board()
    _deliver_lengths(board, "short", [5] * EXPECTED_MIN_SEEN)
    assert board.expected_tokens(_of(board, "short", "a")) == 50
    assert board.expected_tokens(_of(board, "long", "b")) == 1_000, "another order's lengths say nothing about it"


def test_the_expected_length_covers_most_sequences():
    board, _ = _board()
    _deliver_lengths(board, "o", [10] * 60 + [30] * 40)     # the mean is 18 %, the quantile 30 %
    assert board.expected_tokens(_of(board, "o")) == 300


def test_a_few_long_sequences_raise_the_expected_length():
    board, _ = _board()
    _deliver_lengths(board, "o", [25] * 80 + [100] * 20)    # the quantile is 25 %, the mean 40 %
    assert board.expected_tokens(_of(board, "o")) == 400


def test_one_sequence_and_the_base_task_need_the_room_of_max_tokens():
    from reliquary.tinker_market.jobs import EXPECTED_MIN_SEEN

    board, _ = _board()
    board.submit(_sized("held", 5, 10))
    board.lease("m1", max_jobs=1, free_tokens=100_000)      # not idle: its space is checked
    for order in ("base", "client"):
        _deliver_lengths(board, order, [5] * EXPECTED_MIN_SEEN)
    _of(board, "base", "b", max_tokens=500, samples=2, job_class="background")
    _of(board, "client", "one")
    assert board.lease("m1", max_jobs=1, free_tokens=900) == [], "at max_tokens, whatever the lengths"
    _of(board, "client", "two", max_tokens=500, samples=2)
    assert [j["job_id"] for j in board.lease("m1", max_jobs=1, free_tokens=900)] == ["two"]
