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
