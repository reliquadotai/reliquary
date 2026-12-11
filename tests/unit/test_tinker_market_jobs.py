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
