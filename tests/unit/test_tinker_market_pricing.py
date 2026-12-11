import pytest

from reliquary.corpus import token_auction as ta
from reliquary.tinker_market.jobs import GATEWAY_QUIET_S, JobBoard, SampleJob
from reliquary.tinker_market.ledger import TinkerLedger
from reliquary.tinker_market.pricing import TinkerPricing, build_pricing

EMISSION = 100.0                       # alpha per period: 1 alpha/Mtok = 1e-8 pool share per token
CEILING_ALPHA = 2.0


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _params():
    from reliquary.validator import corpus_periods as cp

    return cp.price_params(CEILING_ALPHA, EMISSION, 0) | {"pricing": "auction"}


def _job(i, n=4):
    return SampleJob(job_id=f"j{i}", prompt_tokens=(1, 2), num_samples=n, max_tokens=8, temperature=1.0, stop=(),
                     adapter=None, nonce="ab" * 16)


def _seqs(n=4, tokens=5):
    return [{"tokens": list(range(tokens)), "logprobs": [-0.1] * tokens, "stop_reason": "stop"} for _ in range(n)]


def _market(tmp_path, mode, clock=None):
    clock = clock or Clock()
    board = JobBoard(vocab_size=100, lease_s=60, clock=clock)
    pricing = build_pricing(_params(), model_id="Qwen/Qwen3.5-9B", task_id="order-tinker-x", state_dir=tmp_path,
                            demand=board.demand, holdings=board.holdings, mode=mode, clock=clock)
    board.pricing = pricing
    return board, pricing, clock


def test_the_declared_auction_is_built_in_every_mode_but_off(tmp_path):
    board = JobBoard(vocab_size=100)
    common = dict(model_id="m", task_id="t", state_dir=tmp_path, demand=board.demand, holdings=board.holdings)
    assert build_pricing(_params(), mode="off", **common) is None
    assert build_pricing({"cap": 0.1}, mode="on", **common) is None          # no pricing declared
    assert isinstance(build_pricing(_params(), mode="shadow", **common), TinkerPricing)


def test_a_hotkey_without_an_offer_is_served_at_the_ceiling(tmp_path):
    board, pricing, _ = _market(tmp_path, "on")
    for i in range(3):
        board.submit(_job(i))
    leased = board.lease("5Old", max_jobs=3)
    assert len(leased) == 3
    assert all(board._jobs[j["job_id"]].price == pytest.approx(pricing.ceiling) for j in leased)


def test_applied_the_cheapest_offers_get_the_jobs_up_to_their_capacity(tmp_path):
    board, pricing, _ = _market(tmp_path, "on")
    for i in range(6):
        board.submit(_job(i))
    assert pricing.auction.post_ask("5Cheap", 0.5, capacity=2) is None
    assert pricing.auction.post_ask("5Dear", 1.5, capacity=10) is None
    cheap = board.lease("5Cheap", max_jobs=10)
    assert len(cheap) == 2                                                   # its capacity
    assert board._jobs[cheap[0]["job_id"]].price >= pricing.auction.params.share_of(0.5)
    dear = board.lease("5Dear", max_jobs=10)
    assert len(dear) == 4                                                    # the rest of the demand
    assert board.lease("5Cheap", max_jobs=10) == []                          # nothing more for it now


def test_in_shadow_every_offer_is_served_at_the_ceiling_and_nothing_is_charged(tmp_path):
    board, pricing, clock = _market(tmp_path, "shadow")
    for i in range(4):
        board.submit(_job(i))
    pricing.auction.post_ask("5Cheap", 0.5, capacity=1)
    leased = board.lease("5Cheap", max_jobs=4)
    assert len(leased) == 4                                                  # past its capacity: not applied
    assert all(board._jobs[j["job_id"]].price == pytest.approx(pricing.ceiling) for j in leased)
    clock.t += 10_000
    board.sweep()
    assert pricing.auction.debt_alpha("5Cheap") == 0.0


def test_applied_a_lapse_charges_its_holder_but_not_during_our_outage(tmp_path):
    board, pricing, clock = _market(tmp_path, "on")
    pricing.auction.post_ask("5Late", 1.0, capacity=4)
    board.submit(_job(0))
    board.note_gateway()
    board.lease("5Late", max_jobs=1)
    clock.t += GATEWAY_QUIET_S + 10_000                                      # the gateway quiet meanwhile
    board.sweep()
    assert pricing.auction.debt_alpha("5Late") == 0.0
    board.submit(_job(1))
    board.note_gateway()
    board.lease("5Late", max_jobs=1)
    clock.t += 3600
    board.note_gateway()
    board.sweep()
    assert pricing.auction.debt_alpha("5Late") > 0


def test_applied_a_paid_verdict_carries_its_lease_price_and_pays_back_its_debt(tmp_path):
    board, pricing, clock = _market(tmp_path, "on")
    ledger = TinkerLedger(tmp_path / "ledger.sqlite3", clock=clock)
    pricing.auction.post_ask("5M", 1.0, capacity=4)
    pricing.auction.lease_ended("5M", pricing.auction.params.share_of(1.0), 1.0)   # an earlier lapse: a debt
    owed = pricing.auction.debt_alpha("5M")
    board.submit(_job(0, n=2))
    [lease] = board.lease("5M", max_jobs=1)
    result = board.submit_result("5M", lease["job_id"], _seqs(n=2, tokens=5))
    ledger.deliver(result.job_id, result.miner, [5, 5], price=result.price)
    counts, _ = ledger.intake([{"meta": {"job_id": "j0", "index": i}, "admitted": True, "paid": True}
                               for i in range(2)], debit=pricing.take_debit)
    assert counts["paid"] == 2
    [(doc_json,)] = ledger.db.execute("SELECT doc FROM outbox").fetchall()
    import json

    doc = json.loads(doc_json)
    assert doc["lease_price"] == pytest.approx(result.price)
    taken = min(owed / EMISSION, 10 * result.price)
    assert doc["lease_debit"] == pytest.approx(taken)
    assert pricing.auction.debt_alpha("5M") == pytest.approx(owed - taken * EMISSION)


def test_unpriced_markets_write_the_documents_as_before(tmp_path):
    ledger = TinkerLedger(tmp_path / "ledger.sqlite3")
    ledger.deliver("j0", "5M", [3])
    ledger.intake([{"meta": {"job_id": "j0", "index": 0}, "admitted": True, "paid": True}])
    import json

    [(doc_json,)] = ledger.db.execute("SELECT doc FROM outbox").fetchall()
    assert "lease_price" not in json.loads(doc_json) and "lease_debit" not in json.loads(doc_json)
