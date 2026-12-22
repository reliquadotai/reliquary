
from reliquary.corpus import token_auction as ta
from reliquary.tinker_market.jobs import SampleJob
from reliquary.tinker_market.ledger import TinkerLedger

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


def test_unpriced_markets_write_the_documents_as_before(tmp_path):
    ledger = TinkerLedger(tmp_path / "ledger.sqlite3")
    ledger.deliver("j0", "5M", [3])
    ledger.intake([{"meta": {"job_id": "j0", "index": 0}, "admitted": True, "paid": True}])
    import json

    [(doc_json,)] = ledger.db.execute("SELECT doc FROM outbox").fetchall()
    assert "lease_price" not in json.loads(doc_json) and "lease_debit" not in json.loads(doc_json)
