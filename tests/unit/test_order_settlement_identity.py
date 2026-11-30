"""Dataset orders on any model: settlement of a job is byte-identical.

The archive and the settlement state the period settler writes for a fixed set
of verdicts (every corpus task, orders included, is paid by period since
2026-10-08; the window ``CorpusSettler`` pinned here before is gone), and the
manifest and task contract the admin writes for an operator catalog job and an
eval job (tests/unit/test_admin_*). A digest moving here is a payment change.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

from tests.unit.test_corpus_settlement import _Archives, _Records, _settler, _v

# sha256 of the canonical JSON, computed when the period settler took over (2026-10-08).
# Moved 2026-10-11: the settlement state now records `period_paid` (what each period
# has paid, for the token price ceiling); the archives -- the payment -- are unchanged.
SETTLEMENT_GOLDEN = "ad05aa665d096f09b705caebb8fa820e81d98107d0efd9c5761407d214c299dc"


def _canonical(document) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _settled() -> dict:
    records = _Records({"1" * 64: _v("A", 10), "2" * 64: _v("B", 30),
                        "3" * 64: _v("C", 900, ok=False), "4" * 64: _v("A", 7)})
    archives = _Archives()
    asyncio.run(_settler(records, archives).settle_once())
    # Keys added on purpose since: `tokens_by_hotkey` (2026-11-29), stripped here; a validator-wired settler
    # also writes `token_weight` and `weighted_tokens_by_hotkey` (R24, pinned by WIRED_ARCHIVE_GOLDEN in
    # test_corpus_period_settlement.py), which this unwired settler does not. The rest is pinned.
    assert all("tokens_by_hotkey" in doc for doc in archives.written.values())
    written = {work: {k: v for k, v in doc.items() if k != "tokens_by_hotkey"}
               for work, doc in archives.written.items()}
    return {"archives": written, "state": records.state}


def test_settlement_of_an_existing_job_is_byte_identical():
    assert _canonical(_settled()) == SETTLEMENT_GOLDEN
