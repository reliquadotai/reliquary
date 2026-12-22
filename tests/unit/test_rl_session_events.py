"""The issuer reports its sessions and records their faults on the session record."""
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")
from reliquary.protocol.sandbox_session import SandboxSessionCloseRequest  # noqa: E402

RECEIPT = {"document": {"kind": "open_refusal", "machine_id": "m", "key_id": "k1", "session_id": "s",
                        "token_sha256": "a" * 64, "reason": "no_free_slot", "at": 1}, "signature": "sig"}


class Events:
    def __init__(self):
        self.seen_opened, self.seen_closed = [], []

    def opened(self, record):
        self.seen_opened.append(record.session_id)

    def closed(self, record, final):
        self.seen_closed.append((record.session_id, None if final is None else final["status"]))


def rl(env, *, events=None, check=None):
    env.issuer._events = events
    env.issuer._record_faults = True
    env.issuer._open_refusal_check = check
    return env


def test_the_close_request_carries_a_receipt_only_with_a_failed_open():
    base = {"miner_hotkey": "5Hot", "request_id": "a" * 32, "at": 1, "session_id": "s", "signature": "x"}
    assert SandboxSessionCloseRequest(**base, reason="open_failed").open_refusal is None
    assert SandboxSessionCloseRequest(**base, reason="open_failed", open_refusal=RECEIPT).open_refusal == RECEIPT
    with pytest.raises(ValueError):
        SandboxSessionCloseRequest(**base, reason="withdraw", transcript={}, open_refusal=RECEIPT)
    with pytest.raises(ValueError):
        SandboxSessionCloseRequest(**base, reason="open_failed", open_refusal={"x": "y" * 5000})


def fleet_with(directory_ready=True):
    from reliquary.sandbox.fleet import Fleet

    async def documents():
        return []

    fleet = Fleet(read_documents=documents, clock=lambda: 1_000_000)
    if directory_ready:
        fleet._directory_at = 1_000_000
    record = SimpleNamespace(machine_id="m", session_id="s", token_sha256="a" * 64,
                             issued_at=999_000, expires_at=1_002_000)
    return fleet, record


def test_the_fleet_verifies_a_receipt_signed_while_its_token_was_valid(monkeypatch, caplog):
    seen = []
    monkeypatch.setattr(attest, "open_refusal_valid", lambda receipt, directory, **kw: seen.append(kw) or True,
                        raising=False)
    fleet, record = fleet_with()
    receipt = {**RECEIPT, "document": {**RECEIPT["document"], "at": 1_000_000}}
    assert fleet.open_refusal_valid(receipt, record) is True
    assert seen == [{"machine_id": "m", "session_id": "s", "token_sha256": "a" * 64, "now": 1_000_000}]
    for at in (999_000 - 121, 1_002_000 + 121, "1"):                    # outside the token's validity
        late = {**RECEIPT, "document": {**RECEIPT["document"], "at": at}}
        assert fleet.open_refusal_valid(late, record) is False
    assert len(seen) == 1
    stale, _ = fleet_with(directory_ready=False)
    assert stale.open_refusal_valid(receipt, record) is None             # cannot judge now
    monkeypatch.delattr(attest, "open_refusal_valid", raising=False)      # a reliquary-sandbox without receipts
    with caplog.at_level("ERROR"):
        assert fleet.open_refusal_valid(receipt, record) is False
        assert fleet.open_refusal_valid(receipt, record) is False
    assert sum("re-pin" in r.getMessage() for r in caplog.records) == 1
