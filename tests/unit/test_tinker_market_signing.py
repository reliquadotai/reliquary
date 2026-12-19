import hashlib
import json

from reliquary.tinker_market import signing

PLAIN = [{"tokens": [1, 2], "logprobs": [-0.5, -0.25], "stop_reason": "stop"}]


def test_the_digest_covers_the_commitment_only_when_present():
    old = [{"tokens": [1, 2], "logprobs": [-0.5, -0.25], "stop_reason": "stop"}]
    expected = hashlib.sha256(json.dumps(old, separators=(",", ":"), sort_keys=True).encode()).digest()
    assert signing.sequences_digest(PLAIN) == expected, "a plain sequence keeps its digest"
    committed = [dict(PLAIN[0], routing_sha256="a" * 64)]
    assert signing.sequences_digest(committed) != expected
    assert signing.sequences_digest([dict(PLAIN[0], routing_sha256="b" * 64)]) != \
        signing.sequences_digest(committed)
    uploaded = [dict(committed[0], routing="eJw=")]
    assert signing.sequences_digest(uploaded) != signing.sequences_digest(committed)


def _verify_all(monkeypatch):
    seen = []
    monkeypatch.setattr(signing, "verify_hotkey_signature",
                        lambda hotkey, binding, sig: seen.append(binding) or sig == binding.hex())
    return seen


def test_a_reveal_verifies_only_for_its_route_and_content(monkeypatch):
    _verify_all(monkeypatch)
    body = {"miner_hotkey": "5M", "at": 7, "job_id": "j", "index": 1, "routing": "eJw="}
    body["signature"] = signing.build_reveal_binding(
        hotkey="5M", at=7, job_id="j", index=1, routing="eJw=", validator_hotkey="5V",
        path="/tinker/routing").hex()
    assert signing.verify_reveal(body, validator_hotkey="5V", path="/tinker/routing")
    assert not signing.verify_reveal(body, validator_hotkey="5V", path="/tinker/submit")
    assert not signing.verify_reveal(body, validator_hotkey="5W", path="/tinker/routing")
    assert not signing.verify_reveal(dict(body, index=2), validator_hotkey="5V", path="/tinker/routing")
    assert not signing.verify_reveal(dict(body, routing="eJx="), validator_hotkey="5V", path="/tinker/routing")
    assert not signing.verify_reveal({"miner_hotkey": "5M"}, validator_hotkey="5V", path="/tinker/routing")


def test_a_requests_poll_is_not_a_lease(monkeypatch):
    _verify_all(monkeypatch)
    body = {"miner_hotkey": "5M", "at": 7}
    body["signature"] = signing.build_requests_binding(
        hotkey="5M", at=7, validator_hotkey="5V", path="/tinker/routing-requests").hex()
    assert signing.verify_requests(body, validator_hotkey="5V", path="/tinker/routing-requests")
    assert not signing.verify_requests(dict(body, at=8), validator_hotkey="5V", path="/tinker/routing-requests")
    lease = signing.build_lease_binding(hotkey="5M", at=7, max_jobs=0, adapters_held=[], validator_hotkey="5V",
                                        path="/tinker/routing-requests")
    assert lease.hex() != body["signature"]


# ---- LoRA market phase 1: free space, max context, USD offers --------------------------------------------------

def _lease(**kw):
    return signing.build_lease_binding(hotkey="5M", at=1, max_jobs=2, adapters_held=["a"], validator_hotkey="5V",
                                       path="/tinker/lease", **kw)


def test_old_binding_digest_unchanged_without_new_fields():
    assert _lease() == _lease(free_tokens=None, max_context=None)


def test_lease_binding_covers_free_tokens_and_max_context():
    assert _lease(free_tokens=1000) != _lease(free_tokens=2000) != _lease()
    assert _lease(max_context=8192) != _lease()


def test_usd_ask_binding_covers_the_price():
    a = signing.build_ask_usd_binding(hotkey="5M", at=1, micro_usd_per_munits=200_000, validator_hotkey="5V",
                                      path="/tinker/ask")
    b = signing.build_ask_usd_binding(hotkey="5M", at=1, micro_usd_per_munits=300_000, validator_hotkey="5V",
                                      path="/tinker/ask")
    assert a != b
