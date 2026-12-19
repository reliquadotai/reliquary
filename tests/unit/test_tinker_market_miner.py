import hashlib
import io
import json
import tarfile
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reliquary.environment.forced_sampling import gumbel_key, u_at
from reliquary.miner.vllm_generation import FORCED_SEED_KEY
from reliquary.tinker_market.jobs import JobBoard
from reliquary.tinker_market.miner import AdapterCache, TinkerMiner, draw_extra_args, draw_keys
from reliquary.tinker_market.routes import build_router

NONCE = "ef" * 16


def _auth(token):
    async def auth(given):
        return given == token

    return auth


def _adapter_tar(extra: bytes = b"") -> bytes:
    import torch
    from safetensors.torch import save

    weights = save({"lm_head.lora_A.weight": torch.zeros(2, 4), "lm_head.lora_B.weight": torch.zeros(4, 2)},
                   metadata={"extra": extra.hex()})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in (("adapter_config.json", json.dumps({"r": 32}).encode()),
                           ("adapter_model.safetensors", weights)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeGenerator:
    """The continuous engine: a group ends ``steps`` slices after it joined (sequence i of a job: ``[10 + i, 2]``
    when i is even, else ``max_new`` tokens of 11), with logprobs of -0.5."""

    def __init__(self, steps=1):
        self.steps, self.added, self.running, self.logprobs = steps, [], {}, {}

    def add_group(self, key, prompt, extra, max_new, *, eos_ids, lora_request=None, logprobs=False):
        assert logprobs, "a market job returns its logprobs"
        self.added.append((key, prompt, extra, max_new, eos_ids, lora_request))
        seqs = [[10 + i, 2] if i % 2 == 0 else [11] * max_new for i in range(len(extra))]
        self.running[key] = [self.steps, seqs]

    def has_running_groups(self):
        return bool(self.running)

    def step_groups(self, budget_s):
        done = []
        for key, entry in list(self.running.items()):
            entry[0] -= 1
            if entry[0] <= 0:
                del self.running[key]
                self.logprobs[key] = [[-0.5] * len(seq) for seq in entry[1]]
                done.append((key, entry[1]))
        return done

    def take_logprobs(self, key):
        return self.logprobs.pop(key)

    def abort_groups(self):
        self.running.clear()


def _drive(miner, until, timeout=10.0):
    """Lease and step the engine (the work ``run`` splits over two threads) until ``until()``."""
    end = time.monotonic() + timeout
    while not until():
        assert time.monotonic() < end, "timed out"
        miner.fill()
        miner.pump()
    miner._submitters.shutdown(wait=True)


class FakeLora:
    def __init__(self, name, lora_id, path):
        self.name, self.lora_id, self.path = name, lora_id, path


def test_the_draw_is_the_lease_draw_keyed_by_the_job_nonce():
    extra = draw_extra_args(NONCE, 3, 0.7)[FORCED_SEED_KEY]
    assert (extra["randomness"], extra["prompt_idx"], extra["checkpoint_hash"], extra["rollout_index"]) == \
        (NONCE, 0, "k0", 3)
    assert extra["draw"] == "gumbel_max" and extra["warp"]["t"] == 0.7
    assert draw_keys(NONCE, 3, 4) == [gumbel_key(u_at(NONCE, 0, "k0", 3, t)) for t in range(4)]


def test_adapter_cache_checks_the_hash_and_evicts(tmp_path):
    blobs = {f"u{i}": _adapter_tar(bytes([i])) for i in range(3)}
    fetched = []
    cache = AdapterCache(tmp_path, max_adapters=2, fetch=lambda url: fetched.append(url) or blobs[url])
    shas = [hashlib.sha256(blobs[f"u{i}"]).hexdigest() for i in range(3)]
    path = cache.get(shas[0], "u0")
    assert (path / "adapter_config.json").exists()
    cache.get(shas[0], "u0")
    assert fetched == ["u0"], "a held adapter is not fetched again"
    cache.get(shas[1], "u1")
    cache.get(shas[2], "u2")
    assert cache.held() == shas[1:] and not path.exists()
    with pytest.raises(ValueError, match="hash"):
        cache.get("0" * 64, "u0")


def test_a_miner_serves_two_customers_in_one_batch(tmp_path, caplog):
    caplog.set_level("INFO", logger="reliquary.tinker_market.miner")
    board = JobBoard(vocab_size=1000, lease_s=60)
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth("t"), validator_hotkey="5V", verify=False))
    client = TestClient(app)
    blobs = {"ua": _adapter_tar(b"a"), "ub": _adapter_tar(b"b")}
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    for job_id, url, n in (("ja", "ua", 2), ("jb", "ub", 1)):
        client.post("/rl/trainer/tinker/jobs", headers={"Authorization": "Bearer t"}, json={
            "job_id": job_id, "prompt_tokens": [1, 2], "num_samples": n, "max_tokens": 3, "temperature": 1.0,
            "adapter": {"sha256": sha[url], "url": url}, "nonce": NONCE})
    generator = FakeGenerator()
    miner = TinkerMiner(market_url="http://market/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path, fetch=blobs.__getitem__), eos_ids=[2],
                        post=lambda url, body: client.post(url.removeprefix("http://market"), json=body).json(),
                        wait_s=0, lora_request_class=FakeLora, now=time.time)
    _drive(miner, lambda: miner.submitted == 2)
    added = {key: (extra, lora) for key, _, extra, _, _, lora in generator.added}
    assert added["ja"][1].name == sha["ua"][:16] and added["jb"][1].name == sha["ub"][:16]
    assert [len(added[k][0]) for k in ("ja", "jb")] == [2, 1]
    a = client.get("/rl/trainer/tinker/jobs/ja/result", headers={"Authorization": "Bearer t"}).json()
    assert a["state"] == "done" and [s["stop_reason"] for s in a["sequences"]] == ["stop", "length"]
    assert a["sequences"][0] == {"tokens": [10, 2], "logprobs": [-0.5, -0.5], "stop_reason": "stop"}
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("job ")]
    assert sorted(line.split()[2] for line in logged) == sorted(f"adapter={sha[k][:12]}" for k in ("ua", "ub"))


def test_a_job_with_a_broken_adapter_is_left_to_expire(tmp_path):
    board = JobBoard(vocab_size=1000, lease_s=60)
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth("t"), validator_hotkey="5V", verify=False))
    client = TestClient(app)
    client.post("/rl/trainer/tinker/jobs", headers={"Authorization": "Bearer t"}, json={
        "job_id": "j", "prompt_tokens": [1], "num_samples": 1, "max_tokens": 2,
        "adapter": {"sha256": "1" * 64, "url": "bad"}, "nonce": NONCE})
    generator = FakeGenerator()
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path, fetch=lambda url: b"junk"), eos_ids=[2],
                        post=lambda url, body: client.post(url.removeprefix("http://m"), json=body).json(),
                        wait_s=0, lora_request_class=FakeLora)
    assert miner.fill() == 1
    _drive(miner, lambda: miner.held() == 0)
    assert generator.added == [] and miner.submitted == 0
    assert board.stats()["leased"] == 1


def test_one_engine_call_serves_every_market_and_each_job_goes_back_to_its_own(tmp_path):
    clients = {}
    for name in ("a", "b"):
        board = JobBoard(vocab_size=1000, lease_s=60)
        app = FastAPI()
        app.include_router(build_router(board, gateway_auth=_auth("t"), validator_hotkey="5V", verify=False))
        clients[name] = TestClient(app)
        clients[name].post("/rl/trainer/tinker/jobs", headers={"Authorization": "Bearer t"}, json={
            "job_id": f"j{name}", "prompt_tokens": [1], "num_samples": 1, "max_tokens": 2, "adapter": None,
            "nonce": NONCE})

    def post(url, body):     # http://front/rl/<task>/tinker/... -> that market's /rl/tinker/...
        task, rest = url.removeprefix("http://front/rl/").split("/", 1)
        return clients[task].post(f"/rl/{rest}", json=body).json()

    generator = FakeGenerator()
    miner = TinkerMiner(hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V", generator=generator,
                        cache=AdapterCache(tmp_path), eos_ids=[2], post=post, wait_s=0)
    miner.set_markets(["http://front/rl/a", "http://front/rl/b"])
    _drive(miner, lambda: miner.submitted == 2)
    assert len(generator.added) == 2
    for name in ("a", "b"):
        result = clients[name].get(f"/rl/trainer/tinker/jobs/j{name}/result",
                                   headers={"Authorization": "Bearer t"}).json()
        assert result["state"] == "done"


def test_a_market_that_refuses_the_lease_leaves_the_others_served(tmp_path):
    generator = FakeGenerator()
    job = {"job_id": "j", "prompt_tokens": [1], "num_samples": 1, "max_tokens": 2, "temperature": 1.0,
           "adapter": None, "nonce": NONCE}
    sent, jobs = [], [job]

    def post(url, body):
        if url.endswith("/lease"):
            if "/closed/" in url:
                return {"error": "hotkey not admitted: order closed"}
            return {"jobs": [jobs.pop()] if jobs else []}
        sent.append(url)
        return {"ok": True}

    miner = TinkerMiner(hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V", generator=generator,
                        cache=AdapterCache(tmp_path), eos_ids=[2], post=post, wait_s=0)
    miner.set_markets(["http://front/rl/closed", "http://front/rl/open"])
    _drive(miner, lambda: miner.submitted == 1)
    assert sent == ["http://front/rl/open/tinker/submit"]


def test_the_market_view_is_public():
    board = JobBoard(vocab_size=1000, lease_s=60)
    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=_auth("t"), validator_hotkey="5V", verify=False,
                                    view=lambda: {"kind": "tinker", "open": False, "environments": {}}))
    view = TestClient(app).get("/rl/auction").json()
    assert view["kind"] == "tinker" and view["open"] is False and view["queue"]["queued"] == 0


def _split_qkv_adapter(tmp_path, *, shared_a: bool):
    import json

    import torch
    from safetensors.torch import save_file

    torch.manual_seed(0)
    r, hidden, rows = 4, 16, (6, 6, 10)
    p = "model.language_model.layers.0.linear_attn"
    t = {f"{p}.out_proj.lora_A.weight": torch.randn(r, hidden), f"{p}.out_proj.lora_B.weight": torch.randn(hidden, r)}
    shared = torch.randn(r, hidden)
    for name, out in zip(("in_proj_q", "in_proj_k", "in_proj_v"), rows):
        t[f"{p}.{name}.lora_A.weight"] = shared.clone() if shared_a else torch.randn(r, hidden)
        t[f"{p}.{name}.lora_B.weight"] = torch.randn(out, r)
    save_file(t, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "r": r, "lora_alpha": 2 * r, "target_modules": [f"{p}.in_proj_q", f"{p}.in_proj_k", f"{p}.in_proj_v",
                                                        f"{p}.out_proj", "lm_head"]}))
    return t, p, r


def _product(t, p, name):
    return t[f"{p}.{name}.lora_B.weight"] @ t[f"{p}.{name}.lora_A.weight"]


@pytest.mark.parametrize("shared_a", [False, True])
def test_a_split_gdn_qkv_adapter_becomes_one_in_proj_qkv_with_the_same_product(tmp_path, shared_a):
    import json

    import torch
    from safetensors.torch import load_file

    from reliquary.tinker_market.miner import to_vllm_form

    before, p, r = _split_qkv_adapter(tmp_path, shared_a=shared_a)
    rank = to_vllm_form(tmp_path)
    after = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert not any(".in_proj_q." in k or ".in_proj_k." in k or ".in_proj_v." in k for k in after)
    expected = torch.cat([_product(before, p, n) for n in ("in_proj_q", "in_proj_k", "in_proj_v")], dim=0)
    assert torch.allclose(_product(after, p, "in_proj_qkv"), expected, atol=1e-5)
    assert torch.equal(after[f"{p}.out_proj.lora_A.weight"], before[f"{p}.out_proj.lora_A.weight"])
    assert rank == (r if shared_a else 3 * r)
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["target_modules"] == [f"{p}.in_proj_qkv", f"{p}.out_proj", "lm_head"]
    assert (config["r"], config["lora_alpha"]) == (r, 2 * r)     # the scaling vLLM applies is unchanged


def test_the_engine_rank_covers_the_fused_gdn_projection(tmp_path):
    import json

    from reliquary.tinker_market.miner import vllm_max_lora_rank

    (tmp_path / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "text_config": {"layer_types": ["linear_attention", "full_attention"]}}))
    assert vllm_max_lora_rank(tmp_path, 32) == 128
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    assert vllm_max_lora_rank(tmp_path, 32) == 32


def test_a_miner_posts_its_offer_to_each_market_every_ten_minutes():
    from reliquary.tinker_market.miner import ASK_EVERY_S, TinkerMiner

    posted, clock = [], [1000.0]

    def post(url, body):
        posted.append((url, body))
        return {"accepted": True}

    miner = TinkerMiner(hotkey="5M", sign=lambda b: "sig", validator_hotkey="5V", generator=None,
                        cache=None, eos_ids=[0], post=post, now=lambda: clock[0], ask_alpha_per_mtoken=0.25,
                        ask_capacity=8)
    miner.set_markets(["https://f/rl/a", "https://f/rl/b"])
    miner.post_asks()
    miner.post_asks()
    assert [(u, b["micro_alpha_per_mtoken"], b["capacity"]) for u, b in posted] == [
        ("https://f/rl/a/tinker/ask", 250_000, 8), ("https://f/rl/b/tinker/ask", 250_000, 8)]
    clock[0] += ASK_EVERY_S
    miner.post_asks()
    assert len(posted) == 4
    quiet = TinkerMiner(hotkey="5M", sign=lambda b: "sig", validator_hotkey="5V", generator=None, cache=None,
                        eos_ids=[0], post=post, market_url="https://f/rl/a")
    quiet.post_asks()
    assert len(posted) == 4                                                # no offer configured: nothing posted


def _job(job_id, adapter=None, max_tokens=2):
    return {"job_id": job_id, "prompt_tokens": [1], "num_samples": 1, "max_tokens": max_tokens,
            "temperature": 1.0, "adapter": adapter, "nonce": NONCE}


def _queue_market(jobs, sent):
    """A market handing out ``jobs`` in order and recording each submission."""
    def post(url, body):
        if url.endswith("/lease"):
            take = [jobs.pop(0) for _ in range(min(body["max_jobs"], len(jobs)))]
            return {"jobs": take}
        sent.append(body["job_id"])
        return {"ok": True}

    return post


def test_a_slow_adapter_does_not_hold_the_engine(tmp_path):
    blob = _adapter_tar(b"slow")
    sha = hashlib.sha256(blob).hexdigest()
    release = threading.Event()

    def fetch(url):
        assert release.wait(10)
        return blob

    sent = []
    post = _queue_market([_job("new", {"sha256": sha, "url": "u"}), _job("base")], sent)
    generator = FakeGenerator()
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path, fetch=fetch), eos_ids=[2], post=post,
                        wait_s=0, lora_request_class=FakeLora, step_s=0.01)
    assert miner.fill() == 2
    end = time.monotonic() + 10
    while "base" not in sent:
        assert time.monotonic() < end
        miner.pump()
    assert [key for key, *_ in generator.added] == ["base"], "the base job ran while the adapter downloaded"
    release.set()
    _drive(miner, lambda: "new" in sent)
    assert [key for key, *_ in generator.added] == ["base", "new"]


def test_one_fetch_per_adapter_for_every_job_naming_it(tmp_path):
    blob = _adapter_tar(b"one")
    sha = hashlib.sha256(blob).hexdigest()
    fetched, sent = [], []
    jobs = [_job(f"j{i}", {"sha256": sha, "url": "u"}) for i in range(4)]
    release = threading.Event()

    def fetch(url):
        fetched.append(url)
        assert release.wait(10)
        return blob

    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=FakeGenerator(), cache=AdapterCache(tmp_path, fetch=fetch), eos_ids=[2],
                        post=_queue_market(jobs, sent), wait_s=0, lora_request_class=FakeLora, step_s=0.01)
    assert miner.fill() == 4
    release.set()
    _drive(miner, lambda: len(sent) == 4)
    assert fetched == ["u"]


def test_the_miner_holds_at_most_max_jobs_and_leases_again_as_jobs_finish(tmp_path):
    sent, leases = [], []
    jobs = [_job(f"j{i}") for i in range(5)]
    market = _queue_market(jobs, sent)

    def post(url, body):
        if url.endswith("/lease"):
            leases.append(body["max_jobs"])
        return market(url, body)

    generator = FakeGenerator(steps=3)
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path), eos_ids=[2], post=post, wait_s=0,
                        max_jobs=2, step_s=0.01)
    assert miner.fill() == 2 and miner.fill() == 0, "full: no lease call"
    assert leases == [2]
    _drive(miner, lambda: len(sent) == 5)
    assert max(leases) == 2 and all(n >= 1 for n in leases)


def test_a_finished_job_is_submitted_without_waiting_for_the_others(tmp_path):
    sent = []
    generator = FakeGenerator(steps=2)
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path), eos_ids=[2],
                        post=_queue_market([_job("short"), _job("long")], sent), wait_s=0, step_s=0.01)
    miner.fill()
    miner.pump()                                  # both start, one slice in
    generator.running["long"][0] = 100            # the long job keeps generating
    end = time.monotonic() + 10
    while "short" not in sent:
        assert time.monotonic() < end
        miner.pump()
    assert "long" in generator.running


@pytest.mark.parametrize(("replies", "submitted", "calls"), [
    ([RuntimeError("reset"), {"error": "HTTP 502"}, {"ok": True}], True, 3),
    ([{"error": "lease expired"}], False, 1),
])
def test_a_submission_is_retried_on_network_errors_only(tmp_path, monkeypatch, replies, submitted, calls):
    from reliquary.tinker_market import miner as miner_module

    monkeypatch.setattr(miner_module, "SUBMIT_BACKOFF_S", (0.0, 0.0, 0.0))
    seen = []

    def post(url, body):
        seen.append(1)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=None, cache=None, eos_ids=[2], post=post)
    seqs = [{"tokens": [1], "logprobs": [-0.1], "stop_reason": "length"}]
    assert miner._submit_until("http://m/rl", _job("j"), seqs, until=time.time() + 60) is submitted
    assert len(seen) == calls


def test_run_mines_until_stopped(tmp_path):
    sent = []
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=FakeGenerator(), cache=AdapterCache(tmp_path), eos_ids=[2],
                        post=_queue_market([_job(f"j{i}") for i in range(3)], sent), wait_s=0, step_s=0.01)
    stop = threading.Event()
    thread = threading.Thread(target=miner.run, args=(stop,))
    thread.start()
    end = time.monotonic() + 10
    while len(sent) < 3 and time.monotonic() < end:
        time.sleep(0.01)
    stop.set()
    thread.join(10)
    assert not thread.is_alive() and sorted(sent) == ["j0", "j1", "j2"]


def test_the_miner_stops_leasing_once_it_holds_an_engine_batch_of_sequences(tmp_path):
    sent, leases = [], []
    jobs = [dict(_job(f"j{i}"), num_samples=8) for i in range(6)]
    market = _queue_market(jobs, sent)

    def post(url, body):
        if url.endswith("/lease"):
            leases.append(1)
        return market(url, body)

    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=FakeGenerator(steps=3), cache=AdapterCache(tmp_path), eos_ids=[2], post=post,
                        wait_s=0, max_jobs=32, max_samples=16, step_s=0.01)
    assert miner.fill() == 6 and miner.fill() == 0, "48 sequences held >= 16: no second lease"
    assert len(leases) == 1


def test_a_job_whose_lease_ended_while_its_adapter_downloaded_is_not_started(tmp_path):
    sent = []
    late = dict(_job("late"), lease_expires=time.time() - 1)
    generator = FakeGenerator()
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path), eos_ids=[2],
                        post=_queue_market([late], sent), wait_s=0, step_s=0.01)
    miner.fill()
    miner.pump()
    assert generator.added == [] and miner.held() == 0


def test_a_started_job_stays_held_while_the_engine_takes_it(tmp_path):
    seen = []

    class Slow(FakeGenerator):
        def add_group(self, *args, **kwargs):
            seen.append(miner.held())               # the lease thread's count while the job starts
            super().add_group(*args, **kwargs)

    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=Slow(steps=5), cache=AdapterCache(tmp_path), eos_ids=[2],
                        post=_queue_market([_job("a"), _job("b")], []), wait_s=0, step_s=0.01)
    miner.fill()
    miner.pump()
    assert seen == [2, 2]


def test_an_engine_that_keeps_failing_ends_the_miner(tmp_path):
    class Dead(FakeGenerator):
        def step_groups(self, budget_s):
            raise RuntimeError("EngineDeadError")

    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=Dead(), cache=AdapterCache(tmp_path), eos_ids=[2],
                        post=_queue_market([_job(f"j{i}") for i in range(100)], []), wait_s=0, step_s=0.01)
    stop = threading.Event()
    with pytest.raises(RuntimeError, match="EngineDead"):
        miner.run(stop)
    assert stop.is_set()


def test_the_adapter_cache_must_outlast_the_jobs_held(tmp_path):
    with pytest.raises(ValueError, match="more than max_jobs"):
        TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                    generator=FakeGenerator(), cache=AdapterCache(tmp_path, max_adapters=8), eos_ids=[2],
                    max_jobs=8)


# --- routing on a replay base ---------------------------------------------------------------------------------

from reliquary.moe.routing import (RoutingShape, canonical_routing, decode_routing,  # noqa: E402
                                   routing_rows, routing_sha256)
from reliquary.moe.spool import RoutingSpool  # noqa: E402

SHAPE = RoutingShape(layers=2, top_k=2, experts=8)


def _routed(rows, seed):
    """Unsorted expert pairs, distinct within each (row, layer)."""
    return [[[(seed + r + k + 1) % 8, (seed + r + k) % 8] for k in range(SHAPE.layers)] for r in range(rows)]


class RoutingGenerator(FakeGenerator):
    """``FakeGenerator`` on a replay base: sequence i's routing is ``_routed(rows, i)``; ``none`` names the
    sequences the engine returned no routing for."""

    def __init__(self, none=()):
        super().__init__()
        self.none, self.prompts, self.routing = set(none), {}, {}

    def add_group(self, key, prompt, extra, max_new, **kw):
        super().add_group(key, prompt, extra, max_new, **kw)
        self.prompts[key] = list(prompt)

    def step_groups(self, budget_s):
        done = super().step_groups(budget_s)
        for key, seqs in done:
            self.routing[key] = [None if (key, i) in self.none
                                 else _routed(routing_rows(len(self.prompts[key]), len(s)), i)
                                 for i, s in enumerate(seqs)]
        return done

    def take_routing(self, key):
        return self.routing.pop(key)


def _body_market(jobs, bodies, requests=()):
    """A market handing out ``jobs``, recording each body it gets by route, asking ``requests`` reveals."""
    def post(url, body):
        route = url.rsplit("/tinker/", 1)[1]
        bodies.setdefault(route, []).append(body)
        if route == "lease":
            return {"jobs": [jobs.pop(0) for _ in range(min(body["max_jobs"], len(jobs)))]}
        if route == "routing-requests":
            return {"requests": list(requests)}
        return {"ok": True}

    return post


def _replay_miner(tmp_path, post, generator, now=time.time):
    return TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: b.hex(), validator_hotkey="5V",
                       generator=generator, cache=AdapterCache(tmp_path / "adapters"), eos_ids=[2], post=post,
                       wait_s=0, lora_request_class=FakeLora, step_s=0.01, now=now, routing_shape=SHAPE,
                       spool=RoutingSpool(tmp_path / "spool", max_bytes=1 << 20, now=now))


def _routing_job(job_id, mode, num_samples=2):
    job = dict(_job(job_id), prompt_tokens=[1, 5, 6], num_samples=num_samples)
    if mode is not None:
        job["routing"] = mode
    return job


def _expected(job, index, tokens):
    return canonical_routing(_routed(routing_rows(len(job["prompt_tokens"]), len(tokens)), index), SHAPE,
                             routing_rows(len(job["prompt_tokens"]), len(tokens)))


def test_a_replay_job_submits_one_commitment_per_sequence(tmp_path):
    bodies = {}
    job = _routing_job("j", "commit")
    miner = _replay_miner(tmp_path, _body_market([dict(job)], bodies), RoutingGenerator())
    _drive(miner, lambda: miner.submitted == 1)
    (submit,) = bodies["submit"]
    assert [s["routing_sha256"] for s in submit["sequences"]] == \
        [routing_sha256(_expected(job, i, s["tokens"])) for i, s in enumerate(submit["sequences"])]
    assert len(submit["sequences"]) == 2
    from reliquary.tinker_market import signing
    assert submit["signature"] == signing.build_submit_binding(
        hotkey="5Miner", at=submit["at"], job_id="j", sequences=submit["sequences"], validator_hotkey="5V",
        path="/tinker/submit").hex()


def test_a_job_without_a_routing_key_on_a_replay_base_commits(tmp_path):
    bodies = {}
    miner = _replay_miner(tmp_path, _body_market([_routing_job("j", None)], bodies), RoutingGenerator())
    _drive(miner, lambda: miner.submitted == 1)
    assert all("routing_sha256" in s and "routing" not in s for s in bodies["submit"][0]["sequences"])


def test_an_upload_job_carries_the_routing(tmp_path):
    bodies = {}
    job = _routing_job("j", "upload")
    miner = _replay_miner(tmp_path, _body_market([dict(job)], bodies), RoutingGenerator())
    _drive(miner, lambda: miner.submitted == 1)
    for i, s in enumerate(bodies["submit"][0]["sequences"]):
        rows = routing_rows(len(job["prompt_tokens"]), len(s["tokens"]))
        decoded = decode_routing(s["routing"], SHAPE, rows, max_bytes=1 << 20)
        assert decoded == miner.spool.get("j", i) == _expected(job, i, s["tokens"])
        assert s["routing_sha256"] == routing_sha256(decoded)


def test_a_commit_job_keeps_the_routing_in_the_spool_only(tmp_path):
    bodies = {}
    job = _routing_job("j", "commit")
    miner = _replay_miner(tmp_path, _body_market([dict(job)], bodies), RoutingGenerator())
    _drive(miner, lambda: miner.submitted == 1)
    for i, s in enumerate(bodies["submit"][0]["sequences"]):
        assert "routing" not in s
        assert miner.spool.get("j", i) == _expected(job, i, s["tokens"])


def test_a_job_without_routing_from_the_engine_is_not_submitted(tmp_path):
    bodies = {}
    generator = RoutingGenerator(none={("bad", 1)})
    miner = _replay_miner(tmp_path, _body_market([_routing_job("bad", "commit"), _routing_job("ok", "commit")],
                                                 bodies), generator)
    _drive(miner, lambda: miner.submitted == 1 and not miner._running)
    assert [b["job_id"] for b in bodies["submit"]] == ["ok"]


def test_a_plain_base_ignores_the_routing_key(tmp_path):
    sent = []
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=FakeGenerator(), cache=AdapterCache(tmp_path), eos_ids=[2],
                        post=_queue_market([_routing_job("j", "upload")], sent), wait_s=0,
                        lora_request_class=FakeLora, step_s=0.01)
    _drive(miner, lambda: miner.submitted == 1)
    assert sent == ["j"]


def test_the_miner_answers_each_reveal_request_from_its_spool(tmp_path):
    from reliquary.moe.routing import encode_routing
    from reliquary.tinker_market import signing

    clock = [1000.0]
    bodies = {}
    post = _body_market([], bodies, requests=[{"job_id": "j", "index": 0}, {"job_id": "j", "index": 1}])
    miner = _replay_miner(tmp_path, post, RoutingGenerator(), now=lambda: clock[0])
    miner.spool.put("j", 0, b"\x01\x02")
    miner.spool.put("j", 1, b"\x03\x04")
    miner.poll_reveals()
    (poll,) = bodies["routing-requests"]
    assert poll["signature"] == signing.build_requests_binding(
        hotkey="5Miner", at=1000, validator_hotkey="5V", path="/tinker/routing-requests").hex()
    reveals = bodies["routing"]
    assert [(r["job_id"], r["index"], r["routing"]) for r in reveals] == \
        [("j", 0, encode_routing(b"\x01\x02")), ("j", 1, encode_routing(b"\x03\x04"))]
    assert reveals[0]["signature"] == signing.build_reveal_binding(
        hotkey="5Miner", at=1000, job_id="j", index=0, routing=reveals[0]["routing"], validator_hotkey="5V",
        path="/tinker/routing").hex()
    clock[0] += 5
    miner.poll_reveals()
    assert len(bodies["routing-requests"]) == 1, "at most one poll every 10 s"
    clock[0] += 6
    miner.poll_reveals()
    assert len(bodies["routing-requests"]) == 2


def test_a_request_for_an_unknown_sequence_is_skipped(tmp_path):
    bodies = {}
    post = _body_market([], bodies, requests=[{"job_id": "gone", "index": 0}, {"job_id": "j", "index": "x"}])
    miner = _replay_miner(tmp_path, post, RoutingGenerator())
    miner.poll_reveals()
    assert len(bodies["routing-requests"]) == 1 and "routing" not in bodies


def test_the_lease_thread_polls_reveals(tmp_path):
    bodies = {}
    miner = _replay_miner(tmp_path, _body_market([], bodies), RoutingGenerator())
    miner.fill()
    assert len(bodies["routing-requests"]) == 1


def test_a_market_left_after_a_delivery_is_still_polled_for_reveals(tmp_path):
    clock = [1000.0]
    bodies = {}
    job = _routing_job("j", "commit")
    miner = _replay_miner(tmp_path, _body_market([dict(job)], bodies), RoutingGenerator(), now=lambda: clock[0])
    _drive(miner, lambda: miner.submitted == 1)
    miner.set_markets(["http://other/rl"])                     # the follower dropped the market
    bodies.clear()
    clock[0] += 20
    miner.poll_reveals()
    assert len(bodies["routing-requests"]) == 2, "the current market and the one delivered to"
    clock[0] += miner.spool.ttl_s
    bodies.clear()
    miner.poll_reveals()
    assert len(bodies["routing-requests"]) == 1, "past the spool ttl only the current market"
    assert list(miner._delivered) == []


def test_a_malformed_reveal_reply_does_not_stop_the_lease_round(tmp_path):
    bodies = {}

    def post(url, body):
        route = url.rsplit("/tinker/", 1)[1]
        bodies.setdefault(route, []).append(body)
        if route == "routing-requests":
            return ["not", "a", "dict"]
        if route == "lease":
            return {"jobs": []}
        return {"ok": True}

    miner = _replay_miner(tmp_path, post, RoutingGenerator())
    miner.fill()
    assert len(bodies["routing-requests"]) == 1 and len(bodies["lease"]) == 1


def test_a_spool_write_error_is_logged_and_the_job_not_submitted(tmp_path, caplog):
    import logging

    bodies = {}
    miner = _replay_miner(tmp_path, _body_market([_routing_job("j", "commit")], bodies), RoutingGenerator())

    def full(*a):
        raise OSError(28, "No space left on device")

    miner.spool.put = full
    with caplog.at_level(logging.WARNING, logger="reliquary.tinker_market.miner"):
        _drive(miner, lambda: "lease" in bodies and not miner._running and not miner._ready)
    assert "submit" not in bodies
    assert any("No space left on device" in r.getMessage() for r in caplog.records)


# ---- LoRA market phase 1 --------------------------------------------------------------------------------------

class _FreeGen:
    max_num_seqs = 256

    def free_tokens(self):
        return 40_000


def _phase1_miner(posted, clock, **kw):
    from reliquary.tinker_market.miner import TinkerMiner

    def post(url, body):
        posted.append((url, body))
        return {"jobs": []} if url.endswith("/lease") else {"accepted": True}

    m = TinkerMiner(hotkey="5M", sign=lambda b: "sig", validator_hotkey="5V", generator=_FreeGen(), cache=None,
                    eos_ids=[0], post=post, now=lambda: clock[0], wait_s=0, **kw)
    m.set_markets(["https://f/rl/a"])
    return m


def test_lease_body_carries_free_tokens_when_known():
    posted, clock = [], [1000.0]
    m = _phase1_miner(posted, clock, max_context=16384)
    m.lease_from("https://f/rl/a", 4, 0)
    body = posted[-1][1]
    assert body["free_tokens"] == 40_000 and body["max_context"] == 16384


def test_full_miner_still_heartbeats_every_15s():
    from reliquary.tinker_market.miner import HEARTBEAT_S

    posted, clock = [], [1000.0]
    m = _phase1_miner(posted, clock)
    m.max_jobs = 0                                   # full: no room to lease
    m.fill()
    beats = [b for u, b in posted if u.endswith("/lease")]
    assert len(beats) == 1 and beats[0]["max_jobs"] == 0 and beats[0]["free_tokens"] == 40_000
    clock[0] += HEARTBEAT_S - 1
    m.fill()
    assert len([1 for u, _ in posted if u.endswith("/lease")]) == 1
    clock[0] += 2
    m.fill()
    assert len([1 for u, _ in posted if u.endswith("/lease")]) == 2


def test_ask_posts_usd_offer():
    posted, clock = [], [1000.0]
    m = _phase1_miner(posted, clock, ask_usd_per_munits=0.29)
    m.post_asks()
    [(url, body)] = [(u, b) for u, b in posted if u.endswith("/ask")]
    assert body["micro_usd_per_munits"] == 290_000 and "micro_alpha_per_mtoken" not in body


def test_not_admitted_backs_off_and_logs_cutoff(caplog):
    from reliquary.tinker_market.miner import NOT_ADMITTED_BACKOFF_S, TinkerMiner

    clock, calls = [1000.0], []

    def post(url, body):
        calls.append(url)
        return {"jobs": [], "reason": "not_admitted", "cutoff_usd_per_munits": 0.1}

    m = TinkerMiner(hotkey="5M", sign=lambda b: "sig", validator_hotkey="5V", generator=_FreeGen(), cache=None,
                    eos_ids=[0], post=post, now=lambda: clock[0], wait_s=0)
    m.set_markets(["https://f/rl/a"])
    with caplog.at_level("INFO", logger="reliquary.tinker_market.miner"):
        m.lease(4, 0)
        m.lease(4, 0)
    assert len(calls) == 1 and "0.1" in caplog.text
    clock[0] += NOT_ADMITTED_BACKOFF_S + 1
    m.lease(4, 0)
    assert len(calls) == 2


def test_qwen4_engine_rank_is_declared_rank(tmp_path):
    import json

    from reliquary.tinker_market.miner import vllm_max_lora_rank

    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"layer_types": ["linear_attention"]}}))
    assert vllm_max_lora_rank(tmp_path, 32, published_vllm_form=True) == 32
    assert vllm_max_lora_rank(tmp_path, 32) == 128


def test_heartbeat_is_per_market():
    from reliquary.tinker_market.miner import HEARTBEAT_S

    posted, clock = [], [1000.0]
    m = _phase1_miner(posted, clock)
    m.set_markets(["https://f/rl/a", "https://f/rl/b"])
    m.lease_from("https://f/rl/a", 1, 0)                # market a contacted just now
    clock[0] += HEARTBEAT_S + 1
    m.lease_from("https://f/rl/a", 1, 0)
    m.max_jobs = 0
    posted.clear()
    m.fill()
    beats = sorted(u for u, b in posted if u.endswith("/lease"))
    assert beats == ["https://f/rl/b/tinker/lease"]


def test_miner_passes_job_draw_to_forced_seed():
    draw = {"kind": "inverse_cdf", "t": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.0}
    extra = draw_extra_args(NONCE, 2, 1.0, draw, 5)[FORCED_SEED_KEY]
    assert extra["draw"] == "inverse_cdf" and extra["base_offset"] == 5
    assert extra["warp"] == {"t": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.0}
    assert draw_extra_args(NONCE, 2, 0.7)[FORCED_SEED_KEY]["draw"] == "gumbel_max"


def test_miner_draws_from_the_job_rollout_start(tmp_path):
    sent = []
    job = _job("re") | {"num_samples": 2, "rollout_start": 3}
    generator = FakeGenerator()
    miner = TinkerMiner(market_url="http://m/rl", hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V",
                        generator=generator, cache=AdapterCache(tmp_path, fetch=lambda u: b""), eos_ids=[2],
                        post=_queue_market([job], sent), wait_s=0, lora_request_class=FakeLora, step_s=0.01)
    assert miner.fill() == 1
    _drive(miner, lambda: "re" in sent)
    [(_, _, extra, *_)] = generator.added
    assert extra == [draw_extra_args(NONCE, 3, 1.0), draw_extra_args(NONCE, 4, 1.0)]


def test_reveals_of_a_stopped_order_are_still_served(tmp_path):
    clock = [1000.0]
    bodies = {}
    miner = _replay_miner(tmp_path, _body_market([_routing_job("j", "commit")], bodies), RoutingGenerator(),
                          now=lambda: clock[0])
    _drive(miner, lambda: miner.submitted == 1)
    miner.set_markets([])                 # the follower dropped the stopped order's market
    bodies.clear()
    clock[0] += 20
    assert miner.fill() == 0
    assert len(bodies["routing-requests"]) == 1, "the market delivered to is still polled"
