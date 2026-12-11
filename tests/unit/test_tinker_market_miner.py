import hashlib
import io
import json
import tarfile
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
    def __init__(self):
        self.calls = []

    def generate_batch(self, groups, *, eos_ids, lora_requests=None, logprobs_out=None, stop_ids_per_group=None):
        self.calls.append((groups, lora_requests))
        self.stops = stop_ids_per_group
        answer = []
        for _prompt, extra, max_new in groups:
            answer.append([[10 + i, 2] if i % 2 == 0 else [11] * max_new for i in range(len(extra))])
            logprobs_out.append([[-0.5] * len(seq) for seq in answer[-1]])
        return answer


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
    assert miner.run_once() == 2
    [(groups, loras)] = generator.calls
    assert [lora.name for lora in loras] == [sha["ua"][:16], sha["ub"][:16]], "both adapters in ONE engine call"
    assert [len(extra) for _, extra, _ in groups] == [2, 1]
    a = client.get("/rl/trainer/tinker/jobs/ja/result", headers={"Authorization": "Bearer t"}).json()
    assert a["state"] == "done" and [s["stop_reason"] for s in a["sequences"]] == ["stop", "length"]
    assert a["sequences"][0] == {"tokens": [10, 2], "logprobs": [-0.5, -0.5], "stop_reason": "stop"}
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("job ")]
    assert [f"adapter={sha[k][:12]}" in line for k, line in zip(("ua", "ub"), logged)] == [True, True]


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
    assert miner.run_once() == 0 and generator.calls == []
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
    assert miner.run_once() == 2 and len(generator.calls) == 1
    for name in ("a", "b"):
        result = clients[name].get(f"/rl/trainer/tinker/jobs/j{name}/result",
                                   headers={"Authorization": "Bearer t"}).json()
        assert result["state"] == "done"


def test_a_market_that_refuses_the_lease_leaves_the_others_served(tmp_path):
    generator = FakeGenerator()
    job = {"job_id": "j", "prompt_tokens": [1], "num_samples": 1, "max_tokens": 2, "temperature": 1.0,
           "adapter": None, "nonce": NONCE}
    sent = []

    def post(url, body):
        if url.endswith("/lease"):
            return {"error": "hotkey not admitted: order closed"} if "/closed/" in url else {"jobs": [job]}
        sent.append(url)
        return {"ok": True}

    miner = TinkerMiner(hotkey="5Miner", sign=lambda b: "00", validator_hotkey="5V", generator=generator,
                        cache=AdapterCache(tmp_path), eos_ids=[2], post=post, wait_s=0)
    miner.set_markets(["http://front/rl/closed", "http://front/rl/open"])
    assert miner.run_once() == 1 and sent == ["http://front/rl/open/tinker/submit"]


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
