"""The loopback generate endpoint, over a fake turn core (no GPU)."""

import pytest
from fastapi.testclient import TestClient

from reliquary.miner.corpus_generate_server import (
    Finished,
    GenerateEngine,
    build_generate_app,
)

TERM = 1


class FakeCore:
    """Completes every request in one step: `n % 7 + 100` repeated, then TERM."""

    def __init__(self, fail=False):
        self.added, self._queue, self._fail = [], [], fail

    def add(self, request_id, prompt_ids, max_tokens):
        self.added.append((request_id, list(prompt_ids), max_tokens))
        self._queue.append((request_id, len(prompt_ids), max_tokens))

    def has_unfinished(self):
        return bool(self._queue)

    def step(self):
        out = []
        for request_id, n, cap in self._queue:
            if self._fail:
                out.append(Finished(request_id, error="recomputed"))
                continue
            tokens = tuple([100 + n % 7] * (min(cap, 3) - 1) + [TERM])
            out.append(Finished(request_id, tokens, tuple(-0.5 for _ in tokens), "stop", ("P",)))
        self._queue = []
        return out


@pytest.fixture
def served():
    core = FakeCore()
    engine = GenerateEngine(core, max_total_tokens=40, max_tokens_per_turn=8)
    engine.start()
    yield engine, core, TestClient(build_generate_app(engine, model_name="Qwen/Qwen3.8-27B"))
    engine.stop()


def _post(client, ids, session="s1", max_tokens=None):
    params = {} if max_tokens is None else {"max_tokens": max_tokens}
    headers = {} if session is None else {"X-Session-ID": session}
    return client.post("/inference/v1/generate", headers=headers,
                       json={"model": "Qwen/Qwen3.8-27B", "token_ids": ids, "sampling_params": params})


def test_a_turn_answers_in_the_renderers_shape(served):
    _, _, client = served
    choice = _post(client, [5, 6, 7]).json()["choices"][0]
    assert choice["token_ids"] == [103, 103, TERM] and choice["finish_reason"] == "stop"
    assert choice["logprobs"]["content"][0] == {"token": "token_id:103", "logprob": -0.5}
    renderers_client = pytest.importorskip("renderers.client")
    assert renderers_client._parse_completion_logprobs(choice, choice["token_ids"]) == [-0.5] * 3


def test_max_tokens_is_clamped_to_the_turn_and_total_budgets(served):
    _, core, client = served
    _post(client, [5] * 10, max_tokens=100)
    _post(client, [5] * 36, session="s2")
    assert [cap for _, _, cap in core.added] == [8, 4]


def test_a_prompt_with_no_room_left_is_refused(served):
    _, _, client = served
    assert _post(client, [5] * 40).status_code == 400


def test_a_turn_must_name_its_session(served):
    _, _, client = served
    assert _post(client, [5, 6], session=None).status_code == 400


def test_the_session_log_keeps_every_turn_and_notices_a_rewrite(served):
    engine, _, client = served
    first = _post(client, [5, 6, 7]).json()["choices"][0]["token_ids"]
    _post(client, [5, 6, 7] + first + [40, 41])
    log = engine.take_session("s1")
    assert [len(t.prompt_ids) for t in log.turns] == [3, 8] and log.linear
    assert log.turns[0].proofs == ("P",) and engine.take_session("s1") is None
    _post(client, [5, 6, 7], session="s3")
    _post(client, [9, 9, 9, 9, 9], session="s3")
    assert engine.take_session("s3").linear is False


def test_a_turn_that_cannot_be_proven_is_a_server_error():
    engine = GenerateEngine(FakeCore(fail=True), max_total_tokens=40, max_tokens_per_turn=8)
    engine.start()
    try:
        client = TestClient(build_generate_app(engine, model_name="Qwen/Qwen3.8-27B"))
        assert _post(client, [5, 6]).status_code == 500
    finally:
        engine.stop()


def test_models_reports_the_context_budget(served):
    _, _, client = served
    card = client.get("/v1/models").json()["data"][0]
    assert (card["id"], card["max_model_len"]) == ("Qwen/Qwen3.8-27B", 40)


# -- fix round 1 ---------------------------------------------------------------

import asyncio
import time
from types import SimpleNamespace

import torch

from reliquary.miner.corpus_generate_server import VllmTurnCore
from reliquary.miner.vllm_hidden_capture import HiddenStateCapture


def _wait(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class _Engine:
    def __init__(self, outputs):
        self.outputs, self.aborted = outputs, []

    def step(self):
        out, self.outputs = self.outputs, []
        return out

    def add_request(self, *a, **k):
        pass

    def abort_request(self, ids):
        self.aborted += list(ids)


def _core(engine, capture, prompt_len):
    core = VllmTurnCore.__new__(VllmTurnCore)
    core._engine, core._capture, core._prompt_len = engine, capture, dict(prompt_len)
    core._proof = SimpleNamespace(chunk_tokens=8, topk=2)
    core._stops = frozenset({1})
    return core


def _output(request_id, tokens=(7, 1)):
    comp = SimpleNamespace(token_ids=list(tokens), logprobs=None)
    return SimpleNamespace(request_id=request_id, finished=True, outputs=[comp], num_cached_tokens=0)


def _rows(capture, request_id, n):
    capture.record([request_id], {request_id: n}, torch.randn(n, 8))


def test_one_bad_output_does_not_fail_its_batch_mates():
    capture = HiddenStateCapture()
    _rows(capture, "a-1", 3 + 2 - 1)
    bad = _output("b-1")
    bad.outputs = None  # AttributeError / TypeError inside _finish
    core = _core(_Engine([bad, _output("a-1")]), capture, {"a": 3, "b": 3})
    results = core.step()
    by_id = {r.request_id: r for r in results}
    assert by_id["a"].error is None and by_id["a"].completion_ids == (7, 1)
    assert by_id["b"].error is not None


def test_orphan_capture_rows_are_swept_and_counted():
    capture = HiddenStateCapture()
    _rows(capture, "gone-1", 4)  # a request nobody tracks any more
    _rows(capture, "live-1", 4)  # still decoding
    core = _core(_Engine([]), capture, {"live": 4})
    assert core.pending_capture_count() == 2
    core.step()
    assert core.pending_capture_count() == 1
    core.abort("live")
    assert core.pending_capture_count() == 0 and core._engine.aborted == ["live"]


def test_a_proof_free_core_serves_a_recomputed_turn():
    # The async RL engine sends no span proof: a turn vLLM preempted and recomputed
    # has more rows than scheduled, which only the proof path has to refuse.
    core = _core(_Engine([_output("a-1", (7, 7, 1))]), None, {"a": 3})
    core._proof = None
    (done,) = core.step()
    assert done.error is None and done.completion_ids == (7, 7, 1) and done.proofs == ()
    assert done.finish_reason == "stop" and core.pending_capture_count() == 0


def test_running_requests_are_capped_to_what_the_kv_cache_holds():
    from reliquary.miner.corpus_generate_server import cap_running_to_kv_cache

    def llm(blocks):
        scheduler = SimpleNamespace(max_num_running_reqs=64)
        engine = SimpleNamespace(vllm_config=SimpleNamespace(cache_config=SimpleNamespace(
            num_gpu_blocks=blocks, block_size=16)), engine_core=SimpleNamespace(engine_core=SimpleNamespace(
                scheduler=scheduler)))
        return SimpleNamespace(llm_engine=engine), scheduler

    small, scheduler = llm(blocks=40_000)            # 640k tokens: 11 episodes of 57,344
    assert cap_running_to_kv_cache(small, 64, 57_344) == 11 and scheduler.max_num_running_reqs == 11
    big, scheduler = llm(blocks=400_000)
    assert cap_running_to_kv_cache(big, 64, 57_344) == 64 and scheduler.max_num_running_reqs == 64
    assert cap_running_to_kv_cache(SimpleNamespace(), 64, 57_344) == 64


def test_a_refused_add_leaves_no_prompt_length():
    class Refusing(_Engine):
        def add_request(self, *a, **k):
            raise ValueError("too long")

    core = _core(Refusing([]), HiddenStateCapture(), {})
    core._params = lambda **k: None
    core._sampling = {}
    with pytest.raises(Exception):
        core.add("r", [1, 2, 3], 4)
    assert core._prompt_len == {}


class SlowCore(FakeCore):
    """Never finishes until released; records aborts."""

    def __init__(self):
        super().__init__()
        self.aborted, self.release = [], False

    def step(self):
        return super().step() if self.release else []

    def has_unfinished(self):
        return bool(self._queue)

    def abort(self, request_id):
        self.aborted.append(request_id)
        self._queue = [q for q in self._queue if q[0] != request_id]


def test_dropping_a_session_aborts_its_turn_and_it_stays_dropped():
    core = SlowCore()
    engine = GenerateEngine(core, max_total_tokens=40, max_tokens_per_turn=8)
    engine.start()
    try:
        async def scenario():
            task = asyncio.ensure_future(engine.generate("s9", [5, 6], None))
            assert await asyncio.get_running_loop().run_in_executor(
                None, _wait, lambda: bool(core._queue))
            engine.drop_session("s9")
            with pytest.raises(RuntimeError):
                await task
            with pytest.raises(ValueError):
                await engine.generate("s9", [5, 6], None)
        asyncio.run(scenario())
        assert _wait(lambda: len(core.aborted) == 1)
        assert engine.take_session("s9") is None
    finally:
        engine.stop()


def test_a_cancelled_waiter_aborts_its_request():
    core = SlowCore()
    engine = GenerateEngine(core, max_total_tokens=40, max_tokens_per_turn=8)
    engine.start()
    try:
        async def scenario():
            task = asyncio.ensure_future(engine.generate("s8", [5, 6], None))
            assert await asyncio.get_running_loop().run_in_executor(
                None, _wait, lambda: bool(core._queue))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        asyncio.run(scenario())
        assert _wait(lambda: len(core.aborted) == 1)
    finally:
        engine.stop()


def test_a_request_whose_waiter_is_gone_is_never_added():
    core = FakeCore()
    engine = GenerateEngine(core, max_total_tokens=40, max_tokens_per_turn=8)
    engine._inbox.put(("add", "ghost", [1, 2], 4))  # no pending waiter
    engine.start()
    try:
        time.sleep(0.3)
        assert core.added == []
    finally:
        engine.stop()


class BrokenCore(FakeCore):
    def step(self):
        raise RuntimeError("cuda died")


def test_a_broken_engine_goes_unhealthy_and_refuses_fast():
    engine = GenerateEngine(BrokenCore(), max_total_tokens=40, max_tokens_per_turn=8)
    engine.start()
    try:
        client = TestClient(build_generate_app(engine, model_name="Qwen/Qwen3.8-27B"))
        for _ in range(6):
            assert _post(client, [5, 6]).status_code == 500
            if not engine.healthy:
                break
        assert _wait(lambda: not engine.healthy)
        response = _post(client, [5, 6])
        assert response.status_code == 500 and "unhealthy" in response.text
    finally:
        engine.stop()


def test_a_boolean_max_tokens_is_refused(served):
    _, _, client = served
    assert _post(client, [5, 6], max_tokens=True).status_code == 400


# -- images: the renderers client's `features` (vLLM's /inference/v1/generate schema) ---------------------------

# The shape `renderers.client._build_qwen_vl_features` posts for one image (kwargs_data: base64 msgpack items).
FEATURES = {"mm_hashes": {"image": ["h1"]}, "mm_placeholders": {"image": [{"offset": 2, "length": 3}]},
            "kwargs_data": {"image": ["a2l0ZW0="]}}


class ImageCore(FakeCore):
    def add(self, request_id, prompt_ids, max_tokens, features=None):
        super().add(request_id, prompt_ids, max_tokens)
        self.added[-1] += (features,)


def test_a_turns_image_features_reach_the_core():
    core = ImageCore()
    engine = GenerateEngine(core, max_total_tokens=40, max_tokens_per_turn=8)
    engine.start()
    try:
        client = TestClient(build_generate_app(engine, model_name="Qwen/Qwen3.8-27B"))
        body = {"model": "Qwen/Qwen3.8-27B", "token_ids": [5, 6, 9, 9, 9, 7], "sampling_params": {},
                "features": FEATURES}
        assert client.post("/inference/v1/generate", headers={"X-Session-ID": "s1"}, json=body).status_code == 200
        assert core.added[-1][1:] == ([5, 6, 9, 9, 9, 7], 8, FEATURES)
        assert _post(client, [5, 6]).status_code == 200 and core.added[-1][3] is None
    finally:
        engine.stop()


@pytest.mark.parametrize("features", [[], "x", 3])
def test_features_that_are_not_an_object_are_refused(served, features):
    _, core, client = served
    body = {"model": "Qwen/Qwen3.8-27B", "token_ids": [5, 6], "sampling_params": {}, "features": features}
    assert client.post("/inference/v1/generate", headers={"X-Session-ID": "s1"}, json=body).status_code == 400
    assert core.added == []


def _stub_vllm(monkeypatch):
    """vLLM 0.30's names the scale-out server decodes `features` with, recorded (no vLLM here)."""
    import sys
    import types

    from pydantic import BaseModel

    class PlaceholderRangeInfo(BaseModel):
        offset: int
        length: int

    class MultiModalFeatures(BaseModel):
        mm_hashes: dict[str, list[str]]
        mm_placeholders: dict[str, list[PlaceholderRangeInfo]]
        kwargs_data: dict[str, list[str | None]] | None = None
        mm_metadata: dict[str, list[str | None]] | None = None

    def mm_kwargs_from_features(features):
        return {m: [("item", d) for d in items] for m, items in (features.kwargs_data or {}).items()}

    modules = {
        "vllm.entrypoints.scale_out.token_in_token_out.protocol":
            {"MultiModalFeatures": MultiModalFeatures},
        "vllm.entrypoints.scale_out.token_in_token_out.mm_features":
            {"mm_kwargs_from_features": mm_kwargs_from_features},
        "vllm.inputs": {"mm_input": lambda **k: {"type": "multimodal", **k},
                        "TokensPrompt": lambda **k: {"type": "tokens", **k}},
        "vllm.multimodal.inputs": {"MultiModalKwargsItems": lambda d: ("items", d),
                                   "PlaceholderRange": lambda offset, length: (offset, length)},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


class _Recording(_Engine):
    def add_request(self, request_id, prompt, params):
        self.added = (request_id, prompt, params)


def _image_core(images=True):
    engine = _Recording([])
    core = _core(engine, None, {})
    core._params = lambda **k: k
    core._sampling, core._images = {}, images
    return core, engine


def test_an_image_turn_goes_to_vllm_as_its_multimodal_engine_input(monkeypatch):
    _stub_vllm(monkeypatch)
    core, engine = _image_core()
    core.add("r", [5, 6, 9, 9, 9, 7], 4, features=FEATURES)
    assert engine.added == ("r", {"type": "multimodal", "prompt_token_ids": [5, 6, 9, 9, 9, 7],
                                  "mm_kwargs": ("items", {"image": [("item", "a2l0ZW0=")]}),
                                  "mm_hashes": {"image": ["h1"]}, "mm_placeholders": {"image": [(2, 3)]}},
                            {"max_tokens": 4})
    assert core._prompt_len == {"r": 6}
    core.add("t", [5, 6], 4)
    assert engine.added[1] == {"type": "tokens", "prompt_token_ids": [5, 6]}


@pytest.mark.parametrize("features", [
    {**FEATURES, "mm_placeholders": {"image": [{"offset": 4, "length": 3}]}},      # past the prompt
    {**FEATURES, "kwargs_data": None},                                            # no pixels: a cache handle
    {**FEATURES, "kwargs_data": {"image": [None]}},
    {"mm_hashes": {"image": ["h1"]}},                                             # not the schema
])
def test_image_features_vllm_cannot_serve_here_are_refused(monkeypatch, features):
    _stub_vllm(monkeypatch)
    core, engine = _image_core()
    with pytest.raises(ValueError):
        core.add("r", [5, 6, 9, 9, 9, 7], 4, features=features)
    assert not hasattr(engine, "added") and core._prompt_len == {}


def test_a_core_started_without_images_refuses_image_features(monkeypatch):
    _stub_vllm(monkeypatch)
    core, engine = _image_core(images=False)
    with pytest.raises(ValueError, match="images"):
        core.add("r", [5, 6, 9, 9, 9, 7], 4, features=FEATURES)


@pytest.mark.parametrize("images", [False, True])
def test_a_vision_checkpoint_profiles_images_only_when_asked(monkeypatch, tmp_path, images):
    import json
    import sys
    import types

    seen = {}
    vllm = types.ModuleType("vllm")
    vllm.LLM = lambda **k: seen.update(k) or SimpleNamespace(llm_engine=None)
    vllm.SamplingParams = dict
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {}}))
    sampling = SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0)
    VllmTurnCore(str(tmp_path), sampling=sampling, proof=None, stop_token_ids=[1], max_total_tokens=64,
                 images=images)
    assert ("limit_mm_per_prompt" in seen) is not images
