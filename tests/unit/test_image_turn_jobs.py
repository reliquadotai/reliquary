"""Images on an episode's turn jobs: the validator's renderer images ride on each SampleJob to an engine that reads
them, and to the audit; text jobs and old bindings are unchanged."""
from __future__ import annotations

import base64
import io
import os
from types import SimpleNamespace

import pytest

from reliquary.base_market.episodes import Unsettled
from reliquary.base_market.turns import MarketGenerate, prompt_images
from reliquary.tinker_market import signing
from reliquary.tinker_market.jobs import JobBoard, SampleJob
from reliquary.tinker_market.store import _job_body, _job_of

PAD = 248056
DRAW = {"kind": "gumbel_max", "t": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}


def _png(width=512, height=512, color=(200, 30, 40)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


A, B = _png(), _png(256, 384, (10, 90, 200))


def _job(job_id="j1", images=()):
    return SampleJob(job_id=job_id, prompt_tokens=(1, 2, 3), num_samples=1, max_tokens=4, temperature=1.0, stop=(),
                     adapter=None, nonce="ab" * 16, images=tuple(images))


class _Clock:
    t = 100.0

    def __call__(self):
        return self.t


def test_only_a_miner_whose_engine_reads_enough_images_leases_an_image_job():
    board = JobBoard(vocab_size=100, lease_s=10, clock=_Clock())
    board.submit(_job("text"))
    board.submit(_job("two", images=(A, B)))
    assert [j["job_id"] for j in board.lease("m1", max_jobs=4)] == ["text"]
    assert board.lease("m2", max_jobs=4, max_images=1) == []
    [lease] = board.lease("m3", max_jobs=4, max_images=2)
    assert lease["job_id"] == "two" and lease["images"] == [A, B]


def test_a_text_job_leases_and_stores_as_before_and_an_image_job_keeps_its_images():
    assert "images" not in _job().lease_view() and "images" not in _job_body(_job())
    again = _job_of("j1", _job_body(_job(images=(A,))), 5.0)
    assert again.images == (A,) and _job_of("j1", _job_body(_job()), 5.0).images == ()


def test_a_lease_binding_covers_max_images_only_when_given():
    kw = dict(hotkey="h", at=1, max_jobs=2, adapters_held=(), validator_hotkey="v", path="/tinker/lease")
    assert signing.build_lease_binding(**kw) == signing.build_lease_binding(**kw, max_images=None)
    assert signing.build_lease_binding(**kw, max_images=2) != signing.build_lease_binding(**kw)
    assert signing.build_lease_binding(**kw, max_images=2) != signing.build_lease_binding(**kw, max_images=3)


class _ImageRenderer:
    stop_ids = frozenset({2})
    _images = True

    def __init__(self, images):
        self.images = list(images)


def _gen(renderer):
    market = SimpleNamespace(max_context=None)
    return MarketGenerate(market, order_id="o", renderer=renderer, episode_id="e", prompt_index=0, slot=0,
                          nonce="ab" * 16, draw=DRAW, max_tokens_per_turn=8, max_total_tokens=100, adapter=None,
                          timeout_s=1.0)


def test_a_turn_job_carries_the_renderers_images_and_its_record_keeps_them():
    renderer = _ImageRenderer([A])
    gen = _gen(renderer)
    job = gen._job([1, PAD, PAD, 3])
    assert job.images == (A,)
    gen.record(job, SimpleNamespace(sequences=[{"tokens": [7, 2], "stop_reason": "stop"}], miner="m"))
    assert gen.images == [A]
    renderer.images.append(B)
    assert gen._job([1, PAD, 3, PAD]).images == (A, B)
    text = SimpleNamespace(stop_ids=frozenset({2}), images=[A])      # a renderer that shows no images
    assert prompt_images(text) == [] and _gen(text)._job([1, 2]).images == ()


def test_an_unsettled_episode_keeps_its_last_contexts_and_its_pending_jobs_images():
    gen = _gen(_ImageRenderer([A]))
    first = gen._job([1, PAD, 3])
    gen.record(first, SimpleNamespace(sequences=[{"tokens": [7, 2], "stop_reason": "stop"}], miner="m"))
    gen.renderer.images.append(B)
    gen.pending = gen._job([1, PAD, 3, 7, 2, PAD])
    state = Unsettled.from_doc(Unsettled.of(gen, 0).doc())
    assert state.images == [A] and state.pending["images"] == [A, B]
    state.add(SimpleNamespace(sequences=[{"tokens": [9, 2]}], miner="m"))
    assert state.images == [A, B]
    plain = Unsettled(0, 0)
    assert "images" not in plain.doc() and Unsettled.from_doc(plain.doc()).images == []


CHECKPOINT = os.environ.get("RELIQUARY_TEST_QWEN4_CHECKPOINT")


@pytest.mark.skipif(not CHECKPOINT, reason="set RELIQUARY_TEST_QWEN4_CHECKPOINT (its tokenizer-compat/)")
def test_an_image_engine_gets_one_pad_per_image_and_the_images():
    pytest.importorskip("reliquary_harness.images")
    from reliquary.miner.vllm_generation import VLLMRolloutGenerator

    generator = VLLMRolloutGenerator(CHECKPOINT, engine=object(), images=2)
    assert generator._settings["limit_mm_per_prompt"] == {"image": 2, "video": 0}
    assert "skip_tokenizer_init" not in generator._settings and generator._settings["trust_remote_code"]
    ids = [9, PAD, PAD, PAD, 8, PAD, PAD, 7]
    engine_input = generator._engine_input(ids, [A, B])
    assert engine_input["prompt_token_ids"] == [9, PAD, 8, PAD, 7]
    assert [im.size for im in engine_input["multi_modal_data"]["image"]] == [(512, 512), (256, 384)]
    assert generator._engine_input([1, 2], None) == {"prompt_token_ids": [1, 2]}
    with pytest.raises(ValueError, match="placeholder runs"):
        generator._engine_input(ids, [A])
    with pytest.raises(ValueError, match="reads 2"):
        generator._engine_input(ids, [A, B, A])
    text = VLLMRolloutGenerator(CHECKPOINT, engine=object())
    assert text._settings["limit_mm_per_prompt"] == {"image": 0, "video": 0} and text._settings["skip_tokenizer_init"]
    with pytest.raises(ValueError, match="reads 0"):
        text._engine_input(ids, [A, B])


def test_the_gateway_market_sampler_finds_its_draw_keys():
    from reliquary.tinker_market.miner import draw_keys

    keys = draw_keys("ab" * 16, 1, 3)
    assert len(keys) == 3 and keys == draw_keys("ab" * 16, 1, 3) and keys != draw_keys("ab" * 16, 0, 3)
