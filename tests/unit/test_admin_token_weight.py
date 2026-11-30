"""An order on a checkpoint the token weight table does not weigh writes its formula fallback there, flagged, so the
weight setter (which reads only the table) pays its tokens; a weighed checkpoint is left as it is."""
from __future__ import annotations

import reliquary.admin.service as service
from reliquary.infrastructure import task_registry_store as store
from reliquary.shared.token_weights import TokenWeights, parse_token_weights, render_token_weights, with_weight
from tests.unit.test_admin_eval_jobs import MODEL, REVISION, admin  # noqa: F401
from tests.unit.test_corpus_job_store import _FakeMultiObjectR2
from tests.unit.test_jobs_cli import bucket, registry  # noqa: F401
from tests.unit.test_order_pinned import _order, pins  # noqa: F401
from tests.unit.test_token_weights import DENSE_27B, REF

CHECKPOINT = f"{MODEL}@{REVISION}"
# A dense class of 8.1e9 parameters in its headers: 0.3 of the reference.
CONFIG_8B = {**DENSE_27B, "num_hidden_layers": 16}
COUNT_8B = 8_100_000_000


def _published(r2) -> TokenWeights:
    return parse_token_weights(r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY][0])


def test_an_order_on_an_unweighed_checkpoint_writes_its_fallback_flagged(admin, pins, monkeypatch):  # noqa: F811
    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    monkeypatch.setattr(service, "_ensure_token_weight", _real_ensure)
    admin.configs[CHECKPOINT] = CONFIG_8B
    admin.counts[CHECKPOINT] = COUNT_8B
    created = admin("POST", "/admin/v1/jobs", _order())
    assert created.status_code == 201, created.text
    published = _published(r2)
    assert dict(published.weights) == {CHECKPOINT: 0.3}
    assert published.fallback == {CHECKPOINT} and published.version == 1


def test_a_weighed_checkpoint_is_left_as_it_is_and_its_config_never_read(admin, pins, monkeypatch):  # noqa: F811
    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    monkeypatch.setattr(service, "_ensure_token_weight", _real_ensure)
    measured = with_weight(with_weight(TokenWeights(), REF, 1.0, reference=True), CHECKPOINT, 0.35)
    r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY] = (render_token_weights(measured), '"t1"')
    created = admin("POST", "/admin/v1/jobs", _order())         # admin.configs is empty: no read
    assert created.status_code == 201, created.text
    assert _published(r2) == measured


def test_a_fallback_that_cannot_be_had_never_stops_the_order(admin, pins, monkeypatch):  # noqa: F811
    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    monkeypatch.setattr(service, "_ensure_token_weight", _real_ensure)
    created = admin("POST", "/admin/v1/jobs", _order())         # no config for it
    assert created.status_code == 201, created.text
    assert store.TOKEN_WEIGHTS_OBJECT_KEY not in r2.objects


async def _real_ensure(checkpoint, *, estimate):
    return await store.ensure_token_weight(checkpoint, estimate=estimate)


def test_the_hub_reads_run_off_the_event_loop(admin, pins, monkeypatch):  # noqa: F811
    import asyncio

    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    monkeypatch.setattr(service, "_ensure_token_weight", _real_ensure)
    from reliquary.admin import token_weight_fallback as fallback

    threads, real = [], fallback.estimate_fallback

    def recorded(checkpoint, **readers):
        try:
            asyncio.get_running_loop()
            threads.append("on the event loop")
        except RuntimeError:
            threads.append("worker")
        return real(checkpoint, **readers)

    monkeypatch.setattr(fallback, "estimate_fallback", recorded)
    admin.configs[CHECKPOINT] = CONFIG_8B
    admin.counts[CHECKPOINT] = COUNT_8B
    created = admin("POST", "/admin/v1/jobs", _order())
    assert created.status_code == 201, created.text
    assert threads == ["worker"]


def test_a_dense_order_is_weighed_from_its_headers_and_a_moe_order_needs_a_measure(admin, pins,  # noqa: F811
                                                                                     monkeypatch):
    from unittest.mock import MagicMock

    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    monkeypatch.setattr(service, "_ensure_token_weight", _real_ensure)
    # Expert keys and a big text config on a dense class change nothing: the headers count.
    admin.configs[CHECKPOINT] = {**CONFIG_8B, "num_experts": 512, "num_experts_per_tok": 512,
                                 "text_config": {**CONFIG_8B, "num_hidden_layers": 400}}
    admin.counts[CHECKPOINT] = 600_000_000
    assert admin("POST", "/admin/v1/jobs", _order()).status_code == 201
    assert dict(_published(r2).weights) == {CHECKPOINT: 0.05}
    # A MoE class: no weight written, listed needs_measure, logged.
    r2.objects.clear()
    admin.configs[CHECKPOINT] = {"architectures": ["Qwen3MoeForCausalLM"]}
    logger = MagicMock()
    monkeypatch.setattr(service, "logger", logger)
    assert admin("POST", "/admin/v1/jobs", _order(job_id="order-eval-p2")).status_code == 201
    published = _published(r2)
    assert dict(published.weights) == {} and published.needs_measure == {CHECKPOINT}
    warned = " ".join(str(c.args[0]) % c.args[1:] for c in logger.warning.call_args_list)
    assert "needs a measure" in warned and CHECKPOINT in warned
