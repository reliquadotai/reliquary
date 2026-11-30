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
# About 7.9e9 active parameters: 0.3 of the reference.
CONFIG_8B = {**DENSE_27B, "num_hidden_layers": 16}


def _published(r2) -> TokenWeights:
    return parse_token_weights(r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY][0])


def test_an_order_on_an_unweighed_checkpoint_writes_its_fallback_flagged(admin, pins, monkeypatch):  # noqa: F811
    r2 = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: r2)
    monkeypatch.setattr(service, "_ensure_token_weight", _real_ensure)
    admin.configs[CHECKPOINT] = CONFIG_8B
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


async def _real_ensure(checkpoint, *, read_config):
    return await store.ensure_token_weight(checkpoint, read_config=read_config)
