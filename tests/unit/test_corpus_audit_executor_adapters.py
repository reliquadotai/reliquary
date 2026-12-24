"""The audit executor scores with the sequence's adapter and routing, and load-tests adapters."""

from __future__ import annotations

import asyncio
import hashlib
import io
import tarfile
from types import SimpleNamespace

import httpx
import pytest
import torch
from torch import nn

from reliquary.base_market.draw import audit_spec
from reliquary.moe.routing import RoutingShape, encode_routing
from reliquary.validator import corpus_audit
from reliquary.validator.corpus_audit_executor import AdapterCache, AuditExecutor
from reliquary.validator.corpus_audit_protocol import AUDIT_PROTOCOL_V3, ITEM_ERROR, AuditLease

DRAW = audit_spec("0" * 32, 0, None, 1.0).to_wire()
SHA_A, SHA_B = "a" * 64, "b" * 64


def _tar(payload: bytes = b"{}") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4)

    def forward(self, input_ids=None):
        return input_ids


def _item(tokens, adapter=None, routing=None, load_test=None):
    return {"tokens": tokens, "prompt_len": 2, "proofs": [], "draw": DRAW,
            **({"adapter": {"sha256": adapter, "url": "https://x/" + adapter}} if adapter else {}),
            **({"routing": routing} if routing else {}), **({"load_test": True} if load_test else {})}


def _lease(items):
    return AuditLease.model_validate({
        "protocol": AUDIT_PROTOCOL_V3, "lease_id": "1" * 32, "model_id": "m", "model_revision": "r",
        "chunk_tokens": 8, "topk": 4, "expires_at": 1e12, "items": items, "dtype": "bfloat16"})


def _executor(model, **kw):
    ex = AuditExecutor(http=None, executor_id="e", token="t", model_id="m", model_revision="r",
                       prefix="/rl/internal/audit", base_market=True, **kw)
    ex._models = {"bfloat16": model}
    return ex


@pytest.fixture
def events(monkeypatch):
    log = []

    def fake_score(model, rows, **kw):
        log.append(("score", len(rows)))
        return [("ok", ()) for _ in rows], 0.0, 0.0

    monkeypatch.setattr(corpus_audit, "score_sequences", fake_score)
    return log


def test_items_grouped_by_adapter_attach_detach(events):
    def attach(model, path):
        events.append(("attach", path.name))
        return lambda: events.append(("detach", path.name))

    cache = SimpleNamespace(path=lambda sha, url: SimpleNamespace(name=sha[:1]))
    ex = _executor(_Model(), adapters=cache, attach=attach)
    out = ex._score(_lease([_item([1, 2, 3], SHA_A), _item([1, 2, 4]), _item([1, 2, 5], SHA_A),
                            _item([1, 2, 6], SHA_B)]))
    assert [o["status"] for o in out] == ["ok"] * 4
    assert events == [("attach", "a"), ("score", 2), ("detach", "a"), ("score", 1),
                      ("attach", "b"), ("score", 1), ("detach", "b")]


def test_adapter_cache_verifies_sha(tmp_path):
    data = _tar()
    sha = hashlib.sha256(data).hexdigest()
    fetched = []
    cache = AdapterCache(tmp_path, lambda url: fetched.append(url) or data, max_items=1)
    path = cache.path(sha, "u1")
    assert (path / "adapter_config.json").exists()
    assert cache.path(sha, "u1") == path and fetched == ["u1"]
    with pytest.raises(ValueError, match="sha256"):
        AdapterCache(tmp_path / "b", lambda url: data).path("0" * 64, "u")
    other = _tar(b"x")
    cache._fetch = lambda url: other
    cache.path(hashlib.sha256(other).hexdigest(), "u2")
    assert not (tmp_path / sha).exists()      # least recently used dropped past max_items


def test_load_test_item_reports_ok_and_error(monkeypatch):
    posted = []

    class Http:
        async def post(self, url, json=None, headers=None, timeout=None):
            posted.append((url, json))
            return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    def attach(model, path):
        if path.name == "b":
            raise KeyError("model.layers.0.q_proj")
        return lambda: None

    cache = SimpleNamespace(path=lambda sha, url: SimpleNamespace(name=sha[:1]))
    ex = _executor(_Model(), adapters=cache, attach=attach)
    ex._http, ex._admin_url = Http(), "https://admin"

    async def run():
        for sha in (SHA_A, SHA_B):
            lease = _lease([_item([1] * 20, sha, load_test=True)])
            s, ok, detail = ex._load_test(lease)
            await ex._report_load_test(s, ok, detail)

    asyncio.run(run())
    assert posted[0] == (f"https://admin/admin/v1/adapters/{SHA_A}/load-test", {"ok": True})
    assert posted[1][0].endswith(f"{SHA_B}/load-test")
    assert posted[1][1]["ok"] is False and "q_proj" in posted[1][1]["detail"]


def test_routing_installed_per_item_on_replay_base(events):
    shape = RoutingShape(layers=2, top_k=2, experts=8)
    routing = lambda rows: encode_routing(bytes([0, 1] * (rows * 2)))  # noqa: E731

    class Replay:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("exit")

        def set(self, canonical, rows, prompt_len):
            events.append(("set", len(canonical), rows, prompt_len))

        def clear(self):
            events.append("clear")

        def stats(self):
            return 3, 100

    ex = _executor(_Model(), routing_shape=shape, replay_for=lambda model: Replay())
    out = ex._score(_lease([_item([1, 2, 3, 4], routing=routing(3)), _item([1, 2, 3]),
                            _item([1, 2, 3], routing=routing(2))]))
    assert [o["status"] for o in out] == ["ok", "error", "ok"]
    assert [o.get("routing") for o in out] == [{"cells_over": 3, "cells": 100}, None,
                                               {"cells_over": 3, "cells": 100}]
    assert events == ["enter", ("set", 12, 3, 2), ("score", 1), "clear", "clear",
                      ("set", 8, 2, 2), ("score", 1), "clear", "exit"]


def test_single_turn_items_are_replayed_in_one_batch(events):
    """A replay base's single-turn items go to the scorer together, each under its own claim; a bad routing, a
    twin of another item's tokens and an episode stay alone."""
    shape = RoutingShape(layers=2, top_k=2, experts=8)
    routing = lambda rows: encode_routing(bytes([0, 1] * (rows * 2)))  # noqa: E731

    class Replay:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("exit")

        def set_many(self, entries):
            events.append(("set_many", [(len(t), rows, p) for t, _c, rows, p in entries]))

        def stats_of(self, j):
            return j, 10 * (j + 1)

        def set(self, canonical, rows, prompt_len):
            events.append(("set", rows))

        def stats(self):
            return 7, 70

        def clear(self):
            events.append("clear")

    ex = _executor(_Model(), routing_shape=shape, replay_for=lambda model: Replay())
    out = ex._score(_lease([_item([1, 2, 3, 4], routing=routing(3)), _item([1, 2, 3]),
                            _item([5, 6, 7], routing=routing(2)), _item([1, 2, 3, 4], routing=routing(3))]))
    assert [o["status"] for o in out] == ["ok", "error", "ok", "ok"]
    assert [o.get("routing") for o in out] == [{"cells_over": 0, "cells": 10}, None,
                                               {"cells_over": 1, "cells": 20}, {"cells_over": 7, "cells": 70}]
    assert events == ["enter", ("set_many", [(4, 3, 2), (3, 2, 2)]), ("score", 2), "clear",
                      ("set", 3), ("score", 1), "clear", "exit"]


def test_a_long_sequence_is_replayed_alone(events, monkeypatch):
    from reliquary.validator import corpus_audit_executor

    monkeypatch.setattr(corpus_audit_executor, "REPLAY_BATCH_MAX_TOKENS", 3)
    shape = RoutingShape(layers=2, top_k=2, experts=8)
    routing = lambda rows: encode_routing(bytes([0, 1] * (rows * 2)))  # noqa: E731

    class Replay:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set_many(self, entries):
            events.append(("set_many", len(entries)))

        def stats_of(self, j):
            return 0, 1

        def set(self, canonical, rows, prompt_len):
            events.append(("set", rows))

        def stats(self):
            return 0, 1

        def clear(self):
            pass

    ex = _executor(_Model(), routing_shape=shape, replay_for=lambda model: Replay())
    ex._score(_lease([_item([1, 2, 3, 4], routing=routing(3)), _item([5, 6, 7], routing=routing(2)),
                      _item([8, 9, 10], routing=routing(2))]))
    assert events == [("set_many", 2), ("score", 2), ("set", 3), ("score", 1)]


def test_a_failed_batch_is_replayed_one_by_one(events, monkeypatch):
    shape = RoutingShape(layers=2, top_k=2, experts=8)
    routing = lambda rows: encode_routing(bytes([0, 1] * (rows * 2)))  # noqa: E731

    class Replay:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set_many(self, entries):
            raise ValueError("a forward holds a sequence the replay was not given")

        def set(self, canonical, rows, prompt_len):
            events.append(("set", rows))

        def stats(self):
            return 1, 2

        def clear(self):
            pass

    ex = _executor(_Model(), routing_shape=shape, replay_for=lambda model: Replay())
    out = ex._score(_lease([_item([1, 2, 3, 4], routing=routing(3)), _item([5, 6, 7], routing=routing(2))]))
    assert [o.get("routing") for o in out] == [{"cells_over": 1, "cells": 2}] * 2
    assert events == [("set", 3), ("score", 1), ("set", 2), ("score", 1)]


def _with_tower():
    from reliquary.shared.modeling import VISION_AUDIT_MARK

    model = _Model()
    setattr(model, VISION_AUDIT_MARK, True)
    return model


@pytest.mark.parametrize("replayed", [True, False])
def test_an_item_with_images_is_an_error_on_a_model_without_its_vision_tower(monkeypatch, events, replayed):
    """A text model takes pixel values and ignores them: the item is ours to retry, the text beside it is scored."""
    from contextlib import nullcontext

    from reliquary.shared import vision_inputs

    monkeypatch.setattr(vision_inputs, "commit_vision", lambda commit, model, device=None: {"pixel_values": None})
    shape = RoutingShape(layers=2, top_k=2, experts=8)
    routing = lambda rows: encode_routing(bytes([0, 1] * (rows * 2)))  # noqa: E731

    class Replay(nullcontext):
        set = stats = clear = staticmethod(lambda *a, **kw: (0, 1))

    ex = _executor(_Model(), routing_shape=shape if replayed else False, replay_for=lambda model: Replay())
    out = ex._score(_lease([_item([1, 2, 3, 4], routing=routing(3)),
                            {**_item([5, 6, 7], routing=routing(2)), "images": ["data:image/png;base64,AA"]}]))
    assert [o["status"] for o in out] == ["ok", ITEM_ERROR] and "vision tower" in out[1]["detail"]
    assert events == [("score", 1)]


def test_an_item_with_images_is_replayed_alone_with_its_images(monkeypatch):
    """Never in a batch, which reads text only: the two text items go together, it goes through the whole model."""
    from reliquary.shared import vision_inputs

    shape, log = RoutingShape(layers=2, top_k=2, experts=8), []
    routing = lambda rows: encode_routing(bytes([0, 1] * (rows * 2)))  # noqa: E731
    monkeypatch.setattr(vision_inputs, "commit_vision",
                        lambda commit, model, device=None: {"pixel_values": commit["images"]})

    def fake_score(model, rows, **kw):
        log.append(("score", [len(r[0]) for r in rows], corpus_audit._VISION.get()))
        return [("ok", ()) for _ in rows], 0.0, 0.0

    monkeypatch.setattr(corpus_audit, "score_sequences", fake_score)

    class Replay:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set_many(self, entries):
            log.append(("set_many", [len(t) for t, *_ in entries]))

        def stats_of(self, j):
            return j, 1

        def set(self, canonical, rows, prompt_len):
            log.append(("set", rows))

        def stats(self):
            return 5, 9

        def clear(self):
            pass

    image = "data:image/png;base64,AA"
    ex = _executor(_with_tower(), routing_shape=shape, replay_for=lambda model: Replay())
    out = ex._score(_lease([_item([1, 2, 3, 4], routing=routing(3)),
                            {**_item([5, 6, 7, 8, 9], routing=routing(4)), "images": [image]},
                            _item([5, 6, 7], routing=routing(2))]))
    assert [o["routing"] for o in out] == [{"cells_over": 0, "cells": 1}, {"cells_over": 5, "cells": 9},
                                           {"cells_over": 1, "cells": 1}]
    assert log == [("set_many", [4, 3]), ("score", [4, 3], None),
                   ("set", 4), ("score", [5], {"pixel_values": [image]})]


def test_load_test_item_without_adapter_is_an_error_result():
    ex = _executor(_Model())
    sha, ok, detail = ex._load_test(_lease([_item([1] * 20, load_test=True)]))
    assert (sha, ok) == ("", False) and "adapter" in detail
    corpus = AuditExecutor(http=None, executor_id="e", token="t", model_id="m", model_revision="r")
    corpus._models = {"bfloat16": _Model()}
    assert corpus._load_test(_lease([_item([1] * 20, SHA_A, load_test=True)]))[1] is False


def test_detach_runs_when_scoring_raises(monkeypatch, events):
    def boom(model, rows, **kw):
        raise RuntimeError("cuda")

    monkeypatch.setattr(corpus_audit, "score_sequences", boom)

    def attach(model, path):
        events.append("attach")
        return lambda: events.append("detach")

    cache = SimpleNamespace(path=lambda sha, url: SimpleNamespace(name=sha[:1]))
    ex = _executor(_Model(), adapters=cache, attach=attach)
    out = ex._score(_lease([_item([1, 2, 3], SHA_A)]))
    assert [o["status"] for o in out] == ["error"] and events == ["attach", "detach"]


def _episode_item(tokens, spans, draws, routing=None):
    return {"tokens": tokens, "prompt_len": spans[0][0], "proofs": [], "spans": [list(s) for s in spans],
            "draw": draws[0], "span_draws": draws, **({"routing": routing} if routing else {})}


def test_executor_returns_span_draws():
    """Each turn of an episode scored under its own draw (its offset): a turn drawn from another draw fails alone."""
    from reliquary.corpus import draw_audit, eval_draw
    from reliquary.environment import forced_sampling as fs
    from tests.unit.test_draw_only_audit import tiny

    model = tiny()
    nonce = "c4" * 16

    def extend(tokens, spec, n):
        u = spec.uniforms(n)
        with torch.no_grad():
            for t in range(n):
                hidden = model.model(torch.tensor([tokens])).last_hidden_state[:, -1]
                logits = hidden.float() @ model.lm_head.weight.float().T
                tokens.append(int(fs.pick_rows(logits, [u[t]], draw=fs.DRAW_GUMBEL_MAX)[0]))
        return tokens

    def episode(second_slot):
        tokens = extend(list(range(10, 18)), audit_spec(nonce, 0, None, 1.0, 0), 12)
        tokens += [200, 201]                                          # the observation between turns
        return extend(tokens, audit_spec(nonce, second_slot, None, 1.0, 12), 12)

    spans = [(8, 20), (22, 34)]
    draws = [audit_spec(nonce, 0, None, 1.0, 0).to_wire(), audit_spec(nonce, 0, None, 1.0, 12).to_wire()]
    ex = _executor(model)
    honest, forged = ex._score(_lease([_episode_item(episode(0), spans, draws),
                                       _episode_item(episode(1), spans, draws)]))
    verdicts = []
    for out in (honest, forged):
        assert out["status"] == "ok" and "draw" not in out and len(out["span_draws"]) == 2
        assert [d["positions"] for d in out["span_draws"]] == [12, 12]
        verdicts.append([eval_draw.judge([draw_audit.diagnostics_from_wire(d)])[0] for d in out["span_draws"]])
    assert verdicts == [[True, True], [True, False]]
    # one draw for the whole trajectory (offset 0, positions across turns) reads the same turns alike
    [whole] = ex._score(_lease([{**_episode_item(episode(0), spans, draws), "span_draws": None}]))
    assert whole["draw"]["positions"] == 24 and whole["draw"]["exact"] >= 23


def test_episode_item_on_replay_base_returns_each_turns_routing(monkeypatch):
    shape = RoutingShape(layers=2, top_k=2, experts=8)
    seen = []

    class Replay:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def set(self, canonical, rows, prompt_len):
            seen.append(("set", rows, prompt_len))

        def clear(self):
            pass

        def stats(self):
            return 3, 40

        def stats_between(self, lo, hi):
            seen.append(("between", lo, hi))
            return hi - lo - 1, (hi - lo) * 2

    def fake_score(model, rows, **kw):
        [(tokens, prompt_len, proofs, spans, specs)] = rows
        assert isinstance(specs, list) and len(specs) == len(spans)
        good = {"positions": 1, "stochastic": 1, "exact": 1, "max_miss": 0.0, "last_miss": 0.0}
        return [("ok", (), [good] * len(spans))], 0.0, 0.0

    monkeypatch.setattr(corpus_audit, "score_sequences", fake_score)
    ex = _executor(_Model(), routing_shape=shape, replay_for=lambda model: Replay())
    tokens = list(range(1, 13))
    [out] = ex._score(_lease([_episode_item(tokens, [(3, 6), (8, 12)], [DRAW, DRAW],
                                            routing=encode_routing(bytes([0, 1] * 22)))]))
    assert out["status"] == "ok" and len(out["span_draws"]) == 2
    assert out["span_routing"] == [{"cells_over": 2, "cells": 6}, {"cells_over": 3, "cells": 8}]
    assert seen == [("set", 11, 3), ("between", 2, 5), ("between", 7, 11)]


def test_span_draws_need_as_many_spans():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _lease([{**_episode_item([1, 2, 3, 4, 5], [(2, 3), (4, 5)], [DRAW, DRAW]), "span_draws": [DRAW]}])
    with pytest.raises(ValidationError):
        _lease([{**_episode_item([1, 2, 3, 4, 5], [(2, 3)], [DRAW]), "spans": None}])


def test_a_base_market_executor_tags_its_claim_and_drops_the_tag_for_an_older_control():
    from reliquary.validator.corpus_audit_executor import V3_RETRY_SECONDS
    from reliquary.validator.corpus_audit_protocol import AUDIT_PROTOCOL_V4, AUDIT_SPAN_DRAWS

    claims, now, upgraded = [], [0.0], [False]

    class Http:
        async def post(self, path, json=None, **kw):
            claims.append(list(json.get("protocols") or []))
            refused = AUDIT_SPAN_DRAWS in claims[-1] and not upgraded[0]
            return type("R", (), {"status_code": 422 if refused else 204, "raise_for_status": lambda self: None,
                                  "json": lambda self: {}})()

    ex = AuditExecutor(http=Http(), executor_id="e", token="t", model_id="m", model_revision="r",
                       prefix="/rl/internal/audit", base_market=True, load_model=lambda m, r: None,
                       clock=lambda: now[0])
    ex.heartbeat_if_due = lambda: asyncio.sleep(0)
    asyncio.run(ex.step())
    assert claims[0][-1] == AUDIT_SPAN_DRAWS and AUDIT_PROTOCOL_V4 in claims[1]
    assert AUDIT_SPAN_DRAWS not in claims[1], "only the tag is dropped, the draws stay"
    upgraded[0] = True
    now[0] += V3_RETRY_SECONDS + 1
    asyncio.run(ex.step())
    assert claims[-1][-1] == AUDIT_SPAN_DRAWS


def test_the_images_tag_refused_by_an_older_control_is_offered_again_later(monkeypatch):
    from reliquary.validator.corpus_audit_executor import IMAGES_ENV, V3_RETRY_SECONDS
    from reliquary.validator.corpus_audit_protocol import AUDIT_IMAGES, AUDIT_SPAN_DRAWS

    monkeypatch.setenv(IMAGES_ENV, "1")
    claims, now, upgraded = [], [0.0], [False]

    class Http:
        async def post(self, path, json=None, **kw):
            claims.append(list(json["protocols"]))
            refused = AUDIT_IMAGES in claims[-1] and not upgraded[0]
            return type("R", (), {"status_code": 422 if refused else 204, "raise_for_status": lambda self: None,
                                  "json": lambda self: {}})()

    ex = AuditExecutor(http=Http(), executor_id="e", token="t", model_id="m", model_revision="r",
                       prefix="/rl/internal/audit", base_market=True, load_model=lambda m, r: None,
                       clock=lambda: now[0])
    ex.heartbeat_if_due = lambda: asyncio.sleep(0)
    asyncio.run(ex.step())
    assert claims[0][-1] == AUDIT_IMAGES and claims[1][-1] == AUDIT_SPAN_DRAWS
    asyncio.run(ex.step())
    assert claims[2] == claims[1], "not offered at every claim"
    upgraded[0] = True
    now[0] += V3_RETRY_SECONDS + 1
    asyncio.run(ex.step())
    assert claims[3] == claims[0]


def test_a_base_market_executor_names_its_base_on_every_call():
    ex = AuditExecutor(http=None, executor_id="e", token="t", model_id="Org/M", model_revision="r", base_market=True)
    assert ex._headers["X-Reliquary-Base"] == "Org/M@r" and ex._headers["Authorization"] == "Bearer t"
    corpus = AuditExecutor(http=None, executor_id="e", token="t", model_id="m", model_revision="r")
    assert "X-Reliquary-Base" not in corpus._headers
