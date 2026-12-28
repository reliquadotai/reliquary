"""Agentic episodes on Qwen4: registry versions played by native@1 in Qwen4's own chat format.

``environment/agentic_swe.py`` is part of the signed-bash harness digest and never edited: the qwen4 native digest
and its renderer are served beside it, from ``agentic.renderers``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

needs_sandbox = pytest.mark.skipif(importlib.util.find_spec("reliquary_sandbox") is None,
                                   reason="needs reliquary_sandbox")

ROOT = Path(__file__).resolve().parents[2]
Q4, Q38, Q9 = "Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-9B"
QWEN4_DIGEST = "1aace6946605d905dacdd028737ffbc996fa4807fd8beb4df0e1fc68541b9f4e"
TEXT_ONLY_QWEN4_DIGEST = "d0b85bac02d4c8efa2df06d9cd3f42515b0648e1dc46658f73f9ef9e4bd9f45b"   # 60488cf
QWEN4_PIN = {"id": "native", "version": "1", "digest": QWEN4_DIGEST}
QWEN4_RENDERER = "reliquary-harness:qwen4@1"
AGENTIC_SWE_SHA256 = "cbeb95f0d34a70256b003add602207bbf6201a3cede8e24db687d62314d0fc6a"


@pytest.fixture(autouse=True)
def _native_switch_on(monkeypatch):
    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "1")


def test_agentic_swe_keeps_its_bytes():
    """Its bytes are in the signed-bash harness digest: an edit re-seals every sealed set."""
    actual = hashlib.sha256((ROOT / "reliquary/environment/agentic_swe.py").read_bytes()).hexdigest()
    assert actual == AGENTIC_SWE_SHA256


def test_any_import_of_agentic_swe_serves_the_qwen4_digest():
    code = ("import reliquary.environment.agentic_swe as a; "
            f"print(a.harness_pin_refusal({QWEN4_PIN!r}, variants=False)); print(a.NATIVE_DIGESTS['qwen4'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env=os.environ, check=True).stdout.split()
    assert out == ["None", QWEN4_DIGEST]


def test_the_qwen4_pin_names_the_qwen4_family_and_legacy_digests_stay():
    from reliquary.environment import agentic_swe

    assert agentic_swe.NATIVE_DIGESTS == {
        "qwen38": "f4931446753766c52d8f71f038e7f9027bb740143902fc531bea85f4fc233925",
        "qwen35": "c4d910396b842e87b16d2972525777ad8321de7f4cccdfc347f4625c0fe2bdb1",
        "qwen4": QWEN4_DIGEST}
    assert agentic_swe.harness_refusal() is None
    family = agentic_swe._native_family(QWEN4_PIN)
    assert family.name == "qwen4" and family.renderer == QWEN4_RENDERER


def test_a_job_pinned_at_the_text_only_qwen4_digest_is_still_served_as_qwen4():
    from reliquary.environment import agentic_swe

    old = {**QWEN4_PIN, "digest": TEXT_ONLY_QWEN4_DIGEST}
    assert agentic_swe.harness_pin_refusal(old, variants=False) is None
    assert agentic_swe._native_family(old).name == "qwen4"
    assert agentic_swe.harness_pin_refusal({**QWEN4_PIN, "digest": "0" * 64}, variants=False) is not None


def test_the_native_base_renders_qwen4_with_its_own_module_and_qwen38_as_before(monkeypatch):
    import reliquary_harness.family_renderers as family_renderers
    import reliquary_harness.qwen as harness_qwen

    from reliquary.environment import agentic_swe

    calls = []
    monkeypatch.setattr(family_renderers, "build_family_renderer",
                        lambda d, family: calls.append(("family", d, family.name)) or "q4")
    monkeypatch.setattr(harness_qwen, "build_renderer",
                        lambda d, spec, family=None: calls.append(("qwen", d, family.name)) or "q38")
    agentic_swe._native_base.cache_clear()
    try:
        assert agentic_swe._native_base("/ckpt4", "qwen4")[0] == "q4"
        assert agentic_swe._native_base("/ckpt38", "qwen38")[0] == "q38"
    finally:
        agentic_swe._native_base.cache_clear()
    assert calls == [("family", "/ckpt4", "qwen4"), ("qwen", "/ckpt38", "qwen38")]


QWEN4_CHECKPOINT = os.environ.get("RELIQUARY_TEST_QWEN4_CHECKPOINT")


@pytest.mark.skipif(not QWEN4_CHECKPOINT, reason="set RELIQUARY_TEST_QWEN4_CHECKPOINT (its tokenizer-compat/)")
@needs_sandbox
def test_a_qwen4_job_renders_a_harbor_tasks_record0_in_qwen4s_format():
    from reliquary_sandbox.env_spec_build import build_env_spec_explained

    from reliquary.environment.agentic_swe import NativeRenderers, _native_base

    (env_spec, _routes), why = build_env_spec_explained(dict(BUILDABLE))
    assert why is None
    renderers = NativeRenderers(QWEN4_PIN, QWEN4_CHECKPOINT)
    assert renderers.family.name == "qwen4" and renderers.image_pad_id == 248056   # reads images
    renderer = renderers.for_record0({"env_spec": env_spec})
    text = _native_base(QWEN4_CHECKPOINT, "qwen4")[0]._tokenizer.decode(renderer.initial_ids(None))
    assert text.startswith("<|im_start|>system\nReasoning effort is set to high.")
    assert "<tools>" in text and '"name": "bash"' in text and "<|im_start|>user\nFix the bug.<|im_end|>" in text
    assert text.endswith("<|im_start|>assistant\n<think>")


def test_qwen4_is_open_for_agentic_and_lora_rl_with_its_harness_renderer():
    from reliquary.models.registry import family_for_repo

    family = family_for_repo(Q4)
    assert family.renderer == "reliquary-harness:qwen4@"
    assert family.tasks["agentic"] == "open" and family.tasks["rl_lora"] == "open"


def test_turn_renderer_refusals_on_qwen4():
    from reliquary.agentic import renderers
    from reliquary.environment import agentic_swe

    assert renderers.base_turn_renderer_refusal(Q4) is None
    assert renderers.turn_renderer_refusal(Q4, QWEN4_PIN) is None
    qwen38 = {"id": "native", "version": "1", "digest": agentic_swe.NATIVE_DIGESTS["qwen38"]}
    assert "family" in renderers.turn_renderer_refusal(Q4, qwen38)
    assert "qwen38" in renderers.turn_renderer_refusal(Q4, None)        # bash-vf renders Qwen3.8's template
    assert renderers.turn_renderer_refusal(Q38, None) is None
    assert renderers.turn_renderer_refusal(Q38, QWEN4_PIN) is not None


def test_the_episode_renderer_of_a_pin_on_a_base():
    from reliquary.agentic import renderers
    from reliquary.environment import agentic_swe

    assert renderers.episode_renderer_id(QWEN4_PIN) == QWEN4_RENDERER
    assert renderers.episode_renderer_id(None) == "renderers:qwen38@0.1.11"
    qwen38 = {"id": "native", "version": "1", "digest": agentic_swe.NATIVE_DIGESTS["qwen38"]}
    assert renderers.episode_renderer_id(qwen38) == "renderers:qwen38@0.1.11"


def test_an_episode_renderer_of_the_harness_must_come_with_its_native_pin():
    from reliquary.agentic import renderers

    assert renderers.episode_pin_refusal(QWEN4_RENDERER, QWEN4_PIN) is None
    assert renderers.episode_pin_refusal(QWEN4_RENDERER, None) is not None
    from reliquary_harness.spec import get_spec

    step = get_spec("openenv-step", "2")
    assert renderers.episode_pin_refusal(QWEN4_RENDERER, {"id": step.id, "version": step.version,
                                                          "digest": step.digest}) is not None
    # A renderers template keeps its rules (agentic_swe.episode_support_refusal).
    assert renderers.episode_pin_refusal("renderers:qwen38@0.1.11", None) is None


def test_the_family_episode_entry_for_the_platform():
    from reliquary.agentic import renderers
    from reliquary.environment import agentic_swe
    from reliquary.models.registry import family_by_id

    q4 = renderers.family_episode(family_by_id("qwen4-35b-a3b"))
    assert q4 == {"native": {"renderer": QWEN4_RENDERER, "harness_spec": QWEN4_PIN}, "legacy": None,
                  "native_enabled": True}
    q38 = renderers.family_episode(family_by_id("qwen3.8-27b"))
    assert q38["legacy"] == {"renderer": "renderers:qwen38@0.1.11"}
    assert q38["native"]["harness_spec"]["digest"] == agentic_swe.NATIVE_DIGESTS["qwen38"]
    assert renderers.family_episode(family_by_id("qwen3-8b")) is None   # no turn renderer


def test_the_models_route_carries_each_familys_episode_entry():
    from reliquary.agentic import renderers
    from reliquary.models import registry

    doc = renderers.with_episode_entries(registry.to_document())
    q4 = next(f for f in doc["families"] if f["id"] == "qwen4-35b-a3b")
    assert q4["episode"]["native"]["renderer"] == QWEN4_RENDERER and q4["episode"]["legacy"] is None


def test_the_episode_contract_accepts_a_harness_renderer():
    from reliquary.corpus.job import _RENDERER_RE

    assert _RENDERER_RE.match(QWEN4_RENDERER) and _RENDERER_RE.match("renderers:qwen38@0.1.11")
    assert not _RENDERER_RE.match("reliquary-harness:qwen4@1.0") and not _RENDERER_RE.match("other:qwen4@1")


# Registry versions: every agentic format plays native@1 on a base only native@1 renders.

@pytest.mark.parametrize("fmt", ["harbor", "verifiers", "openenv"])
def test_every_agentic_format_plays_native_on_qwen4(fmt):
    from reliquary.customer_env.frozen import NATIVE, episode_harness, episode_tools, native_family

    assert native_family(fmt, Q4).name == "qwen4"
    assert episode_harness(fmt, Q4) == NATIVE and episode_tools(fmt, Q4) == ("functions",)


@pytest.mark.parametrize("model", [Q38, Q9])
def test_harbor_and_verifiers_keep_bash_on_the_qwen3_bases(model):
    from reliquary.customer_env.frozen import episode_harness, episode_tools

    for fmt in ("harbor", "verifiers"):
        assert episode_harness(fmt, model) is None and episode_tools(fmt, model) == ("bash", "edit")


def test_with_the_native_switch_off_qwen4_plays_nothing(monkeypatch):
    from reliquary.customer_env.frozen import legacy_refusal, native_family

    monkeypatch.setenv("RELIQUARY_NATIVE_HARNESS", "0")
    assert native_family("harbor", Q4) is None
    assert legacy_refusal(Q4).startswith("model_plays_native_only")
    assert legacy_refusal(Q38) is None and legacy_refusal("ReliquaryForge/teutonic-i-graft-sft-cot-v2") is None


def _record(fmt):
    return {"env_id": "customer:reliquary-catalog/ds@" + "c" * 64, "kind": "agentic", "format": fmt}


@pytest.mark.parametrize("fmt", ["harbor", "verifiers", "openenv"])
def test_a_qwen4_episode_block_pins_native_at_the_qwen4_digest(fmt):
    from reliquary.customer_env.rl_episodes import episode_block

    block = episode_block(_record(fmt), identity="gw", model=Q4, max_tokens_per_turn=1024)
    assert block["episode"]["harness"] == QWEN4_PIN and block["episode"]["tools"] == ["functions"]


def test_a_qwen4_episode_block_without_native_is_refused_never_bash():
    from reliquary.customer_env.rl_episodes import episode_block

    with pytest.raises(ValueError, match="^model_plays_native_only"):
        episode_block(_record("harbor"), identity="gw", model=Q4, max_tokens_per_turn=1024, native=False)


def test_a_qwen38_harbor_block_is_unchanged():
    from reliquary.customer_env.rl_episodes import episode_block

    episode = episode_block(_record("harbor"), identity="gw", model=Q38, max_tokens_per_turn=1024)["episode"]
    assert episode["tools"] == ["bash", "edit"] and "harness" not in episode


BUILDABLE = {"format": "harbor", "key": "t0", "index": 0, "image": "img0",
             "messages": [{"role": "user", "content": "Fix the bug."}]}
UNBUILDABLE = {"format": "harbor", "key": "t1", "index": 1, "image": "img1",
               "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}


class _Source:
    def __init__(self, lines):
        self.lines = list(lines)

    def shows_images(self):
        return False

    def task_lines(self):
        return list(self.lines)


@needs_sandbox
def test_the_admin_block_reads_a_harbor_versions_tasks_on_qwen4():
    from reliquary.admin.training import agentic_episode_block

    block = agentic_episode_block("v", _record("harbor"), model=Q4, max_turns=8, max_tokens_per_turn=1024,
                                  customer_source=lambda name: _Source([BUILDABLE]), customer_identity=lambda: "gw")
    assert block["episode"]["harness"] == QWEN4_PIN
    with pytest.raises(ValueError, match="model_plays_native_only"):
        agentic_episode_block("v", _record("harbor"), model=Q4, max_turns=8, max_tokens_per_turn=1024,
                              customer_source=lambda name: _Source([BUILDABLE, UNBUILDABLE]),
                              customer_identity=lambda: "gw")


def test_the_admin_block_of_a_qwen38_harbor_version_reads_no_task():
    from reliquary.admin.training import agentic_episode_block

    def no_source(name):
        raise AssertionError("a Harbor version's tasks are not read on Qwen3.8")

    block = agentic_episode_block("v", _record("harbor"), model=Q38, max_turns=8, max_tokens_per_turn=1024,
                                  customer_source=no_source, customer_identity=lambda: "gw")
    assert "harness" not in block["episode"]


def test_the_versions_read_for_an_order_follow_its_base(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from reliquary.admin import training

    read = []

    async def fake_read(name, store):
        read.append(name)
        return name

    monkeypatch.setattr(training, "read_version_source", fake_read)
    env = SimpleNamespace(name=_record("harbor")["env_id"])
    body = SimpleNamespace(environments=[env], account="acme")
    resolve = lambda name, account: _record("harbor")   # noqa: E731
    assert asyncio.run(training.read_version_sources(body, customer_env=resolve, store=None, model=Q38)) == {}
    assert asyncio.run(training.read_version_sources(body, customer_env=resolve, store=None, model=Q4)) == {
        env.name: env.name}


# Managed LoRA on Qwen4.

def _lora_check(envs, *, templates=None, customer_env=None, customer_source=None):
    from reliquary.admin.training import LoraTraining, TrainingEnvironment, lora_mix_check
    from tests.unit.test_admin_lora_managed import TRAINING, registry_document

    runner = {"grader_socket": True, "sandbox": True, "written_at": time.time()}
    return lora_mix_check(Q4, [TrainingEnvironment(**e) for e in envs], LoraTraining(**TRAINING),
                          account="acme" if customer_env else None, customer_env=customer_env, runner=runner,
                          running=0, limit=4, registry=registry_document(), episode_template=(templates or {}).get,
                          customer_source=customer_source, customer_identity=lambda: "gw")


@pytest.fixture
def served_registry(tmp_path, monkeypatch):
    import json

    from tests.unit.test_admin_lora_managed import registry_document

    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps(registry_document()))
    monkeypatch.setenv("RELIQUARY_ENV_CATALOG_FILE", str(path))


def test_qwen4_single_turn_lora_is_open(served_registry):
    result = _lora_check([{"name": "reliquary_dapo_math_v1", "share_bps": 10000}])
    assert result["renderer"] == "reliquary_qwen4"


def test_a_bash_catalog_agentic_template_is_refused_on_qwen4(served_registry):
    from reliquary.admin.training import LoraMixRefused
    from tests.unit.test_admin_lora_managed import SWE, SWE_TEMPLATE

    with pytest.raises(LoraMixRefused) as refused:
        _lora_check([{"name": SWE, "share_bps": 10000, "max_turns": 8}], templates={SWE: SWE_TEMPLATE})
    assert refused.value.code == "model_no_turn_renderer"


@needs_sandbox
def test_a_harbor_version_trains_native_on_qwen4(served_registry):
    env_id = _record("harbor")["env_id"]
    (row,) = _lora_check([{"name": env_id, "share_bps": 10000, "max_new_tokens": 1024, "max_turns": 8}],
                         customer_env=lambda name, account: _record("harbor"),
                         customer_source=lambda name: _Source([BUILDABLE]))["environments"]
    assert row["episode"]["episode"]["harness"] == QWEN4_PIN
    # The quote says what an episode can hold: the LoRA gateway's 32768 tokens, under the RL cap of 65536.
    assert row["episode"]["episode"]["max_episode_tokens"] == 65536 and row["max_episode_tokens"] == 32768
