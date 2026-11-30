"""The token weight table (docs/design/2026-11-29-base-task-design.md section 8): measured weights against
Qwen3.8-27B FP8 = 1.0, rounded to 0.05, in their own registry object; an unmeasured checkpoint's formula fallback
is written there, flagged (the estimate itself: test_token_weight_fallback.py)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from reliquary.infrastructure import task_registry_store as store
from reliquary.shared.task_registry import RegistryError, render_registry
from reliquary.admin.token_weight_fallback import hub_estimate
from reliquary.shared.token_weights import (
    TOKEN_WEIGHTS_SCHEMA, TokenWeights, parse_token_weights, render_token_weights, round_weight, split_checkpoint,
    with_fallback, with_weight,
)
from tests.unit.test_corpus_job_store import _FakeMultiObjectR2
from tests.unit.test_task_registry_store import _entry

SHA_A, SHA_B, SHA_C, SHA_D = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
REF = f"Qwen/Qwen3.8-27B-FP8@{SHA_A}"
SMALL = f"Qwen/Qwen3.5-9B@{SHA_B}"
DENSE = f"Org/Dense@{SHA_C}"
MOE = f"Qwen/Qwen3-30B-A3B@{SHA_D}"
# A dense config of about 27e9 active parameters (64 layers, hidden 5120), and a 3B-active MoE.
DENSE_27B = {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 151_936, "num_attention_heads": 40,
             "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 21_760, "tie_word_embeddings": False}
MOE_A3B = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "text_config": {"hidden_size": 2048, "num_hidden_layers": 48, "vocab_size": 151_936,
                           "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
                           "intermediate_size": 6144, "moe_intermediate_size": 768, "num_experts": 128,
                           "num_experts_per_tok": 8}, "tie_word_embeddings": False}
CONFIGS = {DENSE: DENSE_27B, MOE: MOE_A3B}


def _table() -> TokenWeights:
    return with_weight(with_weight(TokenWeights(), REF, 1.0, reference=True), SMALL, 0.42)


def _reader(reads=None):
    def read_config(repo, revision):
        if reads is not None:
            reads.append((repo, revision))
        return CONFIGS[f"{repo}@{revision}"]
    return read_config


def _estimate(reads=None):
    """The admin's estimate over ``CONFIGS``, with room for any size of weights."""
    return hub_estimate(_reader(reads), lambda repo, revision: 27 * 10**9)


def test_weights_round_to_the_nearest_0_05_and_never_below_it():
    assert round_weight(1.0) == 1.0
    assert round_weight(0.42) == 0.4
    assert round_weight(0.43) == 0.45
    assert round_weight(1.374) == 1.35 and round_weight(1.376) == 1.4
    assert round_weight(0.01) == 0.05
    assert round_weight(0.15) == 0.15  # no float drift: 3 * 0.05 is written 0.15
    for bad in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            round_weight(bad)


def test_a_checkpoint_is_pinned_by_a_full_commit_sha():
    assert split_checkpoint(REF) == ("Qwen/Qwen3.8-27B-FP8", SHA_A)
    for bad in ("Qwen/Qwen3.5-9B@main", "Qwen/Qwen3.5-9B@abc123", f"Qwen/Qwen3.5-9B@{'A' * 40}",
                "no-revision", f"@{SHA_A}", f"a@b@{SHA_A}"):
        with pytest.raises(RegistryError):
            split_checkpoint(bad)


def test_the_table_versions_each_measure_and_keeps_its_reference_at_one():
    table = _table()
    assert table.version == 2 and table.reference == REF
    assert dict(table.weights) == {REF: 1.0, SMALL: 0.4}
    with pytest.raises(RegistryError):
        with_weight(table, REF, 0.9)                         # the reference is not re-weighted
    with pytest.raises(RegistryError):
        with_weight(table, DENSE, 1.0, reference=True)       # one reference
    with pytest.raises(RegistryError):
        with_weight(TokenWeights(), SMALL, 0.4)              # a measure needs the reference first
    with pytest.raises(RegistryError):
        with_weight(table, "Qwen/Qwen3.5-9B@main", 0.4)


def test_the_table_round_trips_through_its_object():
    raw = render_token_weights(_table())
    assert parse_token_weights(raw) == _table()
    assert json.loads(raw) == {"schema": TOKEN_WEIGHTS_SCHEMA, "version": 2, "reference": REF,
                               "weights": {REF: 1.0, SMALL: 0.4}}


def test_a_malformed_table_is_refused():
    def doc(**fields):
        return json.dumps({"schema": TOKEN_WEIGHTS_SCHEMA, "version": 1, "reference": REF,
                           "weights": {REF: 1.0}, **fields}).encode()

    for bad in (doc(weights={REF: 0.9}),                     # reference not 1.0
                doc(reference=None, weights={SMALL: 0.4}),   # no reference
                doc(weights={REF: 1.0, SMALL: 0.42}),        # not rounded
                doc(weights={REF: 1.0, "x@main": 0.4}),      # not repo@sha
                doc(version=-1), doc(schema="other"), doc(extra=1), b"[1.0]", b"not json"):
        with pytest.raises(RegistryError):
            parse_token_weights(bad)


@pytest.fixture
def r2(monkeypatch):
    client = _FakeMultiObjectR2()
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: client)
    return client


@pytest.mark.asyncio
async def test_set_token_weight_publishes_its_own_object_and_task_writes_never_touch_it(r2):
    r2.objects[store.REGISTRY_KEY] = (render_registry({"default": _entry("default", 0.5)}), '"r1"')
    assert await store.read_token_weights() == TokenWeights()

    await store.set_token_weight(REF, 1.0, reference=True)
    await store.set_token_weight(SMALL, 0.42)
    assert await store.read_token_weights() == _table()
    table_object = r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY]
    await store.set_task_cap("default", 0.4)
    assert (await store.read_registry())[0]["default"].params["cap"] == 0.4
    assert r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY] == table_object
    assert "token_weights" not in json.loads(r2.objects[store.REGISTRY_KEY][0])


@pytest.mark.asyncio
async def test_a_bad_table_never_blocks_a_task_read_or_write(r2):
    r2.objects[store.REGISTRY_KEY] = (render_registry({"default": _entry("default", 0.5)}), '"r1"')
    r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY] = (b'{"schema": "other"}', '"t1"')
    await store.set_task_cap("default", 0.4)
    assert (await store.read_registry())[0]["default"].params["cap"] == 0.4
    with pytest.raises(RegistryError):
        await store.read_token_weights()


@pytest.mark.asyncio
async def test_the_table_version_only_goes_up(r2):
    await store.set_token_weight(REF, 1.0, reference=True)
    current, etag = await store._read_token_weights_object()
    rewound = TokenWeights(version=current.version, reference=REF, weights={REF: 1.0, SMALL: 0.4})
    with pytest.raises(RegistryError, match="increase"):
        await store._write_token_weights_object(rewound, current, etag)
    assert await store.read_token_weights() == current


@pytest.mark.asyncio
async def test_set_token_weight_reapplies_against_the_winner_of_a_race(r2, monkeypatch):
    await store.set_token_weight(REF, 1.0, reference=True)
    original, raced = r2.put_object, []

    async def put(**kw):
        if not raced:
            # Another operator publishes a measure between our read and our write.
            raced.append(True)
            winner = with_weight(await store.read_token_weights(), DENSE, 1.2)
            r2.objects[store.TOKEN_WEIGHTS_OBJECT_KEY] = (render_token_weights(winner), '"won"')
        return await original(**kw)

    monkeypatch.setattr(r2, "put_object", put)
    await store.set_token_weight(SMALL, 0.42)
    table = await store.read_token_weights()
    assert table.version == 3 and dict(table.weights) == {REF: 1.0, DENSE: 1.2, SMALL: 0.4}


# -- the bench script -----------------------------------------------------------

SCRIPT = Path(__file__).parents[2] / "scripts" / "token_weight_bench.py"
H100 = "NVIDIA H100 80GB HBM3"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("token_weight_bench", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measured(spt, device=H100):
    return lambda plan: {"device": device, "wall_seconds": 10.0, "output_tokens": 1000,
                         "h100_seconds_per_output_token": spt}


def test_the_bench_dry_run_prints_its_plan_and_loads_nothing(bench, capsys, monkeypatch):
    monkeypatch.setattr(bench, "run_bench", lambda plan: pytest.fail("a dry run runs nothing"))
    assert bench.main([SMALL, "--reference-result", "ref.json", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["repo"] == "Qwen/Qwen3.5-9B" and plan["revision"] == SHA_B and plan["engine"] == "vllm"
    assert plan["prompt_tokens"] == 512 and plan["output_tokens"] == 2048 and plan["num_prompts"] >= 512
    assert plan["num_prompts"] > plan["max_num_seqs"] == 256
    assert plan["sampling"]["min_tokens"] == plan["sampling"]["max_tokens"] == 2048
    assert plan["sampling"]["ignore_eos"] is True and plan["reference"] == "ref.json"


def test_the_bench_weighs_against_the_reference_run(bench, tmp_path, capsys, monkeypatch):
    ref = tmp_path / "ref.json"
    monkeypatch.setattr(bench, "run_bench", _measured(0.01))
    assert bench.main([REF, "--reference", "--output", str(ref)]) == 0
    assert json.loads(ref.read_text())["weight"] == 1.0
    monkeypatch.setattr(bench, "run_bench", _measured(0.0042))
    assert bench.main([SMALL, "--reference-result", str(ref)]) == 0
    assert "weight 0.40" in capsys.readouterr().out.splitlines()[-1]


def test_the_bench_never_publishes_against_a_reference_not_run_on_an_h100(bench, tmp_path, monkeypatch):
    ref = tmp_path / "ref.json"
    monkeypatch.setattr(bench, "run_bench", _measured(0.01, device="NVIDIA A100-SXM4-80GB"))
    assert bench.main([REF, "--reference", "--any-gpu", "--output", str(ref)]) == 0
    monkeypatch.setattr(bench, "run_bench", lambda plan: pytest.fail("refused before running"))
    with pytest.raises(SystemExit, match="not an H100"):
        bench.main([SMALL, "--reference-result", str(ref), "--publish"])


def test_the_bench_checks_the_card_before_loading_weights(bench):
    bench.check_device(H100, any_gpu=False)
    bench.check_device("NVIDIA A100-SXM4-80GB", any_gpu=True)
    with pytest.raises(SystemExit, match="not an H100"):
        bench.check_device("NVIDIA A100-SXM4-80GB", any_gpu=False)
    source = SCRIPT.read_text()
    assert source.index("check_device(device") < source.index("llm = LLM(")


def test_the_bench_refuses_a_bad_checkpoint_or_a_non_h100_publish(bench):
    with pytest.raises(SystemExit):
        bench.parse_args(["Qwen/Qwen3.5-9B@main", "--reference"])
    with pytest.raises(SystemExit):
        bench.parse_args([SMALL, "--reference", "--any-gpu", "--publish"])
    with pytest.raises(SystemExit):
        bench.parse_args([SMALL])                               # reference or a reference run


def test_a_fallback_is_written_flagged_and_a_measure_clears_the_flag():
    table = with_fallback(TokenWeights(), DENSE, 1.0)
    # No measured weight yet, so no reference is needed.
    assert dict(table.weights) == {DENSE: 1.0} and table.fallback == {DENSE} and table.reference is None
    assert parse_token_weights(render_token_weights(table)) == table
    assert json.loads(render_token_weights(table))["fallback"] == [DENSE]
    assert with_fallback(table, DENSE, 0.5) is table
    measured = with_weight(with_weight(table, REF, 1.0, reference=True), DENSE, 1.12)
    assert measured.fallback == frozenset() and measured.weights[DENSE] == 1.1
    assert "fallback" not in json.loads(render_token_weights(measured))


def test_a_checkpoint_without_a_fallback_is_listed_needs_measure_with_no_weight():
    table = with_fallback(TokenWeights(), MOE, None)
    assert table.needs_measure == {MOE} and MOE not in table.weights and table.fallback == frozenset()
    assert json.loads(render_token_weights(table))["needs_measure"] == [MOE]
    assert parse_token_weights(render_token_weights(table)) == table
    assert with_fallback(table, MOE, 0.5) is table                  # listed: left as it is until measured
    with pytest.raises(RegistryError):
        with_fallback(TokenWeights(), DENSE, 1.05)                    # a fallback never above the cap
    measured = with_weight(with_weight(table, REF, 1.0, reference=True), MOE, 0.12)
    assert measured.needs_measure == frozenset() and measured.weights[MOE] == 0.1
    assert "needs_measure" not in json.loads(render_token_weights(measured))
    # A listed checkpoint has no weight.
    bad = json.dumps({"schema": TOKEN_WEIGHTS_SCHEMA, "version": 2, "reference": REF,
                      "weights": {REF: 1.0, SMALL: 0.4}, "needs_measure": [SMALL]}).encode()
    with pytest.raises(RegistryError):
        parse_token_weights(bad)


def test_a_fallback_flag_names_a_weighed_checkpoint_other_than_the_reference():
    def doc(**fields):
        return json.dumps({"schema": TOKEN_WEIGHTS_SCHEMA, "version": 2, "reference": REF,
                           "weights": {REF: 1.0, SMALL: 0.4}, **fields}).encode()

    assert parse_token_weights(doc(fallback=[SMALL])).fallback == {SMALL}
    for bad in (doc(fallback=[DENSE]), doc(fallback=[REF]), doc(fallback=SMALL), doc(fallback=[1])):
        with pytest.raises(RegistryError):
            parse_token_weights(bad)


@pytest.mark.asyncio
async def test_ensure_token_weight_writes_a_missing_fallback_once(r2):
    reads = []
    assert await store.ensure_token_weight(DENSE, estimate=_estimate(reads)) == 1.0
    assert await store.ensure_token_weight(DENSE, estimate=_estimate(reads)) == 1.0
    table = await store.read_token_weights()
    assert table.version == 1 and table.fallback == {DENSE} and len(reads) == 1
    await store.set_token_weight(REF, 1.0, reference=True)
    assert await store.ensure_token_weight(REF, estimate=_estimate(reads)) == 1.0 and len(reads) == 1
    # A MoE class: listed needs_measure once, no weight.
    assert await store.ensure_token_weight(MOE, estimate=_estimate(reads)) is None
    assert await store.ensure_token_weight(MOE, estimate=_estimate(reads)) is None
    table = await store.read_token_weights()
    assert table.needs_measure == {MOE} and MOE not in table.weights and len(reads) == 2



def test_the_consensus_side_can_import_no_hub_reader():
    import reliquary.shared.token_weights as shared

    for name in ("hub_config", "resolve_weights", "token_weight", "fallback_weight", "active_parameters",
                 "hub_parameter_count"):
        assert not hasattr(shared, name), name
    root = Path(__file__).parents[2] / "reliquary"
    assert "huggingface_hub" not in (root / "shared" / "token_weights.py").read_text()
    for consensus in ("validator/weight_only.py", "validator/corpus_period_settlement.py"):
        assert "token_weight_fallback" not in (root / consensus).read_text(), consensus
