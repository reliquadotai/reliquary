"""The token weight table (docs/design/2026-11-29-base-task-design.md section 8): measured weights against
Qwen3.8-27B FP8 = 1.0, rounded to 0.05; an unmeasured checkpoint falls back to active parameters / 27e9, logged."""
from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path

import pytest

from reliquary.infrastructure import task_registry_store as store
from reliquary.shared.task_registry import RegistryError, parse_registry, render_registry
from reliquary.shared.token_weights import (
    TokenWeights, active_parameters, parse_token_weights, round_weight, token_weight, with_weight,
)
from tests.unit.test_task_registry_store import FakeR2, _entry

REF = "Qwen/Qwen3.8-27B-FP8@0123abcd"
SMALL = "Qwen/Qwen3.5-9B@feedbeef"
# A dense config of about 27e9 active parameters (64 layers, hidden 5120), and a 3B-active MoE.
DENSE_27B = {"hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 151_936, "num_attention_heads": 40,
             "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 21_760, "tie_word_embeddings": False}
MOE_A3B = {"text_config": {"hidden_size": 2048, "num_hidden_layers": 48, "vocab_size": 151_936,
                           "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
                           "intermediate_size": 6144, "moe_intermediate_size": 768, "num_experts": 128,
                           "num_experts_per_tok": 8}, "tie_word_embeddings": False}


def _table() -> TokenWeights:
    return with_weight(with_weight(TokenWeights(), REF, 1.0, reference=True), SMALL, 0.42)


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


def test_the_table_versions_each_measure_and_keeps_its_reference_at_one():
    table = _table()
    assert table.version == 2 and table.reference == REF
    assert dict(table.weights) == {REF: 1.0, SMALL: 0.4}
    with pytest.raises(RegistryError):
        with_weight(table, REF, 0.9)                         # the reference is not re-weighted
    with pytest.raises(RegistryError):
        with_weight(table, "Other/Ref@1", 1.0, reference=True)  # one reference
    with pytest.raises(RegistryError):
        with_weight(TokenWeights(), SMALL, 0.4)               # a measure needs the reference first
    with pytest.raises(RegistryError):
        with_weight(table, "no-revision", 0.4)


def test_the_table_round_trips_through_the_registry_and_an_empty_one_keeps_the_old_bytes():
    entries = {"default": _entry("default", 0.6)}
    rendered = render_registry(entries, _table())
    assert parse_token_weights(rendered) == _table()
    assert parse_registry(rendered) == entries
    assert json.loads(rendered)["token_weights"] == {"version": 2, "reference": REF,
                                                     "weights": {REF: 1.0, SMALL: 0.4}}
    assert render_registry(entries, TokenWeights()) == render_registry(entries)
    assert parse_token_weights(render_registry(entries)) == TokenWeights()


def test_a_malformed_table_is_refused():
    def doc(table):
        return json.dumps({"registry_version": 1, "tasks": {}, "token_weights": table}).encode()

    for bad in ({"version": 1, "reference": REF, "weights": {REF: 0.9}},          # reference not 1.0
                {"version": 1, "reference": None, "weights": {SMALL: 0.4}},       # no reference
                {"version": 1, "reference": REF, "weights": {REF: 1.0, SMALL: 0.42}},  # not rounded
                {"version": 1, "reference": REF, "weights": {REF: 1.0, "x": 0.4}},     # not repo@revision
                {"version": -1, "reference": None, "weights": {}},
                {"version": 1, "reference": REF, "weights": {REF: 1.0}, "extra": 1},
                [1.0]):
        with pytest.raises(RegistryError):
            parse_token_weights(doc(bad))


@pytest.mark.asyncio
async def test_registry_writes_keep_the_table_and_set_token_weight_publishes_it(monkeypatch):
    client = FakeR2(render_registry({"default": _entry("default", 0.5)}))
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: client)

    await store.set_token_weight(REF, 1.0, reference=True)
    await store.set_token_weight(SMALL, 0.42)
    assert await store.read_token_weights() == _table()
    # Any other registry write carries the table through, even across a lost race.
    client.steal_once = client.body
    await store.set_task_cap("default", 0.4)
    assert (await store.read_registry())[0]["default"].params["cap"] == 0.4
    assert await store.read_token_weights() == _table()


def test_a_measured_checkpoint_reads_its_weight_without_its_config():
    def no_config(repo, revision):
        raise AssertionError("a measured checkpoint does not read its config")

    assert token_weight(_table(), SMALL, read_config=no_config) == 0.4


def test_an_unmeasured_checkpoint_falls_back_to_its_active_parameters_and_is_logged(caplog):
    reads = []

    def read_config(repo, revision):
        reads.append((repo, revision))
        return {"Org/Dense@r1": DENSE_27B, "Qwen/Qwen3-30B-A3B@r2": MOE_A3B}[f"{repo}@{revision}"]

    with caplog.at_level(logging.WARNING, logger="reliquary.shared.token_weights"):
        assert token_weight(_table(), "Org/Dense@r1", read_config=read_config) == 1.0
        assert token_weight(_table(), "Qwen/Qwen3-30B-A3B@r2", read_config=read_config) == 0.1
    assert reads == [("Org/Dense", "r1"), ("Qwen/Qwen3-30B-A3B", "r2")]
    logged = [r.getMessage() for r in caplog.records]
    assert len(logged) == 2 and all("not measured" in m and "fallback" in m for m in logged)
    assert "Org/Dense@r1" in logged[0] and "1.00" in logged[0]


def test_active_parameters_count_routed_experts_only():
    assert 26.5e9 < active_parameters(DENSE_27B) < 27.5e9
    assert 2.5e9 < active_parameters(MOE_A3B) < 3.5e9
    with pytest.raises(ValueError):
        active_parameters({"hidden_size": 1})


# -- the bench script -----------------------------------------------------------

SCRIPT = Path(__file__).parents[2] / "scripts" / "token_weight_bench.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("token_weight_bench", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_bench_dry_run_prints_its_plan_and_loads_nothing(bench, capsys, monkeypatch):
    monkeypatch.setattr(bench, "run_bench", lambda plan: pytest.fail("a dry run runs nothing"))
    assert bench.main([SMALL, "--reference-result", "ref.json", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["repo"] == "Qwen/Qwen3.5-9B" and plan["revision"] == "feedbeef" and plan["engine"] == "vllm"
    assert plan["prompt_tokens"] == 512 and plan["output_tokens"] == 2048 and plan["num_prompts"] >= 512
    assert plan["sampling"]["min_tokens"] == plan["sampling"]["max_tokens"] == 2048
    assert plan["sampling"]["ignore_eos"] is True and plan["reference"] == "ref.json"


def test_the_bench_weighs_against_the_reference_run(bench, tmp_path, capsys, monkeypatch):
    ref = tmp_path / "ref.json"
    monkeypatch.setattr(bench, "run_bench", lambda plan: {"device": "NVIDIA H100 80GB HBM3", "wall_seconds": 10.0,
                                                          "output_tokens": 1000,
                                                          "h100_seconds_per_output_token": 0.01})
    assert bench.main([REF, "--reference", "--output", str(ref)]) == 0
    assert json.loads(ref.read_text())["weight"] == 1.0
    monkeypatch.setattr(bench, "run_bench", lambda plan: {"device": "NVIDIA H100 80GB HBM3", "wall_seconds": 10.0,
                                                          "output_tokens": 1000,
                                                          "h100_seconds_per_output_token": 0.0042})
    assert bench.main([SMALL, "--reference-result", str(ref)]) == 0
    assert "weight 0.40" in capsys.readouterr().out.splitlines()[-1]


def test_the_bench_refuses_a_bad_checkpoint_or_a_non_h100_publish(bench):
    with pytest.raises(RegistryError):
        bench.parse_args(["no-revision", "--reference"])
    with pytest.raises(SystemExit):
        bench.parse_args([SMALL, "--reference", "--any-gpu", "--publish"])
    with pytest.raises(SystemExit):
        bench.parse_args([SMALL])                               # reference or a reference run


@pytest.mark.asyncio
async def test_a_task_write_against_a_moved_registry_conflicts_instead_of_rewinding_the_table(monkeypatch):
    from botocore.exceptions import ClientError

    entries = {"default": _entry("default", 0.5)}
    client = FakeR2(render_registry(entries, _table()))
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: client)
    with pytest.raises(ClientError):
        await store.write_registry(entries, '"stale"')
    assert parse_token_weights(client.body) == _table() and client.puts == 0


@pytest.mark.asyncio
async def test_a_bad_table_never_stops_a_task_read(monkeypatch):
    document = json.loads(render_registry({"default": _entry("default", 0.5)}))
    document["token_weights"] = {"version": 1, "reference": REF, "weights": {REF: 0.9}}
    client = FakeR2(json.dumps(document).encode())
    monkeypatch.setattr(store, "get_s3_client", lambda **kw: client)
    assert set((await store.read_registry())[0]) == {"default"}
    with pytest.raises(RegistryError):
        await store.read_token_weights()
