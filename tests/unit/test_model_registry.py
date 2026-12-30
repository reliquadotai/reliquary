import json
from dataclasses import replace

import pytest

from reliquary.models import registry as r


def test_launch_families_task_states():
    nine, big = r.family_by_id("qwen3.5-9b"), r.family_by_id("qwen3.8-27b")
    assert dict(nine.tasks) == {"batch": "open", "eval": "open", "agentic": "open",
                                "rl_lora": "open", "rl_full": "early_access"}
    assert dict(big.tasks) == {"batch": "open", "eval": "open", "agentic": "open",
                               "rl_lora": "early_access", "rl_full": "early_access"}


def test_every_other_family_is_early_access_only():
    for f in r.FAMILIES:
        if f.id not in ("qwen3.5-9b", "qwen3.8-27b", "qwen4-35b-a3b"):
            assert set(f.tasks.values()) <= {"early_access", "closed"}


def test_27b_family_lists_its_base():
    assert r.family_for_repo("Qwen/Qwen3.8-27B").id == "qwen3.8-27b"
    assert r.family_for_repo("qwen/qwen3.8-27b") is None


def _closed(f, **kw):
    return replace(f, tasks={t: "closed" for t in r.TASKS}, **kw)


def _with(f, **tasks):
    return replace(f, tasks={**{t: "closed" for t in r.TASKS}, **tasks})


def test_validation_accepts_shipped_families():
    r.validate(r.FAMILIES)


def test_validation_rejects_duplicate_shape():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError):
        r.validate([f, replace(f, id="other")])


def test_validation_rejects_agentic_open_without_renderer():
    f = _with(r.family_by_id("qwen3.5-9b"), agentic="open")
    with pytest.raises(ValueError):
        r.validate([replace(f, renderer=None)])


def test_validation_rejects_rl_lora_open_without_lora():
    f = _with(r.family_by_id("qwen3.5-9b"), rl_lora="open")
    with pytest.raises(ValueError, match="rl_lora not closed without lora block"):
        r.validate([replace(f, lora=None)])


def test_validation_rejects_rl_full_without_rl_fit():
    f = _with(r.family_by_id("qwen3.5-9b"), rl_full="early_access")
    with pytest.raises(ValueError):
        r.validate([replace(f, rl_fit=())])


def test_validation_rejects_rl_without_miles_type():
    f = r.family_by_id("qwen3.5-9b")
    bad = replace(f.bases[0], miles_model_type=None)
    with pytest.raises(ValueError, match="miles_model_type"):
        r.validate([replace(f, bases=(bad,))])


def test_validation_rejects_unsupported_architecture():
    f = _with(r.family_by_id("qwen3.5-9b"), batch="open")
    with pytest.raises(ValueError):
        r.validate([replace(f, architecture="NopeForCausalLM")])


def test_validation_rejects_experts_on_non_moe_architecture():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError):
        r.validate([replace(f, shape=replace(f.shape, experts=8))])


def test_to_document_shape():
    doc = r.to_document()
    assert doc["schema"] == "reliquary/models/v1"
    assert len(doc["families"]) == len(r.FAMILIES)
    d = next(x for x in doc["families"] if x["id"] == "qwen3.8-27b")
    assert d["shape"] == {"hidden_size": 5120, "num_layers": 64, "experts": None}
    assert d["params_b"] == {"total": 27, "active": 27}
    assert d["bases"][0]["miles_model_type"] == "qwen3.8-27B"
    assert d["rl_fit"][0]["measured"] is True
    assert d["lora"] == {"gpu_families": ["H200", "B200"], "tp": 2, "ep": 1, "gpus": 2, "max_lora_rank": 32,
                         "renderer_thinking": "qwen3_8_xhigh_reasoning",
                         "renderer_no_thinking": "qwen3_8_disable_thinking"}
    nine = next(x for x in doc["families"] if x["id"] == "qwen3.5-9b")["lora"]
    assert (nine["renderer_thinking"], nine["renderer_no_thinking"]) == ("qwen3_5", "qwen3_5_disable_thinking")
    eight = next(x for x in doc["families"] if x["id"] == "qwen3-8b")["lora"]
    assert (eight["renderer_thinking"], eight["renderer_no_thinking"]) == ("qwen3", "qwen3_disable_thinking")
    assert next(x for x in doc["families"] if x["id"] == "qwen3-30b-a3b")["lora"] is None


def test_validation_rejects_unknown_state():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError, match="state"):
        r.validate([replace(f, tasks={**f.tasks, "batch": "beta"})])


def test_validation_rejects_unknown_task_key():
    f = r.family_by_id("qwen3.5-9b")
    with pytest.raises(ValueError, match="unknown task"):
        r.validate([replace(f, tasks={**f.tasks, "dance": "open"})])


def test_validation_rejects_repo_in_two_families():
    f = r.family_by_id("qwen3.5-9b")
    g = r.family_by_id("qwen3-8b")
    with pytest.raises(ValueError, match="repo"):
        r.validate([f, replace(g, bases=f.bases)])


def test_validation_rejects_agentic_early_access_without_renderer():
    f = _with(r.family_by_id("qwen3.5-9b"), agentic="early_access")
    with pytest.raises(ValueError, match="renderer"):
        r.validate([replace(f, renderer=None)])


def test_validation_rejects_rl_lora_early_access_without_lora():
    f = _with(r.family_by_id("qwen3.5-9b"), rl_lora="early_access")
    with pytest.raises(ValueError, match="rl_lora not closed without lora block"):
        r.validate([replace(f, lora=None)])


def test_document_has_no_tinker_word():
    assert "tinker" not in json.dumps(r.to_document()).lower()


def _null_paths(value, path=""):
    if value is None:
        return {path}
    if isinstance(value, dict):
        return set().union(*(_null_paths(v, f"{path}.{k}".lstrip(".")) for k, v in value.items()), set())
    if isinstance(value, list):
        return set().union(*(_null_paths(v, f"{path}[]") for v in value), set())
    return set()


def test_document_nullable_fields_are_the_platform_contract():
    # The platform parses these nulls (reliquary-platform scripts/fixtures/models-v1.json, regenerated with
    # `PYTHONPATH=. python -c "import json; from reliquary.models.registry import to_document;
    # print(json.dumps(to_document(), indent=1, sort_keys=True))"`). A new nullable field is a contract change.
    nulls = set().union(*(_null_paths(f) for f in r.to_document()["families"]))
    assert nulls == {"shape.experts", "renderer", "bases[].miles_model_type", "lora", "moe_audit"}


# -- software stack and MoE audit block --------------------------------------------------------------------------

_AUDIT = r.MoeAudit(replay=True, draw_floor=0.97, inv_epsilon=0.1, group_size=16, group_threshold=0.003,
                    calibrated_on="test", top_k=8)


def _moe():
    return r.family_by_id("qwen3.5-35b-a3b")


def test_top_k_is_bounded_by_the_experts():
    f = replace(r.family_by_id("qwen4-35b-a3b"))
    for k in (0, f.shape.experts + 1):
        with pytest.raises(ValueError, match="top_k"):
            r.validate([replace(f, moe_audit=replace(f.moe_audit, top_k=k))])
    doc = next(d for d in r.to_document()["families"] if d["id"] == f.id)["moe_audit"]
    assert (doc["top_k"], doc["reveal_deadline_s"], doc["commitment_ttl_s"]) == (8, 600, 14400)


def test_a_family_defaults_to_stack_v1():
    assert r.family_by_id("qwen3.5-9b").stack == "v1"
    assert r.family_by_id("qwen3.5-9b").moe_audit is None


def test_an_unknown_stack_is_refused():
    with pytest.raises(ValueError, match="unknown stack"):
        r.validate([replace(r.family_by_id("qwen3.5-9b"), stack="v2")])


def test_a_replayed_moe_needs_its_audit_block():
    with pytest.raises(ValueError, match="moe_audit"):
        r.validate([replace(_with(_moe(), batch="open"), stack="qwen4")])


def test_a_v1_moe_keeps_its_own_audit():
    r.validate([_with(_moe(), batch="open")])


def test_moe_audit_on_a_dense_family_is_refused():
    with pytest.raises(ValueError, match="moe_audit"):
        r.validate([replace(r.family_by_id("qwen3.5-9b"), stack="qwen4", moe_audit=_AUDIT)])


def test_replay_on_the_v1_stack_is_refused():
    with pytest.raises(ValueError, match="replay"):
        r.validate([replace(_moe(), moe_audit=_AUDIT)])


@pytest.mark.parametrize("bad", [{"draw_floor": 1.2}, {"draw_floor": 0.0}, {"group_threshold": 1.0},
                                 {"group_threshold": -0.1}, {"group_size": 0}, {"base_draw_floor": 0.0},
                                 {"base_draw_floor": 1.2}, {"base_gap_tolerance": 0.0}, {"base_gap_tolerance": 65.0},
                                 {"base_far_rate": -0.1}, {"base_far_rate": 1.0}])
def test_moe_audit_bounds_are_checked(bad):
    with pytest.raises(ValueError):
        r.validate([replace(_moe(), stack="qwen4", moe_audit=replace(_AUDIT, **bad))])


def test_the_document_carries_stack_and_moe_audit():
    doc = r.to_document()
    for family in doc["families"]:
        assert family["stack"] in r.STACKS
        audit = family["moe_audit"]
        assert audit is None or set(audit) == {"replay", "draw_floor", "base_draw_floor", "base_gap_tolerance", "base_far_rate", "inv_epsilon", "group_size",
                                               "group_threshold", "group_bands", "group_thresholds", "group_min_rows", "group_early_factor", "top_k",
                                               "reveal_deadline_s", "commitment_ttl_s"}
    json.dumps(doc)


# -- launch catalogue ---------------------------------------------------------------------------------------------


def test_the_launch_catalogue_is_9b_27b_and_qwen4():
    offered = {f.id for f in r.FAMILIES if any(s != "closed" for s in f.tasks.values())}
    assert offered == {"qwen3.5-9b", "qwen3.8-27b", "qwen4-35b-a3b"}


def test_the_miner_default_names_the_base_with_a_market():
    """Without a market of its base a miner polls for work forever: only Qwen4 has one."""
    import inspect

    from reliquary.cli import main as cli

    source = inspect.getsource(cli)
    assert 'typer.Option("Qwen/Qwen4-35B-A3B", "--base-model"' in source
    for without_market in ("Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"):
        assert f'typer.Option("{without_market}", "--base-model"' not in source


def test_the_miner_command_refuses_a_job_count_the_market_or_its_own_cache_cannot_take():
    """Before any download: the market refuses every lease past its bound, the miner a cache its jobs can fill."""
    from typer.testing import CliRunner

    from reliquary.cli.main import app
    from reliquary.tinker_market.routes import MAX_JOBS_PER_LEASE

    args = ["mine-tinker", "--validator-url", "http://127.0.0.1:9", "--validator-hotkey", "5x"]
    past = CliRunner().invoke(app, [*args, "--max-jobs", str(MAX_JOBS_PER_LEASE + 1), "--max-adapters-on-disk", "200"])
    assert past.exit_code == 2 and str(MAX_JOBS_PER_LEASE) in past.output
    full = CliRunner().invoke(app, [*args, "--max-jobs", str(MAX_JOBS_PER_LEASE)])
    assert full.exit_code == 2 and "must be above --max-jobs" in full.output


def test_the_miner_loads_the_weights_named_and_stops_as_the_base_model_does(monkeypatch, tmp_path):
    """``--weights``: another repository's weights in the engine, the base model's stop ids."""
    import sys
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from reliquary.cli import main as cli
    from reliquary.tinker_market import follow

    calls, eos, loaded = [], [], []

    class Stop(Exception):
        pass

    def download(repo, revision=None, **kw):
        calls.append((repo, revision, kw))
        return f"/models/{repo}"

    def engine(path, **kw):
        loaded.append(path)
        return SimpleNamespace()

    def stop_ids(path):
        eos.append(path)
        raise Stop

    monkeypatch.setitem(sys.modules, "bittensor",
                        SimpleNamespace(Wallet=lambda **k: SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5M"))))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "reliquary.miner.vllm_generation", SimpleNamespace(VLLMRolloutGenerator=engine))
    monkeypatch.setattr(follow, "first_revision", lambda *a, **k: "rev")
    monkeypatch.setattr("httpx.get", lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None, json=lambda: []))
    monkeypatch.setattr("reliquary.tinker_market.miner.vllm_max_lora_rank", lambda *a, **k: 32)
    monkeypatch.setattr(cli, "_model_eos_ids", stop_ids)
    base, args = "Qwen/Qwen4-35B-A3B", ["mine-tinker", "--validator-url", "http://127.0.0.1:9",
                                        "--validator-hotkey", "5x"]
    for extra in ([], ["--weights", f"{base}-FP8@abc"]):
        ran = CliRunner().invoke(cli.app, [*args, "--work-dir", str(tmp_path), *extra])
        assert isinstance(ran.exception, Stop), ran.output
    assert loaded == [f"/models/{base}", f"/models/{base}-FP8"] and eos == [f"/models/{base}"] * 2
    assert calls == [(base, "rev", {}), (f"{base}-FP8", "abc", {}),
                     (base, "rev", {"ignore_patterns": ["*.safetensors"]})]


def test_the_miner_pages_name_one_validator_address():
    """A miner signs for this address: a second one in the pages would have every lease of it refused."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    named = [re.findall(r"--validator-hotkey (5[1-9A-HJ-NP-Za-km-z]{47})\b", (root / page).read_text(encoding="utf-8"))
             for page in ("README.md", "docs/mining-tinker.md")]
    assert named[0] == named[1] and len(named[0]) == 1
    assert not re.findall(r"\b5[1-9A-HJ-NP-Za-km-z]{47}\b", (root / "docs/mining.md").read_text(encoding="utf-8"))


def test_the_lora_run_defaults_name_qwen35_9b():
    import inspect

    from reliquary.lora_rl import registry_rl

    rl_source = inspect.getsource(registry_rl)
    assert 'model_name: str = "Qwen/Qwen3.5-9B"' in rl_source
    assert 'renderer_name: str = "qwen3_5_disable_thinking"' in rl_source


def test_qwen4_lora_block_valid():
    r.validate(r.FAMILIES)
    f = r.family_by_id("qwen4-35b-a3b")
    assert f.tasks["rl_lora"] == "open" and f.bases[0].miles_model_type == "qwen4-35B-A3B"
    d = next(x for x in r.to_document()["families"] if x["id"] == "qwen4-35b-a3b")
    assert d["lora"] == {"gpu_families": ["H200"], "tp": 1, "ep": 2, "gpus": 2, "max_lora_rank": 32,
                         "renderer_thinking": "reliquary_qwen4",
                         "renderer_no_thinking": "reliquary_qwen4_disable_thinking"}


def test_validation_rejects_bad_factor_table():
    from reliquary.models.spec import MarketFactors

    f = next(x for x in r.FAMILIES if x.id == "qwen4-35b-a3b")
    for bad in (MarketFactors((8192, 32768), (1.0, 2.0, 3.0, 4.0), 0.076),
                MarketFactors((32768, 8192), (1.0, 2.0, 3.0), 0.076),
                MarketFactors((8192,), (1.0, 0.0), 0.076)):
        with pytest.raises(ValueError, match="market_factors"):
            r.validate([replace(f, market_factors=bad)])


def test_qwen4_carries_the_measured_factor_table():
    f = next(x for x in r.FAMILIES if x.id == "qwen4-35b-a3b")
    assert f.market_factors.edges == (8192, 32768, 65536)
    assert f.market_factors.f == (1.00, 2.05, 3.06, 5.45) and f.market_factors.g == 0.076


def test_qwen4_adapters_are_published_in_vllm_form():
    assert r.family_by_id("qwen4-35b-a3b").lora_published_vllm_form is True
    assert r.family_by_id("qwen3.5-9b").lora_published_vllm_form is False


# -- group thresholds by position band -----------------------------------------------------------------------------

def test_no_family_has_bands_and_qwen4_judges_the_base_model_apart():
    assert not [f.id for f in r.FAMILIES if f.moe_audit and f.moe_audit.group_bands]
    audit = r.family_by_id("qwen4-35b-a3b").moe_audit
    assert (audit.draw_floor, audit.base_draw_floor, audit.base_gap_tolerance, audit.base_far_rate) == (
        0.95, 0.93, 20.0, 0.002)


def test_no_bands_allow_cells_times_the_threshold():
    assert _AUDIT.group_bands == () and _AUDIT.group_thresholds == ()
    assert _AUDIT.group_allowance(first_row=0, rows=1000, layers=40) == 1000 * 40 * 0.003
    assert _AUDIT.group_allowance(first_row=70000, rows=10, layers=40) == 10 * 40 * 0.003


def test_bands_weight_each_row_by_its_band():
    a = replace(_AUDIT, group_bands=(8192, 32768), group_thresholds=(0.002, 0.004, 0.006))
    assert a.group_allowance(first_row=100, rows=1000, layers=40) == pytest.approx(1000 * 40 * 0.002)
    # 192 rows under 8192, 808 above
    assert a.group_allowance(first_row=8000, rows=1000, layers=40) == pytest.approx(40 * (192 * 0.002 + 808 * 0.004))
    # across both bounds
    assert a.group_allowance(first_row=8000, rows=30000, layers=1) == pytest.approx(
        192 * 0.002 + 24576 * 0.004 + 5232 * 0.006)
    # past the last bound: the last threshold
    assert a.group_allowance(first_row=40000, rows=100, layers=40) == pytest.approx(100 * 40 * 0.006)


@pytest.mark.parametrize("bad", [{"group_bands": (8192,), "group_thresholds": (0.002,)},
                                 {"group_bands": (), "group_thresholds": (0.002,)},
                                 {"group_bands": (8192, 4096), "group_thresholds": (0.002, 0.003, 0.004)},
                                 {"group_bands": (0,), "group_thresholds": (0.002, 0.003)},
                                 {"group_bands": (8192,), "group_thresholds": (0.002, 1.0)}])
def test_band_bounds_are_checked(bad):
    with pytest.raises(ValueError, match="band"):
        r.validate([replace(_moe(), stack="qwen4", moe_audit=replace(_AUDIT, **bad))])


def test_the_document_carries_the_bands():
    q = next(d for d in r.to_document()["families"] if d["id"] == "qwen4-35b-a3b")["moe_audit"]
    f = r.family_by_id("qwen4-35b-a3b").moe_audit
    assert q["group_bands"] == list(f.group_bands) and q["group_thresholds"] == list(f.group_thresholds)


def test_group_min_rows_defaults_to_zero_and_qwen4_takes_32k():
    assert _AUDIT.group_min_rows == 0
    assert r.family_by_id("qwen4-35b-a3b").moe_audit.group_min_rows == 32768
    with pytest.raises(ValueError, match="moe_audit"):
        r.validate([replace(_moe(), stack="qwen4", moe_audit=replace(_AUDIT, group_min_rows=-1))])
    q = next(d for d in r.to_document()["families"] if d["id"] == "qwen4-35b-a3b")["moe_audit"]
    assert q["group_min_rows"] == 32768


def test_group_early_factor_defaults_off_and_qwen4_takes_two():
    assert _AUDIT.group_early_factor == 0.0
    assert r.family_by_id("qwen4-35b-a3b").moe_audit.group_early_factor == 2.0
    for bad in (-1.0, 0.5):
        with pytest.raises(ValueError, match="moe_audit"):
            r.validate([replace(_moe(), stack="qwen4", moe_audit=replace(_AUDIT, group_early_factor=bad))])
    q = next(d for d in r.to_document()["families"] if d["id"] == "qwen4-35b-a3b")["moe_audit"]
    assert q["group_early_factor"] == 2.0
