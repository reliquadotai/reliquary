"""Starting one corpus validator on several task ids, and the contract it runs."""

from __future__ import annotations

from dataclasses import asdict
import json

import pytest
from typer.testing import CliRunner

from reliquary.environment.abi import canonical_sha256
from reliquary.validator.task_config import merge_corpus_contracts  # noqa: E402
from tests.unit.test_jobs_cli import _rl_entry, registry  # noqa: F401

PROFILE_ID = "corpus-multi-test"


def _process_contract():
    """Two environments, a toploc proof and an architecture: what a merged
    corpus contract looks like."""
    from reliquary.cli.main import _with_enforced_toploc
    from reliquary.constants import PROTOCOL_GENERATION_CONTRACT

    contract = _with_enforced_toploc(dict(PROTOCOL_GENERATION_CONTRACT))
    contract["environments"] = {name: contract["environments"][name]
                                for name in ("openmathinstruct", "opencodeinstruct")}
    return {**contract, "profile_id": PROFILE_ID, "model_architecture": "Qwen3ForCausalLM"}


def _narrowed(contract, environment):
    return {**contract, "environments": {environment: contract["environments"][environment]}}


def _corpus_entry(task_id, job_id, environment, cap, contract=None):
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION, TaskEntry
    from reliquary.validator.emission_price import PRODUCTION_PRICE_PARAMS

    contract = contract if contract is not None else _narrowed(_process_contract(), environment)
    params = asdict(PRODUCTION_PRICE_PARAMS)
    params["cap"] = params["floor"] = cap
    params["settlement"] = "period-ema-v1"
    return TaskEntry(
        task_id=task_id, profile_id=PROFILE_ID, profile_sha256=canonical_sha256(contract),
        mechanism=MECHANISM_CORPUS_GENERATION, params=params, status="active",
        retired_at=None, job_id=job_id, contract=contract,
    )


def _entries():
    return {
        "corpus-math": _corpus_entry("corpus-math", "math-v1", "openmathinstruct", 0.1),
        "corpus-code": _corpus_entry("corpus-code", "code-v1", "opencodeinstruct", 0.2),
    }


# --------------------------------------------------------------------------
# merge_corpus_contracts
# --------------------------------------------------------------------------


def test_merging_two_narrowed_contracts_gives_back_the_whole():
    entries = _entries()
    merged = merge_corpus_contracts({t: e.contract for t, e in entries.items()})
    assert merged == _process_contract()


def test_merging_contracts_with_different_proofs_names_the_field_and_tasks():
    entries = _entries()
    other = json.loads(json.dumps(entries["corpus-code"].contract))
    other["proofs"][0]["mant_mean_threshold"] += 10.0
    with pytest.raises(ValueError) as caught:
        merge_corpus_contracts({"corpus-math": entries["corpus-math"].contract, "corpus-code": other})
    assert "proofs" in str(caught.value)
    assert "corpus-math" in str(caught.value) and "corpus-code" in str(caught.value)


def test_merging_one_environment_declared_two_ways_refuses():
    contract = _process_contract()
    a = _narrowed(contract, "openmathinstruct")
    b = json.loads(json.dumps(a))
    b["environments"]["openmathinstruct"]["max_new_tokens"] += 1
    with pytest.raises(ValueError, match="openmathinstruct"):
        merge_corpus_contracts({"corpus-a": a, "corpus-b": b})


# --------------------------------------------------------------------------
# resolve_corpus_task_configs
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The CLI
# --------------------------------------------------------------------------


def _boot(monkeypatch, registry, ids, side_effect=None, options=()):  # noqa: F811
    from types import SimpleNamespace

    import bittensor
    import reliquary.cli.main as cli_module
    import reliquary.constants as constants
    import reliquary.infrastructure.chain as chain
    import reliquary.validator.corpus_validator as corpus_validator

    monkeypatch.setattr(constants, "TASK_IDS", tuple(ids))
    monkeypatch.setattr(constants, "TASK_ID", ids[0])
    monkeypatch.setattr(constants, "PROTOCOL_PROFILE_ID", PROFILE_ID)
    contract = _entries()[ids[0]].contract if len(ids) == 1 else _process_contract()
    monkeypatch.setattr(constants, "PROTOCOL_GENERATION_CONTRACT", contract)
    monkeypatch.setattr(bittensor, "Wallet", lambda **kw: SimpleNamespace())

    async def subtensor():
        return SimpleNamespace()

    monkeypatch.setattr(chain, "get_subtensor", subtensor)
    calls = []

    async def fake_run(**kwargs):
        calls.append(kwargs)
        if side_effect is not None:
            raise side_effect

    monkeypatch.setattr(corpus_validator, "run_corpus_validator", fake_run)
    return CliRunner().invoke(cli_module.app, ["validate", *options]), calls


def test_tasks_contract_with_two_ids_prints_the_merged_contract(registry):  # noqa: F811
    from reliquary.cli.main import app

    registry["entries"] = _entries()
    result = CliRunner().invoke(app, ["tasks", "contract", "--task-id", "corpus-math",
                                      "--task-id", "corpus-code"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == _process_contract()


def test_tasks_contract_with_one_id_is_unchanged(registry):  # noqa: F811
    from reliquary.cli.main import app

    registry["entries"] = _entries()
    result = CliRunner().invoke(app, ["tasks", "contract", "--task-id", "corpus-math"])
    assert result.exit_code == 0, result.output
    assert result.output == json.dumps(_entries()["corpus-math"].contract, sort_keys=True,
                                       separators=(",", ":")) + "\n"


def test_tasks_contract_refuses_contracts_that_cannot_share_a_process(registry):  # noqa: F811
    from reliquary.cli.main import app

    entries = _entries()
    other = json.loads(json.dumps(entries["corpus-code"].contract))
    other["proofs"][0]["mant_mean_threshold"] += 10.0
    entries["corpus-code"] = _corpus_entry("corpus-code", "code-v1", "opencodeinstruct", 0.2,
                                           contract=other)
    registry["entries"] = entries
    result = CliRunner().invoke(app, ["tasks", "contract", "--task-id", "corpus-math",
                                      "--task-id", "corpus-code"])
    assert result.exit_code == 1
    assert "proofs" in result.output
