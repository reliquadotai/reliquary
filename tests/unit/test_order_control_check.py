"""The service image's build check (``python -m reliquary.validator.order_control_check``)."""

import dataclasses

import pytest

from reliquary.admin.training import trainable_environments
from reliquary.environment.agentic import external
from reliquary.environment.registry import ENVIRONMENT_SPECS
from reliquary.eval.qualification import ORDER_ENVIRONMENTS
from reliquary.protocol import environment_catalog
from reliquary.validator import order_control_check as check


@pytest.fixture
def verified(monkeypatch):
    """Every package installed as pinned; returns the envs whose artifact was verified."""
    seen = []
    monkeypatch.setattr(check, "_import", lambda name: None)
    monkeypatch.setattr(external, "verify_external_artifact", lambda spec: seen.append(spec.name))
    return seen


def test_everything_the_image_serves_is_checked(verified, capsys):
    assert check.main() == 0
    report = check.runtime_report()
    assert set(report["imports"]) == {"bittensor_drand", "huggingface_hub", "transformers"}
    assert set(report["environments"]) == set(ORDER_ENVIRONMENTS) != set()
    assert set(report["rl_environments"]) == set(trainable_environments()) != set()
    external_envs = {name for name in trainable_environments()
                     if ENVIRONMENT_SPECS[name].external_distribution is not None}
    assert set(verified) == set(ORDER_ENVIRONMENTS) | external_envs
    assert "ORDER_CONTROL_RUNTIME_OK" in capsys.readouterr().out


def test_every_missing_piece_is_named(verified, monkeypatch, capsys):
    def no_drand(name):
        if name == "bittensor_drand":
            raise ModuleNotFoundError(f"No module named {name!r}")

    def not_installed(spec):
        if spec.name in ("reliquary_logic_v2", "reliquary_hard_math_v1"):
            raise ValueError(f"external environment distribution {spec.external_distribution!r} is not installed")

    monkeypatch.setattr(check, "_import", no_drand)
    monkeypatch.setattr(external, "verify_external_artifact", not_installed)
    assert check.main() == 1
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert len(lines) == 3 and "ORDER_CONTROL_RUNTIME_OK" not in captured.out
    assert lines[0].startswith("MISSING imports: bittensor_drand: ")
    assert lines[1].startswith("MISSING environments: reliquary_logic_v2: ") and "'reliquary-logic'" in lines[1]
    assert lines[2].startswith("MISSING rl_environments: reliquary_hard_math_v1: ")


def test_an_order_source_must_be_the_one_the_catalog_names(verified, monkeypatch, capsys):
    env = "reliquary_logic_v2"
    entry = environment_catalog.ENVIRONMENT_CATALOG[env]
    moved = {**environment_catalog.ENVIRONMENT_CATALOG,
             env: dataclasses.replace(entry, environment_manifest_sha256="0" * 64)}
    monkeypatch.setattr(environment_catalog, "ENVIRONMENT_CATALOG", moved)
    assert check.main() == 1
    assert f"MISSING environments: {env}: " in capsys.readouterr().err
