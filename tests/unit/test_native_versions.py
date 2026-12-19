"""Native versions as the served registry names them, and single-turn graders from its served specs. The registry
is mandatory: no served file, an unreadable one or an env it does not serve is refused (no code fallback)."""
from __future__ import annotations

import json

import pytest

from reliquary.environment import native_versions as nv
from reliquary.environment.served_specs import INSTALLED_SPECS, spec_document

NAME = "reliquarylogic_v1"                 # installed in-tree: its spec creates without an external package
VERSION = "customer:reliquary/reliquarylogic_v1@" + "a" * 64


def _doc(spec=None, version=VERSION):
    pin = spec_document(spec or INSTALLED_SPECS[NAME])
    return {"schema": "reliquary/env-catalog/v1", "environments": [
        {"name": NAME, "version": version, "kind": "single_turn", "rows": [], "grader": {"spec": pin}}]}


def test_names_and_versions_both_ways():
    doc = _doc()
    assert nv.native_version(NAME, doc) == VERSION and nv.native_name(VERSION, doc) == NAME
    assert nv.native_version("other", doc) is None and nv.native_name("customer:x/y@" + "b" * 64, doc) is None


def test_the_served_file_is_read_and_a_bad_one_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps(_doc()))
    monkeypatch.setenv(nv.CATALOG_FILE_ENV, str(path))
    assert nv.native_version(NAME) == VERSION
    for body in ("{}", "not json"):
        path.write_text(body)
        with pytest.raises(nv.RegistryUnavailable, match="not a served catalog|unreadable"):
            nv.native_version(NAME)
    path.unlink()
    with pytest.raises(nv.RegistryUnavailable, match="unreadable"):
        nv.served_document()


def test_no_served_file_is_refused(monkeypatch):
    monkeypatch.delenv(nv.CATALOG_FILE_ENV, raising=False)
    for call in (nv.served_document, lambda: nv.native_version(NAME), lambda: nv.native_name(VERSION),
                 lambda: nv.single_turn_environment(NAME, VERSION)):
        with pytest.raises(nv.RegistryUnavailable, match="reliquary registry sync") as refused:
            call()
        assert refused.value.code == "registry_unavailable"


def test_a_single_turn_env_is_graded_by_its_served_spec(caplog):
    caplog.set_level("WARNING", logger=nv.__name__)
    env = nv.single_turn_environment(NAME, VERSION, document=_doc())
    assert len(env) > 0 and hasattr(env, "compute_reward")
    nv.single_turn_environment(NAME, "customer:reliquary/reliquarylogic_v1@" + "c" * 64, document=_doc())
    assert "the registry now serves" in caplog.text
    with pytest.raises(nv.NotInRegistry, match="no version of it") as refused:
        nv.single_turn_environment("reliquary_code_v1", document=_doc())
    assert refused.value.code == "environment_not_in_registry" and isinstance(refused.value, ValueError)
    assert nv.registry_entry(NAME, _doc())["version"] == VERSION and nv.registry_entry("other", _doc()) is None


def test_a_spec_the_image_does_not_back_is_refused():
    from dataclasses import replace

    moved = replace(INSTALLED_SPECS[NAME], contract_version=INSTALLED_SPECS[NAME].contract_version + "-moved")
    with pytest.raises(ValueError, match="not the installed one"):
        nv.single_turn_environment(NAME, document=_doc(moved))


def test_the_code_registry_is_never_the_fallback(monkeypatch):
    import reliquary.environment as environment

    monkeypatch.setattr(environment, "load_environment", lambda name: pytest.fail("code registry read"))
    monkeypatch.delenv(nv.CATALOG_FILE_ENV, raising=False)
    with pytest.raises(nv.RegistryUnavailable):
        nv.single_turn_environment(NAME, VERSION)
