"""Grader packages a served registry snapshot pins: made ready on the host, then used first in process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from reliquary.environment import pinned_packages as pins
from reliquary.environment.registry import ENVIRONMENT_SPECS
from reliquary.environment.served_specs import INSTALLED_SPECS, served_specs, spec_document

REPO = pins.ALLOWED_REPOS[0]
COMMIT = "c" * 40
DIST, MODULE = "reliquary-toygrade", "reliquary_toygrade"
RESOURCE = f"{MODULE}/artifact.json"


def artifact(version: str) -> dict:
    return {"schema": "x", "environment": "toy", "files": {"a": version}}


def write_package(root: Path, version: str, requires: tuple[str, ...] = ()) -> None:
    """``DIST`` installed under ``root`` the way ``pip --target`` lays it out."""
    (root / MODULE).mkdir(parents=True, exist_ok=True)
    (root / MODULE / "__init__.py").write_text(f"VERSION = {version!r}\n")
    (root / MODULE / "artifact.json").write_text(json.dumps(artifact(version), indent=2))
    info = root / f"{MODULE}-{version}.dist-info"
    info.mkdir(exist_ok=True)
    meta = f"Metadata-Version: 2.1\nName: {DIST}\nVersion: {version}\n" + "".join(f"Requires-Dist: {r}\n"
                                                                              for r in requires)
    (info / "METADATA").write_text(meta)


def installer(version: str, requires: tuple[str, ...] = (), calls: list | None = None):
    def install(url: str, target: Path) -> None:
        if calls is not None:
            calls.append(url)
        write_package(target, version, requires)
    return install


def spec(manifest: str, base: str = "reliquary_hard_math_v1", name: str | None = None) -> dict:
    doc = spec_document(INSTALLED_SPECS[base])
    return {**doc, "name": name or base, "external_distribution": DIST, "external_artifact_resource": RESOURCE,
            "environment_manifest_sha256": manifest}


def document(manifest: str, env: str = "reliquary_hard_math_v1", source: dict | None = None) -> dict:
    source = source or {"repo": REPO, "commit": COMMIT, "subdirectory": "environments/x/toygrade"}
    return {"schema": "reliquary/env-catalog/v1", "environments": [
        {"name": env, "rows": [], "grader": {"spec": spec(manifest, name=env), "source": source, "image": None}}]}


def test_a_pinned_package_is_installed_checked_and_reused(tmp_path):
    want = pins.canonical_digest(artifact("2.0"))
    calls = []
    got = pins.ensure(document(want), tmp_path / "pkgs", install=installer("2.0", calls=calls))
    entry = got["reliquary_hard_math_v1"]
    assert entry["path"] == str(tmp_path / "pkgs" / "reliquary_hard_math_v1" / COMMIT)
    assert entry["manifest_sha256"] == want and entry["distribution"] == DIST and len(entry["tree_sha256"]) == 64
    assert calls == [f"git+{REPO}@{COMMIT}#subdirectory=environments/x/toygrade"]
    again = pins.ensure(document(want), tmp_path / "pkgs", install=installer("2.0", calls=calls))
    assert again == got and len(calls) == 1                          # idempotent: no second install


def test_what_cannot_be_made_ready_is_refused(tmp_path):
    want = pins.canonical_digest(artifact("2.0"))
    with pytest.raises(pins.PinnedPackageError, match="spec pins"):
        pins.ensure(document(want), tmp_path / "a", install=installer("1.9"))       # another manifest
    assert not any((tmp_path / "a" / "reliquary_hard_math_v1").glob(COMMIT))      # nothing half-installed kept
    with pytest.raises(pins.PinnedPackageError, match="lacks: definitely-not-a-package"):
        pins.ensure(document(want), tmp_path / "b", install=installer("2.0", ("definitely-not-a-package>=1",)))
    with pytest.raises(pins.PinnedPackageError, match="lacks: pytest"):
        pins.ensure(document(want), tmp_path / "c", install=installer("2.0", ("pytest>=999",)))
    for bad, why in (({"repo": "https://github.com/evil/x.git", "commit": COMMIT, "subdirectory": "a"}, "allowed"),
                     ({"repo": REPO, "commit": "main", "subdirectory": "a"}, "full commit"),
                     ({"repo": REPO, "commit": COMMIT, "subdirectory": "../a"}, "safe subdirectory")):
        with pytest.raises(pins.PinnedPackageError, match=why):
            pins.ensure(document(want, source=bad), tmp_path / "d", install=installer("2.0"))


def test_an_image_that_has_the_pinned_package_installs_nothing(tmp_path):
    code = ENVIRONMENT_SPECS["reliquary_hard_math_v1"]
    installed = pins.artifact_digest(code.external_distribution, code.external_artifact_resource)
    if installed is None:
        pytest.skip("reliquary-hard-math is not installed here")
    doc = {"schema": "reliquary/env-catalog/v1", "environments": [
        {"name": "reliquary_hard_math_v1", "grader": {"spec": spec_document(code), "source": None}}]}
    assert pins.ensure(doc, tmp_path, install=installer("x", calls=(calls := []))) == {} and calls == []


def test_served_specs_take_a_package_backed_pin_and_refuse_an_unbacked_one(tmp_path):
    want = pins.canonical_digest(artifact("2.0"))
    doc = document(want)
    with pytest.raises(ValueError, match="not the installed one"):
        served_specs(doc)
    doc[pins.PACKAGES_KEY] = pins.ensure(doc, tmp_path, install=installer("2.0"))
    got = served_specs(doc)
    assert got["reliquary_hard_math_v1"].external_distribution == DIST
    assert got["reliquary_logic_v2"] == INSTALLED_SPECS["reliquary_logic_v2"]
    doc[pins.PACKAGES_KEY]["reliquary_hard_math_v1"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned package is not the one"):
        served_specs(doc)


PROBE = f"""
import importlib.metadata, sys
from reliquary.environment.registry import ENVIRONMENT_SPECS, get_environment_spec
import {MODULE}
from reliquary.environment.served_specs import INSTALLED_SPECS, SERVED_SPECS
print(importlib.metadata.version({DIST!r}), {MODULE}.VERSION, get_environment_spec("reliquary_hard_math_v1").external_distribution,
      ENVIRONMENT_SPECS["reliquary_hard_math_v1"].environment_manifest_sha256[:8],
      INSTALLED_SPECS["reliquary_hard_math_v1"].external_distribution, SERVED_SPECS["reliquary_hard_math_v1"].external_distribution,
      ENVIRONMENT_SPECS["reliquary_logic_v2"] == INSTALLED_SPECS["reliquary_logic_v2"])
"""


def test_a_process_serving_the_file_grades_with_the_pinned_package_not_the_image_one(tmp_path):
    site = tmp_path / "site"                                      # the image's older copy, already on the path
    write_package(site, "1.0")
    want = pins.canonical_digest(artifact("2.0"))
    doc = document(want)
    doc[pins.PACKAGES_KEY] = pins.ensure(doc, tmp_path / "pkgs", install=installer("2.0"))
    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps(doc))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), os.environ.get("PYTHONPATH", ""),
                                                        str(Path(__file__).resolve().parents[2])])}
    plain = subprocess.run([sys.executable, "-c", f"import {MODULE}; print({MODULE}.VERSION)"], env=env,
                           capture_output=True, text=True, check=True)
    assert plain.stdout.strip() == "1.0"                          # without the file: the image's
    served = subprocess.run([sys.executable, "-c", PROBE], env={**env, pins.CATALOG_FILE_ENV: str(path)},
                            capture_output=True, text=True)
    assert served.returncode == 0, served.stderr
    hard_math = INSTALLED_SPECS["reliquary_hard_math_v1"].external_distribution
    assert served.stdout.split() == ["2.0", "2.0", DIST, want[:8], hard_math, DIST, "True"]


def test_a_new_external_env_is_known_to_the_registry_of_a_serving_process(tmp_path):
    want = pins.canonical_digest(artifact("2.0"))
    doc = document(want, env="reliquary_chem_v1")
    doc[pins.PACKAGES_KEY] = pins.ensure(doc, tmp_path / "pkgs", install=installer("2.0"))
    path = tmp_path / "env-catalog.json"
    path.write_text(json.dumps(doc))
    probe = ("from reliquary.environment.registry import get_environment_spec, ENVIRONMENT_SPECS; "
             "import reliquary_toygrade as m; print(get_environment_spec('reliquary_chem_v1').name, m.VERSION, "
             "'reliquary_chem_v1' in ENVIRONMENT_SPECS)")
    out = subprocess.run([sys.executable, "-c", probe], env={**os.environ, pins.CATALOG_FILE_ENV: str(path)},
                         capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.split() == ["reliquary_chem_v1", "2.0", "True"], out.stderr


@pytest.mark.skipif(not os.environ.get("RELIQUARY_PINNED_LIVE"), reason="network: set RELIQUARY_PINNED_LIVE=1")
def test_the_real_logic_package_at_its_pinned_commit_has_catalysts_manifest(tmp_path):
    code = INSTALLED_SPECS["reliquary_logic_v2"]
    doc = {"schema": "reliquary/env-catalog/v1", "environments": [{"name": "reliquary_logic_v2", "grader": {
        "spec": {**spec_document(code), "environment_manifest_sha256": code.environment_manifest_sha256},
        "source": {"repo": REPO, "commit": "824d4cc98174fd578ccb26860e4401f16d65fc58",
                   "subdirectory": "environments/reasoning/reliquary_logic"}}}]}
    if pins.artifact_digest(code.external_distribution, code.external_artifact_resource) == \
            code.environment_manifest_sha256:
        pytest.skip("the image already has the pinned package")
    got = pins.ensure(doc, tmp_path)
    assert got["reliquary_logic_v2"]["manifest_sha256"] == code.environment_manifest_sha256


def chem_pinned(version: str) -> dict:
    """``test_registry_serve.chemistry`` whose package is the toy one, at ``version``'s manifest."""
    from tests.unit.test_registry_serve import chemistry

    env = json.loads(json.dumps(chemistry()))
    want = pins.canonical_digest(artifact(version))
    env["runtime"]["body"]["environment_manifest_sha256"] = want
    env["grader"]["spec"].update(environment_manifest_sha256=want, external_distribution=DIST,
                                 external_artifact_resource=RESOURCE)
    return env


def test_the_watch_serves_a_snapshot_only_once_its_pinned_packages_are_ready(tmp_path):
    from reliquary.customer_env.registry_watch import CATALOG_FILE, SHADOW_FILE, RegistryWatch
    from tests.unit.test_registry_serve import KEY, Bucket, publish, served_envs

    bucket, now = Bucket(), [0.0]
    publish(tmp_path, bucket, [*served_envs(), chem_pinned("2.0")], block=10)
    calls = []
    watch = RegistryWatch(bucket, KEY.ss58_address, state_dir=tmp_path, mode="serve", every_s=600,
                          clock=lambda: now[0], block_of=lambda: 10, packages_dir=tmp_path / "pkgs",
                          install=installer("2.0", calls=calls))
    watch.tick()
    served = json.loads((tmp_path / CATALOG_FILE).read_text())
    assert list(served[pins.PACKAGES_KEY]) == ["reliquary_chem_v1"] and len(calls) == 1
    assert served[pins.PACKAGES_KEY]["reliquary_chem_v1"]["path"].endswith("reliquary_chem_v1/" + "4" * 40)
    now[0] = 600
    watch.tick()                                                     # shadow now reads the served file
    assert json.loads((tmp_path / SHADOW_FILE).read_text())["packages"]["reliquary_chem_v1"] == "pinned dir"
    before = (tmp_path / CATALOG_FILE).read_text()
    publish(tmp_path, bucket, [*served_envs(), {**chem_pinned("3.0"), "lengths": {"train": 5001}}], block=10)
    watch._install = installer("2.9")                                # the pinned commit builds another manifest
    now[0] = 1200
    assert watch.tick() is False and (tmp_path / CATALOG_FILE).read_text() == before


def test_a_pin_that_would_shadow_the_package_another_env_grades_with_is_left_out(tmp_path, monkeypatch):
    """Two versions of one distribution (telecom solo v1 and v2): the image's copy is v1's. Installing v2's in front
    of it would make every process grade v1 with v2's code, so v2 is left out, graded as without a served file."""
    v1, v2 = pins.canonical_digest(artifact("1.0")), pins.canonical_digest(artifact("2.0"))
    site = tmp_path / "site"
    write_package(site, "1.0")
    monkeypatch.syspath_prepend(str(site))
    source = {"repo": REPO, "commit": COMMIT, "subdirectory": "environments/x/toygrade"}
    doc = {"schema": "reliquary/env-catalog/v1", "environments": [
        {"name": n, "rows": [], "grader": {"spec": spec(m, name=n), "source": source, "image": None}}
        for n, m in (("reliquary_hard_math_v1", v1), ("reliquary_science_v1", v2))]}
    assert pins.image_held_distributions(doc) == {DIST: "reliquary_hard_math_v1"}
    calls = []
    assert pins.ensure(doc, tmp_path / "pkgs", install=installer("2.0", calls=calls)) == {} and calls == []
    alone = {**doc, "environments": doc["environments"][1:]}               # nobody grades with the image's copy
    assert list(pins.ensure(alone, tmp_path / "pkgs", install=installer("2.0", calls=calls))) == \
        ["reliquary_science_v1"] and len(calls) == 1
