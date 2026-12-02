from pathlib import Path

import pytest

from scripts import install_logic_runtime as installer
from scripts.qualify_verifiers_interop import LOGIC_WHEEL_SHA256
from reliquary.environment.registry import get_environment_spec


def test_logic_release_pin_matches_runtime_catalog_and_qualification():
    spec = get_environment_spec("reliquary_logic_v2")
    assert installer.PIN["artifact_sha256"] == spec.environment_manifest_sha256
    assert installer.PIN["wheel_sha256"] == LOGIC_WHEEL_SHA256
    assert installer.PIN["tag"] == "logic-v0.1.0a1"


def test_bad_candidate_wheel_never_reaches_pip(tmp_path, monkeypatch):
    wheel = tmp_path / "candidate.whl"
    wheel.write_bytes(b"untrusted wheel bytes")
    commands = []
    monkeypatch.setattr(installer.subprocess, "run", lambda *args, **kwargs: commands.append(args))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        installer.install(wheel)
    assert commands == []
    assert wheel.read_bytes() == b"untrusted wheel bytes"


def test_download_hash_is_checked_before_install(monkeypatch):
    import io

    monkeypatch.setattr(installer.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wrong release"))
    commands = []
    monkeypatch.setattr(installer.subprocess, "run", lambda *args, **kwargs: commands.append(args))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        installer.install(None)
    assert commands == []


def test_cpu_role_images_do_not_install_optional_logic_stack():
    root = Path(__file__).resolve().parents[2]
    for role in ("cpu-executor", "signer"):
        assert "install_logic_runtime" not in (root / "docker" / f"Dockerfile.{role}").read_text()


def test_validator_image_installs_fla_with_the_project_transformers_pin():
    """The flash-linear-attention step runs before the project is installed. With transformers left free there,
    pip takes the newest release and its extra requirements outlive the downgrade to the project's pin, which
    fails the installer's ``pip check``. The step must name the same pin as pyproject."""
    import re

    root = Path(__file__).resolve().parents[2]
    pins = re.findall(r'"(transformers==[^"]+)"', (root / "pyproject.toml").read_text())
    assert len(pins) == 1
    steps = [line for line in (root / "Dockerfile").read_text().splitlines()
             if line.startswith("RUN pip install") and "flash-linear-attention==" in line]
    assert len(steps) == 1
    assert f'"{pins[0]}"' in steps[0]


def test_order_control_image_installs_the_tasksets_with_the_project_transformers_pin():
    """The tasksets go to their own directory, last on ``sys.path``, with their dependencies. With transformers
    left free there, pip brings the newest release and what it requires; a package the venv lacks is then
    importable, the venv's transformers loads it, and ``corpus order-control`` fails at import. The step must
    name the same pin as pyproject, and the build must import what the service imports when it starts."""
    import re

    root = Path(__file__).resolve().parents[2]
    pins = re.findall(r'"(transformers==[^"]+)"', (root / "pyproject.toml").read_text())
    assert len(pins) == 1
    recipe = (root / "docker" / "Dockerfile.order-control").read_text()
    steps = [line for line in recipe.splitlines() if "pip install --target /opt/evalsets-site" in line
             and "--no-deps" not in line]
    assert len(steps) == 1
    assert f'"{pins[0]}"' in steps[0]
    for module in ("reliquary.protocol.signatures", "reliquary.protocol.tokens", "reliquary.shared.hf_compat",
                   "reliquary.validator.eval_control"):
        assert f'"{module}"' in recipe
    assert "from transformers import PretrainedConfig, PreTrainedModel" in recipe
