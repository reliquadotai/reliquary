"""reliquary-sandbox is an optional extra pinned by one commit."""

import re
import tomllib
from pathlib import Path

import pytest

from reliquary import sandbox

ROOT = Path(__file__).resolve().parents[2]


CLIENT = "git+https://github.com/reliquadotai/reliquary-sandbox-client.git@"
GATEWAY = "git+https://github.com/reliquadotai/reliquary-sandbox.git@"


def test_every_sandbox_extra_pins_the_same_commit_as_the_code():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    for name in ("sandbox", "sandbox-miner"):
        assert extras[name][0] == f"reliquary-sandbox[verifiers] @ {CLIENT}{sandbox.SANDBOX_COMMIT}"
    harness = next(d for d in project["dependencies"] if d.startswith("reliquary-harness"))
    assert f"{CLIENT}{sandbox.SANDBOX_COMMIT}#subdirectory=harness" in harness
    assert extras["sandbox-test"][0] == f"reliquary-sandbox-gateway[service] @ {GATEWAY}{sandbox.SANDBOX_GATEWAY_COMMIT}"


def test_only_the_test_extra_brings_the_gateway():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    for name, specs in extras.items():
        if name != "sandbox-test":
            assert not any("reliquary-sandbox-gateway" in s or GATEWAY in s for s in specs), name


def test_the_miner_extra_brings_the_verifiers_bridge():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert extras["sandbox-miner"][0].startswith("reliquary-sandbox[verifiers]")


def test_a_missing_sandbox_names_the_extra(monkeypatch):
    def missing():
        raise ImportError("No module named 'reliquary_sandbox'")

    monkeypatch.setattr(sandbox, "_import_sandbox", missing)
    with pytest.raises(sandbox.SandboxUnavailable, match=r"reliquary\[sandbox\]"):
        sandbox.require_sandbox()


def test_an_installed_sandbox_passes():
    pytest.importorskip("reliquary_sandbox.attest")
    sandbox.require_sandbox()


def test_another_sandbox_commit_is_refused(monkeypatch):
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: "0" * 40)
    assert "0000000" in sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT)
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT) is None
    assert "job pins" in sandbox.sandbox_commit_refusal("1" * 40)


@pytest.mark.parametrize("historical_pin", [
    "be50c76824aaccd6506d8f50a84941b4cd548f6f",
    "fc2fa643e8b80ce51fec6c6acf162a306e803684",
])
def test_historical_job_pins_are_not_served_as_the_new_build(monkeypatch, historical_pin):
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    refusal = sandbox.sandbox_commit_refusal(historical_pin)
    assert historical_pin in refusal and "job pins" in refusal


PREVIOUS_RELEASE = "f8c208bd35848a13cf5b9e44b64309d835d1d81e"


def test_a_job_pinned_at_the_previous_release_keeps_running(monkeypatch):
    """release-2026-11-13 serves offline tasks identically (option digests, bridged
    identities, fingerprints): jobs created before it are not refused by new builds."""
    assert PREVIOUS_RELEASE in sandbox.COMPATIBLE_SANDBOX_COMMITS
    assert sandbox.SANDBOX_COMMIT in sandbox.COMPATIBLE_SANDBOX_COMMITS
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(PREVIOUS_RELEASE) is None
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: PREVIOUS_RELEASE)
    assert sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT) is None
    assert sandbox.sandbox_commit_refusal(PREVIOUS_RELEASE) is None


def test_a_machine_advertising_a_transcript_cap_over_the_wire_cap_is_refused():
    """A machine whose signed transcripts may exceed the submission body's transcript
    cap would sign honest episodes no miner can submit: it is not placed."""
    from reliquary.protocol.corpus_submission import MAX_TRANSCRIPT_BYTES

    assert sandbox.transcript_cap_refusal({"max_transcript_bytes": MAX_TRANSCRIPT_BYTES}) is None
    assert sandbox.transcript_cap_refusal({"max_transcript_bytes": 256 * 1024}) is None
    assert "over" in sandbox.transcript_cap_refusal(
        {"max_transcript_bytes": MAX_TRANSCRIPT_BYTES + 1})
    for caps in ({}, {"max_transcript_bytes": "8"}, {"max_transcript_bytes": True},
                 {"max_transcript_bytes": 0}, None):
        assert sandbox.transcript_cap_refusal(caps) is not None


def test_the_egress_release_stays_compatible():
    """d680d5e is 7743b57 (release-2026-11-13) plus the harness distribution's terminus-2@1:
    the same sandbox code, so a job or an install at 7743b57 is served as at d680d5e."""
    assert "7743b57410bd10c8d30217388b28c2c589f39e31" in sandbox.COMPATIBLE_SANDBOX_COMMITS


def test_jobs_pinned_before_native_keep_running(monkeypatch):
    """ad84192 adds native@1 and reliquary-tools/3 beside what ff8d1af served: a job pinning ff8d1af keeps
    running (its harness digest is in `PREVIOUS_HARNESS_DIGESTS`)."""
    before = "ff8d1aff6b46eeef98d6ec8b9c30be927abf8407"
    assert before in sandbox.COMPATIBLE_SANDBOX_COMMITS
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(before) is None


def test_jobs_pinned_at_the_first_native_client_keep_running(monkeypatch):
    """2f5dd21 only moves the env-spec builder into reliquary_sandbox (no harness digest moves): a job
    pinning ad84192 keeps running."""
    before = "ad8419263d3e86c35405000b3e45bb84d5b54c8e"
    assert before in sandbox.COMPATIBLE_SANDBOX_COMMITS
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(before) is None
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: before)
    assert sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT) is None


def test_jobs_pinned_before_the_control_tools_keep_running(monkeypatch):
    """745eae3 only drops an env's control tools from its env spec and marks them on the task (no harness digest
    moves): a job pinning 2f5dd21 keeps running; the gateway 9fb01fe refuses a call to one."""
    assert sandbox.SANDBOX_GATEWAY_COMMIT == "21a767b0f2d9699590e2bdf7cb95cfae36546218"
    before = "2f5dd21c081d714affcdc90e5e907c4e0e632ddf"
    assert before in sandbox.COMPATIBLE_SANDBOX_COMMITS
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(before) is None
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: before)
    assert sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT) is None


def test_jobs_pinned_before_the_qwen4_renderer_keep_running(monkeypatch):
    """60488cf only adds the harness's qwen4 family (no sandbox module, no released digest moves): a job pinning
    745eae3 keeps running, and an install still at 745eae3 is accepted."""
    before = "745eae37154cbec3d71fa5586e2f078f2c4fb398"
    assert before in sandbox.COMPATIBLE_SANDBOX_COMMITS
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(before) is None
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: before)
    assert sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT) is None


def test_jobs_pinned_before_qwen4_read_images_keep_running(monkeypatch):
    """492a0b3 only changes the qwen4 renderer (image parts; no sandbox module moves, the old qwen4 digest is still
    served): a job pinning 60488cf keeps running, and an install still at 60488cf is accepted."""
    assert sandbox.SANDBOX_COMMIT == "492a0b3a7899ac76cd9d52a65fe17ff941c6e8ad"
    before = "60488cfbb056e14e637395f44cda9adc0c78778d"
    assert before in sandbox.COMPATIBLE_SANDBOX_COMMITS
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: sandbox.SANDBOX_COMMIT)
    assert sandbox.sandbox_commit_refusal(before) is None
    monkeypatch.setattr(sandbox, "_installed_commit", lambda: before)
    assert sandbox.sandbox_commit_refusal(sandbox.SANDBOX_COMMIT) is None


def test_the_order_control_image_installs_the_client_this_build_pins():
    dockerfile = (ROOT / "docker" / "Dockerfile.order-control").read_text()
    assert f"ARG SBX={sandbox.SANDBOX_COMMIT}\n" in dockerfile
