"""The relocatable audit env (docker/Dockerfile.audit-env) runs the audit on the validator image's exact stack: a
different torch, kernel or transformers build changes the logits the audit compares, and an honest miner fails."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = (
    "torch==2.7.0",
    "https://download.pytorch.org/whl/cu128",
    "flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    "flash-linear-attention==0.5.0",
    "transformers==5.10.4",
    "causal_conv1d-1.5.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
)


def _text(name: str) -> str:
    return (ROOT / name).read_text()


def test_audit_env_pins_the_validator_stack():
    validator, env = _text("Dockerfile"), _text("docker/Dockerfile.audit-env")
    for pin in PINS:
        assert pin in validator, f"the validator image no longer pins {pin}: update this test and the audit env"
        assert pin in env, f"the audit env does not pin {pin}"


def test_audit_env_retries_the_python_download():
    env = _text("docker/Dockerfile.audit-env")
    line = next(l for l in env.splitlines() if "uv python install" in l)
    attempts = re.search(r"for i in ([\d ]+);", line)
    assert attempts is not None and len(attempts.group(1).split()) >= 3


def test_audit_env_packs_the_runtime_for_unpacking_at_root():
    env = _text("docker/Dockerfile.audit-env")
    assert "tar -C / -cf - opt/py opt/av" in env and "/out/audit-env.tar.zst" in env
    assert "--relocatable" in env


# The qwen4 stack's env: the same numerical stack but the transformers that ships Qwen4 (and the hub it needs).
QWEN4_PINS = tuple(p for p in PINS if not p.startswith("transformers==")) + (
    "transformers==5.27.1", "huggingface-hub==2.8.0")


def test_the_qwen4_audit_env_pins_its_stack():
    env = _text("docker/Dockerfile.audit-env-qwen4")
    for pin in QWEN4_PINS:
        assert pin in env, f"the qwen4 audit env does not pin {pin}"
    assert "transformers==5.10.4" not in env
    assert "tar -C / -cf - opt/py opt/av" in env and "--relocatable" in env


def test_the_qwen4_miner_image_pins_the_qwen4_vllm_build():
    miner = _text("Dockerfile.miner-qwen4")
    assert "FROM vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae" in miner
    from reliquary.miner.vllm_generation import SUPPORTED_VLLM_V2_BUILDS

    assert f"vllm.__version__ == '{SUPPORTED_VLLM_V2_BUILDS[0]}'" in miner


def test_the_qwen4_miner_image_keeps_the_images_numerical_stack():
    miner = _text("Dockerfile.miner-qwen4")
    assert "cmp /tmp/before.txt /tmp/after.txt" in miner, "torch, vLLM, transformers and hub must come out unchanged"
    workflow = _text(".github/workflows/miner-image-qwen4.yml")
    assert "tests/unit/test_vllm_forced_draw_v2.py" in workflow, "CI runs the forced-draw tests inside the image"
