"""Independent bounded-fill contract tests; fixtures are never release evidence."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

ENVIRONMENTS = ("openmathinstruct", "opencodeinstruct", "reliquary_logic_v2")


def _bounded_script(source, **overrides):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")}
    environment.update({
        "RELIQUARY_PROTOCOL_PROFILE": "qwen3-4b-base-dapo-reliquary-v1",
        "RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED": "1",
        "RELIQUARY_FILL_CLOSED_PROOF_SERVICE_MODE": "bounded",
        "RELIQUARY_FILL_CLOSED_PROOF_DRAIN_SECONDS": "240",
        "RELIQUARY_FILL_CLOSED_MAX_SECONDS": "1800",
    })
    environment.update(overrides)
    return subprocess.run([sys.executable, "-c", source], env=environment,
                          capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("overrides", [
    {"RELIQUARY_FILL_CLOSED_PROOF_DRAIN_SECONDS": "0"},
    {"RELIQUARY_FILL_CLOSED_PROOF_DRAIN_SECONDS": "nan"},
    {"RELIQUARY_FILL_CLOSED_PROOF_DRAIN_SECONDS": "1800"},
    {"RELIQUARY_FILL_CLOSED_PRECOMMIT_SECONDS": "1560"},
    {"RELIQUARY_FILL_CLOSED_PROOF_SERVICE_MODE": "invented"},
])
def test_incoherent_bounded_operator_settings_refuse_import(overrides):
    result = _bounded_script("from reliquary import constants", **overrides)
    assert result.returncode != 0
    assert "FILL_CLOSED" in result.stderr


# Reuse the established typed-wire/manifest fixture, not fabricated release receipts.
