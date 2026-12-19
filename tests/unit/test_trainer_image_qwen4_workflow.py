"""The qwen4 trainer image rebuilds on a change to any module the gateway pod imports from the registry."""
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/trainer-image-qwen4.yml"


def test_the_path_filter_covers_the_registry_and_the_routing_modules():
    doc = yaml.safe_load(WORKFLOW.read_text())
    # PyYAML reads the bare `on` key as True
    paths = (doc.get("on") or doc[True])["pull_request"]["paths"]
    assert {"reliquary/models/**", "reliquary/moe/**", "reliquary/tinker_market/gateway_pod.py"} <= set(paths)
