"""The pieces the LoRA market shares with the old miner/validator path live in shared modules; the old modules
re-export them (their callers keep working until phase 4), and the market's code imports the shared ones."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "reliquary"


@pytest.mark.parametrize("old,new,names", [
    ("reliquary.validator.rl_async_episodes", "reliquary.agentic.blocks",
     ("validate_episode_block", "async_episode_policy", "load_episode_environment", "episode_prompt_rows")),
    ("reliquary.validator.rl_async_service", "reliquary.agentic.renderers", ("renderer_for_checkpoint",)),
    ("reliquary.miner.harness_episode", "reliquary.agentic.renderers", ("native_env_spec",)),
    ("reliquary.base_market.__main__", "reliquary.sandbox.orchestrator",
     ("orchestrator_sessions", "orchestrator_sessions_on")),
    ("reliquary.base_market.__main__", "reliquary.agentic.runner", ("runner_factory_for",)),
])
def test_old_locations_re_export_the_shared_pieces(old, new, names):
    import importlib

    old_module, new_module = importlib.import_module(old), importlib.import_module(new)
    for name in names:
        assert getattr(old_module, name) is getattr(new_module, name), f"{old}.{name}"


SHARED = {"validate_episode_block", "async_episode_policy", "load_episode_environment", "episode_prompt_rows",
          "renderer_for_checkpoint", "native_env_spec", "orchestrator_sessions", "orchestrator_sessions_on",
          "runner_factory_for"}
OLD_PATH = ("reliquary.validator.rl_async_episodes", "reliquary.validator.rl_async_service",
            "reliquary.miner.harness_episode", "reliquary.base_market.__main__")


@pytest.mark.parametrize("path", ["lora_rl/agentic_rl.py", "base_market/__main__.py"])
def test_the_market_code_imports_no_shared_piece_from_the_old_path(path):
    tree = ast.parse((ROOT / path).read_text())
    found = sorted(f"{node.module}.{a.name}" for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module in OLD_PATH for a in node.names
                   if a.name in SHARED)
    assert found == [], f"{path} imports shared pieces from the old path: {found}"
    # Turn renderers are picked in one place (agentic.renderers), never straight from agentic_swe.
    direct = sorted(a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                    and node.module == "reliquary.environment.agentic_swe" for a in node.names
                    if a.name in ("job_turn_renderer", "episode_renderer", "NativeRenderers", "load_turn_renderer"))
    assert direct == [], f"{path} builds renderers outside agentic.renderers: {direct}"


def test_the_sealed_files_stay_put():
    """agentic_swe.py is part of the signed-bash harness digest: the renderers stay there, re-exported."""
    from reliquary.agentic import renderers
    from reliquary.environment import agentic_swe

    assert renderers.job_turn_renderer.__module__ == agentic_swe.__name__
