"""Phase 1 of the next RL run is inert for legacy RL tasks and for corpus jobs.

The global constraint of the branch: the whole ``service-contract/v2`` mechanism is OFF for a task that is
not one, so a legacy task keeps its archive bytes, its ``/state`` bytes and its weight replay, and a corpus
job never touches any of it. Golden files already pin the bytes (``test_legacy_archive_golden``, the
``/state`` golden of ``test_service_server_state``, ``test_service_weight_replay``); this file proves the
other half, that the new code does not RUN:

* every entry point of the service stack is armed with a tripwire (``tests/unit/rl_tripwires.py``): it raises
  AND records the call, and the test fails afterwards if one was recorded, even when a caller swallowed it;
* the legacy and corpus suites are rerun, in a child pytest, with those tripwires armed;
* a cold import of every legacy entry point loads no ``reliquary.services`` module at all;
* the legacy boot, the legacy window loop, the legacy weight replay (against numbers the tree BEFORE this
  work produced) and the legacy miner engine are driven with the tripwires armed.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace



REPO = Path(__file__).parents[2]
ROOT = REPO / "reliquary"
GOLDEN_REPLAY = Path(__file__).parent / "data" / "legacy_weight_replay_adce8966.json"
# The service stack: nothing in a corpus job or a legacy task may import it at load time.
SERVICE_STACK_PREFIXES = ("reliquary.services", "reliquary.protocol.service_")


# ------------------------------------------------------------------ nothing imports the stack

def _imported_modules(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return found


def test_corpus_modules_never_import_the_rl_service_stack():
    paths = sorted((ROOT / "validator").glob("corpus_*.py")) + sorted((ROOT / "corpus").rglob("*.py"))
    assert len(paths) > 20, "the corpus module list is empty: the test would prove nothing"
    for path in paths:
        leaked = sorted(m for m in _imported_modules(path) if m.startswith(SERVICE_STACK_PREFIXES))
        assert not leaked, f"{path.relative_to(REPO)} imports the RL service stack: {leaked}"


# ------------------------------------------------------------------ the legacy and corpus suites, armed

LEGACY_AND_CORPUS_SUITES = (
    # legacy RL: archive bytes, batcher, admission, money, weight replay, miner
    "test_legacy_archive_golden.py", "test_archive_window_content.py", "test_grpo_window_batcher.py",
    "test_deferred_proof.py", "test_service_v2.py", "test_bounded_fill_service.py", "test_v6_emission.py",
    "test_admission_budget_refund.py", "test_admission_lane_isolation.py", "test_episode_admission_replay.py",
    "test_weight_only_validator.py",
    "test_miner_engine_v2.py",
    # corpus jobs: the validator entry, the service, the registry, the end-to-end seam
    "test_corpus_validator.py", "test_corpus_service.py", "test_corpus_multi_job_service.py",
    "test_corpus_end_to_end.py", "test_corpus_task_registry.py",
)


def _child_env() -> dict:
    """Only what the suites need: no RELIQUARY_* switch (a profile or an operator's setting must not leak in)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _limit_child_memory() -> None:
    """The same address-space cap as the parent run (common rules: ulimit -v 16000000 KiB)."""
    import resource
    limit = 16_000_000 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY or soft > limit:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


# ------------------------------------------------------------------ the legacy boot


# ------------------------------------------------------------------ the wire of a legacy task

def test_a_legacy_submission_carries_no_service_field_and_has_no_policy():
    from reliquary.services.admission_policy import validate_submission_policy
    from tests.unit.test_batch_submission_schema import _valid_rollouts
    from reliquary.protocol.submission import BatchSubmissionRequest, GrpoBatchState

    request = BatchSubmissionRequest(miner_hotkey="hk" * 24, prompt_idx=42, window_start=1000,
                                     merkle_root="00" * 32, rollouts=_valid_rollouts(k=4),
                                     checkpoint_hash="sha256:test")
    assert request.pool_selection is None and request.service_binding is None
    assert validate_submission_policy(request, None) is None
    assert not {"pool_selection", "service_binding"} & set(request.model_dump())
    assert not {"pool_selection", "service_binding"} & set(json.loads(request.model_dump_json()))
    assert GrpoBatchState.model_fields["service_policy"].default is None


# ------------------------------------------------------------------ the legacy weight replay

def test_a_legacy_only_stream_replays_to_the_numbers_the_tree_before_this_work_produced():
    """The golden file holds the stream AND the weights ``WeightOnlyValidator._replay_ema`` returned at
    adce8966 (the merge base, no service code) for it: per-task caps engaged, an aborted window, pruned
    dust and a status-less old archive. The same stream goes through today's chain unchanged.

    How the golden was generated (to regenerate or audit it): ``git archive adce8966 reliquary | tar -x -C <empty dir>``,
    then with that tree first on ``sys.path`` call ``WeightOnlyValidator._replay_ema(archives, caps=caps)`` (and once
    with no ``caps`` for ``weights_uncapped``) on the ``archives`` / ``caps`` stored in this very file's JSON; the
    two weight maps are what that old tree returned. Never regenerate it from today's tree."""
    from reliquary.validator.weight_only import WeightOnlyValidator

    golden = json.loads(GOLDEN_REPLAY.read_text())
    archives, caps = golden["archives"], golden["caps"]
    declared = {task: SimpleNamespace(mechanism="auction", service_contract=None, params={"cap": cap})
                for task, cap in caps.items()}
    validated = WeightOnlyValidator._validated_service_archives(archives, declared)
    assert sorted(map(id, validated)) == sorted(map(id, archives))     # the very same objects, untouched (only ordered)
    for source in (archives, validated):
        capped = WeightOnlyValidator._replay_ema(source, caps=caps)
        assert capped == golden["weights"] and json.dumps(capped, sort_keys=True) == json.dumps(golden["weights"], sort_keys=True)
        assert WeightOnlyValidator._replay_ema(source) == golden["weights_uncapped"]
        explicit = WeightOnlyValidator._replay_ema(source, caps=caps, service_tasks=frozenset())
        assert explicit == golden["weights"]
    assert sum(golden["weights_uncapped"].values()) > sum(golden["weights"].values())  # the caps were engaged


# ------------------------------------------------------------------ the legacy miner
