"""What this process is allowed to be, according to the registry.

Separate from the store so the refusals are testable without R2, and so the
decision to exit the process stays in the CLI where every other fatal startup
condition already lives.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from reliquary.protocol.composition import MODEL_IDENTITY_FIELDS
from reliquary.shared.task_id import DEFAULT_TASK_ID
from reliquary.shared.task_registry import TaskEntry


def legacy_registry_fallback(
    entries: Mapping[str, TaskEntry], task_ids: Iterable[str]
) -> bool:
    """True iff the legacy pre-registry behaviour is the right one to take.

    One predicate, called by both the startup path (which passes the single
    task this process is) and the weight submitter (which passes the set of
    tasks that have archives). Written independently they drifted, and the
    only safe answer is the narrow one: no registry object exists AT ALL and
    the only task in play is the legacy ``default``. A registry that exists
    but does not name us is a refusal, not a fallback -- otherwise a task
    nobody declared gets paid, which is what the check is for.
    """
    if entries:
        return False
    return set(task_ids) == {DEFAULT_TASK_ID}


# What one loaded model and one auditor impose on every corpus job it serves:
# the checkpoint, the architecture it is loaded as, and the proof it is audited
# with. Everything else a corpus job reads is its manifest's or its own
# environment's (see `merge_corpus_contracts`).
# The same tuple composition calls a model's identity, so a composed job and a
# template-seeded one agree on what "the same model" means.
CORPUS_SHARED_CONTRACT_FIELDS = MODEL_IDENTITY_FIELDS


def merge_corpus_contracts(contracts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """One contract a process can run for several corpus tasks at once.

    The corpus path reads from the process contract only the model, the proofs
    and each environment's own definition (its prompt template renders that
    source's rows); sampling, lengths and the renderer come from each job's
    manifest. So: the shared fields must agree, the environments are unioned
    (one environment declared two ways refuses), and the remaining fields are
    taken from the first task id in sorted order, whatever order is given. The
    one of those the corpus path does read, ``protocol_version`` (openmathinstruct's
    row set), must gate every environment the same way as each task's own.
    """
    from reliquary.constants import PROTOCOL_GATED_PROMPT_SOURCES

    items = sorted(contracts.items())
    first_task, first = items[0]
    environments: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for task_id, contract in items:
        for key in CORPUS_SHARED_CONTRACT_FIELDS:
            if first.get(key) != contract.get(key):
                raise ValueError(
                    f"tasks {first_task!r} and {task_id!r} carry different {key!r}; "
                    "one process loads one model and audits with one proof"
                )
        for name, body in (contract.get("environments") or {}).items():
            if name in environments and environments[name] != body:
                raise ValueError(
                    f"tasks {owner[name]!r} and {task_id!r} declare environment {name!r} differently"
                )
            environments.setdefault(name, body)
            owner.setdefault(name, task_id)
    merged = {**first, "environments": environments}
    if len({contract.get("profile_id") for _, contract in items}) > 1:
        merged["profile_id"] = "+".join(task_id for task_id, _ in items)
    for task_id, contract in items:
        for name in contract.get("environments") or ():
            gate = PROTOCOL_GATED_PROMPT_SOURCES.get(name)
            if gate is not None and gate(contract["protocol_version"]) != gate(
                merged["protocol_version"]
            ):
                raise ValueError(
                    f"task {task_id!r} reads {name!r} under protocol version "
                    f"{contract['protocol_version']}, whose rows differ from those under "
                    f"{merged['protocol_version']} (task {first_task!r})"
                )
    return merged
