"""A validator restarted on this image reads every live task exactly as origin/main did.

The fixture was written by origin/main's code: one manifest per live corpus job kind
(text general/IF/safety/structured direct+thinking, competitive code, hard math,
science, eval set, SWE replay, suite telecom/envscaler) and a registry holding the
legacy RL task and corpus period tasks, with main's fingerprints. A task is immutable
once created: the same stored bytes must give the same contracts, hashes and pay bounds.
"""

import hashlib
import json
from pathlib import Path

import pytest

from reliquary.corpus.job import parse_job
from reliquary.protocol.release_contract import canonical_sha256
from reliquary.shared import task_registry as tr
from reliquary.validator import corpus_periods as cp

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "restart_survival_main.json").read_text())
STORED, EXPECTED = FIXTURE["stored"], FIXTURE["expected"]


@pytest.mark.parametrize("name", sorted(STORED["manifests"]))
def test_each_live_job_kind_keeps_its_contract(name):
    job = parse_job(STORED["manifests"][name])
    contract = job.to_contract()
    assert {"contract_sha": canonical_sha256(contract), "reparse_equal": parse_job(contract) == job,
            "total_slots": job.total_slots} == EXPECTED[f"job:{name}"]


def test_the_stored_registry_renders_to_the_same_bytes():
    raw = STORED["registry"].encode()
    entries = tr.parse_registry(raw)
    assert hashlib.sha256(tr.render_registry(entries)).hexdigest() == EXPECTED["registry:stored_sha"]
    assert hashlib.sha256(raw).hexdigest() == EXPECTED["registry:stored_sha"]


def test_every_registry_entry_keeps_its_contract_price_and_period_settlement():
    entries = tr.parse_registry(STORED["registry"].encode())
    assert {f"entry:{t}" for t in entries} == {k for k in EXPECTED if k.startswith("entry:")}
    for task_id, entry in entries.items():
        assert {
            "mechanism": entry.mechanism, "profile_sha256": entry.profile_sha256,
            "contract_sha": canonical_sha256(entry.contract) if entry.contract else None,
            "params_sha": canonical_sha256(dict(entry.params)),
            "period_task": cp.is_period_task(entry),
            "pay_ceiling": cp.pay_ceiling(entry.params),
            "job_id": entry.job_id,
        } == EXPECTED[f"entry:{task_id}"], task_id
