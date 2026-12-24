"""The miner takes the task's contract from the validator when none is given,
and refuses one that does not describe the job's checkpoint."""

from types import SimpleNamespace


JOB = SimpleNamespace(job_id="code-v1", checkpoint_repo="org/M", checkpoint_revision="r1")
CONTRACT = {"model_id": "org/M", "model_revision": "r1",
            "proofs": [{"scheme": "toploc-v1", "chunk_tokens": 32, "topk": 128}]}


def test_the_restart_test_leaves_no_contract_behind():
    import os

    from reliquary.protocol.profiles import TASK_CONTRACT_ENV_VAR

    assert TASK_CONTRACT_ENV_VAR not in os.environ
