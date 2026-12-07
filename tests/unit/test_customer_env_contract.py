"""The envelope contract, and how versions registered before it read as envelopes."""

import dataclasses
import hashlib
import json

import pytest

from reliquary.customer_env import env_id
from reliquary.customer_env.contract import (
    ENVELOPE_VERSION,
    Envelope,
    EnvelopeInvalid,
    OpenEnvProtocol,
    Requirements,
    from_record,
    validate,
)

IMAGE = "registry.reliqua.ai/harbor/ds/env-0123456789abcdef@sha256:" + "a" * 64
VERIFIER = "registry.reliqua.ai/harbor/ds/verifier-0123456789abcdef@sha256:" + "b" * 64


def _task(key, **extra):
    return {"format": "harbor", "key": key, "image": IMAGE, "messages": [{"role": "user", "content": "do it"}],
            "resources": {"cpu": 2.0, "memory": 4.0, "gpu": None, "disk": None},
            "timeout": {"setup": None, "agent": 900.0, "finalize": None, "scoring": 120.0}, **extra}


def _version(tasks, **record):
    body = b"".join(json.dumps(t, sort_keys=True, separators=(",", ":")).encode() + b"\n" for t in tasks)
    sha = hashlib.sha256(body).hexdigest()
    version = str(env_id("reliquary-catalog", "ds", sha))
    base = {"env_id": version, "status": "qualified", "kind": "agentic", "format": "harbor", "uses": ["eval"],
            "license": "apache-2.0", "source": {"hub": "huggingface", "owner": "o", "name": "ds"},
            "image_digest": None,
            "prompt_set": {"count": len(tasks), "sha256": sha, "refused": 0, "file": "tasks.jsonl",
                           "verified": True, "excluded": {"t9": "qualification: an idle agent graded 1.0"}}}
    return {**base, **record}, body


def test_a_catalog_harbor_record_reads_as_its_envelope():
    tasks = [_task("t1"), _task("t2", network={"profile": "packages-guarded", "agent": True, "grading": True},
                                verifier_image=VERIFIER)]
    record, body = _version(tasks)
    envelope = from_record(record, body)
    assert envelope.version == ENVELOPE_VERSION and envelope.format == "harbor"
    assert envelope.task_count == 2 and envelope.excluded == 1
    assert envelope.images == (VERIFIER, IMAGE) or set(envelope.images) == {IMAGE, VERIFIER}
    assert envelope.requirements == Requirements(tier="terminal", network=("packages-guarded",), agent_online=True,
                                                 cpus=2.0, memory_gb=4.0, gpus=0, max_duration_s=1020.0)
    assert envelope.verified and envelope.uses == ("eval",) and envelope.grader == "tests"
    assert envelope.sha256() == from_record(record, body).sha256()


def test_an_unverified_catalog_record_is_not_sold_for_evals():
    record, body = _version([_task("t1")], uses=[])
    record["prompt_set"]["verified"] = False
    envelope = from_record(record, body)
    assert not envelope.verified and envelope.uses == ()


def test_tasks_other_than_the_qualified_ones_are_refused():
    record, body = _version([_task("t1")])
    with pytest.raises(EnvelopeInvalid, match="not the qualified one"):
        from_record(record, body + b"\n{}")
    with pytest.raises(EnvelopeInvalid, match="not a qualified version"):
        from_record({**record, "status": "queued"}, body)


def test_a_gpu_task_asks_for_the_gpu_tier():
    record, body = _version([_task("t1", resources={"cpu": 4.0, "memory": 16.0, "gpu": 1})])
    assert from_record(record, body).requirements.tier == "gpu"


@pytest.fixture
def server():
    record, body = _version([_task("t1")])
    base = from_record(record, body)
    image = "registry.reliqua.ai/envs/port-sim@sha256:" + "c" * 64
    return dataclasses.replace(
        base, format="openenv", images=(image,), grader="server", interaction="tools",
        requirements=Requirements(tier="env-server", cpus=1.0, memory_gb=2.0),
        protocol=OpenEnvProtocol(image=image, action_schema={"type": "object"}))


def test_an_env_server_carries_its_openenv_protocol(server):
    assert validate(server) is server
    with pytest.raises(EnvelopeInvalid, match="OpenEnv protocol"):
        validate(dataclasses.replace(server, protocol=None))
    with pytest.raises(EnvelopeInvalid, match="/ws session"):
        validate(dataclasses.replace(server, protocol=dataclasses.replace(server.protocol, path="/step")))
    with pytest.raises(EnvelopeInvalid, match="server's image"):
        validate(dataclasses.replace(server, protocol=dataclasses.replace(server.protocol, image=IMAGE)))


@pytest.mark.parametrize("change, why", [
    ({"images": ("docker.io/library/python:3.12",)}, "pinned by digest"),
    ({"uses": ("eval",), "verified": False}, "only a verified version"),
    ({"license": ""}, "licence"),
    ({"format": "gym"}, "format"),
    ({"tasks_sha256": "0" * 64}, "sha256"),
])
def test_contract_rules(change, why):
    record, body = _version([_task("t1")])
    envelope: Envelope = from_record(record, body)
    with pytest.raises(EnvelopeInvalid, match=why):
        validate(dataclasses.replace(envelope, **change))


def test_requirements_rules():
    record, body = _version([_task("t1")])
    envelope = from_record(record, body)
    for requirements, why in [(Requirements(tier="terminal", network=("open",)), "network profiles"),
                              (Requirements(tier="terminal", agent_online=True), "egress profile"),
                              (Requirements(tier="terminal", gpus=1), "GPU"),
                              (Requirements(tier="terminal", services=2), "sidecars"),
                              (Requirements(tier="cluster"), "tier")]:
        with pytest.raises(EnvelopeInvalid, match=why):
            validate(dataclasses.replace(envelope, requirements=requirements))


def _tgz(files: dict[str, str]) -> str:
    import base64
    import io
    import tarfile

    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(out.getvalue()).decode()


def test_a_judge_setting_marks_the_version_judged_and_names_its_api():
    judged = _task("t2", verifier_env={"GA_JUDGE_URL": "https://router.huggingface.co/v1", "GA_JUDGE_MODEL": "m"})
    record, body = _version([_task("t1"), judged])
    envelope = from_record(record, body)
    assert envelope.grader == "llm-judge"
    assert envelope.requirements.external_apis == ("router.huggingface.co",)


def test_tests_that_call_an_llm_api_are_a_judge():
    task = _task("t1", tests_tgz_b64=_tgz({"test.sh": "curl https://api.openai.com/v1/chat/completions -d @x"}))
    record, body = _version([task])
    assert from_record(record, body).grader == "llm-judge"


def test_plain_tests_are_tests():
    task = _task("t1", tests_tgz_b64=_tgz({"test.sh": "pytest -q /tests && echo 1 > /logs/verifier/reward.txt"}),
                 env={"PYTHONPATH": "/app"})
    record, body = _version([task])
    envelope = from_record(record, body)
    assert envelope.grader == "tests" and envelope.requirements.external_apis == ()


def test_an_openenv_record_reads_as_an_env_server_envelope():
    image = "registry.reliqua.ai/envs/counter@sha256:" + "f" * 64
    tasks = [{"format": "openenv", "key": f"seed-{i}", "index": i, "image": image, "port": 8000,
              "reset": {"seed": i}, "action_schema": {"type": "object", "properties": {"amount": {}}},
              "limits": {"memory_bytes": 2 * 1024**3, "wall_s": 1800}} for i in range(2)]
    record, body = _version(tasks, format="openenv", uses=[])
    record["prompt_set"]["verified"] = False
    envelope = from_record(record, body)
    assert envelope.format == "openenv" and envelope.grader == "server" and envelope.interaction == "tools"
    assert envelope.requirements.tier == "env-server" and envelope.requirements.memory_gb == 2.0
    assert envelope.protocol.image == image and envelope.protocol.path == "/ws"
    assert "amount" in envelope.protocol.action_schema["properties"]


def _native(lines, **record):
    body = b"".join(json.dumps(line, sort_keys=True, separators=(",", ":")).encode() + b"\n" for line in lines)
    sha = hashlib.sha256(body).hexdigest()
    base = {"env_id": str(env_id("reliquary", "sets", sha)), "status": "qualified", "kind": "agentic",
            "format": "native", "uses": ["eval"], "license": "unknown", "source": {"hub": "reliquary"},
            "image_digest": None, "prompt_set": {"count": len(lines), "sha256": sha, "verified": True}}
    return {**base, **record}, body


def test_a_native_record_reads_as_a_native_envelope():
    signed = {"execution": "signed_sandbox", "source_policy_sha256": None}
    record, body = _native([{"ref": "episode-set", "key": "tmax", "image_lock_sha256": "c" * 64,
                             "source_policy": signed},
                            {"ref": "episode-set", "key": "swe", "image_lock_sha256": None, "source_policy": signed}])
    envelope = from_record(record, body)
    assert (envelope.format, envelope.interaction, envelope.requirements.tier) == ("native", "terminal", "terminal")
    assert envelope.images == () and envelope.image_locks == ("c" * 64,)
    assert envelope.to_json()["image_locks"] == ("c" * 64,)
    single, body = _native([{"ref": "eval-set", "key": "math"}], kind="single_turn")
    envelope = from_record(single, body)
    assert (envelope.interaction, envelope.requirements.tier, envelope.image_locks) == ("single-turn", "none", ())
    assert "image_locks" not in envelope.to_json()  # an envelope without locks hashes as before them
    suite, body = _native([{"ref": "subnet-env", "key": "telecom", "kind": "suite"}], uses=["rl"],
                          prompt_set={"count": 1, "sha256": hashlib.sha256(
                              json.dumps({"ref": "subnet-env", "key": "telecom", "kind": "suite"}, sort_keys=True,
                                         separators=(",", ":")).encode() + b"\n").hexdigest(), "verified": False})
    assert from_record(suite, body).interaction == "tools"


def test_only_a_native_version_pins_image_locks():
    record, body = _version([_task("t1")])
    with pytest.raises(EnvelopeInvalid, match="only a native version"):
        validate(dataclasses.replace(from_record(record, body), image_locks=("c" * 64,)))
    record, body = _native([{"ref": "eval-set", "key": "math"}], kind="single_turn")
    with pytest.raises(EnvelopeInvalid, match="sha256"):
        validate(dataclasses.replace(from_record(record, body), image_locks=("nope",)))
