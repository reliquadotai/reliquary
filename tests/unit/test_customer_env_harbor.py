"""Importing a Harbor dataset: its tasks read as files (nothing of it runs), each distinct image mirrored or
built once into our registry, then frozen as the declarations its gateway serves."""

import base64
import gzip
import hashlib
import io
import json
import subprocess
import tarfile

import pytest

from reliquary.customer_env.harbor import (
    HARBOR_EGRESS_PROFILE,
    HARBOR_IMAGE_PREFIX,
    SOLUTION_ENV_FILE,
    NotServed,
    declaration,
    image_name,
    read_dataset,
    read_task,
    tasks_body,
)
from reliquary.customer_env.harbor_images import ImageFailed, declarations, import_images

TOML_PUBLISHED = '''version = "1.0"
[verifier]
timeout_sec = 900.0
[agent]
timeout_sec = 1800.0
[environment]
docker_image = "alexgshaw/fix-bug:20251031"
cpus = 2
memory = "4G"
storage = "10G"
'''
TOML_BUILT = '''artifacts = ["/app/output/report.json"]
[task]
name = "bench/sum-numbers"
[verifier]
timeout_sec = 600.0
[agent]
timeout_sec = 3600.0
[environment]
cpus = 1
memory_mb = 2048
storage_mb = 4096
gpus = 0
'''


def make_task(root, name, toml, *, dockerfile="FROM ubuntu:24.04\n", solution="echo fixed > /app/state\n",
              extra=None):
    task = root / name
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(toml)
    (task / "instruction.md").write_text(f"Do {name}.\n")
    (task / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    if dockerfile is not None:
        (task / "environment").mkdir()
        (task / "environment" / "Dockerfile").write_text(dockerfile)
    if solution is not None:
        (task / "solution").mkdir()
        (task / "solution" / "solve.sh").write_text(solution)
    for path, body in (extra or {}).items():
        (task / path).parent.mkdir(parents=True, exist_ok=True)
        (task / path).write_text(body)
    return task


def test_a_published_task_reads_its_image_limits_and_tests(tmp_path):
    task = read_task(make_task(tmp_path, "fix-bug", TOML_PUBLISHED, dockerfile=None))
    assert task.image.ref == "alexgshaw/fix-bug:20251031" and task.image.build is None
    assert task.resources == {"cpu": 2.0, "memory": 4.0, "gpu": None, "disk": 10.0}
    assert task.timeout["agent"] == 1800.0 and task.timeout["scoring"] == 810.0  # 900 s declared, cut to the window
    assert task.instruction == "Do fix-bug."
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(task.solution)), mode="r:gz") as tar:
        assert tar.getnames() == [SOLUTION_ENV_FILE, "solve.sh"]
        assert tar.extractfile("solve.sh").read() == b"echo fixed > /app/state\n"
    with tarfile.open(fileobj=io.BytesIO(task.tests_tgz), mode="r:gz") as tar:
        assert tar.getnames() == ["test.sh"]


def test_a_dockerfile_task_is_built_from_its_environment_by_content_hash(tmp_path):
    a = read_task(make_task(tmp_path, "sum-a", TOML_BUILT))
    b = read_task(make_task(tmp_path, "sum-b", TOML_BUILT))
    c = read_task(make_task(tmp_path, "sum-c", TOML_BUILT, dockerfile="FROM python:3.12-slim\n"))
    assert a.image.ref is None and a.image.context_sha256 == b.image.context_sha256 != c.image.context_sha256
    assert a.name == "bench/sum-numbers" and a.resources["memory"] == 2.0
    assert a.artifacts == [{"source": "/app/output/report.json", "exclude": [], "required": False}]
    assert image_name("FineEnvs/Open AI-Math", a) == f"{HARBOR_IMAGE_PREFIX}fineenvs-open-ai-math/env-" + \
        a.image.context_sha256[:16]


def test_the_tests_archive_is_reproducible(tmp_path):
    one = read_task(make_task(tmp_path / "x", "t", TOML_BUILT)).tests_tgz
    two = read_task(make_task(tmp_path / "y", "t", TOML_BUILT)).tests_tgz
    assert one == two


@pytest.mark.parametrize("toml, extra, reason", [
    (TOML_BUILT.replace("gpus = 0", "gpus = 1"), None, "GPU"),
    (TOML_BUILT.replace("timeout_sec = 600.0", 'timeout_sec = 600.0\nenvironment_mode = "shared"')
     + '[verifier.environment]\ndocker_image = "v:1"\n', None, "shared verifier cannot"),
    (TOML_BUILT + '[verifier.environment]\ngpus = 1\n', None, "GPU or a health check"),
    (TOML_BUILT.replace("timeout_sec = 600.0", 'timeout_sec = 600.0\nenvironment_mode = "separate"'),
     {"tests/docker-compose.yaml": "services: {}\n"}, "verifier environment that is a compose"),
    (TOML_BUILT.replace("[verifier]", '[verifier]\nenvironment_mode = "both"'), None, "not one Harbor defines"),
    (TOML_BUILT + 'network_mode = "open"\n', None, "not one Harbor defines"),
    (TOML_BUILT.replace("[verifier]", '[verifier]\nenv = {KEY = "Bearer ${OPENAI_API_KEY}"}'), None,
     "template inside a value"),
    (TOML_BUILT + 'healthcheck = {retries = 3}\n', None, "needs a command"),
    (TOML_BUILT + 'healthcheck = {command = "true", every = 3}\n', None, "unknown fields"),
    (TOML_BUILT + 'healthcheck = {command = "true", retries = -1}\n', None, "out of range"),
    (TOML_BUILT, {"environment/docker-compose.yaml": "services: {}\n"}, "compose"),
    ("not = [toml", None, "does not read"),
    ('artifacts = [{ source = "/shared", service = "api" }]\n' + TOML_BUILT.split("\n", 1)[1], None,
     "compose service"),
    ('artifacts = ["out"]\n' + TOML_BUILT.split("\n", 1)[1], None, "absolute paths"),
])
def test_a_task_that_cannot_be_served_says_why(tmp_path, toml, extra, reason):
    with pytest.raises(NotServed, match=reason):
        read_task(make_task(tmp_path, "t", toml, extra=extra))


def test_a_separate_verifier_in_a_fresh_copy_of_the_environment_is_our_grading(tmp_path):
    toml = TOML_BUILT.replace("timeout_sec = 600.0", 'timeout_sec = 600.0\nenvironment_mode = "separate"') \
        + "allow_internet = false\n"
    task = read_task(make_task(tmp_path, "t", toml))
    assert task.network is None
    assert "network" not in declaration(task, 0, f"{HARBOR_IMAGE_PREFIX}b/t@sha256:{'a' * 64}")


@pytest.mark.parametrize("tail, network", [
    ("", {"agent": True, "grading": True}),  # Harbor's default baseline is public
    ("allow_internet = true\n", {"agent": True, "grading": True}),
    ('network_mode = "public"\n', {"agent": True, "grading": True}),
    ('network_mode = "allowlist"\n', {"agent": True, "grading": True}),
    ("allow_internet = false\n", None),
    ('network_mode = "no-network"\nallow_internet = true\n', None),
])
def test_the_environment_baseline_puts_both_phases_on_our_egress_profile(tmp_path, tail, network):
    task = read_task(make_task(tmp_path, "t", TOML_BUILT + tail))
    assert task.network == (None if network is None else {"profile": HARBOR_EGRESS_PROFILE, **network})


def test_a_phase_overrides_the_baseline_and_the_declaration_carries_the_plan(tmp_path):
    toml = (TOML_BUILT.replace("[verifier]", '[verifier]\nnetwork_mode = "no-network"')
            + "allow_internet = true\n")
    task = read_task(make_task(tmp_path, "t", toml))
    assert task.network == {"profile": HARBOR_EGRESS_PROFILE, "agent": True, "grading": False}
    line = declaration(task, 0, f"{HARBOR_IMAGE_PREFIX}b/t@sha256:{'a' * 64}")
    assert line["network"] == task.network
    offline = read_task(make_task(tmp_path / "o", "t", TOML_BUILT.replace(
        "[agent]", '[agent]\nnetwork_mode = "public"') + "allow_internet = false\n"))
    assert offline.network == {"profile": HARBOR_EGRESS_PROFILE, "agent": True, "grading": False}


def test_a_shared_task_says_so_and_a_separate_one_keeps_its_declaration(tmp_path):
    image = f"{HARBOR_IMAGE_PREFIX}b/t@sha256:{'a' * 64}"
    shared = read_task(make_task(tmp_path, "t", TOML_BUILT))
    assert shared.shared and declaration(shared, 0, image)["verifier_mode"] == "shared"
    separate = read_task(make_task(tmp_path / "s", "t", TOML_BUILT.replace(
        "timeout_sec = 600.0", 'timeout_sec = 600.0\nenvironment_mode = "separate"')))
    assert not separate.shared and "verifier_mode" not in declaration(separate, 0, image)


def test_a_whole_value_template_is_left_unset_or_set_to_its_default(tmp_path):
    toml = TOML_BUILT.replace("[verifier]", '[verifier]\nenv = {KEY = "${OPENAI_API_KEY}", MODE = "${MODE:-strict}"}')
    task = read_task(make_task(tmp_path, "t", toml + 'env = {HF_TOKEN = "${HF_TOKEN}", LANG = "C"}\n'))
    assert task.verifier_env == {"MODE": "strict"} and task.env == {"LANG": "C"}


def test_a_health_check_is_declared_with_harbors_defaults(tmp_path):
    toml = TOML_BUILT + '[environment.healthcheck]\ncommand = "test -f /ready"\nretries = 30\ninterval_sec = 2.0\n'
    task = read_task(make_task(tmp_path, "t", toml))
    assert task.healthcheck == {"command": "test -f /ready", "interval_sec": 2.0, "timeout_sec": 30.0,
                                "start_period_sec": 0.0, "start_interval_sec": 5.0, "retries": 30}
    line = declaration(task, 0, f"{HARBOR_IMAGE_PREFIX}b/t@sha256:{'a' * 64}")
    assert line["healthcheck"] == task.healthcheck
    plain = read_task(make_task(tmp_path / "p", "t", TOML_BUILT))
    assert plain.healthcheck is None and "healthcheck" not in declaration(plain, 0, line["image"])


GUARD = """services:
  main:
    extra_hosts:
      - "pypi.org:0.0.0.0"
      - "github.com:0.0.0.0"
      - "files.pythonhosted.org:::"
"""


def test_a_compose_that_only_guards_egress_gets_the_guarded_profile(tmp_path):
    online = TOML_BUILT + 'allow_internet = true\n'
    task = read_task(make_task(tmp_path, "t", online, extra={"environment/docker-compose.yaml": GUARD}))
    assert task.network == {"profile": "packages-guarded", "agent": True, "grading": True}
    assert task.image.build.endswith("/environment")
    hf = GUARD.replace("github.com:0.0.0.0", "huggingface.co:0.0.0.0")  # a host the guarded profile reaches
    assert read_task(make_task(tmp_path / "h", "t", online, extra={"environment/docker-compose.yaml": hf})).network is None
    offline = read_task(make_task(tmp_path / "o", "t", TOML_BUILT + 'allow_internet = false\n',
                                  extra={"environment/docker-compose.yaml": GUARD}))
    assert offline.network is None


@pytest.mark.parametrize("compose", [
    GUARD.replace("0.0.0.0", "10.0.0.5", 1),                      # a host sent somewhere: not a guard
    GUARD + "  db:\n    image: postgres:16\n",                    # a second service
    GUARD.replace("    extra_hosts:", "    ports: [\"80:80\"]\n    extra_hosts:"),
    "services: [oops]\n",
])
def test_any_other_compose_is_refused(tmp_path, compose):
    with pytest.raises(NotServed, match="compose file"):
        read_task(make_task(tmp_path, "t", TOML_BUILT, extra={"environment/docker-compose.yaml": compose}))


def test_a_task_without_tests_or_image_is_refused(tmp_path):
    task = make_task(tmp_path, "no-image", TOML_BUILT, dockerfile=None)
    with pytest.raises(NotServed, match="names no image"):
        read_task(task)
    (task / "tests" / "test.sh").unlink()
    with pytest.raises(NotServed, match="no tests/test.sh"):
        read_task(task)


class Docker:
    """docker build/push and crane copy/digest: each copied or pushed target gets a digest in our registry."""

    def __init__(self, fail=(), workdir="/app", held=()):
        self.calls, self.fail, self.workdir, self.held = [], set(fail), workdir, set(held)

    def __call__(self, argv):
        self.calls.append(list(argv))
        verb = argv[1]
        if verb in self.fail or (verb == "copy" and any(f in argv[-2] for f in self.fail)):
            return subprocess.CompletedProcess(argv, 1, "", f"{verb} refused")
        if verb == "config":
            return subprocess.CompletedProcess(argv, 0, json.dumps({"config": {"WorkingDir": self.workdir}}), "")
        written = any(c[1] in ("push", "copy") and c[-1] == argv[-1] for c in self.calls[:-1])
        if verb == "digest" and not (written or argv[-1] in self.held):  # not in our registry (yet)
            return subprocess.CompletedProcess(argv, 1, "", "MANIFEST_UNKNOWN")
        if verb == "digest":
            return subprocess.CompletedProcess(argv, 0, "sha256:" + hashlib.sha256(argv[-1].encode()).hexdigest() + "\n",
                                               "")
        return subprocess.CompletedProcess(argv, 0, "", "")


def test_each_distinct_image_is_done_once_and_pinned(tmp_path):
    make_task(tmp_path, "fix-bug", TOML_PUBLISHED, dockerfile=None)
    make_task(tmp_path, "fix-bug-2", TOML_PUBLISHED, dockerfile=None)
    make_task(tmp_path, "sum-a", TOML_BUILT)
    make_task(tmp_path, "sum-b", TOML_BUILT)
    make_task(tmp_path, "gpu", TOML_BUILT.replace("gpus = 0", "gpus = 2"))
    docker = Docker()
    lines, refused, solutions = declarations(tmp_path, "harborframework/tb", run=docker)
    assert [d["key"] for d in lines] == ["fix-bug", "fix-bug-2", "sum-a", "sum-b"]
    assert [d["index"] for d in lines] == [0, 1, 2, 3]
    assert refused == [{"key": "gpu", "reason": "GPU tasks are not served"}]
    assert sorted(c[1] for c in docker.calls if c[1] in ("copy", "build")) == ["build", "copy"]
    copy = next(c for c in docker.calls if c[1] == "copy")
    assert copy[:4] == ["crane", "copy", "--platform", "linux/amd64"]
    assert copy[4] == "mirror.gcr.io/alexgshaw/fix-bug:20251031"  # Docker Hub through its mirror
    assert lines[0]["image"] == lines[1]["image"] != lines[2]["image"] == lines[3]["image"]
    assert all(d["image"].startswith(HARBOR_IMAGE_PREFIX + "harborframework-tb/") and "@sha256:" in d["image"]
               for d in lines)
    assert set(solutions) == {"fix-bug", "fix-bug-2", "sum-a", "sum-b"}
    first = lines[0]
    assert first["format"] == "harbor" and first["messages"] == [{"role": "user", "content": "Do fix-bug."}]
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(first["tests_tgz_b64"])))) as tar:
        assert tar.getnames() == ["test.sh"]
    rest = {k: v for k, v in first.items() if k != "content_sha256"}
    assert first["content_sha256"] == hashlib.sha256(
        json.dumps(rest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    assert tasks_body(lines).count(b"\n") == 4


def test_images_done_in_parallel_give_the_same_declarations(tmp_path):
    for name in ("fix-bug", "fix-bug-2"):
        make_task(tmp_path, name, TOML_PUBLISHED, dockerfile=None)
    for name in ("a", "b", "c"):
        make_task(tmp_path, name, TOML_BUILT, dockerfile=f"FROM ubuntu:24.04\nRUN echo {name}\n")
    serial, parallel = Docker(), Docker()
    assert declarations(tmp_path, "x/y", run=serial) == declarations(tmp_path, "x/y", run=parallel, jobs=8)
    assert sorted(c[1] for c in parallel.calls if c[1] in ("copy", "build")) == ["build"] * 3 + ["copy"]


def test_a_context_our_registry_already_holds_is_not_built_again(tmp_path):
    make_task(tmp_path, "sum-a", TOML_BUILT)
    first = Docker()
    lines, _, _ = declarations(tmp_path, "x/y", run=first)
    target = next(c[-1] for c in first.calls if c[1] == "push")
    again = Docker(held={target})
    assert declarations(tmp_path, "x/y", run=again)[0] == lines
    assert not any(c[1] in ("build", "push") for c in again.calls)


def test_a_failed_image_refuses_only_its_tasks(tmp_path):
    make_task(tmp_path, "fix-bug", TOML_PUBLISHED, dockerfile=None)
    make_task(tmp_path, "sum-a", TOML_BUILT)
    tasks, _ = read_dataset(tmp_path)
    images, refused, verifiers, _ = import_images(tasks, "x/y", run=Docker(fail={"alexgshaw/fix-bug:20251031"}))
    assert verifiers == {}
    assert list(images) == ["sum-a"] and refused[0]["key"] == "fix-bug" and "copy refused" in refused[0]["reason"]


SEPARATE = TOML_BUILT.replace("timeout_sec = 600.0", 'timeout_sec = 600.0\nenvironment_mode = "separate"')


def test_a_verifier_timeout_beyond_the_gateways_window_is_cut_to_it(tmp_path):
    from reliquary.customer_env.harbor import MAX_SCORING_S

    task = read_task(make_task(tmp_path, "t", TOML_BUILT.replace("timeout_sec = 600.0", "timeout_sec = 12234.0")))
    assert task.timeout["scoring"] == MAX_SCORING_S == 810.0
    assert read_task(make_task(tmp_path / "s", "t", TOML_BUILT)).timeout["scoring"] == 600.0


def test_an_artifact_table_of_the_agents_box_is_its_source(tmp_path):
    toml = 'artifacts = [{ source = "/app/out" }, "/app/log"]\n' + TOML_BUILT.split("\n", 1)[1]
    task = read_task(make_task(tmp_path, "t", toml))
    assert [a["source"] for a in task.artifacts] == ["/app/out", "/app/log"]


def test_a_verifier_image_follows_harbors_precedence(tmp_path):
    published = read_task(make_task(tmp_path / "p", "t", TOML_BUILT.replace("gpus = 0", "gpus = 0\nallow_internet = false") + (
        '[verifier.environment]\ndocker_image = "kx/verifier:1"\nworkdir = "/app/t"\nallow_internet = true\n'),
        extra={"tests/Dockerfile": "FROM ubuntu:24.04\n"}))
    assert published.verifier_image.ref == "kx/verifier:1" and published.verifier_workdir == "/app/t"
    assert published.network == {"profile": HARBOR_EGRESS_PROFILE, "agent": False, "grading": True}
    built = read_task(make_task(tmp_path / "b", "t", SEPARATE, extra={"tests/Dockerfile": "FROM ubuntu:24.04\n"}))
    assert built.verifier_image.build.endswith("/tests") and built.verifier_image.context_sha256
    assert built.verifier_workdir is None and built.network == {"profile": HARBOR_EGRESS_PROFILE, "agent": True,
                                                                   "grading": True}
    fresh = read_task(make_task(tmp_path / "f", "t", SEPARATE))
    shared = read_task(make_task(tmp_path / "s", "t", TOML_BUILT, extra={"tests/Dockerfile": "FROM x\n"}))
    assert fresh.verifier_image is None and shared.verifier_image is None  # Harbor reads tests/ only when separate


def test_each_verifier_image_is_done_once_and_declared_with_its_task(tmp_path):
    for name in ("a", "b"):
        make_task(tmp_path, name, SEPARATE, extra={"tests/Dockerfile": "FROM ubuntu:24.04\n"})
    make_task(tmp_path, "c", SEPARATE)
    docker = Docker()
    lines, refused, _ = declarations(tmp_path, "harborframework/tb3", run=docker)
    assert refused == [] and [c[1] for c in docker.calls].count("build") == 2  # one env, one verifier context
    assert lines[0]["verifier_image"] == lines[1]["verifier_image"] != lines[0]["image"]
    assert "/verifier-" in lines[0]["verifier_image"] and "verifier_image" not in lines[2]
    failing = Docker(fail={"build"})
    assert declarations(tmp_path, "harborframework/tb3", run=failing)[0] == []


def test_a_declaration_names_a_verifier_image_exactly_when_the_task_has_one(tmp_path):
    image, verifier = (f"{HARBOR_IMAGE_PREFIX}b/{n}@sha256:{'a' * 64}" for n in ("t", "v"))
    with_one = read_task(make_task(tmp_path / "v", "t", SEPARATE, extra={"tests/Dockerfile": "FROM x\n"}))
    without = read_task(make_task(tmp_path / "n", "t", SEPARATE))
    for task, given in ((with_one, None), (without, verifier)):
        with pytest.raises(ValueError, match="verifier image of its own"):
            declaration(task, 0, image, given)
    with pytest.raises(ValueError, match="mirrored task images"):
        declaration(with_one, 0, image, "docker.io/v@sha256:" + "a" * 64)
    assert declaration(with_one, 0, image, verifier)["verifier_image"] == verifier


def test_a_docker_hub_image_the_mirror_misses_is_copied_from_docker_hub():
    from reliquary.customer_env.harbor_images import mirror

    docker = Docker(fail={"mirror.gcr.io"})
    pinned = mirror("alexgshaw/fix-bug:20251031", f"{HARBOR_IMAGE_PREFIX}x/fix-bug:1", run=docker)
    assert [c[4] for c in docker.calls if c[1] == "copy"] == ["mirror.gcr.io/alexgshaw/fix-bug:20251031",
                                                               "docker.io/alexgshaw/fix-bug:20251031"]
    assert pinned.startswith(f"{HARBOR_IMAGE_PREFIX}x/fix-bug@sha256:")
    ghcr = Docker()
    mirror("ghcr.io/o/i:1", f"{HARBOR_IMAGE_PREFIX}x/i:1", run=ghcr)
    assert [c[4] for c in ghcr.calls if c[1] == "copy"] == ["ghcr.io/o/i:1"]


def test_a_task_without_a_workdir_runs_in_its_images(tmp_path):
    make_task(tmp_path, "no-workdir", TOML_BUILT)
    make_task(tmp_path, "workdir", TOML_BUILT.replace("gpus = 0", 'gpus = 0\nworkdir = "/srv"'))
    lines, _, _ = declarations(tmp_path, "x/y", run=Docker(workdir="/app"))
    assert {d["key"]: d["workdir"] for d in lines} == {"no-workdir": "/app", "workdir": "/srv"}
    lines, _, _ = declarations(tmp_path, "x/y", run=Docker(workdir=""))
    assert {d["key"]: d["workdir"] for d in lines} == {"no-workdir": None, "workdir": "/srv"}


def test_the_reference_is_played_as_harbors_oracle_plays_it(tmp_path):
    from reliquary.customer_env.harbor_qualify import CHUNK, MAX_CALLS, POLL_S, reference_calls

    task = make_task(tmp_path, "t", TOML_BUILT + '[solution.env]\nMODE = "it\'s"\n',
                     extra={"solution/big.bin": "x" * 300_000})
    solution = read_task(task).solution
    calls = reference_calls(solution, {"workdir": "/app", "timeout": {"agent": 900.0}})
    chunks = [c for c in calls if c.startswith("printf %s ")]
    assert "".join(c[len("printf %s '"):-len("' >> /tmp/rq-solution.b64")] for c in chunks) == solution
    assert all(len(c) < 120 * 1024 for c in calls) and len(chunks) == -(-len(solution) // CHUNK)
    start = next(c for c in calls if "setsid nohup" in c)
    assert "cd /app" in start and "timeout 900 /solution/solve.sh" in start and SOLUTION_ENV_FILE in start
    waits = calls[calls.index(start) + 1:]
    assert len(waits) == 900 // POLL_S + 2 and all(f"-lt {POLL_S}" in w for w in waits)
    long = reference_calls(solution, {"timeout": {"agent": 28800.0}})  # 8 h: every wait fits
    assert len(long) == len(calls) - len(waits) + 28800 // POLL_S + 2 <= MAX_CALLS
    assert "cd /" in next(c for c in long if "setsid nohup" in c)
    huge = reference_calls(solution, {"timeout": {"agent": 200000.0}})
    assert len(huge) == MAX_CALLS
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(solution)), mode="r:gz") as tar:
        assert tar.extractfile(SOLUTION_ENV_FILE).read() == b"export MODE='it'\"'\"'s'\n"


def test_only_our_pinned_images_make_a_declaration(tmp_path):
    task = read_task(make_task(tmp_path, "t", TOML_BUILT))
    for image in ("docker.io/x/y@sha256:" + "a" * 64, HARBOR_IMAGE_PREFIX + "x/y:latest"):
        with pytest.raises(ValueError, match="mirrored task images"):
            declaration(task, 0, image)
    with pytest.raises(ImageFailed):
        raise ImageFailed("x")


# ---- qualification and registration ----------------------------------------------------------

from reliquary.customer_env.harbor_qualify import (  # noqa: E402
    HarborQualifier,
    HarborRefused,
    read_declarations,
    sample_of,
    version_of,
)
from reliquary.customer_env.registry import Registry, subnet_key  # noqa: E402
from reliquary.customer_env.runner import RewardInfrastructureError, ScoreResult  # noqa: E402


def imported(tmp_path, n=5):
    for i in range(n):
        make_task(tmp_path / "ds", f"task-{i}", TOML_BUILT.replace("bench/sum-numbers", f"bench/t{i}"),
                  dockerfile=f"FROM ubuntu:24.04\nRUN echo {i}\n")
    return declarations(tmp_path / "ds", "fineenvs/x", run=Docker())


class Episodes:
    """A local gateway's stand-in: the reference solves every task but `broken`; doing nothing solves none."""

    def __init__(self, broken=(), idle_passes=(), fail=False):
        self.broken, self.idle_passes, self.fail, self.calls = set(broken), set(idle_passes), fail, []

    def run(self, image, declared, script, *, env_id):
        self.calls.append((declared["key"], script))
        assert image == declared["image"] and env_id.startswith("customer:catalog/x@")
        if self.fail:
            raise RewardInfrastructureError("spawn_failed: no gateway")
        if script == "true":
            return ScoreResult(1.0 if declared["key"] in self.idle_passes else 0.0)
        return ScoreResult(0.0 if declared["key"] in self.broken else 1.0)


class FlakyEpisodes(Episodes):
    """Some tasks cannot even open (a health check that never passes)."""

    def __init__(self, unopenable, **kw):
        super().__init__(**kw)
        self.unopenable = set(unopenable)

    def run(self, image, declared, script, *, env_id):
        if declared["key"] in self.unopenable:
            raise RewardInfrastructureError("local_gateway: EpisodeError: 422: health check failed 3 times in a row")
        return super().run(image, declared, script, env_id=env_id)


def test_a_task_that_cannot_open_is_left_out_and_most_failing_is_ours(tmp_path):
    lines, _, solutions = imported(tmp_path, n=10)
    body = tasks_body(lines)
    registry, version = registered(tmp_path, body)
    record = HarborQualifier(registry, episodes=FlakyEpisodes({"task-4"}), store=Store(), sample=10).run(
        version, body, solutions)
    assert record.status == "qualified"
    assert record.prompt_set["excluded"]["task-4"].startswith("qualification: open failed: ")
    (tmp_path / "b").mkdir()
    registry, version = registered(tmp_path / "b", body)
    record = HarborQualifier(registry, episodes=FlakyEpisodes({f"task-{i}" for i in range(5)}), store=Store(),
                             sample=10).run(version, body, solutions)
    assert (record.status, record.reason) == ("refused", "infrastructure")


class Store:
    def __init__(self):
        self.objects = {}

    def create_bytes(self, key, body):
        assert self.objects.get(key, body) == body
        self.objects[key] = body


def registered(tmp_path, body):
    from reliquary.customer_env import parse_env_id

    registry = Registry(str(tmp_path / "envs.sqlite"))
    version = version_of("catalog", "x", body)
    registry.submit(parse_env_id(version), "harbor-imports/catalog/x")
    return registry, version


def test_a_harbor_import_qualifies_on_its_sample_and_publishes_its_tasks(tmp_path):
    lines, _, solutions = imported(tmp_path)
    body = tasks_body(lines)
    registry, version = registered(tmp_path, body)
    store = Store()
    record = HarborQualifier(registry, episodes=Episodes(), store=store, sample=3).run(version, body, solutions)
    assert (record.status, record.kind, record.format, record.uses) == ("qualified", "agentic", "harbor", ["eval"])
    assert record.verified is True and record.verified_at == record.qualified_at
    assert record.prompt_set["sha256"] == hashlib.sha256(body).hexdigest() == version.rsplit("@", 1)[1]
    assert len(record.examples) == 3 and all(e["passed"] for e in record.examples)
    from reliquary.customer_env import parse_env_id

    env = parse_env_id(version)
    assert store.objects[subnet_key(env, "tasks.jsonl")] == body
    assert json.loads(store.objects[subnet_key(env, "record.json")])["format"] == "harbor"
    assert sample_of(version, lines, solutions, 3) == sample_of(version, lines, solutions, 3)


def test_a_dataset_qualifies_without_the_sampled_tasks_our_boxes_cannot_serve(tmp_path):
    lines, _, solutions = imported(tmp_path, n=10)
    body = tasks_body(lines)
    registry, version = registered(tmp_path, body)
    record = HarborQualifier(registry, episodes=Episodes(broken={"task-3"}, idle_passes={"task-7"}),
                             store=Store(), sample=10).run(version, body, solutions)
    assert record.status == "qualified" and record.prompt_set["sha256"] == hashlib.sha256(body).hexdigest()
    assert record.prompt_set["excluded"] == {"task-3": "qualification: the reference graded 0.0",
                                             "task-7": "qualification: an idle agent graded 1.0"}
    (tmp_path / "b").mkdir()
    registry, version = registered(tmp_path / "b", body)
    record = HarborQualifier(registry, episodes=Episodes(broken={"task-1", "task-2", "task-3", "task-4"}),
                             store=Store(), sample=10).run(version, body, solutions)
    assert (record.status, record.reason) == ("refused", "examples_failed")  # 60% of the sample


@pytest.mark.parametrize("episodes, reason", [
    (Episodes(broken={"task-0", "task-1", "task-2", "task-3", "task-4"}), "examples_failed"),
    (Episodes(idle_passes={f"task-{i}" for i in range(5)}), "examples_failed"),
    (Episodes(fail=True), "infrastructure"),
])
def test_a_harbor_import_whose_tests_do_not_measure_is_refused(tmp_path, episodes, reason):
    lines, _, solutions = imported(tmp_path)
    body = tasks_body(lines)
    registry, version = registered(tmp_path, body)
    record = HarborQualifier(registry, episodes=episodes, store=Store()).run(version, body, solutions)
    assert (record.status, record.reason) == ("refused", reason)


def test_declarations_that_are_not_harbor_lines_are_refused(tmp_path):
    lines, _, _ = imported(tmp_path, n=2)
    with pytest.raises(HarborRefused, match="position"):
        read_declarations(tasks_body(list(reversed(lines))))
    with pytest.raises(HarborRefused, match="position"):
        read_declarations(tasks_body([{**lines[0], "image": "docker.io/x@sha256:" + "a" * 64}]))


def test_an_evaluation_reads_each_harbor_task_in_its_own_image(tmp_path):
    from reliquary.corpus.job import parse_job
    from reliquary.customer_env.episode_source import CustomerEpisodeSource
    from tests.unit.test_corpus_job_episode import _manifest
    from tests.unit.test_corpus_job_signed_sandbox import sandbox_spec, signed_episode

    lines, _, solutions = imported(tmp_path, n=3)
    body = tasks_body(lines)
    registry, version = registered(tmp_path, body)
    record = HarborQualifier(registry, episodes=Episodes(), store=Store()).run(version, body, solutions)
    source = CustomerEpisodeSource(version, record.view(), body, env_package="reliquary-sandbox==0.1.0+g" + "0" * 16)
    assert source.harbor and source.image is None
    assert [source.task_image(i) for i in range(3)] == [d["image"] for d in lines]
    assert source.lock_images == {d["image"] for d in lines} and source.prompt(1) == "Do task-1."
    episode = signed_episode(sandbox=sandbox_spec(env="customer", env_package=source.identity))
    episode["env"] = {"package": "customer", "version": source.tasks_sha256, "split": source.split, "num_images": 1}
    episode["customer"] = {"env_id": version, "tasks_sha256": source.tasks_sha256, "image": None}
    job = parse_job(_manifest(prompt_source="eval-set:x:3:" + "e" * 64, episode=episode))
    assert job.episode.customer["image"] is None


def test_the_admin_registers_a_harbor_import_once_and_qualifies_it(tmp_path):
    import asyncio as aio

    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from reliquary.customer_env.admin import CustomerEnvs, add_routes
    from tests.unit.test_customer_env_admin import Bucket

    lines, _, solutions = imported(tmp_path)
    body = tasks_body(lines).decode()
    registry = Registry(str(tmp_path / "admin.sqlite"))
    store = Bucket()

    def app(episodes):
        router = APIRouter(prefix="/admin/v1")
        add_routes(router, CustomerEnvs(registry, None, episodes), deliveries=Bucket(), eval_store=store)
        application = FastAPI()
        application.include_router(router)
        return TestClient(application)

    request = {"account": "catalog", "name": "x", "tasks_jsonl": body, "solutions": solutions, "license": "MIT",
               "source": {"hub": "huggingface", "owner": "FineEnvs", "name": "x", "revision": "abc123"}, "sample": 2}
    assert app(None).post("/admin/v1/customer-envs/harbor-versions", json=request).status_code == 503
    with app(Episodes()) as client:
        answer = client.post("/admin/v1/customer-envs/harbor-versions", json=request)
        assert answer.status_code == 200, answer.text
        version = answer.json()["env_id"]
        for _ in range(100):
            if registry.get(version).status in ("qualified", "refused"):
                break
            aio.run(aio.sleep(0.05))
        record = registry.get(version)
        assert (record.status, record.format, record.license, record.source["owner"]) == (
            "qualified", "harbor", "MIT", "FineEnvs")
        again = client.post("/admin/v1/customer-envs/harbor-versions", json=request).json()
        assert again == {"env_id": version, "status": "qualified"}
        bad = client.post("/admin/v1/customer-envs/harbor-versions",
                          json={**request, "tasks_jsonl": "{}\n"})
        assert bad.status_code == 422
        files = client.post("/admin/v1/customer-envs/episode-files", json={"env_id": version}).json()
        assert files["format"] == "harbor" and files["image"] is None
