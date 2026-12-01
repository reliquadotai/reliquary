"""An agentic customer version: its tasks are declared on the reward host, its examples run as episodes, and the
in-box runner answers on its own descriptor."""
import hashlib
import io
import json
from types import SimpleNamespace

import pytest

from reliquary.customer_env.episode import NotServed, declaration, main, messages
from reliquary.customer_env.qualify import AGENTIC_USES, Qualifier
from reliquary.customer_env.registry import Registry, resolve, subnet_key
from reliquary.customer_env.runner import RewardInfrastructureError, ScoreResult
from tests.unit.test_customer_env_package import PYPROJECT, archive, good
from tests.unit.test_customer_env_qualify import EXAMPLES_OK, IMAGE, LOCK, Builder, Store, fake_worker

AGENTIC = PYPROJECT + 'kind = "agentic"\n'


class Model(SimpleNamespace):
    def model_dump(self, mode="json"):
        return dict(vars(self))


def task(**data):
    fields = {"name": "fix-bug", "prompt": "Fix the failing test.", "system_prompt": None, "image": None,
              "workdir": "/app", "resources": Model(cpu=2.0, memory=4.0, gpu=None, disk=None),
              "timeout": Model(setup=None, agent=900.0, finalize=None, scoring=120.0),
              "artifacts": [Model(source="/app", exclude=[])], **data}
    return SimpleNamespace(data=SimpleNamespace(**fields), key="k1", hash="h1",
                           config=SimpleNamespace(judges=[]), hooks=lambda attr: [object()],
                           runtime_env=lambda: {"LANG": "C"})


def test_a_declaration_freezes_the_prompt_and_what_the_sandbox_needs():
    d = declaration(task(), 3)
    assert (d["key"], d["index"], d["workdir"], d["task_hash"]) == ("k1", 3, "/app", "h1")
    assert d["messages"] == [{"role": "user", "content": "Fix the failing test."}]
    assert d["resources"]["cpu"] == 2.0 and d["timeout"]["agent"] == 900.0
    assert d["artifacts"] == [{"source": "/app", "exclude": []}] and d["runtime_env"] == {"LANG": "C"}
    rest = {k: v for k, v in d.items() if k != "content_sha256"}
    assert d["content_sha256"] == hashlib.sha256(
        json.dumps(rest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    assert declaration(task(prompt="Fix it."), 3)["content_sha256"] != d["content_sha256"]


def test_the_prompt_is_one_user_turn():
    assert messages(task(prompt=[{"role": "user", "content": "Fix it."}])) == [{"role": "user", "content": "Fix it."}]
    with pytest.raises(NotServed, match="system prompt"):
        messages(task(system_prompt="You are in /app."))
    with pytest.raises(NotServed, match="one user turn"):
        messages(task(prompt=[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]))


@pytest.mark.parametrize("change, reason", [
    ({"image": "python:3.12"}, "its own image"),
    ({"resources": Model(cpu=1.0, memory=1.0, gpu="A100", disk=None)}, "GPU"),
    ({"prompt": None}, "no prompt"),
    ({"prompt": [{"role": "user", "content": [{"type": "image_url"}]}]}, "user turn of text"),
])
def test_a_task_the_sandbox_cannot_serve_is_refused(change, reason):
    with pytest.raises(NotServed, match=reason):
        declaration(task(**change), 0)


def test_judges_and_rewardless_tasks_are_refused():
    judged = task()
    judged.config = SimpleNamespace(judges=["a judge"])
    with pytest.raises(NotServed, match="judges"):
        declaration(judged, 0)
    rewardless = task()
    rewardless.hooks = lambda attr: []
    with pytest.raises(NotServed, match="reward"):
        declaration(rewardless, 0)


@pytest.mark.parametrize("argv, load, kind", [
    (["solve", "k1"], None, "usage"),
    (["score"], None, "usage"),
    (["score", "nope"], KeyError, "unknown_task"),
    (["setup", "k1"], ImportError, "load_failed"),
])
def test_the_runner_reports_on_its_descriptor(argv, load, kind):
    def load_task(key):
        raise (load or AssertionError)("missing module")

    out = io.BytesIO()
    main(argv, load_task=load_task, out=out)
    (line,) = out.getvalue().splitlines()
    assert json.loads(line) == {"ok": False, "kind": kind, "detail": json.loads(line)["detail"]}


def test_a_task_without_grading_setup_has_nothing_to_do():
    out = io.BytesIO()
    main(["grading_setup", "k1"], load_task=lambda key: task(), out=out)
    assert json.loads(out.getvalue()) == {"ok": True, "result": "done"}


class Episodes:
    """A local gateway's stand-in: a script that writes 2 solves t1."""

    def __init__(self, flip=False, fail=False):
        self.calls, self.flip, self.fail = [], flip, fail

    def run(self, image, declared, script, *, env_id):
        assert env_id.startswith("customer:acct/my-env@")
        assert image == IMAGE
        self.calls.append((declared["key"], script))
        if self.fail:
            raise RewardInfrastructureError("spawn_failed: no local gateway")
        solved = "2" in script
        if self.flip and len(self.calls) > 2:
            solved = not solved
        return ScoreResult(1.0 if solved else 0.0)


def agentic_setup(tmp_path, episodes):
    data = archive(good(**{"pyproject.toml": AGENTIC, "requirements.lock": LOCK, "examples.jsonl": EXAMPLES_OK}))
    sha = hashlib.sha256(data).hexdigest()
    from reliquary.customer_env import env_id

    env = env_id("acct", "my-env", sha)
    registry = Registry(str(tmp_path / "envs.sqlite"))
    registry.submit(env, f"customer-envs/acct/my-env/{sha}.tar.gz")
    store = Store()
    return Qualifier(registry, read_object=lambda key: data, builder=Builder(), open_worker=fake_worker(),
                     store=store, episodes=episodes), registry, store, env


def test_an_agentic_version_declares_its_tasks_and_runs_its_examples_as_episodes(tmp_path):
    episodes = Episodes()
    q, registry, store, env = agentic_setup(tmp_path, episodes)
    record = q.run(str(env))
    assert (record.status, record.reason, record.kind) == ("qualified", None, "agentic"), record.detail
    assert record.uses == list(AGENTIC_USES)
    body = store.objects[subnet_key(env, "tasks.jsonl")]
    tasks = [json.loads(line) for line in body.splitlines()]
    assert [t["key"] for t in tasks] == [f"t{i}" for i in range(5)]  # "tools" refused
    assert record.prompt_set == {"count": 5, "sha256": hashlib.sha256(body).hexdigest(), "refused": 1,
                                 "file": "tasks.jsonl"}
    assert subnet_key(env, "prompts.jsonl") not in store.objects
    assert [c[0] for c in episodes.calls] == ["t1", "t1", "t1", "t1"]  # two examples, twice
    assert record.cost["scoring_ms_per_item"] == 0.0
    assert resolve(registry, str(env), account="acct", product="eval").env_id == str(env)
    with pytest.raises(ValueError, match="not_qualified_for"):
        resolve(registry, str(env), account="acct", product="rl")


def test_an_agentic_version_with_a_wrong_example_or_no_gateway_is_refused(tmp_path):
    q, registry, store, env = agentic_setup(tmp_path, None)
    assert (q.run(str(env)).reason) == "agentic_not_supported"
    (tmp_path / "b").mkdir()
    q, registry, store, env = agentic_setup(tmp_path / "b", Episodes(fail=True))
    assert q.run(str(env)).reason == "infrastructure"


def test_an_agentic_version_that_scores_differently_twice_is_reported(tmp_path):
    q, registry, store, env = agentic_setup(tmp_path, Episodes(flip=True))
    record = q.run(str(env))
    assert (record.status, record.reason) == ("qualified", "nondeterministic")


def test_the_local_gateway_serves_the_one_task_as_a_qualified_version_and_reads_the_signed_reward(tmp_path):
    import os

    from reliquary.customer_env.local_episodes import DIR_ENV, LocalGatewayEpisodes, score_of
    from tests.unit.test_customer_env_episode_eval import ENV_ID, IMAGE, declaration

    seen, pulled = {}, []

    def run_episode(workdir, *, split, image, script, options):
        root = os.environ[DIR_ENV]
        from reliquary.customer_env.episode_source import CustomerEpisodeSource

        folder = os.path.join(root, *split.replace("@", "/").split("/"))
        record = json.load(open(os.path.join(folder, "record.json")))
        body = open(os.path.join(folder, "tasks.jsonl"), "rb").read()
        source = CustomerEpisodeSource(ENV_ID, record, body, env_package="x==1+g0123456789abcdef")
        seen.update(split=split, prompt=source.prompt(0), script=script, options=options)
        return {"status": "graded", "reward": 1.0}

    episodes = LocalGatewayEpisodes(workdir=tmp_path, run_episode=run_episode, pull=pulled.append,
                                    episode_helper_busybox="/bb")
    assert episodes.run(IMAGE, declaration(0), "echo fixed > /app/x", env_id=ENV_ID) == ScoreResult(1.0)
    assert seen["prompt"] == "Fix bug 0." and seen["script"] == "echo fixed > /app/x"
    assert seen["options"] == {"episode_helper_busybox": "/bb"} and pulled == [IMAGE]
    assert DIR_ENV not in os.environ
    verifier = "registry.reliqua.ai/harbor/x/v@sha256:" + "e" * 64
    harbor = {"format": "harbor", "image": IMAGE, "verifier_image": verifier}
    LocalGatewayEpisodes(workdir=tmp_path, run_episode=lambda *a, **k: {"status": "graded", "reward": 0.0},
                         pull=pulled.append).run(IMAGE, harbor, "true", env_id=ENV_ID)
    assert pulled[1:] == [IMAGE, verifier]  # a verifier image of its own is present before the episode
    assert score_of({"status": "box_failed"}) == ScoreResult(0.0, "box_failed")
    # a reference that outran the task's budgets or the session's lifetime earned its 0
    assert score_of({"status": "budget_exhausted", "reason": "max_calls"}) == \
        ScoreResult(0.0, "budget_exhausted: max_calls")
    assert score_of({"status": "expired"}) == ScoreResult(0.0, "expired")
    with pytest.raises(RewardInfrastructureError, match="episode_aborted"):
        score_of({"status": "aborted", "reason": "ours"})
