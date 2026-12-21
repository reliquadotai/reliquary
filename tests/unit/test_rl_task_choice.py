"""A miner's choice among the RL tasks behind one front (``GET /rl/tasks``): the task that pays best for the envs it
serves, a pinned task kept, an old validator's bare ``/rl`` routes, and the move to another task once the open
leases are done."""
from __future__ import annotations

import asyncio


from reliquary.miner.rl_task_choice import TaskChooser, task_prefix  # noqa: E402


def env(share, price, *, ceiling=10.0, budget=4, allowance=None):
    view = {"pricing": "auction", "price_alpha_per_mtoken": price, "ceiling_alpha_per_mtoken": ceiling,
            "budget": budget, "share": share}
    if allowance is not None:
        view["allowance"] = allowance
    return view


def task(task_id, **envs):
    return {"task_id": task_id, "environments": {e: v["share"] for e, v in envs.items()},
            "auction": {"lag_target": 2, "environments": envs, "stopped": None}, "draw_floor": 0.9}


async def test_a_pinned_task_is_kept():
    fetched = []

    async def fetch():
        fetched.append(1)
        return [task("a", math=env(1.0, 1.0)), task("b", math=env(1.0, 9.0))]

    pinned = TaskChooser(fetch, served_envs={"math"}, asks={}, pinned="a")
    assert await pinned.choose() == "a" and await pinned.choose("a") == "a"
    assert fetched == [] and task_prefix("a") == "/rl/a"
    free = TaskChooser(fetch, served_envs={"math"}, asks={})
    assert await free.choose() == "b" and await free.choose("a") == "b"
    # nothing to pick (every budget spent) or the list unreachable: the miner stays where it is
    async def spent():
        return [task("a", math=env(1.0, 1.0, budget=0)), task("b", math=env(1.0, 9.0, budget=0))]

    async def down():
        raise OSError("down")

    assert await TaskChooser(spent, served_envs={"math"}, asks={}).choose("a") == "a"
    assert await TaskChooser(down, served_envs={"math"}, asks={}).choose("a") == "a"


async def until(condition, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        assert loop.time() < deadline, "condition not reached"
        await asyncio.sleep(0.001)


M1 = {"id": "Qwen/Qwen3.5-4B", "revision": "r1"}
M2 = {"id": "Qwen/Qwen3.5-2B", "revision": "r2"}


async def test_a_move_needs_a_fifth_more_pay_unless_the_task_has_no_work_or_is_gone():
    listing = []

    async def fetch():
        return listing

    chooser = TaskChooser(fetch, served_envs={"math"}, asks={})
    listing[:] = [task("a", math=env(1.0, 1.0)), task("b", math=env(1.0, 1.19))]
    assert await chooser.choose("a") == "a"
    listing[:] = [task("a", math=env(1.0, 1.0)), task("b", math=env(1.0, 1.2))]
    assert await chooser.choose("a") == "b"
    listing[:] = [task("a", math=env(1.0, 9.0, budget=0)), task("b", math=env(1.0, 1.0))]
    assert await chooser.choose("a") == "b"                      # a has no work left
    listing[:] = [task("a", math=env(1.0, 9.0, budget=0))]
    assert await chooser.choose("a") == "a"                      # no work anywhere: stay
    listing[:] = [task("b", math=env(1.0, 9.0, budget=0))]
    assert await chooser.choose("a") is None                     # a is gone and nothing qualifies: bare /rl
    listing[:] = [task("a", math=env(1.0, 1.0)), task("b", math=env(1.0, 5.0))]
    chooser.deny("b")
    assert await chooser.choose("a") == "a" and await chooser.choose() == "a"


def model_index(config_sha, tokenizer_sha="t" * 64):
    files = [{"name": "config.json", "sha256": config_sha, "size": 1, "key": "k1"},
             {"name": "tokenizer.json", "sha256": tokenizer_sha, "size": 1, "key": "k2"},
             {"name": "generation_config.json", "sha256": "g" * 64, "size": 1, "key": "k3"}]
    return {"anchors": [{"version": 0, "model_files": files}]}


def test_the_engines_model_is_the_first_anchors_config_and_tokenizer():
    from reliquary.miner.rl_task_choice import ModelFingerprint

    engine = ModelFingerprint()
    assert engine.matches(model_index("c" * 64))                # the first anchor names the engine's model
    assert engine.matches(model_index("c" * 64))
    other = model_index("c" * 64)
    other["anchors"][0]["model_files"][2]["sha256"] = "x" * 64  # a generation config is not the model
    assert engine.matches(other)
    assert not engine.matches(model_index("d" * 64))
    assert not engine.matches(model_index("c" * 64, tokenizer_sha="u" * 64))
    assert engine.matches({"anchors": []})                       # no model files listed: nothing to compare


def contract_env(share, phase, *, price=None, state="active", ceiling=10.0):
    view = {"pricing": "contract", "phase": phase, "ceiling_alpha_per_mtoken": ceiling, "budget": 0, "share": share,
            "contract": None if price is None else {"price_alpha_per_mtoken": price, "slots": 4, "allowance": 4,
                                                    "state": state}}
    return view


def test_the_chooser_reads_its_own_contract_on_the_current_task():
    listed = [task("a", math=contract_env(1.0, "running")), task("b", math=env(1.0, 1.0))]

    async def fetch():
        return listed

    chooser = TaskChooser(fetch, served_envs={"math"}, asks={"math": 1.0})
    assert asyncio.run(chooser.choose("a")) == "b"                     # the listing shows no contract of its own
    chooser.note_own_view("a", {"environments": {"math": contract_env(1.0, "running", price=3.0)}})
    assert asyncio.run(chooser.choose("a")) == "a"


def test_the_chooser_reads_its_own_contracts_on_every_contract_task():
    """A standing offer may win a contract on another task: the chooser reads it there and goes."""
    listed = [task("a", math=env(1.0, 5.0)), task("b", math=contract_env(1.0, "running"))]
    own = {"b": {"environments": {"math": contract_env(1.0, "running", price=0.1)}}}
    seen = []

    async def fetch():
        return listed

    async def fetch_own(task_id):
        seen.append(task_id)
        return own.get(task_id)

    chooser = TaskChooser(fetch, served_envs={"math"}, asks={"math": 1.0}, fetch_own=fetch_own)
    assert asyncio.run(chooser.choose("a")) == "b"                     # held, though a pays 50x more
    assert seen == ["b"]                                               # only the contract task is asked
    # Held on its current task: it stays, whatever another pays.
    listed.append(task("c", math=contract_env(1.0, "running")))
    own["c"] = {"environments": {"math": contract_env(1.0, "running", price=9.0)}}
    assert asyncio.run(chooser.choose("b")) == "b"
    # A contract being left is no reason to stay or go.
    own["b"] = {"environments": {"math": contract_env(1.0, "running", price=0.1, state="exiting")}}
    assert asyncio.run(chooser.choose("b")) == "c"
