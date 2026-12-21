from reliquary.miner.rl_task_choice import expected_pay
from reliquary.tinker_market.follow import TinkerFollower, first_revision, tinker_markets

REV = "a" * 40


def _row(task_id, *, model="Qwen/Qwen3-8B", revision=REV, open_=True, price=1.0, kind="tinker"):
    view = {"kind": kind, "task_id": task_id, "model": {"id": model, "revision": revision}, "open": open_,
            "price_alpha_per_mtoken": price, "environments": {}}
    return {"task_id": task_id, "environments": {}, "auction": view, "model": view["model"]}


LISTING = [_row("t-cheap", price=0.5), _row("t-best", price=2.0), _row("t-closed", open_=False),
           _row("t-other", model="Qwen/Qwen3-32B"), _row("t-oldrev", revision="b" * 40, price=9.0),
           {"task_id": "rl-run", "environments": {"math": 1.0}, "auction": {"environments": {}},
            "model": {"id": "Qwen/Qwen3-8B", "revision": REV}}]


def test_the_open_markets_of_the_engine_model_best_paid_first():
    markets = tinker_markets(LISTING, model_id="Qwen/Qwen3-8B", revision=REV)
    assert [m["task_id"] for m in markets] == ["t-best", "t-cheap"]
    assert [m["task_id"] for m in tinker_markets(LISTING, model_id="Qwen/Qwen3-8B", revision=REV,
                                                 pinned="t-cheap")] == ["t-cheap"]
    assert first_revision(LISTING, model_id="Qwen/Qwen3-8B") == "b" * 40, "the engine loads the best market's"
    assert first_revision(LISTING, model_id="Qwen/Qwen3-14B") is None


def test_an_rl_miner_finds_nothing_to_serve_in_a_tinker_market():
    assert expected_pay(_row("t-best"), served_envs=["math"], asks={}, customer_envs=True) is None


class Miner:
    def __init__(self):
        self.markets, self.rounds = [], 0

    def set_markets(self, urls):
        self.markets = urls



def test_the_follower_reads_the_list_again_when_due_and_keeps_its_markets_on_error():
    now = [0.0]
    answers = [LISTING, RuntimeError("down"), [_row("t-new")]]

    def fetch():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    miner = Miner()
    follower = TinkerFollower(miner, validator_url="http://front/", fetch=fetch, model_id="Qwen/Qwen3-8B",
                              revision=REV, clock=lambda: now[0], refresh_s=60)
    follower.step()
    assert miner.markets == ["http://front/rl/t-best", "http://front/rl/t-cheap"]
    follower.step()
    assert len(answers) == 2, "not read again before it is due"
    now[0] = 60
    follower.step()
    assert miner.markets == ["http://front/rl/t-best", "http://front/rl/t-cheap"]
    now[0] = 120
    follower.step()
    assert miner.markets == ["http://front/rl/t-new"]


def test_follow_keeps_one_url_per_base():
    from reliquary.tinker_market.follow import tinker_markets

    def row(task, base):
        return {"task_id": task, "auction": {"kind": "tinker", "open": True, "task_id": task, "base": base,
                                              "model": {"id": "Q4", "revision": "r"}}}

    found = tinker_markets([row("o1", "Q4@r"), row("o2", "Q4@r"), row("plain", None)], model_id="Q4")
    assert [m["task_id"] for m in found] == ["o1", "plain"]


def test_follow_prefers_an_open_order_url_of_a_base():
    from reliquary.tinker_market.follow import tinker_markets

    def row(task, order_open):
        return {"task_id": task, "auction": {"kind": "tinker", "open": True, "task_id": task, "base": "Q4@r",
                                              "order_open": order_open, "model": {"id": "Q4", "revision": "r"}}}

    found = tinker_markets([row("o-retired", False), row("o-live", True)], model_id="Q4")
    assert [m["task_id"] for m in found] == ["o-live"]
