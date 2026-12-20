"""Following agentic orders over fakes: discovery from the order list and each manifest, the orders this install
serves, ranking by pay, several at once, and switching when one ends or leaves the list."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from reliquary.miner import order_follow

SIGNED, SUITE, REPLAY = "signed", "suite", "replay"


def _job(job_id, kind=SIGNED, repo="org/A", revision="a" * 40, max_total_tokens=60000):
    episode = None if kind is None else SimpleNamespace(kind=kind, max_total_tokens=max_total_tokens)
    return SimpleNamespace(job_id=job_id, checkpoint_repo=repo, checkpoint_revision=revision, episode=episode)


def _order(job_id, state="open", price=None, ceiling=None, budget=None, leased=None, repo="org/A",
           revision="a" * 40):
    order = {"job_id": job_id, "state": state, "model": repo, "revision": revision}
    if price is not None or ceiling is not None:
        order["pricing"] = "auction"
        order["auction"] = {k: v for k, v in (("price_alpha_per_mtoken", price), ("ceiling_alpha_per_mtoken", ceiling),
                                              ("budget", budget), ("leased", leased)) if v is not None}
    return order


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def _signed_is_the_episode_kind(monkeypatch):
    from reliquary.corpus import job as job_module

    monkeypatch.setattr(job_module, "is_signed_sandbox",
                        lambda job: job.episode is not None and job.episode.kind == SIGNED)


def test_the_single_turn_follower_leaves_agentic_orders_to_mine_agentic():
    manifests = {"st": {"job_id": "st"}, "swe": {"job_id": "swe", "episode": {"harness": "x"}}}
    reads = []

    def read(job_id):
        reads.append(job_id)
        return manifests[job_id]

    takes = order_follow.single_turn_filter(read)
    lists = iter([[_order("swe"), _order("st")]] * 2)
    mined = []
    order_follow.follow_orders(list_orders=lambda: next(lists), mine=lambda j: mined.append(j) or 0,
                               fetch=lambda m: None, sleep=lambda s: None, rounds=2, takes=takes)
    assert mined == ["st", "st"] and sorted(reads) == ["st", "swe"]     # each manifest read once
