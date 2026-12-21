"""The rows a replay base's episode audit replays: each turn's completion and its whole context under that turn's own
reveal, row for row, and the statistic window over the turn's completion rows alone."""
from __future__ import annotations

import base64
import zlib
from types import SimpleNamespace

from tests.unit.test_base_market_audit import CHEAT, GOOD, Env, Episodes, Reveals

RB = 2                       # routing bytes per row in these tests (layers x top_k)


def _rows(raw: bytes) -> list[bytes]:
    return [raw[r * RB:(r + 1) * RB] for r in range(len(raw) // RB)]


def _reveals(item, *, block: int | None):
    """Each turn's reveal as a prefix-caching engine returns it: rows in full ``block``-row blocks of the previous
    turn's context come back as that turn computed them, the others (recomputed or new) tagged with this turn.
    ``block`` None: every earlier row comes back as computed (a whole-context cache)."""
    out, prev = [], b""
    for k, span in enumerate(item["spans"]):
        rows = span["end"] - 1
        prev_rows = len(prev) // RB
        cached = prev_rows if block is None else (prev_rows // block) * block
        fresh = b"".join(bytes([k + 1, r % 256]) for r in range(cached, rows))
        out.append(prev[:cached * RB] + fresh)
        prev = out[-1]
    return out


def _episode(tmp_path, turns, *, block, missed=()):
    reveals = Reveals()
    env = Env(tmp_path, kind="eval", reveals=reveals)
    env.stats = []
    env.coord.on_routing_stats = lambda *a: env.stats.append(a)
    env.coord.token_budget = 10 ** 9
    ep = Episodes(env)
    sid, item = ep.deliver(turns, obs=5)
    env.sweep()
    own = _reveals(item, block=block)
    for k, span in enumerate(item["spans"]):
        key = (span["board_job"], 0)
        reveals.states[key] = "missed" if k in missed else "revealed"
        if k not in missed:
            reveals.routings[key] = own[k]
    env.sweep()
    return env, ep, sid, item, own


def _decoded(wire) -> bytes:
    return zlib.decompress(base64.b64decode(wire.routing))


def _check_rows(item, own, lease):
    """Every judged span: its whole context and completion replayed on its own reveal; the executor's statistic
    window (``stats_between(a - 1, b - 1)``) inside the measured rows. Returns the rows those windows cover."""
    covered = []
    by_bounds = {(s["start"], s["end"]): k for k, s in enumerate(item["spans"])}
    for wire in lease.items:
        routing, rows = _decoded(wire), len(wire.tokens) - 1
        assert len(routing) == rows * RB and wire.tokens == item["tokens"][:len(wire.tokens)]
        for a, b in wire.spans:
            k = by_bounds[(a, b)]
            assert _rows(routing)[:b - 1] == _rows(own[k]), f"turn {k}: context and completion on its own reveal"
            assert wire.prompt_len - 1 <= a - 1 <= b - 1 <= rows
            covered += [(k, r) for r in range(a - 1, b - 1)]
    return covered


def test_each_turn_replays_its_own_reveal_when_an_earlier_tail_was_recomputed(tmp_path):
    turns = [("5A", 6), ("5B", 9), ("5A", 4), ("5C", 7)]
    env, ep, sid, item, own = _episode(tmp_path, turns, block=5)
    lease = ep.claim()
    assert [len(w.spans) for w in lease.items] == [1, 1, 1, 1], "no reveal extends the one before"
    covered = _check_rows(item, own, lease)
    assert sorted(covered) == [(k, r) for k, s in enumerate(item["spans"]) for r in range(s["start"] - 1, s["end"] - 1)]


def test_turns_whose_reveals_extend_each_other_share_one_replay(tmp_path):
    env, ep, sid, item, own = _episode(tmp_path, [("5A", 6), ("5B", 9), ("5A", 4)], block=None)
    [wire] = ep.claim().items
    assert wire.spans == [(s["start"], s["end"]) for s in item["spans"]] and _decoded(wire) == own[-1]
    _check_rows(item, own, SimpleNamespace(items=[wire]))


def test_a_long_run_splits_and_each_part_replays_its_last_turns_reveal(tmp_path, monkeypatch):
    from reliquary.base_market import audit

    monkeypatch.setattr(audit, "EPISODE_WINDOW_TOKENS", 20)
    env, ep, sid, item, own = _episode(tmp_path, [("5A", 6), ("5B", 9), ("5A", 4), ("5C", 7)], block=None)
    lease = ep.claim()
    assert len(lease.items) > 1
    covered = _check_rows(item, own, lease)
    assert len(covered) == sum(s["end"] - s["start"] for s in item["spans"])


def test_a_turn_without_its_reveal_is_skipped_and_the_next_replays_its_own(tmp_path):
    env, ep, sid, item, own = _episode(tmp_path, [("5A", 6), ("5B", 9), ("5C", 4)], block=5, missed=(1,))
    lease = ep.claim()
    assert [w.spans for w in lease.items] == [[(s["start"], s["end"])] for s in (item["spans"][0], item["spans"][2])]
    _check_rows(item, own, lease)


def test_episode_statistics_carry_each_turns_first_row(tmp_path):
    env, ep, sid, item, own = _episode(tmp_path, [("5A", 6), ("5B", 9)], block=5)
    lease = ep.claim()
    stats = [[{"cells_over": 0, "cells": (b - a)}] for a, b in (w.spans[0] for w in lease.items)]
    ep.score(lease, [[GOOD]] * len(lease.items), routing=stats)
    spans = item["spans"]
    assert env.stats == [(s["miner"], s["board_job"], 0, 0, s["end"] - s["start"], s["start"] - 1) for s in spans]


def test_a_turn_failing_on_its_own_reveal_is_charged_at_once(tmp_path):
    env, ep, sid, item, own = _episode(tmp_path, [("5A", 6), ("5B", 9)], block=5)
    lease = ep.claim()
    ep.score(lease, [[GOOD], [CHEAT]], routing=[[{"cells_over": 0, "cells": 6}], [{"cells_over": 0, "cells": 9}]])
    v = env.records.verdicts[sid]
    assert v["reason"] == "draw_mismatch" and [t["passed"] for t in v["turns"]] == [True, False]
    assert env.records.miner("5B")["failure_ids"] and ep.calls == [(sid, False, True, ("5B",))]
    assert ep.claim() is None, "nothing judged again"


def test_backlog_counts_every_replay_part(tmp_path):
    env, ep, sid, item, own = _episode(tmp_path, [("5A", 6), ("5B", 9), ("5A", 4)], block=5)
    assert env.coord.backlog()["units"] == sum(s["end"] for s in item["spans"])


def test_a_sequence_statistic_carries_its_first_row(tmp_path):
    from tests.unit.test_base_market_audit import _replay_env, _score_routing

    env, job, sids = _replay_env(tmp_path)
    _score_routing(env, env.claim(), GOOD, {"cells_over": 0, "cells": 2})
    [stat] = env.stats
    assert stat[:5] == ("5Miner", job.job_id, 0, 0, 2) and stat[5] == len(job.prompt_tokens) - 1
