"""An episode's billed input: every turn's prompt summed, its cached share apart."""

import asyncio

import pytest

from reliquary.corpus.trajectory import episode_input_tokens
from reliquary.infrastructure import corpus_record_store as records
from tests.unit.test_corpus_record_store import ID, _record, r2, staged_r2  # noqa: F401


def test_every_turn_resends_the_context_and_reuses_the_previous_one():
    # Prompt 100; turn 0 writes [0, 10); an observation of 5; turn 1 writes [15, 25).
    assert episode_input_tokens(100, [(0, 10), (15, 25)]) == (100 + 115, 110)
    assert episode_input_tokens(100, [(0, 10)]) == (100, 0)
    assert episode_input_tokens(100, []) == (0, 0)


@pytest.mark.parametrize("prompt,spans", [(-1, [(0, 1)]), (10, [(0, 0)]), (10, [(0, 5), (5, 8)]),
                                          (10, [(3, 5), (1, 2)]), (10, [(0.0, 5)])])
def test_spans_that_are_not_turns_are_refused(prompt, spans):
    with pytest.raises(ValueError):
        episode_input_tokens(prompt, spans)


def test_an_episode_receipt_may_carry_its_input(staged_r2):  # noqa: F811
    record = {**_record(episode=True), "input_tokens": 215, "input_tokens_cached": 110}
    ref = asyncio.run(records.stage_submission("math-v1", ID, record))
    assert asyncio.run(records.read_staged_submission("math-v1", ref)) == record


@pytest.mark.parametrize("episode,fields", [
    (False, {"input_tokens": 5, "input_tokens_cached": 0}),       # single-turn: never
    (True, {"input_tokens": 5}),                                  # both or neither
    (True, {"input_tokens": 5, "input_tokens_cached": 6}),        # cached is a share of input
    (True, {"input_tokens": -1, "input_tokens_cached": 0}),
    (True, {"input_tokens": 5.0, "input_tokens_cached": 0}),
])
def test_a_bad_input_count_never_reaches_staging(staged_r2, episode, fields):  # noqa: F811
    with pytest.raises(ValueError):
        asyncio.run(records.stage_submission("math-v1", ID, {**_record(episode=episode), **fields}))
    assert not staged_r2.objects
