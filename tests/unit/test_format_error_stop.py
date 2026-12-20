"""A malformed model turn on an async RL lease: the miner's loop ends the episode on it (`format_error`), the
validator admits the episode with reward 0 and the lease keeps its 16 episodes; a corpus or window episode still
refuses it. The model's turn is malformed when it writes turn markup or a stop before its end (its own made-up
observation, its own next turn), or ends a turn with calls on the end-of-text token."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.corpus.trajectory_parse import STOP_FORMAT_ERROR, turn_format_violation
from tests.unit.test_trajectory_parse import CALL, EOT, TERM, TEXT, TR, FakeRenderer


def test_a_turn_is_malformed_by_its_markup_or_its_end_of_text_with_calls():
    r = FakeRenderer()
    assert turn_format_violation(r, [TEXT, CALL, TERM]) is None                 # a closed turn
    assert turn_format_violation(r, [TEXT, EOT]) is None                         # end of text, no call: the end
    assert turn_format_violation(r, [TEXT, TEXT]) is None                        # cut at a cap: not the model's form
    assert turn_format_violation(r, [TEXT, TR, TEXT, TERM]) == "turn markup or stop inside the turn"
    assert turn_format_violation(r, [TEXT, TERM, TEXT, TERM]) == "turn markup or stop inside the turn"
    assert turn_format_violation(r, [TEXT, CALL, TR]) == "turn markup ends the turn"
    assert turn_format_violation(r, [TEXT, CALL, EOT]) == \
        "a turn with calls ended on another stop than the turn terminator"


def _checker(monkeypatch, exhausted=()):
    from reliquary.validator import episode_admission
    from reliquary.validator.rl_episode import LeaseEpisodeChecker

    def verified(policy, transcript, expected, **kwargs):
        index = int(expected.engagement.rsplit(":", 1)[1])
        status = "budget_exhausted" if index in exhausted else "graded"
        return SimpleNamespace(claims=SimpleNamespace(session_id=f"s{index}"),
                               final=SimpleNamespace(reward=1.0, status=status), calls=(), open=None)

    monkeypatch.setattr(episode_admission, "verified_transcript", verified)
    monkeypatch.setattr(episode_admission, "episode_shape_refusal", lambda *a, **k: None)
    policy = SimpleNamespace(environment="swe_v1", sandbox_env="e", split="train", tools=("bash",), max_turns=8,
                             max_tokens_per_turn=64, max_episode_tokens=4096)
    renderer = SimpleNamespace(initial_ids=lambda prompt: [1, 2, 3])
    checker = LeaseEpisodeChecker(policy=policy, renderer=renderer, source=SimpleNamespace(prompt=lambda i: "p"),
                                  directory=lambda now: object(), token_verifier=None)
    lease = SimpleNamespace(nonce="ab" * 32, lease_id="L1", prompt_idx=0, hotkey="h", checkpoint=1)
    return checker, lease


def _rollouts(stops):
    return [SimpleNamespace(force_span=None, tokens=[TEXT, TERM], spans=((0, 2),),
                            episode={"transcript": {}, "stop": stops.get(i, "agent_completed")}) for i in range(16)]


def test_the_lease_checker_scores_a_format_error_episode_0_and_keeps_the_lease(monkeypatch):
    checker, lease = _checker(monkeypatch)
    graded = checker.grade(lease, _rollouts({3: STOP_FORMAT_ERROR, 9: STOP_FORMAT_ERROR}), received=0.0)
    assert getattr(graded, "reject", None) is None
    assert [graded.rewards[i] for i in range(16)] == [0.0 if i in (3, 9) else 1.0 for i in range(16)]


def test_a_format_error_and_a_budget_close_in_one_lease_both_score_0(monkeypatch):
    checker, lease = _checker(monkeypatch, exhausted=(5,))
    graded = checker.grade(lease, _rollouts({3: STOP_FORMAT_ERROR, 5: "episode_closed"}), received=0.0)
    assert getattr(graded, "reject", None) is None
    assert [graded.rewards[i] for i in range(16)] == [0.0 if i in (3, 5) else 1.0 for i in range(16)]
    assert [i for i, cut in enumerate(graded.truncated) if cut] == [5]       # only the budget close counts as cut


def test_a_budget_close_must_be_what_the_episode_says_it_stopped_on(monkeypatch):
    checker, lease = _checker(monkeypatch, exhausted=(5,))
    graded = checker.grade(lease, _rollouts({5: STOP_FORMAT_ERROR}), received=0.0)
    assert graded.reject == "episode_transcript"


# -- end to end: the miner's loop against the real gateway, the validator's shared checks -----------------------

pytest.importorskip("renderers")
pytest.importorskip("reliquary_sandbox_service.episodes.testing")


from tests.unit import harness_episode_parity as parity  # noqa: E402
from tests.unit.harness_tokenizers import TOKENIZERS  # noqa: E402

needs_tokenizer = pytest.mark.skipif(not TOKENIZERS, reason="set RELIQUARY_QWEN38_TOKENIZER")
WRITE = parity._turn("Write it.", parity._call("bash", command="write /work/answer.txt 42"))
# The model writes its own observation and next turn inside its turn (the smoke's 2B did).
MADE_UP = ("Check it.\n</think>\n\n" + parity._call("bash", command="cat /work/answer.txt")
           + "\n<|im_start|>user\n<tool_response>\n42\n</tool_response><|im_end|>")
# The model ends a turn with a call on the end-of-text token.
END_OF_TEXT = "Check it.\n</think>\n\n" + parity._call("bash", command="cat /work/answer.txt") + "<|endoftext|>"
DONE = parity._turn("Done.", content="Written.")
POLICY = SimpleNamespace(max_turns=6, max_tokens_per_turn=512, max_episode_tokens=1 << 16)
