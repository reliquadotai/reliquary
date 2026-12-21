"""A malformed model turn on an async RL lease: the miner's loop ends the episode on it (`format_error`), the
validator admits the episode with reward 0 and the lease keeps its 16 episodes; a corpus or window episode still
refuses it. The model's turn is malformed when it writes turn markup or a stop before its end (its own made-up
observation, its own next turn), or ends a turn with calls on the end-of-text token."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.corpus.trajectory_parse import turn_format_violation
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


def _rollouts(stops):
    return [SimpleNamespace(force_span=None, tokens=[TEXT, TERM], spans=((0, 2),),
                            episode={"transcript": {}, "stop": stops.get(i, "agent_completed")}) for i in range(16)]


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
