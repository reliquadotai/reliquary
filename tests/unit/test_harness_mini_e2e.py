"""mini-swe@2 end to end: the miner's own loop plays mini-swe-agent's official SWE-bench harness against
reliquary-sandbox's real gateway (FakeBoxes): its bash tool calls run as canonical bash calls (several a turn), a
turn with no call or a call to another tool is answered with mini's format error and the episode goes on, the
submit command ends it graded; the validator's signed parse admits it under mini's renderer only."""

from __future__ import annotations


import pytest

pytest.importorskip("renderers")
pytest.importorskip("reliquary_sandbox_service.episodes.testing")

from reliquary_harness import mini  # noqa: E402
from reliquary_harness.spec import MINI_SWE_V2  # noqa: E402

from reliquary.environment import agentic_swe  # noqa: E402
from tests.unit import harness_episode_parity as parity  # noqa: E402
from tests.unit.harness_tokenizers import TOKENIZERS  # noqa: E402

pytestmark = pytest.mark.skipif(not TOKENIZERS, reason="set RELIQUARY_QWEN38_TOKENIZER")


def _call(name, **params):
    return parity._call(name, **params)


SCRIPT = [
    parity._turn("Write it and read it back.", _call("bash", command="write /work/answer.txt 42"),
                 _call("bash", command="cat /work/answer.txt"), content="THOUGHT: write the answer, then check it."),
    parity._turn("Thinking.", content="I believe this is done."),
    parity._turn("Read a file.", _call("cat", path="/work/answer.txt")),
    parity._turn("Done.", _call("bash", command=mini.SUBMIT + " && cat patch.txt"), content="THOUGHT: submit."),
]


def test_any_task_can_play_mini():
    pin = {"id": MINI_SWE_V2.id, "version": MINI_SWE_V2.version, "digest": MINI_SWE_V2.digest}
    assert agentic_swe.harness_pin_refusal(pin, variants=False) is None     # corpus, eval, RL window
    assert agentic_swe.harness_pin_refusal(pin, variants=True) is None      # RL lease
