"""V6 pays fixed selected-group slots and archives the payment policy."""
from types import SimpleNamespace

import pytest

from reliquary.constants import BFT_ANSWER_BUDGET, BFT_THINKING_BUDGET
from reliquary.validator.admission import AdmissionContext


def _context(
    eos_token_ids=(99,), environment="openmathinstruct", think_close_ids=(),
):
    return AdmissionContext(
        randomness="cd" * 16,
        environment=environment,
        vocab_size=None,
        max_sequence_length=4096,
        eos_token_ids=eos_token_ids,
        canonical_force_ids=(),
        think_close_ids=think_close_ids,
        bootstrap=False,
        enforce_envelope_signature=False,
        enforce_legacy_merkle=False,
    )


def _natural_cap_rollout():
    """An ACCEPTED cap shape that never emitted an EOS token.

    ``_classify_termination`` returns ``"ok"`` for this (see
    ``_natural_cap_termination``): openmathinstruct, unforced, a completion
    exactly BFT_THINKING_BUDGET + BFT_ANSWER_BUDGET long that fills the
    token stream, with a think-close token inside phase one. It is
    admitted and graded -- it simply never chose to stop.
    """
    completion = [7] + [3] * (BFT_THINKING_BUDGET + BFT_ANSWER_BUDGET - 1)
    return SimpleNamespace(
        commit={
            "tokens": [1] + completion,
            "rollout": {
                "prompt_length": 1,
                "completion_length": len(completion),
            },
        }
    )


@pytest.mark.classic_window
def test_an_accepted_cap_shape_without_eos_pays_nothing(monkeypatch):
    """The single property per-token payment rests on.

    A rollout that ran to the budget without ever emitting EOS is still
    ACCEPTED (``_classify_termination`` -> ``"ok"``), so it is not the
    ``"truncated"`` reject shape. If it were paid for its length, padding
    to the cap would earn the maximum per group and the strictly negative
    margin on padding -- the reason the flat slot share could be removed
    at all -- would invert.
    """
    import reliquary.validator.admission as admission
    monkeypatch.setattr(admission, "FILL_CLOSED_ENABLED", True)

    context = _context(think_close_ids=(7,))
    cap_shape = _natural_cap_rollout()
    # The shape is ACCEPTED, not rejected -- that is what makes it decisive.
    assert admission._classify_termination(cap_shape, context) == "ok"

    request = SimpleNamespace(rollouts=[cap_shape])
    assert admission.count_eos_completion_tokens(request, context) == 0


def test_a_declared_completion_length_cannot_inflate_the_payment(monkeypatch):
    """Payment counts the validator's OWN slice, never a miner's number.

    ``completion_length`` arrives in the miner's commit. Nothing on the
    general path binds it to ``len(tokens)``, so a short EOS-terminated
    rollout can declare a huge one; under a proportional split that buys
    the pool.
    """
    import reliquary.validator.admission as admission
    monkeypatch.setattr(admission, "FILL_CLOSED_ENABLED", True)

    context = _context()
    real_completion = [2] * 499 + [99]
    inflated = SimpleNamespace(
        commit={
            "tokens": [1] + real_completion,
            "rollout": {
                "prompt_length": 1,
                # Ten times the truth.
                "completion_length": 10 * len(real_completion),
            },
        }
    )
    request = SimpleNamespace(rollouts=[inflated])

    # Still admitted: the slice ends on EOS whatever the declaration says.
    assert admission._classify_termination(inflated, context) == "ok"
    assert admission.count_eos_completion_tokens(request, context) == 500


def test_counting_is_gated_off_outside_v6(monkeypatch):
    """v4/v5 pay a flat slot share, so they must not pay a third
    ``_classify_termination`` pass per submission -- and their archives
    carry ``eos_tokens=0``."""
    import reliquary.validator.admission as admission
    monkeypatch.setattr(admission, "FILL_CLOSED_ENABLED", False)

    context = _context()
    eos_terminated = SimpleNamespace(
        commit={
            "tokens": [1, 2, 3, 4, 5, 99],
            "rollout": {"prompt_length": 1, "completion_length": 5},
        }
    )
    calls = []
    real = admission._classify_termination
    monkeypatch.setattr(
        admission, "_classify_termination",
        lambda rollout, ctx: (calls.append(rollout), real(rollout, ctx))[1],
    )

    request = SimpleNamespace(rollouts=[eos_terminated])
    assert admission.count_eos_completion_tokens(request, context) == 0
    assert calls == []


# --- R20: payment lives in the assembler, not the seal path ------------

ENV_ORDER = ["openmathinstruct", "opencodeinstruct"]


# --- I1: the direct admission path must carry eos_tokens too ----------


# --- I4 (R24): the archive's batch is what was PAID -------------------


# --- Minor: a duplicate payload digest is refused at precommit --------


# --- R29: an expired precommit gives its payload digest back ----------
