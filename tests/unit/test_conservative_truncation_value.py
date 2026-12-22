"""Conservative valuation of truncated rollouts — closes the manufactured-zero
hole in the difficulty auction.

The auction pays more for hard prompts, so breaking one of your own correct
rollouts (suppress EOS -> runs to the cap -> grades 0) makes a prompt look
harder and pays more. Scoring the minimum over every interpretation of the
truncated rollouts removes that gain entirely.
"""


from reliquary.validator.difficulty_auction import difficulty_score  # noqa: E402

DELTA = 1.0


def _vec(k, n=8):
    """Binary reward vector with k correct out of n."""
    return [1.0] * k + [0.0] * (n - k)


def _honest(k, n=8):
    return difficulty_score(_vec(k, n), delta=DELTA).value


def test_token_budget_is_internally_consistent():
    """The v3 Math budget fits its cap while Code retains the 32k ceiling."""
    from reliquary.protocol.profiles import PROFILES

    profile = PROFILES["qwen35-4b-auction-v3"]
    math = profile.environments["openmathinstruct"]
    code = profile.environments["opencodeinstruct"]
    assert math.max_new_tokens == 16384
    # One uniform ceiling: Code has no BFT, so a higher cap only lets a group
    # run past the collection window and lose every rollout.
    assert code.max_new_tokens == 16384
    assert math.bft is not None
    forced_total = math.bft.thinking_budget + math.bft.answer_budget
    assert forced_total < math.max_new_tokens
    assert math.max_new_tokens - forced_total >= 256


def test_truncation_allowance_is_per_env():
    """Both lanes retain the single-unknown contract."""
    from reliquary import constants as C

    # Math keeps one: BFT terminates every rollout, so a truncated math rollout
    # means a non-compliant client. Code has no BFT and the 4B loops on ~10% of
    # its rollouts, where a ceiling of one rejects ~19% of HONEST groups whole.
    assert C.max_truncated_for_environment("openmathinstruct") == 1
    assert C.max_truncated_for_environment("opencodeinstruct") == 3


def test_collection_window_can_absorb_a_full_budget_generation():
    """The collection deadline must track BFT_THINKING_BUDGET.

    A miner generates its M_ROLLOUTS in one batch, so a group's generation time
    is set by its LONGEST rollout — and with the 4B a long rollout lands in ~96%
    of groups, so essentially every submission takes budget / per-seq-rate. If
    the window is too short for that, honest miners are cut off precisely on the
    hard prompts that reason longest. The live 2B fleet ran ~130 tok/s/seq and a
    4B decodes roughly half as fast, so the window must clear ~65 tok/s/seq.
    """
    from reliquary import constants as C

    required_rate = C.BFT_THINKING_BUDGET / C.WINDOW_COLLECTION_SECONDS
    assert required_rate <= 65.0, (
        f"window {C.WINDOW_COLLECTION_SECONDS}s demands "
        f"{required_rate:.0f} tok/s/seq to generate {C.BFT_THINKING_BUDGET} "
        "tokens; the expected 4B fleet rate is ~65 tok/s/seq"
    )
