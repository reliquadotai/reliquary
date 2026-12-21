import time


from reliquary.constants import M_ROLLOUTS
from reliquary.protocol.service_contract import ServiceContract
from tests.unit.service_v2_fixtures import CODE, contract_v2_dict
from reliquary.validator.admission import AdmissionContext, AdmissionReceiptBinding, parse_and_validate_submission


OMI = "openmathinstruct"
POOL_SEEDS = 2 * M_ROLLOUTS
SEEDS = tuple(range(1, POOL_SEEDS, 2))           # the default subset of these tests: every odd seed
OTHER = tuple(range(M_ROLLOUTS))                 # another valid subset of the same pool


def _contract(pool=True, missing_box="uncertain"):
    value = contract_v2_dict(envs=(OMI, CODE), missing_box=missing_box)
    if not pool:
        for env in value["environments"].values():
            env["sampling"] = {"kind": "legacy/v1"}
    return ServiceContract.from_dict(value)


def _parse(request, announcement, max_sequence_length=4096):
    raw = request.model_dump_json().encode()
    context = AdmissionContext(randomness="cd" * 16, environment="openmathinstruct", vocab_size=128,
                               max_sequence_length=max_sequence_length, eos_token_ids=(99,), canonical_force_ids=(), think_close_ids=(),
                               bootstrap=False, enforce_envelope_signature=True, enforce_legacy_merkle=True,
                               service_policy=announcement)
    binding = AdmissionReceiptBinding(miner_hotkey=request.miner_hotkey, prompt_idx=request.prompt_idx,
        window_start=request.window_start, merkle_root=request.merkle_root, checkpoint_hash=request.checkpoint_hash,
        environment="openmathinstruct", payload_bytes=len(raw), drand_round=request.drand_round,
        protocol_version=request.protocol_version, nonce=request.nonce)
    return parse_and_validate_submission(raw, binding, context, time.monotonic() + 5), context


HALF = [1.0] * (M_ROLLOUTS // 2) + [0.0] * (M_ROLLOUTS - M_ROLLOUTS // 2)
BINARY = (0.0, 1.0)


# ---- O1(a): the rollout length is bounded at admission on the service path (every lane) -------------------
# The schema already ties completion_length to the largest per-environment cap; the environment's own bound can
# be smaller, which is what a long-completion payload would exploit. Shrink it to make the group oversize.


def test_service_length_valid_episode_branch_uses_the_episode_bound_not_the_completion_bound(monkeypatch):
    from reliquary import constants
    from reliquary.validator import admission
    from reliquary.validator.admission import service_length_valid
    monkeypatch.setattr(admission, "episode_limits_for_environment", lambda environment: (4, 10, 1000))
    monkeypatch.setitem(constants.MAX_NEW_TOKENS_PROTOCOL_CAP_BY_ENV, OMI, 1)
    meta = {"prompt_length": 2, "episode": {"turns": []}, "completion_length": 8}
    assert service_length_valid(list(range(10)), meta, OMI)          # 10 tokens fit the episode bound (the cap of 1 is not used)
    assert not service_length_valid(list(range(11)), meta, OMI)
    monkeypatch.setattr(admission, "episode_limits_for_environment", lambda environment: None)
    assert not service_length_valid(list(range(10)), meta, OMI)       # no episode profile: falls back to the completion bound


def test_service_length_valid_missing_prompt_length_is_zero_and_a_bad_one_is_refused(monkeypatch):
    from reliquary import constants
    from reliquary.validator.admission import service_length_valid
    monkeypatch.setitem(constants.MAX_NEW_TOKENS_PROTOCOL_CAP_BY_ENV, OMI, 5)
    assert service_length_valid([1, 2, 3, 4, 5], {}, OMI)            # prompt_length defaults to 0: 5 completion tokens
    assert not service_length_valid([1, 2, 3, 4, 5, 6], {}, OMI)
    for bad in (-1, 6, "x", None, [1], 10 ** 400):
        assert not service_length_valid([1, 2, 3, 4, 5], {"prompt_length": bad}, OMI), bad


def test_service_length_valid_completion_length_claim_is_parsed_strictly(monkeypatch):
    from reliquary import constants
    from reliquary.validator.admission import service_length_valid
    monkeypatch.setitem(constants.MAX_NEW_TOKENS_PROTOCOL_CAP_BY_ENV, OMI, 5)
    tokens = [1, 2, 3, 4, 5]
    assert service_length_valid(tokens, {"prompt_length": 0, "completion_length": "4"}, OMI)   # a numeric string is read as a number
    assert not service_length_valid(tokens, {"prompt_length": 0, "completion_length": "6"}, OMI)
    for bad in ("abc", None, [3], {"a": 1}, 10 ** 400):
        assert not service_length_valid(tokens, {"prompt_length": 0, "completion_length": bad}, OMI), bad


# ---------------------------------------------------------------- R31 amended (F1): the classification pass
