from unittest.mock import MagicMock

import torch
from reliquary.validator import verifier


def test_proof_result_has_seed_fields():
    p = verifier.ProofResult(all_passed=True, passed=0, checked=0, has_sparse_outputs=False)
    assert p.seed_n_stochastic == 0 and p.seed_n_match == 0
    assert p.seed_n_positions == 0
    assert p.seed_n_hard_mismatch == 0
    assert p.seed_max_cdf_miss == 0.0
    assert p.seed_first_hard_mismatch_offset is None


# ══════════════════════════════════════════════════════════════════════
# Integration coverage for the seed_u_values WIRING inside
# verify_commitment_proofs itself: the offset-skip filter
# (`t - prompt_length < len(seed_u_values)`), the `logits_gpu[pos_tensor]`
# gather, and the `seed_tokens`/`seed_u` construction. The two unit tests
# above only exercise the extracted `_gpu_seed_consistency` helper and the
# ProofResult defaults -- neither drives seed_u_values through the real
# function, so an off-by-one in that wiring would go undetected.
# ══════════════════════════════════════════════════════════════════════

_HIDDEN_DIM = 128
_VOCAB_SIZE = 4
_RANDOMNESS = "aa" * 32
_PROMPT_LENGTH = 2
_COMPLETION_LENGTH = 4
_SEQ_LEN = _PROMPT_LENGTH + _COMPLETION_LENGTH


def _make_mock_model():
    param = torch.zeros(1)
    model = MagicMock()
    model.parameters.return_value = iter([param])
    return model
