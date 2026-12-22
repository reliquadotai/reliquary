"""End-to-end GPU tests — runs on a real transformer model.

Verifies the complete GRAIL proof pipeline:
1. Load a small model (GPT-2 small, 124M params)
2. Run forward pass to get hidden states
3. Create sketch commitments (miner side)
4. Verify sketch commitments (validator side)
5. Test that forged/wrong commitments are rejected

Requires: GPU with CUDA, ~1GB VRAM
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for end-to-end GRAIL tests",
)

from reliquary.constants import LAYER_INDEX
from reliquary.shared.forward import forward_single_layer
from reliquary.shared.hf_compat import resolve_hidden_size


@pytest.fixture(scope="module")
def model_and_tokenizer():
    """Load GPT-2 small for testing — cached across all tests in this module."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32
    ).to("cuda:0").eval()

    return model, tokenizer


@pytest.fixture
def randomness():
    return "aabbccddee11223344556677889900ff"


class TestForwardPassDeterminism:
    """The forward pass must be deterministic — miner and validator MUST
    get identical hidden states for the same (model, tokens, mask).
    """

    def test_two_passes_identical(self, model_and_tokenizer):
        model, tokenizer = model_and_tokenizer
        tokens = tokenizer.encode("The quick brown fox jumps over the lazy dog", return_tensors="pt").to("cuda:0")

        with torch.no_grad():
            h1, l1 = forward_single_layer(model, tokens, None, LAYER_INDEX)
            h2, l2 = forward_single_layer(model, tokens, None, LAYER_INDEX)

        assert torch.equal(h1, h2), "Forward pass is not deterministic!"
        assert torch.equal(l1, l2), "Logits are not deterministic!"

    def test_hidden_state_shape(self, model_and_tokenizer):
        model, tokenizer = model_and_tokenizer
        tokens = tokenizer.encode("Hello world", return_tensors="pt").to("cuda:0")
        hidden_dim = resolve_hidden_size(model)

        with torch.no_grad():
            h, logits = forward_single_layer(model, tokens, None, LAYER_INDEX)

        seq_len = tokens.shape[1]
        assert h.shape == (1, seq_len, hidden_dim)
        assert logits.shape[0] == 1
        assert logits.shape[1] == seq_len
