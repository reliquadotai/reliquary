"""The formula fallback of an unmeasured checkpoint's token weight (design 2026-11-29 section 8, ruling R33).

Admin side only. The weight setter and the settlers read the published table (``shared.token_weights``) and
never this module, so nothing in consensus reads the Hub. The admin writes a fallback when an order is created
(``admin.service``); an operator writes one with ``reliquary token-weights set-fallback``.

Nothing the uploader writes as a number is trusted:
- only a known dense class (``architectures[0]`` in ``DENSE_CLASSES``) gets a fallback, whose active parameters
  are all its parameters;
- that count is the sum of the tensor shapes in the safetensors headers (``get_safetensors_metadata``), never a
  config field or the index's ``total_size``;
- the weight is that count / 27e9, rounded to 0.05, capped at 1.0.
A MoE, wrapper or unknown class gets no weight: it is listed ``needs_measure`` until the bench measures it, and
its tokens do not count meanwhile.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from reliquary.shared.token_weights import (
    FALLBACK_CAP,
    REFERENCE_ACTIVE_PARAMETERS,
    round_weight,
    split_checkpoint,
)

ConfigReader = Callable[[str, str], Mapping[str, Any]]
# (repo, revision) -> parameters in the safetensors headers, summed over every dtype.
ParameterCounter = Callable[[str, str], int]

# Dense text classes: every parameter runs for every token.
DENSE_CLASSES = frozenset({
    "Qwen3ForCausalLM", "Qwen3_5ForCausalLM", "Qwen2ForCausalLM", "LlamaForCausalLM", "MistralForCausalLM",
    "Gemma2ForCausalLM", "Gemma3ForCausalLM", "Phi3ForCausalLM", "Olmo2ForCausalLM",
})


@dataclass(frozen=True)
class Fallback:
    # None: no fallback for this class; the checkpoint needs a measure.
    weight: float | None
    architecture: str | None
    parameters: int | None = None

    @property
    def needs_measure(self) -> bool:
        return self.weight is None


def estimate_fallback(checkpoint: str, *, read_config: ConfigReader,
                      count_parameters: ParameterCounter) -> Fallback:
    """``checkpoint``'s fallback: for a dense class, its header parameter count / 27e9, rounded, capped at 1.0;
    for any other class, none (``needs_measure``). Raises when a read fails, so nothing is written (R28)."""
    repo, revision = split_checkpoint(checkpoint)
    names = read_config(repo, revision).get("architectures")
    architecture = names[0] if isinstance(names, list) and names and isinstance(names[0], str) else None
    if architecture not in DENSE_CLASSES:
        return Fallback(weight=None, architecture=architecture)
    parameters = count_parameters(repo, revision)
    if isinstance(parameters, bool) or not isinstance(parameters, int) or parameters <= 0:
        raise ValueError(f"{checkpoint}: no parameter count in its safetensors headers ({parameters!r})")
    weight = min(FALLBACK_CAP, round_weight(parameters / REFERENCE_ACTIVE_PARAMETERS))
    return Fallback(weight=weight, architecture=architecture, parameters=parameters)


def hub_config(repo: str, revision: str) -> Mapping[str, Any]:
    """A checkpoint's ``config.json`` at its pinned revision, from the Hub (cached locally by huggingface_hub)."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "config.json", revision=revision), encoding="utf-8") as handle:
        return json.load(handle)


def hub_parameter_count(repo: str, revision: str) -> int:
    """The parameters of the checkpoint's tensors, from their safetensors headers, summed over every dtype."""
    from huggingface_hub import HfApi

    metadata = HfApi().get_safetensors_metadata(repo, revision=revision)
    return int(sum(int(n) for n in metadata.parameter_count.values()))


def hub_estimate(read_config: ConfigReader | None = None,
                 count_parameters: ParameterCounter | None = None) -> Callable[[str], Fallback]:
    """The estimate the admin and the CLI write, reading the Hub unless readers are given."""
    def estimate(checkpoint: str) -> Fallback:
        return estimate_fallback(checkpoint, read_config=read_config or hub_config,
                                 count_parameters=count_parameters or hub_parameter_count)
    return estimate


__all__ = ["DENSE_CLASSES", "Fallback", "estimate_fallback", "hub_config", "hub_estimate", "hub_parameter_count"]
