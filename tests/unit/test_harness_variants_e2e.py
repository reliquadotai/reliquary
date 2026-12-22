"""Surface variants end to end: the miner's own loop plays a variant against reliquary-sandbox's
real gateway (FakeBoxes), the gateway only ever sees canonical tools, and the validator's signed
parse admits the episode under that variant's renderer and refuses it under any other."""

from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("renderers")
pytest.importorskip("reliquary_sandbox_service.episodes.testing")

from reliquary_harness.spec import BASH_SURFACE_V1  # noqa: E402

from reliquary.corpus.signed_parse import parse_signed_trajectory, signed_records  # noqa: E402
from reliquary.environment.agentic_swe import load_turn_renderer  # noqa: E402
from tests.unit import harness_episode_parity as parity  # noqa: E402
from tests.unit.harness_tokenizers import TOKENIZERS  # noqa: E402

pytestmark = pytest.mark.skipif(not TOKENIZERS, reason="set RELIQUARY_QWEN38_TOKENIZER")
EXIT_CODES = dataclasses.replace(BASH_SURFACE_V1, version="test-exit-codes",
                                 variants={"axes": [{"name": "observation", "values": ["plain", "exit-code"]}]})


def _directory() -> str:
    return next(iter(TOKENIZERS.values()))


def _script(spec, variant):
    names = spec.surface_names(_renderer(spec, variant).variant.values)
    return [
        parity._turn("Write it and look.", parity._call(names["bash"], command="write /work/answer.txt 42"),
                     parity._call(names["bash"], command="cat /missing")),
        parity._turn("Fix the text.", parity._call(names["edit"], path="/work/answer.txt", old_str="42", new_str="42")),
        parity._turn("Done.", content="Written."),
    ]


def _renderer(spec, variant):
    return load_turn_renderer(_directory(), ("bash", "edit"), spec=spec, variant=variant)


def _trajectory(engine):
    prompt = engine.requests[0]["token_ids"]
    full = engine.requests[-1]["token_ids"] + engine.completions[-1]
    spans = []
    for request, completion in zip(engine.requests, engine.completions):
        start = len(request["token_ids"]) - len(prompt)
        spans.append((start, start + len(completion)))
    return prompt, full[len(prompt):], spans


def _parse(renderer, result, engine):
    prompt, tokens, spans = _trajectory(engine)
    found = signed_records(result.transcript)
    return parse_signed_trajectory(renderer, prompt_ids=prompt, tokens=tokens, spans=spans,
                                   stop=result.trace.stop_condition, max_turns=6, calls=found.calls,
                                   offered=found.tools, final=found.final)
