"""Qwen4 chat renderer for the tinker cookbook (text-only system, user and assistant turns).

Token ids follow Qwen4's official encoder (``encoding_qwen4.py`` at ``REVISION``), not its Jinja template:
the encoder tokenizes each protocol segment on its own and message text with control tokens disabled, so a
``<think>`` typed by a user stays text. The compat template renders the same string, but tokenizing that
string gives other ids in those cases.

Layout, effort ``high`` (the encoder's default; thinking off is effort ``off``)::

    <|im_start|>system\\nReasoning effort is set to high.<|im_end|>
    \\n<|im_start|>user\\n{text}<|im_end|>
    \\n<|im_start|>assistant\\n<think>{reasoning}</think>{content}<|im_end|>
    \\n<|im_start|>assistant\\n<think>                  (generation prompt; ``<think></think>`` when off)
"""
from __future__ import annotations

import functools
from typing import Any

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
THINKING = "reliquary_qwen4"
NO_THINKING = "reliquary_qwen4_disable_thinking"

IM_START, IM_END, THINK_O, THINK_C = "<|im_start|>", "<|im_end|>", "<think>", "</think>"
EFFORTS = ("xhigh", "high", "low")


def load_tokenizer(*, local_files_only: bool = False):
    """The compat tokenizer at ``REVISION``: same BPE as the official one, no remote code."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    root = snapshot_download(MODEL, revision=REVISION, allow_patterns=["tokenizer-compat/*"],
                             local_files_only=local_files_only)
    return AutoTokenizer.from_pretrained(f"{root}/tokenizer-compat")


def _segment(tokenizer: Any, text: str, special: bool) -> list[int]:
    """One encoder segment: control tokens recognized only when ``special``."""
    if not text:
        return []
    if hasattr(tokenizer, "tokenize_segment"):          # the official Qwen4Tokenizer
        return list(tokenizer.tokenize_segment(text, allow_special=special))
    # split_special_tokens toggles state shared by the tokenizer: not thread-safe.
    return list(tokenizer.encode(text, add_special_tokens=False, split_special_tokens=not special))


def _renderer_classes():
    import tinker
    from tinker_cookbook.renderers.base import (
        Message,
        ParseTermination,
        RenderContext,
        RenderedMessage,
        Renderer,
        TextPart,
        ThinkingPart,
    )

    def text_and_reasoning(message: Message) -> tuple[str, str]:
        content = message.get("content")
        if isinstance(content, str):
            return content, ""
        text, reasoning = [], []
        for part in content or []:
            if part["type"] == "text":
                text.append(part["text"])
            elif part["type"] == "thinking":
                reasoning.append(part["thinking"])
            else:
                raise NotImplementedError(f"Qwen4 renderer: {part['type']} content is not supported")
        return "".join(text), "".join(reasoning)

    class Qwen4Renderer(Renderer):
        """Qwen4 with thinking on (effort ``high`` unless given)."""

        def __init__(self, tokenizer: Any, image_processor: Any = None, reasoning_effort: str = "high"):
            super().__init__(tokenizer)
            effort = "off" if self.disables_thinking else reasoning_effort
            if not self.disables_thinking and effort not in EFFORTS:
                raise ValueError(f"reasoning effort {effort!r}: one of {EFFORTS}")
            self.reasoning_effort = effort

        def _sp(self, text: str) -> list[int]:
            return _segment(self.tokenizer, text, True)

        def _dt(self, text: str) -> list[int]:
            return _segment(self.tokenizer, text, False)

        @property
        def _bos_tokens(self) -> list[int]:
            # The encoder's effort turn, first in every conversation.
            return (self._sp(f"{IM_START}system\n") + self._dt(f"Reasoning effort is set to {self.reasoning_effort}.")
                    + self._sp(IM_END))

        @property
        def _end_message_token(self) -> int:
            (token,) = self._sp(IM_END)
            return token

        def get_stop_sequences(self) -> list[int]:
            return [self._end_message_token]

        def _check(self, messages: list[Message]) -> None:
            for m in messages:
                if m["role"] not in ("system", "user", "assistant"):
                    raise NotImplementedError(f"Qwen4 renderer: role {m['role']!r} is not supported")
                if m.get("tool_calls") or m.get("unparsed_tool_calls"):
                    raise NotImplementedError("Qwen4 renderer: tool calls are not supported")

        def build_generation_prompt(self, messages: list[Message], *args: Any, **kwargs: Any):  # type: ignore[override]
            self._check(messages)
            return super().build_generation_prompt(messages, *args, **kwargs)

        def build_supervised_example(self, messages: list[Message], *args: Any, **kwargs: Any):  # type: ignore[override]
            self._check(messages)
            return super().build_supervised_example(messages, *args, **kwargs)

        def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
            role = message["role"]
            header = self._sp("\n") + self._sp(f"{IM_START}{role}\n")
            text, reasoning = text_and_reasoning(message)
            if role != "assistant":
                output = self._dt(text) + self._sp(IM_END)
                return RenderedMessage(header=tinker.EncodedTextChunk(tokens=header),
                                       output=[tinker.EncodedTextChunk(tokens=output)])
            reasoning, text = reasoning.strip(), text.strip()
            header += self._sp(THINK_O)
            if self.disables_thinking and not reasoning:
                header += self._sp(THINK_C)               # prefilled with the prompt, carries no loss
                output = []
            else:
                output = self._dt(reasoning) + self._sp(THINK_C)
            output += self._dt(text) + self._sp(IM_END)
            return RenderedMessage(header=tinker.EncodedTextChunk(tokens=header),
                                   output=[tinker.EncodedTextChunk(tokens=output)])

        def _get_generation_suffix(self, role: str, ctx: RenderContext) -> list[int]:
            suffix = self._sp("\n") + self._sp(f"{IM_START}{role}\n") + self._sp(THINK_O)
            return suffix + self._sp(THINK_C) if self.disables_thinking else suffix

        def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
            """Sampled tokens after the prompt: ``reasoning</think>content<|im_end|>`` (``content<|im_end|>``
            when off). No end token: truncated, MALFORMED. An unclosed think block is MALFORMED too."""
            end = self._end_message_token
            (think_c,) = self._sp(THINK_C)
            ids = list(response)
            if ids.count(end) > 1:                       # the sampler ran past the stop sequence
                return Message(role="assistant", content=self.tokenizer.decode(ids)), ParseTermination.MALFORMED
            terminated = end in ids
            if terminated:
                ids = ids[: ids.index(end)]
            if think_c in ids:
                cut = ids.index(think_c)
                reasoning, text = self.tokenizer.decode(ids[:cut]), self.tokenizer.decode(ids[cut + 1:])
                message = Message(role="assistant", content=[ThinkingPart(type="thinking", thinking=reasoning),
                                                             TextPart(type="text", text=text)])
            elif self.disables_thinking or not terminated:
                message = Message(role="assistant", content=self.tokenizer.decode(ids))
            else:
                message = Message(role="assistant", content=[ThinkingPart(type="thinking",
                                                                          thinking=self.tokenizer.decode(ids))])
                return message, ParseTermination.MALFORMED
            return message, ParseTermination.STOP_SEQUENCE if terminated else ParseTermination.MALFORMED

    class Qwen4DisableThinkingRenderer(Qwen4Renderer):
        """Qwen4 with thinking off (effort ``off``): the prompt ends in ``<think></think>``."""

        disables_thinking = True

    return Qwen4Renderer, Qwen4DisableThinkingRenderer


@functools.cache
def renderer_classes():
    """(thinking, no-thinking) renderer classes, built on first use (the cookbook is imported lazily)."""
    return _renderer_classes()


def register() -> None:
    """Register the two renderer names and Qwen4's tokenizer with the cookbook. Idempotent."""
    from tinker_cookbook import renderers, tokenizer_utils

    thinking, no_thinking = renderer_classes()
    renderers.register_renderer(THINKING, lambda tokenizer, image_processor=None: thinking(tokenizer))
    renderers.register_renderer(NO_THINKING, lambda tokenizer, image_processor=None: no_thinking(tokenizer))
    tokenizer_utils.register_tokenizer(MODEL, _cached_tokenizer)


@functools.cache
def _cached_tokenizer():
    return load_tokenizer()
