"""Versioned JSON boundary between the corpus control and a remote audit executor.

A lease carries what the auditor feeds the model (token ids, the prompt length
and the committed proofs); a result carries, per item, the chunk comparisons
``score_sequences`` computes. The pass/fail decision never crosses: the control
applies the proof's thresholds itself.

v3 (a forced-draw job's samples, ``corpus.draw_audit``): an item carries no proof
but its public draw context (``draw``), single-turn or with spans; its score
carries the draw's diagnostics, which the control's judge reads.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from reliquary.protocol.toploc_wire import MAX_PROOF_B64_CHARS

AUDIT_PROTOCOL = "reliquary.corpus-audit/v1"
# Agentic trajectories: items carry their assistant spans (spec §5 N4).
AUDIT_PROTOCOL_V2 = "reliquary.corpus-audit/v2"
# Forced-draw samples: items carry their draw, scores its diagnostics.
AUDIT_PROTOCOL_V3 = "reliquary.corpus-audit/v3"
# Greedy forced-draw samples (a warp keeping one token, top_k 1): v3, their misses scored on the logits alone
# (``forced_sampling._greedy``). An executor that predates it scores them with the noise: it never claims them.
AUDIT_PROTOCOL_V4 = "reliquary.corpus-audit/v4"
PROTOCOLS = (AUDIT_PROTOCOL, AUDIT_PROTOCOL_V2, AUDIT_PROTOCOL_V3, AUDIT_PROTOCOL_V4)
DRAW_PROTOCOLS = (AUDIT_PROTOCOL_V3, AUDIT_PROTOCOL_V4)
# Not a lease protocol: a claim's tag that the executor scores items with span draws (an episode's turns). An
# executor without it is never leased one.
AUDIT_SPAN_DRAWS = "reliquary.corpus-audit/span-draws"
# A claim's tag that the executor holds the checkpoint's vision tower: it scores items whose prompts show images. An
# executor without it is never leased one.
AUDIT_IMAGES = "reliquary.corpus-audit/images"
MAX_ITEM_IMAGES = 64
MAX_IMAGE_URI_CHARS = 16 << 20
ProtocolName = Literal["reliquary.corpus-audit/v1", "reliquary.corpus-audit/v2", "reliquary.corpus-audit/v3",
                       "reliquary.corpus-audit/v4"]
ClaimTag = Literal["reliquary.corpus-audit/v1", "reliquary.corpus-audit/v2", "reliquary.corpus-audit/v3",
                   "reliquary.corpus-audit/v4", "reliquary.corpus-audit/span-draws",
                   "reliquary.corpus-audit/images"]
# An agentic item's assistant spans, one per turn: as many as the longest trajectory admission takes (a signed
# episode, ``protocol.submission.MAX_SIGNED_EPISODE_TURNS``; a test pins the bound to every turn cap). Below it, an
# admitted trajectory fits no lease: every executor refuses it, loses the lease and is quarantined.
MAX_ITEM_SPANS = 256
# Bounds of one lease: what keeps a request and a response a few megabytes.
MAX_LEASE_ITEMS = 64
MAX_LEASE_TOKENS = 262_144
MAX_SEQUENCE_TOKENS = 65_536
# A drawn (v3) long-context sample: its prompt (``JobSpec.max_prompt_tokens``) and its completion, alone in a lease.
MAX_DRAWN_SEQUENCE_TOKENS = MAX_LEASE_TOKENS
MAX_ITEM_PROOFS = 4096

ITEM_OK = "ok"
ITEM_ERROR = "error"
ITEM_STATUSES = ("ok", "proof_undecodable", "bad_proof_shape", "error")

ExecutorId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")]
LeaseId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Proof = Annotated[str, Field(max_length=MAX_PROOF_B64_CHARS)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# A job's compute dtype (``corpus.job.DTYPES``): its rows are scored with the model in it, and nothing else.
DtypeName = Literal["bfloat16", "float16"]


class ClaimRequest(_Strict):
    executor_id: ExecutorId
    model_id: str = Field(min_length=1, max_length=256)
    model_revision: str = Field(min_length=1, max_length=256)
    # What the executor can score; an executor that predates v2 sends none.
    protocols: list[ClaimTag] = Field(
        default_factory=lambda: [AUDIT_PROTOCOL], min_length=1, max_length=5)
    # The dtypes whose weights it holds now; absent (an older executor, or bfloat16 alone): bfloat16.
    dtypes: list[DtypeName] | None = Field(default=None, min_length=1, max_length=2)


class HeartbeatRequest(_Strict):
    executor_id: ExecutorId
    detail: dict[str, int | float | str | bool] | None = Field(default=None, max_length=32)
    # The leases the executor holds right now (grade executors). Absent (an
    # older executor, an audit one): the control takes nothing back on it.
    held_leases: list[LeaseId] | None = Field(default=None, max_length=256)


class AuditItem(_Strict):
    tokens: list[Annotated[int, Field(ge=0)]] = Field(min_length=2, max_length=MAX_DRAWN_SEQUENCE_TOKENS)
    prompt_len: int = Field(ge=1)
    proofs: list[Proof] = Field(max_length=MAX_ITEM_PROOFS)
    # v2: assistant spans in `tokens` coordinates; `proofs` are their lists concatenated.
    spans: list[tuple[int, int]] | None = Field(default=None, max_length=MAX_ITEM_SPANS)
    # v3: the sample's public draw context (``corpus.draw_audit.DrawSpec`` wire); no proofs then.
    draw: dict | None = None
    # A base market's items: the sequence's adapter ``{sha256, url}``, its revealed routing on a replay base
    # (``moe.routing.encode_routing``), and ``load_test`` for an adapter to try (attach and one forward, unscored).
    adapter: dict | None = None
    routing: str | None = Field(default=None, max_length=1 << 26)
    load_test: bool | None = None
    # An episode's turns: one ``DrawSpec`` wire per span (each turn's own draw offset); ``draw`` is the first's.
    span_draws: list[dict] | None = Field(default=None, max_length=MAX_ITEM_SPANS)
    # The images its prompt shows (data URIs, prompt order), one run of the checkpoint's image placeholder each.
    images: list[Annotated[str, Field(max_length=MAX_IMAGE_URI_CHARS, pattern=r"^data:image/")]] | None = Field(
        default=None, min_length=1, max_length=MAX_ITEM_IMAGES)

    @model_serializer(mode="wrap")
    def _without_null_images(self, handler):
        # An executor from before images forbids the field: an item without images never carries it.
        data = handler(self)
        if data.get("images") is None:
            data.pop("images", None)
        return data

    @field_validator("adapter")
    @classmethod
    def _adapter(cls, adapter):
        if adapter is not None:
            sha, url = adapter.get("sha256"), adapter.get("url")
            if set(adapter) != {"sha256", "url"} or not isinstance(sha, str) or len(sha) != 64 \
                    or not isinstance(url, str) or not url:
                raise ValueError("an item's adapter is {sha256: 64 hex, url}")
        return adapter

    @field_validator("draw")
    @classmethod
    def _draw_spec(cls, draw):
        if draw is not None:
            from reliquary.corpus.draw_audit import DrawSpec

            DrawSpec.from_wire(draw)
        return draw

    @field_validator("span_draws")
    @classmethod
    def _span_draw_specs(cls, draws):
        if draws is not None:
            from reliquary.corpus.draw_audit import DrawSpec

            for draw in draws:
                DrawSpec.from_wire(draw)
        return draws

    @model_validator(mode="after")
    def _spans_fit(self) -> "AuditItem":
        if self.span_draws is not None and (self.draw is None or self.spans is None
                                            or len(self.span_draws) != len(self.spans)):
            raise ValueError("span draws need a drawn item with as many spans")
        if self.draw is not None and self.proofs:
            raise ValueError("a drawn item carries no proofs: the draw is its check")
        if self.draw is None and len(self.tokens) > MAX_SEQUENCE_TOKENS:
            raise ValueError(f"a proven item holds at most {MAX_SEQUENCE_TOKENS} tokens")
        if self.spans is not None:
            edge = self.prompt_len
            for start, end in self.spans:
                if not (edge <= start < end <= len(self.tokens)):
                    raise ValueError("spans must be ordered, disjoint, after the prompt and inside tokens")
                edge = end
        return self


class AuditLease(_Strict):
    protocol: ProtocolName = AUDIT_PROTOCOL
    lease_id: LeaseId
    model_id: str
    model_revision: str
    chunk_tokens: int = Field(gt=0)
    topk: int = Field(gt=0)
    expires_at: float
    items: list[AuditItem] = Field(min_length=1, max_length=MAX_LEASE_ITEMS)
    min_chunk_tokens: int | None = Field(default=None, gt=0)
    # The dtype its items are scored in (their job's); absent: bfloat16. Only an executor that claimed it gets one.
    dtype: DtypeName | None = None

    @model_validator(mode="after")
    def _v2_iff_spans(self) -> "AuditLease":
        drawn = [item.draw is not None for item in self.items]
        if any(drawn) or self.protocol in DRAW_PROTOCOLS:
            if not all(drawn) or self.protocol not in DRAW_PROTOCOLS or self.min_chunk_tokens is not None:
                raise ValueError("a v3 or v4 lease's items all carry a draw, and only such a lease's do")
            if any(draw_protocol(item.draw) != self.protocol for item in self.items):
                raise ValueError("a greedy draw (top_k 1) goes in a v4 lease, any other draw in a v3 one")
            return self
        spanned = any(item.spans is not None for item in self.items)
        if spanned != (self.protocol == AUDIT_PROTOCOL_V2) or spanned != (self.min_chunk_tokens is not None):
            raise ValueError("a v2 lease carries spans and min_chunk_tokens, a v1 lease neither")
        return self


def draw_protocol(draw: dict) -> str:
    """The lease protocol of a drawn item (its ``DrawSpec`` wire): v4 for a greedy warp (top_k 1), else v3."""
    warp = (draw or {}).get("warp") or {}
    return AUDIT_PROTOCOL_V4 if warp.get("top_k") == 1 else AUDIT_PROTOCOL_V3


class RoutingStats(_Strict):
    """A replayed sequence's router statistic: cells over the inversion bound, of all its cells."""
    cells_over: int = Field(ge=0)
    cells: int = Field(ge=0)


class ItemScore(_Strict):
    status: Literal["ok", "proof_undecodable", "bad_proof_shape", "error"]
    # Per chunk: exp_mismatches, mant_err_mean, mant_err_median.
    chunks: list[tuple[Annotated[int, Field(ge=0)], float, float]] = Field(
        default_factory=list, max_length=MAX_ITEM_PROOFS)
    detail: str | None = Field(default=None, max_length=512)
    # v3: the item's draw diagnostics (``corpus.draw_audit.diagnostics_to_wire``).
    draw: dict | None = None
    # A replay base's item: the router statistic of its replayed forward.
    routing: RoutingStats | None = None
    # An item with span draws: each span's diagnostics and, on a replay base, its router statistic, in span order.
    span_draws: list[dict] | None = Field(default=None, max_length=MAX_ITEM_SPANS)
    span_routing: list[RoutingStats] | None = Field(default=None, max_length=MAX_ITEM_SPANS)

    @field_validator("draw")
    @classmethod
    def _diagnostics(cls, draw):
        if draw is not None:
            from reliquary.corpus.draw_audit import diagnostics_from_wire

            diagnostics_from_wire(draw)
        return draw

    @field_validator("span_draws")
    @classmethod
    def _span_diagnostics(cls, draws):
        if draws is not None:
            from reliquary.corpus.draw_audit import diagnostics_from_wire

            for draw in draws:
                diagnostics_from_wire(draw)
        return draws

    @field_validator("chunks")
    @classmethod
    def _finite(cls, chunks):
        for _, mean, median in chunks:
            if not (math.isfinite(mean) and math.isfinite(median)) or mean < 0 or median < 0:
                raise ValueError("chunk measures must be finite and non-negative")
        return chunks


class AuditResult(_Strict):
    scores: list[ItemScore] = Field(min_length=1, max_length=MAX_LEASE_ITEMS)


__all__ = [
    "AUDIT_IMAGES",
    "AUDIT_SPAN_DRAWS",
    "AUDIT_PROTOCOL",
    "AUDIT_PROTOCOL_V2",
    "AUDIT_PROTOCOL_V3",
    "AUDIT_PROTOCOL_V4",
    "DRAW_PROTOCOLS",
    "draw_protocol",
    "PROTOCOLS",
    "MAX_ITEM_SPANS",
    "AuditItem",
    "AuditLease",
    "AuditResult",
    "ClaimRequest",
    "DtypeName",
    "HeartbeatRequest",
    "ITEM_ERROR",
    "ITEM_OK",
    "ITEM_STATUSES",
    "ItemScore",
    "MAX_LEASE_ITEMS",
    "MAX_LEASE_TOKENS",
]
