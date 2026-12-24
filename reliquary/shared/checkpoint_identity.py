"""Canonical validation for publicly addressable checkpoints."""

from __future__ import annotations

import re


_IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")


def require_checkpoint_number(
    value: object,
    *,
    field: str = "checkpoint number",
) -> int:
    """Return a canonical non-negative checkpoint number."""

    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def is_immutable_checkpoint_revision(value: object) -> bool:
    """Return whether *value* is a full lowercase Git/HF commit OID."""

    return isinstance(value, str) and _IMMUTABLE_REVISION.fullmatch(value) is not None


def require_immutable_checkpoint_revision(
    value: object,
    *,
    field: str = "checkpoint revision",
) -> str:
    """Return a validated immutable revision or raise ``ValueError``."""

    if not is_immutable_checkpoint_revision(value):
        raise ValueError(f"{field} must be a lowercase 40-character commit OID")
    return value
