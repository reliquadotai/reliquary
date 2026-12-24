"""HTTP client used by miners to push GRPO submissions to the validator.

V1 assumption: a single validator. Discovery returns the first axon advertised
by a hotkey holding `validator_permit`. Multi-validator routing is intentionally
out of scope here — see the GRPO refactor plan.
"""

from __future__ import annotations

import logging
from typing import Any


from reliquary.constants import VALIDATOR_HTTP_PORT

logger = logging.getLogger(__name__)

# Retry configuration: 3 attempts, exponential backoff 1s / 2s / 4s.
_RETRY_DELAYS = (1.0, 2.0, 4.0)
# Default timeout is generous: the validator may need several seconds to verify
# a submission even in the async-queue path (the queue can back up under load).
# Miners running against slow links (Targon port-forward etc.) benefit further.
_DEFAULT_TIMEOUT = 60.0
_CONTROL_TIMEOUT = 3.0
_OPTIONAL_TIMEOUT = 2.0
_CONTROL_RETRY_DELAYS = (0.2, 0.5, 1.0)
_PRECOMMIT_HEADER = "X-Reliquary-Precommit"
_DRAND_BOUNDARY_SAFETY_SECONDS = 1.0
_DRAND_BOUNDARY_SETTLE_SECONDS = 0.05


class NoValidatorFoundError(RuntimeError):
    """No metagraph entry advertises a usable validator endpoint."""


def discover_validator(metagraph: Any, port: int = VALIDATOR_HTTP_PORT) -> tuple[str, str | None]:
    """The HTTP URL and the hotkey of the first validator advertised on the metagraph.

    Picks the first uid with validator_permit=True and an axon IP that isn't
    the unset placeholder. Multi-validator coordination is out of scope; this
    deliberately picks ONE validator. The hotkey is ``metagraph.hotkeys[uid]``
    (None when the metagraph carries none).
    """
    permits = getattr(metagraph, "validator_permit", None)
    axons = getattr(metagraph, "axons", None)
    if permits is None or axons is None:
        raise NoValidatorFoundError(
            "metagraph missing validator_permit or axons attributes"
        )
    hotkeys = list(getattr(metagraph, "hotkeys", None) or ())
    for uid, (permit, axon) in enumerate(zip(permits, axons)):
        if not permit:
            continue
        ip = getattr(axon, "ip", None)
        if not ip or ip in ("0.0.0.0", ""):
            continue
        # Use the validator's own port if it's set; fall back to the protocol default.
        axon_port = getattr(axon, "port", None) or port
        hotkey = hotkeys[uid] if uid < len(hotkeys) else getattr(axon, "hotkey", None)
        return f"http://{ip}:{axon_port}", hotkey
    raise NoValidatorFoundError("no validator with permit and routable axon")
