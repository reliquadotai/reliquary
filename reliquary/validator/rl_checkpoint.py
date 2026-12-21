"""`GET /rl/checkpoint`: the trainer's checkpoint index, signed with the
validator hotkey, plus short-lived presigned GET URLs into the private
``reliquary-public`` bucket (docs/rl-async-design.md §4.8).

The index is reread from the bucket at most every ``refresh_seconds`` and signed
once per distinct index. URLs are presigned per answer (a local HMAC, no call to
R2) and are not covered by the signature: what a miner downloads is checked
against the per-object SHA-256 in the signed index.
"""

from __future__ import annotations

import logging
from typing import Any, Callable


logger = logging.getLogger(__name__)

PRESIGN_TTL_SECONDS = 900
REFRESH_SECONDS = 5.0


UPLOAD_TTL_SECONDS = 3600


def presigner(client: Any, bucket: str, ttl: int = PRESIGN_TTL_SECONDS,
              operation: str = "get_object") -> Callable[[str], str]:
    def presign(key: str) -> str:
        return client.generate_presigned_url(
            operation, Params={"Bucket": bucket, "Key": key}, ExpiresIn=int(ttl))
    return presign
