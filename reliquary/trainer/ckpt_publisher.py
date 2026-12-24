"""Publish one checkpoint per optimizer step as lossless sparse deltas.

docs/rl-async-design.md §4.8. Per step the publisher writes to the
``reliquary-public`` bucket:

- the delta from the previous step (bf16 positions whose bits changed);
- a cumulative delta to this step from each running base (the last anchor and
  every ``cumulative_stride``-th step, at most ``max_cumulative_bases``), for
  miners that lag; a base whose cumulative grows past ``max_cumulative_bytes``
  is dropped, and those miners take the anchor;
- every ``anchor_interval`` steps (and on the first publication) a full anchor
  as safetensors shards, with the model's non-weight files (``model_dir``: HF
  config, generation config, tokenizer, chat template) so a miner can load it
  from the bucket alone;
- ``index.json`` last, so a reader never sees an entry whose object is missing.
  Pruned objects leave the index first and are deleted ``prune_grace_s`` later
  (the validator's presigned URL lifetime): a miner that just fetched the old
  index can still download them. The pending deletions are memory only: a
  restart leaves them in the bucket.

A cumulative base keeps one bit per weight (the union of changed positions),
1.1 GB on a 9B model; the values come from the current step. The publisher
holds a CPU copy of the last published checkpoint (the delta's base), so the
trainer is free to keep updating its own weights. It never reads deltas back.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any



logger = logging.getLogger(__name__)

PRUNE_GRACE_S = 900.0   # rl_checkpoint.PRESIGN_TTL_SECONDS: a URL handed out before a prune stays good


class R2ObjectStore:
    """The few object operations the publisher needs, over a sync boto3 client."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client, self.bucket = client, bucket

    def put_bytes(self, key: str, data: bytes) -> None:
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def put_file(self, key: str, path: Path) -> None:
        from reliquary.trainer.publisher import _multipart_transfer_config

        self._client.upload_file(str(path), self.bucket, key, Config=_multipart_transfer_config())

    def get_bytes(self, key: str) -> bytes | None:
        try:
            return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self._client.exceptions.NoSuchKey:
            return None

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=key)


_NORM_CHUNK = 1 << 24
