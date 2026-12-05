"""Whether one bucket identity reads the contract orders' closings as the pass and the watch need, and nothing more.

Run it once with each identity, the pass's reading one and the watch's, as their environment holds them
(``R2_ACCOUNT_ID``, ``R2_BUCKET_ID``, ``R2_ACCESS_KEY_ID``, ``R2_SECRET_ACCESS_KEY`` and, for temporary
credentials, ``R2_SESSION_TOKEN``):

    python scripts/r2_closings_probe.py

It only reads, and asks R2 itself (the S3 API, signed with those credentials), so it judges the scope the bucket
grants, not the repository's code. Five checks, each one line of JSON, then a summary:

- ``list``: one listing of ``reliquary/corpus-closings/`` succeeds;
- ``present``: a closing the listing shows (or ``--present-key``) is read;
- ``absent``: a key under the prefix that does not exist answers that it does not (404), not a refusal: a missing
  closing is told apart from a denied one;
- ``outside``: a key outside the prefix (``--outside-key``, by default the public payouts index) is refused (403);
- ``list-outside``: a listing of the bucket's ``reliquary/`` prefix, around the closings, is refused (403).

With no closing in the bucket yet, ``present`` is skipped unless ``--present-key`` names one, and says so. Exit 0
when every check holds, 1 when one does not, 2 when the identity is incomplete. What it prints names keys, codes and
HTTP statuses, never the credentials nor the text of R2's answers (which can name the account).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections.abc import Callable

CLOSINGS_PREFIX = "reliquary/corpus-closings/"
OUTSIDE_KEY = "reliquary/public/payouts/index.json"
OUTSIDE_PREFIX = "reliquary/"
MISSING = {"NoSuchKey", "404", "NotFound"}
REFUSED = {"AccessDenied", "403", "Forbidden", "Unauthorized", "401"}


def _answer(call: Callable[[], object]) -> tuple[str, int | None, object]:
    """``("ok", 200, result)`` or ``(code, HTTP status, None)`` for an answer R2 refused or did not find."""
    from botocore.exceptions import ClientError

    try:
        return "ok", 200, call()
    except ClientError as exc:
        error = exc.response.get("Error", {}) or {}
        status = (exc.response.get("ResponseMetadata", {}) or {}).get("HTTPStatusCode")
        return str(error.get("Code") or status or "error"), status, None


def _kind(code: str, status: int | None) -> str:
    if code == "ok":
        return "read"
    if code in MISSING or status == 404:
        return "missing"
    if code in REFUSED or status in (401, 403):
        return "refused"
    return "error"


def probe(client, bucket: str, *, present_key: str | None = None, absent_key: str | None = None,
          outside_key: str = OUTSIDE_KEY, outside_prefix: str = OUTSIDE_PREFIX) -> list[dict]:
    """The five checks, against ``client`` (an S3 client of the identity under test)."""
    checks: list[dict] = []

    def check(name: str, target: str, expected: str, code: str, status: int | None, **extra) -> None:
        got = _kind(code, status)
        checks.append({"check": name, "target": target, "expected": expected, "got": got, "code": code,
                       "status": status, "ok": got == expected, **extra})

    listed: list[str] = []

    def list_all(prefix: str) -> list[str]:
        keys: list[str] = []
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys += [obj["Key"] for obj in page.get("Contents", []) or []]
        return keys

    code, status, result = _answer(lambda: list_all(CLOSINGS_PREFIX))
    listed = list(result or [])
    check("list", CLOSINGS_PREFIX, "read", code, status, listed=len(listed))
    present = present_key or (sorted(listed)[0] if listed else None)
    if present is None:
        checks.append({"check": "present", "target": None, "expected": "read", "got": "skipped", "ok": True,
                       "note": "no closing in the bucket yet: name one with --present-key once one is written"})
    else:
        code, status, _ = _answer(lambda: client.get_object(Bucket=bucket, Key=present)["Body"].read())
        check("present", present, "read", code, status)
    absent = absent_key or f"{CLOSINGS_PREFIX}probe-absent-{uuid.uuid4().hex}.json"
    code, status, _ = _answer(lambda: client.get_object(Bucket=bucket, Key=absent)["Body"].read())
    check("absent", absent, "missing", code, status)
    code, status, _ = _answer(lambda: client.get_object(Bucket=bucket, Key=outside_key)["Body"].read())
    check("outside", outside_key, "refused", code, status)
    code, status, _ = _answer(lambda: client.list_objects_v2(Bucket=bucket, Prefix=outside_prefix, MaxKeys=1))
    check("list-outside", outside_prefix, "refused", code, status)
    return checks


def _client():
    """An S3 client of R2 signed with the environment's identity; None when it is incomplete."""
    from botocore.config import Config
    from botocore.session import get_session

    def value(name: str) -> str | None:
        text = (os.environ.get(name) or "").strip()
        return text or None

    account, key, secret = value("R2_ACCOUNT_ID"), value("R2_ACCESS_KEY_ID"), value("R2_SECRET_ACCESS_KEY")
    if not (account and key and secret):
        return None
    return get_session().create_client(
        "s3", endpoint_url=f"https://{account}.r2.cloudflarestorage.com", region_name="auto",
        aws_access_key_id=key, aws_secret_access_key=secret, aws_session_token=value("R2_SESSION_TOKEN"),
        config=Config(signature_version="s3v4", retries={"max_attempts": 2}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--present-key", default=None, help="a closing key that exists (default: the first listed)")
    parser.add_argument("--outside-key", default=OUTSIDE_KEY, help="a key the identity must not read")
    parser.add_argument("--outside-prefix", default=OUTSIDE_PREFIX, help="a prefix the identity must not list")
    args = parser.parse_args(argv)
    client = _client()
    if client is None:
        print("the identity is incomplete: set R2_ACCOUNT_ID, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY "
              "(and R2_SESSION_TOKEN for temporary credentials)", file=sys.stderr)
        return 2
    bucket = (os.environ.get("R2_BUCKET_ID") or "").strip() or "reliquary"
    checks = probe(client, bucket, present_key=args.present_key, outside_key=args.outside_key,
                   outside_prefix=args.outside_prefix)
    for line in checks:
        print(json.dumps(line, sort_keys=True))
    temporary = bool((os.environ.get("R2_SESSION_TOKEN") or "").strip())
    print(json.dumps({"summary": "ok" if all(c["ok"] for c in checks) else "failed", "bucket": bucket,
                      "temporary_credentials": temporary, "failed": [c["check"] for c in checks if not c["ok"]]},
                     sort_keys=True))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
