"""R2/S3 object storage for window rollout files.

Connection lifecycle: every call to ``get_s3_client()`` creates a FRESH
``aiobotocore`` session + client. We do not cache the session at module
scope. aiobotocore's session owns an internal HTTP connection pool;
when the upstream (Cloudflare R2) intermittently slows or rejects
connections, broken sockets accumulate in the pool and every subsequent
``create_client`` call inherits that bad state. The validator runs
24/7 and uploads ~10-15 files/hr, so a single bad spell can silently
poison the cache for the entire lifetime of the process.

By creating a fresh session per call we pay a small allocation cost
(~10 ms) on each upload in exchange for **guaranteed clean transport
state**; the sessions share only botocore's parsed descriptions
(``_descriptions``). Tested against the same R2 endpoint under load — the previous
shared-session pattern timed out for hours while a fresh-session client
(in another process) succeeded in under a second on the same call.
"""

import asyncio
import contextlib
import gzip
import json
import logging
import os
import re
import threading
from functools import lru_cache
from typing import Any

from aiobotocore.session import get_session

from botocore.config import Config
from botocore.loaders import Loader, create_loader

from reliquary.shared.strict_json import strict_json_loads
from reliquary.shared.task_id import TASK_ID_RE as _TASK_ID_RE, normalise_task_id

logger = logging.getLogger(__name__)


def _task_id(task_id: str | None) -> str:
    """The task whose archives we are addressing. Env-read like the R2 config."""
    resolved = task_id if task_id is not None else os.getenv("RELIQUARY_TASK_ID")
    return normalise_task_id(resolved)


def dataset_prefix(task_id: str | None = None) -> str:
    """Where a task's window archives live. ``default`` keeps the legacy flat path."""
    resolved = _task_id(task_id)
    if resolved == "default":
        return "reliquary/dataset/window-"
    return f"reliquary/tasks/{resolved}/dataset/window-"


def dataset_object_key(window_start: int, task_id: str | None = None) -> str:
    return f"{dataset_prefix(task_id)}{int(window_start)}.json.gz"


_LISTING_LOOP: asyncio.AbstractEventLoop | None = None
_LISTING_LOOP_LOCK = threading.Lock()


def _listing_loop() -> asyncio.AbstractEventLoop:
    global _LISTING_LOOP
    with _LISTING_LOOP_LOCK:
        if _LISTING_LOOP is None or _LISTING_LOOP.is_closed():
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="r2-listing", daemon=True).start()
            _LISTING_LOOP = loop
        return _LISTING_LOOP


async def off_loop(coro):
    """Await ``coro`` run on a dedicated thread's own event loop.

    A big listing's pages are parsed (XML) in the coroutine that reads them;
    on the serving loop that held it for seconds (py-spy, 2026-10-01). On its
    own loop the parse only competes for the GIL. Cancelling the caller
    cancels the listing.
    """
    if asyncio.get_running_loop() is _LISTING_LOOP:
        return await coro
    future = asyncio.run_coroutine_threadsafe(coro, _listing_loop())
    return await asyncio.wrap_future(future)


async def list_task_ids(*, strict: bool = False, **client_kwargs) -> list[str]:
    """Every task with an archive namespace, ``default`` always included."""
    from botocore.exceptions import ClientError

    bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    tasks = {"default"}
    async with get_s3_client(**client_kwargs) as client:
        paginator = client.get_paginator("list_objects_v2")
        try:
            async for page in paginator.paginate(
                Bucket=bucket, Prefix="reliquary/tasks/", Delimiter="/"
            ):
                for entry in page.get("CommonPrefixes", []) or []:
                    candidate = entry.get("Prefix", "")[len("reliquary/tasks/"):].strip("/")
                    if _TASK_ID_RE.match(candidate):
                        tasks.add(candidate)
        except ClientError:
            if strict:
                raise
            logger.exception("list_task_ids failed")
    return sorted(tasks)


# The session token of temporary R2 credentials, beside R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.
SESSION_TOKEN_VARIABLE = "R2_SESSION_TOKEN"
# The key and the secret that token goes with.
KEY_VARIABLES = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


def r2_identity(access_key_id: str | None = None, secret_access_key: str | None = None,
                session_token: str | None = None) -> dict:
    """The credentials a client signs with, as botocore names them.

    One identity is a key, its secret and, for temporary credentials (issued for a time and for a scope: a
    prefix, a set of actions), their session token. It is handed in whole, or it is the environment's
    (``R2_ACCESS_KEY_ID``, ``R2_SECRET_ACCESS_KEY``, ``R2_SESSION_TOKEN``) whole. Nothing crosses from one
    to the other: the environment is read only when nothing is handed in, which is the three arguments left
    at None. One argument that is not None, whatever it holds, makes the identity the one handed in.

    A value that is empty or only spaces is not there, handed in or in the environment. Whichever it is, a
    part of an identity is refused before a client is built: a key without its secret, a secret without its
    key, a token without both. So is an identity handed in that holds nothing: its caller meant one, and the
    environment's does not stand in for it. The refusal names the variables, never what they hold.

    No token (none handed in with the pair, or the environment's variable unset or empty): the key and the
    secret alone, as before tokens were read. An environment that names no identity at all gives an empty
    key and an empty secret, as before: a client is still built, and the bucket refuses its requests.

    Nothing here tries other credentials when R2 refuses these, an expired token included: one client is
    built with one identity, and the caller's request fails with R2's answer.
    """
    handed = (access_key_id, secret_access_key, session_token)
    if all(value is None for value in handed):
        key, secret, token = (os.getenv(name) for name in (*KEY_VARIABLES, SESSION_TOKEN_VARIABLE))
        nothing = None
        halved = (f"{KEY_VARIABLES[0]} and {KEY_VARIABLES[1]} are set together: the environment holds one "
                  "without the other")
        alone = (f"{SESSION_TOKEN_VARIABLE} is set without {KEY_VARIABLES[0]} and {KEY_VARIABLES[1]}: a session "
                 "token goes with the key and the secret it was issued with")
    else:
        key, secret, token = handed
        nothing = ("an identity that is handed in holds a key and its secret, and this one holds nothing (a value "
                   "that is empty or only spaces is not there): the environment's is used only when no identity "
                   "is handed in at all")
        halved = ("a key and its secret are handed in together: nothing of an identity that is handed in is "
                  "taken from the environment")
        alone = ("a session token goes with the key and the secret it was issued with: hand in all three, or "
                 "none (the environment's)")
    key, secret = (value if value and value.strip() else "" for value in (key, secret))
    token = (token or "").strip()
    if nothing and not (key or secret or token):
        raise ValueError(nothing)
    if bool(key) != bool(secret):
        raise ValueError(halved)
    if token and not key:
        raise ValueError(alone)
    identity = {"aws_access_key_id": key, "aws_secret_access_key": secret}
    if token:
        identity["aws_session_token"] = token
    return identity


@lru_cache(maxsize=1)
def _descriptions() -> Loader:
    """botocore's JSON descriptions (the S3 API, every region's endpoints), parsed once per process. botocore completes
    them while its first S3 client is built and used, and every later one writes the same values: for S3 clients only.
    They hold no connection. A session that parses its own holds its caller's loop ~0.1 s and leaves ~35,000 objects
    to the garbage collector."""
    return create_loader()


def get_s3_client(
    account_id: str | None = None,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
    bucket_name: str | None = None,
    max_pool_connections: int | None = None,
    session_token: str | None = None,
):
    """Create a fresh S3 client context for R2.

    See module docstring for why we do NOT cache the session.

    Credentials: ``access_key_id``, ``secret_access_key`` and ``session_token`` name one identity, handed
    in or the environment's (``r2_identity``). Temporary credentials need their token.

    Timeouts:
    - connect_timeout=15s — generous for transient R2 latency spikes
      (Cloudflare's edge → R2 origin can take 5-10s under load). The
      previous 3s was below typical 99p connect latency, leading to
      false-positive timeouts. 15s still bounds total tail latency:
      with 3 retries × (15s connect + 30s read) the upper bound is
      135s before propagating an exception.
    - read_timeout=30s — unchanged. Sufficient for the ~200-500KB
      gzipped window archives we PUT.
    - retries.max_attempts=3 — bumped from 2 to give one more shot at
      transient failures.
    - retries.mode=standard — default-ish, exponential backoff between
      attempts.
    """
    account_id = account_id or os.getenv("R2_ACCOUNT_ID", "")
    identity = r2_identity(access_key_id, secret_access_key, session_token)
    endpoint = os.getenv("R2_ENDPOINT_URL") or f"https://{account_id}.r2.cloudflarestorage.com"
    region = os.getenv("R2_REGION", "us-east-1")

    config = Config(
        connect_timeout=15,
        read_timeout=30,
        retries={"max_attempts": 3, "mode": "standard"},
        # botocore's default (10) unless a caller needs more calls in flight.
        **({"max_pool_connections": max_pool_connections} if max_pool_connections else {}),
    )
    # Fresh session per call — see module docstring.
    session = get_session()
    session.register_component("data_loader", _descriptions())
    return session.create_client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        config=config,
        **identity,
    )


def _encode_json_payload(key: str, data: Any) -> bytes:
    payload = json.dumps(data, separators=(",", ":")).encode()
    if key.endswith(".gz"):
        payload = gzip.compress(payload)
    return payload


async def _read_object_body(response: dict) -> bytes:
    body = response["Body"]
    try:
        return await body.read()
    finally:
        body.close()


async def upload_json(key: str, data: Any, **client_kwargs) -> bool:
    """Upload JSON without serializing or compressing on the event loop."""
    payload = await asyncio.to_thread(_encode_json_payload, key, data)
    async with get_s3_client(**client_kwargs) as client:
        bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
        await client.put_object(Bucket=bucket, Key=key, Body=payload)
    return True


async def upload_bytes(key: str, body: bytes, *, content_type: str, cache_control: str,
                       if_absent: bool = False, **client_kwargs) -> bool:
    """PUT raw bytes with explicit cache headers (public static files).

    ``if_absent`` makes the PUT conditional (``If-None-Match: *``): an existing key is never
    replaced. If it already exists its bytes must be identical (an idempotent re-upload after a
    crash); different bytes raise ``ValueError`` and nothing is written.
    """
    from botocore.exceptions import ClientError

    async with get_s3_client(**client_kwargs) as client:
        bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
        extra = {"IfNoneMatch": "*"} if if_absent else {}
        try:
            await client.put_object(Bucket=bucket, Key=key, Body=body, ContentType=content_type,
                                    CacheControl=cache_control, **extra)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if not if_absent or (code not in ("PreconditionFailed", "412") and status != 412):
                raise
            existing = await _read_object_body(await client.get_object(Bucket=bucket, Key=key))
            if existing != body:
                raise ValueError(f"immutable object {key} already exists with different bytes") from exc
    return True


async def download_bytes(key: str, **client_kwargs) -> bytes | None:
    """The raw bytes of an object; None only when it does not exist (any other failure raises)."""
    from botocore.exceptions import ClientError

    try:
        async with get_s3_client(**client_kwargs) as client:
            bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
            return await _read_object_body(await client.get_object(Bucket=bucket, Key=key))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code", "") in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise


async def download_json(
    key: str,
    *,
    strict: bool = False,
    client=None,
    **client_kwargs,
) -> dict | None:
    """Download and parse JSON from S3.

    The compatibility default preserves the historic best-effort behavior.
    Durable protocol state uses ``strict=True`` so only an explicit 404 means
    "absent"; transport, authentication, and decode failures remain errors.

    ``client``: an open client to read with, for a command that reads many
    objects in one go; opening one takes about 0.15 s of CPU. ``client_kwargs``
    then only name the bucket. None: a fresh one for this call.
    """
    from botocore.exceptions import ClientError

    try:
        async with contextlib.nullcontext(client) if client is not None else get_s3_client(**client_kwargs) as s3:
            bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
            resp = await s3.get_object(Bucket=bucket, Key=key)
            body = await _read_object_body(resp)
            def _decode() -> dict:
                decoded = gzip.decompress(body) if key.endswith(".gz") else body
                return strict_json_loads(decoded)
            return await asyncio.to_thread(_decode)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"NoSuchKey", "404", "NotFound"}:
            return None
        if strict:
            raise
        logger.debug("download_json failed for %s: %s", key, exc)
        return None
    except Exception as e:
        if strict:
            raise
        logger.debug("download_json failed for %s: %s", key, e)
        return None


def _sync_boto3_put(
    bucket: str, key: str, body: bytes,
    account_id: str, access_key_id: str, secret_access_key: str,
    endpoint: str, region: str,
) -> None:
    """Synchronous boto3 PutObject. Runs in a thread via asyncio.to_thread.

    Each invocation builds its own boto3 client (and underlying urllib3
    HTTP connection pool). This guarantees no shared transport state
    across uploads — the same pattern the miner-side backfill script
    has used reliably against this endpoint.
    """
    # Imported lazily so the module can still be imported on hosts that
    # only have aiobotocore (e.g. tests that mock everything).
    import boto3
    from botocore.config import Config as _SyncConfig

    cfg = _SyncConfig(
        connect_timeout=15,
        read_timeout=30,
        retries={"max_attempts": 3, "mode": "standard"},
    )
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        config=cfg,
    )
    client.put_object(Bucket=bucket, Key=key, Body=body)


async def upload_window_dataset(
    window_start: int,
    data: dict,
    *,
    task_id: str | None = None,
    **client_kwargs,
) -> bool:
    """Upload archive to flat R2 path reliquary/dataset/window-<N>.json.gz.

    The output of this is the actual deliverable of the network: a stream of
    {prompt, completions, rewards} bundles ready to feed a training pipeline.
    The ``validator_hotkey`` is embedded in the archive body for provenance
    (see ``_archive_window``). Paths are flat so any reader — trainer or
    weight-only validator — can enumerate windows without knowing which
    validator wrote them.

    Implementation note: this is the **hot path** — awaited synchronously
    from the validator's main loop after each window seal. We use sync
    boto3 in ``asyncio.to_thread`` here rather than aiobotocore because
    today (2026-05-11) we observed aiobotocore's async path hit recurring
    ConnectTimeoutError under load while sync boto3 against the exact same
    endpoint succeeded in <0.3s from the same host. The Layer 1 fix
    (fresh session per call) helps but doesn't eliminate the aiobotocore
    failure mode entirely; using boto3 here gives us a known-good
    transport for the critical archive PUT.

    Cold-path functions (`upload_json`, `download_json`, etc.) keep using
    the aiobotocore client because they're not in the main-loop hot path
    and a brief failure is non-fatal (they're called from less
    time-sensitive code paths).
    """
    key = dataset_object_key(window_start, task_id)
    payload = json.dumps(data, separators=(",", ":")).encode()
    compressed = gzip.compress(payload)

    account_id = client_kwargs.get("account_id") or os.getenv("R2_ACCOUNT_ID", "")
    access_key_id = client_kwargs.get("access_key_id") or os.getenv("R2_ACCESS_KEY_ID", "")
    secret_access_key = client_kwargs.get("secret_access_key") or os.getenv("R2_SECRET_ACCESS_KEY", "")
    endpoint = os.getenv("R2_ENDPOINT_URL") or f"https://{account_id}.r2.cloudflarestorage.com"
    region = os.getenv("R2_REGION", "us-east-1")
    bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")

    await asyncio.to_thread(
        _sync_boto3_put,
        bucket, key, compressed,
        account_id, access_key_id, secret_access_key,
        endpoint, region,
    )

    logger.info(
        "Uploaded GRPO dataset for window %d (%d slots, %d bytes, key=%s)",
        window_start, len(data.get("slots", [])), len(compressed), key,
    )
    return True


PROJECTED_KEY_MAX_LENGTH = 256
PROJECTED_MAP_MAX_ENTRIES = 10_000


INVALID_PROJECTION = "invalid"  # marker a consumer refuses (``None`` would read as "absent")


def _projectable_value(value) -> bool:
    # Floats are dropped on purpose: a row key the consumer needs (prompt_idx, hotkey, env_name) is an int or a
    # string, so a float is either forged or irrelevant, and dropping it makes the consumer refuse the row.
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, str) and len(value) <= PROJECTED_KEY_MAX_LENGTH)


def _bounded_number_map(value, depth: int = 1) -> bool:
    """A map of short string keys to numbers (never a bool); ``depth`` 2 is a map of such maps.
    At most PROJECTED_MAP_MAX_ENTRIES entries in all (leaves)."""
    budget = [PROJECTED_MAP_MAX_ENTRIES]

    def walk(node, level) -> bool:
        if not isinstance(node, dict):
            return False
        budget[0] -= len(node)
        if budget[0] < 0:
            return False
        for key, item in node.items():
            if not isinstance(key, str) or len(key) > PROJECTED_KEY_MAX_LENGTH:
                return False
            if level > 1:
                if not walk(item, level - 1):
                    return False
            elif isinstance(item, bool) or not isinstance(item, (int, float)):
                return False
        return True
    return walk(value, depth)


async def list_recent_datasets(
    current_window: int,
    n: int,
    *,
    strict: bool = False,
    task_id: str | None = None,
    fields: tuple[str, ...] | None = None,
    row_fields: dict[str, tuple[str, ...]] | None = None,
    number_map_fields: tuple[str, ...] = (),
    nested_number_map_fields: tuple[str, ...] = (),
    **client_kwargs,
) -> list[dict]:
    """Download last *n* window archives from the flat R2 prefix in ascending order.

    Returns a list of parsed archive payloads (the dicts written by
    ``upload_window_dataset``). Tries windows in ``[current_window - n,
    current_window)``; skips any that don't exist or fail to parse.

    Used by the validator at startup to reconstruct ``CooldownMap`` state
    and replay the EMA.

    ``row_fields`` (only with ``fields``): ``{field: keys}`` projects each row of the list
    ``field`` to ``keys`` right after decoding, so the rows' bulk is never retained. A non-dict
    row becomes ``None``; a non-list value becomes the string ``"invalid"`` (NOT ``None``, which a consumer may
    read as an absent field, e.g. an empty batch); the consumer refuses both; a row value is
    kept only if it is an int or a string of at most ``PROJECTED_KEY_MAX_LENGTH`` characters.
    ``number_map_fields`` (only with ``fields``): each such field must be a map of at most
    ``PROJECTED_MAP_MAX_ENTRIES`` string keys (each at most ``PROJECTED_KEY_MAX_LENGTH`` long) to
    numbers; anything else becomes ``None``, which the consumer refuses (the archive is dropped).
    ``nested_number_map_fields`` is the same for a map of such maps (entries counted over all leaves).
    """
    from botocore.exceptions import ClientError

    if n <= 0 or current_window <= 0:
        return []

    start = max(0, current_window - n)
    keys = [
        (w, dataset_object_key(w, task_id))
        for w in range(start, current_window)
    ]

    archives: list[dict] = []
    async with get_s3_client(**client_kwargs) as client:
        bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
        async def download(window_start, key):
            try:
                resp = await client.get_object(Bucket=bucket, Key=key)
                body = await _read_object_body(resp)
                def decode():
                    return strict_json_loads(gzip.decompress(body))
                data = await asyncio.to_thread(decode)
                if (
                    not isinstance(data, dict)
                    or data.get("window_start") != window_start
                ):
                    raise ValueError(
                        f"archive {key} does not bind window {window_start}"
                    )
                if fields is None:
                    return data
                projected = {field: data[field] for field in fields if field in data}
                del data
                for field, keys in (row_fields or {}).items():
                    if field in projected:
                        rows = projected[field]
                        projected[field] = INVALID_PROJECTION if not isinstance(rows, list) else [
                            {k: row[k] for k in keys if k in row and _projectable_value(row[k])}
                            if isinstance(row, dict) else None
                            for row in rows
                        ]
                for field in number_map_fields + nested_number_map_fields:
                    if field in projected and not _bounded_number_map(
                            projected[field], 2 if field in nested_number_map_fields else 1):
                        projected[field] = None
                return projected
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                if code in ("NoSuchKey", "404"):
                    logger.debug("skip missing window %d (%s)", window_start, key)
                    return None
                if strict:
                    raise
                logger.warning(
                    "skip window %d: %s (%s)", window_start, code, e,
                )
            except Exception as e:
                if strict:
                    raise
                logger.warning("skip window %d: parse failed (%s)", window_start, e)
        # Bound both downloads and decoded payloads; preserve chronological
        # results and finish/cancel every task before closing its S3 client.
        # Projected reward replay deliberately retains its one-archive memory
        # ceiling; full recovery already requests bounded archive chunks.
        concurrency = 1 if fields is not None else 4
        for offset in range(0, len(keys), concurrency):
            tasks = [asyncio.create_task(download(*item)) for item in keys[offset:offset + concurrency]]
            try:
                archives.extend(item for item in await asyncio.gather(*tasks) if item is not None)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    return archives


async def list_all_window_keys(
    *,
    strict: bool = False,
    task_id: str | None = None,
    **client_kwargs,
) -> list[int]:
    """Paginate the flat dataset prefix and return all window_n ints present.

    Used by validators at startup to derive ``window_n`` without local state.
    Returns a sorted ascending list, empty if no archives exist.
    """
    from botocore.exceptions import ClientError

    bucket = client_kwargs.get("bucket_name") or os.getenv("R2_BUCKET_ID", "reliquary")
    prefix = dataset_prefix(task_id)
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.json\.gz$")

    windows: list[int] = []
    async with get_s3_client(**client_kwargs) as client:
        paginator = client.get_paginator("list_objects_v2")
        try:
            async for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get("Contents", []) or []:
                    m = pattern.match(obj["Key"])
                    if m:
                        windows.append(int(m.group(1)))
        except ClientError:
            if strict:
                raise
            logger.exception("list_all_window_keys failed")
            return []
    return sorted(windows)


def public_checkpoint_bucket() -> str:
    """The checkpoint transport bucket (kept private, read via presigned URLs)."""
    return os.getenv("R2_PUBLIC_BUCKET", "reliquary-public")


def public_checkpoint_client():
    """Sync boto3 client for the checkpoint bucket, from R2_PUBLIC_ENDPOINT,
    R2_PUBLIC_ACCESS_KEY_ID and R2_PUBLIC_SECRET_ACCESS_KEY: a token scoped to
    that bucket alone, separate from the private buckets' R2_* credentials."""
    import boto3
    from botocore.config import Config as _SyncConfig

    endpoint = os.getenv("R2_PUBLIC_ENDPOINT", "")
    if not endpoint:
        raise RuntimeError("R2_PUBLIC_ENDPOINT is not set")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=os.getenv("R2_REGION", "auto"),
        aws_access_key_id=os.getenv("R2_PUBLIC_ACCESS_KEY_ID", ""),
        aws_secret_access_key=os.getenv("R2_PUBLIC_SECRET_ACCESS_KEY", ""),
        config=_SyncConfig(
            signature_version="s3v4",
            connect_timeout=15,
            read_timeout=120,
            retries={"max_attempts": 5, "mode": "standard"},
            max_pool_connections=32,
        ),
    )
