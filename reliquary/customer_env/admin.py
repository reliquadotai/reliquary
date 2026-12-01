"""The admin routes for customer envs (the platform's side is docs/design/2026-11-26-customer-environments-design.md).

The admin host indexes versions and orchestrates qualification; it never unpacks an archive (the builder
host does) and never runs a customer's code (the reward host does).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from reliquary.customer_env import ACCOUNT_RE, NAME_RE, env_id, parse_env_id
from reliquary.customer_env.catalog_import import CatalogVersion
from reliquary.customer_env.registry import Registry, resolve

logger = logging.getLogger(__name__)
MAX_IN_FLIGHT_PER_ACCOUNT = 3


class SubmitVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=63)
    object_key: str = Field(min_length=1, max_length=512, pattern=r"^customer-envs/[A-Za-z0-9._/-]+$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Visibility(BaseModel):
    """The owner's change (the platform checked who asks): ``public`` is final once true."""
    model_config = ConfigDict(extra="forbid")
    env_id: str = Field(min_length=1, max_length=300)
    account: str = Field(min_length=1, max_length=128)
    public: bool | None = None
    listed: bool | None = None


class CatalogPage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account: str = Field(min_length=1, max_length=128)
    cursor: str | None = Field(default=None, max_length=1024)
    limit: int = Field(default=50, ge=1, le=50, strict=True)


class HarborVersion(BaseModel):
    """An imported Harbor dataset (``customer_env.harbor_images`` on the builder host): its declarations, its
    reference solutions by task key, and its provenance."""
    model_config = ConfigDict(extra="forbid")
    account: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=63)
    tasks_jsonl: str = Field(min_length=1, max_length=256 * 1024 * 1024)
    solutions: dict[str, str] = Field(default_factory=dict)
    license: str | None = Field(default=None, max_length=100)
    source: dict[str, Any] | None = None
    sample: int | None = Field(default=None, ge=1, le=200)


class EpisodeFiles(BaseModel):
    model_config = ConfigDict(extra="forbid")
    env_id: str = Field(min_length=1, max_length=300)


MAX_EPISODE_FILES_BYTES = 64 * 1024 * 1024


class OrderSets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    env_id: str = Field(min_length=1, max_length=300)
    account: str = Field(min_length=1, max_length=128)
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    purpose: Literal["batch", "eval"] = "eval"
    sampling: dict[str, Any] = Field(default_factory=dict)
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, gt=0)
    max_prompt_tokens: int | None = Field(default=None, gt=0, le=131072)

    @field_validator("sampling")
    @classmethod
    def _sampling_only(cls, value: dict[str, Any]) -> dict[str, Any]:
        # Merged into each line's body: anything but sampling (``messages``...) would replace the frozen prompt.
        from reliquary.orders.uploads import _SAMPLING_KEYS

        extra = sorted(set(value) - _SAMPLING_KEYS)
        if extra:
            raise ValueError(f"sampling takes only {sorted(_SAMPLING_KEYS)}, not {extra}")
        return value


class _SyncStore:
    """An async bucket store for the qualifier's worker thread."""

    def __init__(self, store, loop) -> None:
        self._store, self._loop = store, loop

    def create_bytes(self, key: str, body: bytes):
        create = getattr(self._store, "create_bytes", None) or self._store.put_bytes
        return asyncio.run_coroutine_threadsafe(create(key, body), self._loop).result(300)


@dataclass
class CustomerEnvs:
    """``make_qualifier(read_object, store) -> Qualifier`` for one run; ``registry`` the index."""

    registry: Registry
    make_qualifier: Any
    # The qualifier's episodes (a reward host's local gateway), for Harbor imports; None where none runs.
    episodes: Any = None


def from_environment() -> CustomerEnvs | None:
    """``RELIQUARY_CUSTOMER_ENV_DB``, ``RELIQUARY_BUILDER_URL`` and ``RELIQUARY_REWARD_HOST_URL`` (with the
    client certificate of ``scoring.from_environment``), or None: the routes then answer 503.
    ``RELIQUARY_REWARD_HOST_EPISODES=1``: the reward host plays agentic examples (``host --episodes``).
    With the database alone, the index serves (catalog versions, reads, visibility) but nothing qualifies here."""
    db, builder_url = os.environ.get("RELIQUARY_CUSTOMER_ENV_DB"), os.environ.get("RELIQUARY_BUILDER_URL")
    reward_url = os.environ.get("RELIQUARY_REWARD_HOST_URL")
    if not db:
        return None
    if not (builder_url and reward_url):
        return CustomerEnvs(Registry(db), None)
    from reliquary.customer_env.host import RemoteBuilder, RemoteEpisodes, RemoteRewardClient
    from reliquary.customer_env.qualify import Qualifier

    cert = (os.environ.get("RELIQUARY_REWARD_HOST_CLIENT_CERT"), os.environ.get("RELIQUARY_REWARD_HOST_CLIENT_KEY"))
    tls = {"cert": cert if all(cert) else None, "ca": os.environ.get("RELIQUARY_REWARD_HOST_CA")}
    registry = Registry(db)
    builder = RemoteBuilder(builder_url, cert=tls["cert"], verify=tls["ca"] or True)

    # Agentic versions qualify on the reward host's local gateway, when it serves one.
    episodes = (RemoteEpisodes(reward_url, **tls) if os.environ.get("RELIQUARY_REWARD_HOST_EPISODES") == "1"
                else None)

    def make_qualifier(read_object, store):
        return Qualifier(registry, read_object=read_object, builder=builder, store=store, episodes=episodes,
                         open_worker=lambda image: RemoteRewardClient(reward_url, image, fresh=True, **tls))

    return CustomerEnvs(registry, make_qualifier, episodes)


def order_resolver(envs: CustomerEnvs | None):
    """``resolve(env, account)`` for a training order (ValueError when it may not train on it), or None."""
    if envs is None:
        return None

    def resolve_for_rl(env: str, account: str):
        return resolve(envs.registry, env, account=account, product="rl")

    return resolve_for_rl


def add_routes(router: APIRouter, envs: CustomerEnvs | None, *, deliveries, eval_store,
               load_tokenizer=None) -> None:
    running: dict[str, asyncio.Task] = {}

    def need() -> CustomerEnvs:
        if envs is None:
            raise HTTPException(503, "customer_envs_unavailable")
        if deliveries is None:
            raise HTTPException(503, "platform_bucket_unavailable")
        return envs

    def start(env: str) -> None:
        if envs is None or envs.make_qualifier is None:
            raise HTTPException(503, "customer_envs_no_builder: versions qualify on a builder and reward host")
        if env in running and not running[env].done():
            return
        loop = asyncio.get_running_loop()

        def read_object(key: str) -> bytes:
            body = asyncio.run_coroutine_threadsafe(deliveries.get_bytes(key), loop).result(300)
            if body is None:
                raise FileNotFoundError(key)
            return body

        qualifier = envs.make_qualifier(read_object, _SyncStore(eval_store, loop))
        running[env] = asyncio.create_task(asyncio.to_thread(qualifier.run, env))

    @router.post("/customer-envs")
    async def submit(body: SubmitVersion) -> dict:
        envs_ = need()
        if not ACCOUNT_RE.match(body.account) or not NAME_RE.match(body.name):
            raise HTTPException(422, "account or name is not of the allowed form")
        if ".." in body.object_key:
            raise HTTPException(422, "object_key must not climb out of customer-envs/")
        version = env_id(body.account, body.name, body.sha256)
        existing = envs_.registry.get(str(version))
        if existing is None and envs_.registry.in_flight(body.account) >= MAX_IN_FLIGHT_PER_ACCOUNT:
            raise HTTPException(409, "too_many_qualifications")
        record, created = envs_.registry.submit(version, body.object_key)
        if created:
            start(record.env_id)
        return {"env_id": record.env_id, "status": record.status}

    @router.post("/customer-envs/harbor-versions")
    async def harbor_version(body: HarborVersion) -> dict:
        """Registers an imported Harbor dataset as a version and qualifies it on a sample of its tasks
        (``customer_env.harbor_qualify``); idempotent on its declarations."""
        import hashlib

        from reliquary.customer_env.harbor_qualify import HarborQualifier, HarborRefused, read_declarations
        from reliquary.customer_env.package import PackageInvalid, _license, _source

        envs_ = need()
        if envs_.episodes is None:
            raise HTTPException(503, "customer_envs_no_local_gateway: Harbor versions qualify on a local gateway")
        if not ACCOUNT_RE.match(body.account) or not NAME_RE.match(body.name):
            raise HTTPException(422, "account or name is not of the allowed form")
        data = body.tasks_jsonl.encode()
        try:
            read_declarations(data)
            license_, source = _license(body.license, "license"), _source(body.source)
        except (HarborRefused, PackageInvalid) as exc:
            raise HTTPException(422, f"package_invalid: {exc}"[:500]) from None
        sha = hashlib.sha256(data).hexdigest()
        version = env_id(body.account, body.name, sha)
        existing = envs_.registry.get(str(version))
        if existing is None and envs_.registry.in_flight(body.account) >= MAX_IN_FLIGHT_PER_ACCOUNT:
            raise HTTPException(409, "too_many_qualifications")
        record, created = envs_.registry.submit(version, f"harbor-imports/{body.account}/{body.name}/{sha}")
        if created:
            envs_.registry.update(record.env_id, kind="agentic", format="harbor", license=license_, source=source)
            loop = asyncio.get_running_loop()
            qualifier = HarborQualifier(envs_.registry, episodes=envs_.episodes, store=_SyncStore(eval_store, loop),
                                        **({"sample": body.sample} if body.sample else {}))
            running[record.env_id] = asyncio.create_task(
                asyncio.to_thread(qualifier.run, record.env_id, data, dict(body.solutions)))
        return {"env_id": record.env_id, "status": envs_.registry.get(record.env_id).status}

    @router.post("/customer-envs/catalog-versions")
    async def catalog_version(body: CatalogVersion) -> dict:
        """A Harbor dataset the builder imported and qualified, registered public and listed for the catalog
        account (``customer_env.catalog_import``); idempotent on its declarations."""
        from reliquary.customer_env.catalog_import import CatalogRefused, register, registry_image_exists

        if envs is None:
            raise HTTPException(503, "customer_envs_unavailable")
        if eval_store is None:
            raise HTTPException(503, "subnet_bucket_unavailable")
        if not ACCOUNT_RE.match(body.account) or not NAME_RE.match(body.name):
            raise HTTPException(422, "account or name is not of the allowed form")
        image_exists = registry_image_exists(
            os.environ.get("RELIQUARY_IMAGE_REGISTRY_URL", "https://registry.reliqua.ai"),
            os.environ.get("RELIQUARY_IMAGE_REGISTRY_USER"), os.environ.get("RELIQUARY_IMAGE_REGISTRY_PASSWORD"))
        loop = asyncio.get_running_loop()
        try:
            record = await asyncio.to_thread(register, envs.registry, _SyncStore(eval_store, loop), body,
                                             image_exists=image_exists)
        except CatalogRefused as exc:
            raise HTTPException(422, f"catalog_version_refused: {exc}"[:500]) from None
        return record.view()

    @router.get("/customer-envs/accounts/{account}")
    async def for_account(account: str) -> dict:
        envs_ = need()
        if not ACCOUNT_RE.match(account):
            raise HTTPException(422, "bad account")
        return {"versions": [r.view() for r in envs_.registry.for_account(account)]}

    @router.get("/customer-envs/catalog")
    async def catalog() -> dict:
        return {"versions": [r.view() for r in need().registry.catalog()]}

    @router.post("/customer-envs/catalog-page")
    async def catalog_page(body: CatalogPage) -> dict:
        try:
            return need().registry.catalog_page(body.account, body.cursor, body.limit)
        except ValueError:
            raise HTTPException(422, "invalid_catalogue_page") from None

    @router.post("/customer-envs/visibility")
    async def visibility(body: Visibility) -> dict:
        envs_ = need()
        try:
            env = str(parse_env_id(body.env_id))
            return envs_.registry.publish(env, account=body.account, public=body.public,
                                          listed=body.listed).view()
        except KeyError:
            raise HTTPException(404, "customer_env_unknown") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)[:500]) from None

    @router.post("/customer-envs/episode-files")
    async def episode_files(body: EpisodeFiles) -> dict:
        """A qualified agentic version's frozen files, as its order's gateways serve them
        (``reliquary_sandbox.customer_versions``): its public record and ``tasks.jsonl``, checked here."""
        import hashlib

        from reliquary.customer_env.registry import subnet_key

        envs_ = need()
        try:
            env = parse_env_id(body.env_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        record = envs_.registry.get(str(env))
        if record is None:
            raise HTTPException(404, "customer_env_unknown")
        if record.status != "qualified" or record.kind != "agentic":
            raise HTTPException(409, "customer_env_not_agentic: only a qualified agentic version has episode files")
        record_body = await eval_store.get_bytes(subnet_key(env, "record.json"))
        tasks = await eval_store.get_bytes(subnet_key(env, "tasks.jsonl"))
        if record_body is None or tasks is None or hashlib.sha256(tasks).hexdigest() != record.prompt_set["sha256"]:
            raise HTTPException(503, "customer_env_tasks_unavailable")
        if len(tasks) + len(record_body) > MAX_EPISODE_FILES_BYTES:
            raise HTTPException(413, "customer_env_tasks_too_large")
        return {"env_id": record.env_id, "image": record.image_digest, "format": record.format,
                "tasks_sha256": record.prompt_set["sha256"],
                "record": json.loads(record_body), "tasks_jsonl": tasks.decode("utf-8")}

    def _record(raw: str):
        envs_ = need()
        try:
            env = str(parse_env_id(unquote(raw)))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        record = envs_.registry.get(env)
        if record is None:
            raise HTTPException(404, "customer_env_unknown")
        return envs_, record

    @router.get("/customer-envs/{raw:path}")
    async def one(raw: str) -> dict:
        return _record(raw)[1].view()

    @router.delete("/customer-envs/{raw:path}")
    async def disable(raw: str) -> dict:
        envs_, record = _record(raw)
        if record.status in ("queued", "building", "qualifying"):
            raise HTTPException(409, "customer_env_qualifying")
        if record.public:  # other accounts order it: its owner unlists it instead
            raise HTTPException(409, "customer_env_public_is_final: unlist it instead")
        return envs_.registry.update(record.env_id, status="disabled").view()

    @router.post("/customer-envs/order-sets")
    async def order_sets(body: OrderSets) -> dict:
        from reliquary.customer_env import orders
        from reliquary.orders import uploads

        envs_ = need()
        try:
            record = resolve(envs_.registry, body.env_id, account=body.account, product=body.purpose)
            if record.kind == "agentic":
                return await agentic_order_set(record, eval_store, start=body.start, end=body.end)
            rows = orders.select(await orders.read_rows(eval_store, record.env_id, record.prompt_set["sha256"]),
                                 body.start, body.end)
        except ValueError as exc:
            raise HTTPException(422, str(exc)[:500]) from None
        file = orders.batch_file(rows, body.sampling, purpose=body.purpose)
        if load_tokenizer is None:
            from reliquary.validator.eval_control import load_cpu_tokenizer as tokenizer_loader
        else:
            tokenizer_loader = load_tokenizer

        async def read_object(_key):
            return file

        try:
            return await uploads.ingest(
                object_key=f"customer-envs/{record.account}/{record.name}/{record.sha256}/order",
                sha256=None, model=body.model, revision=body.revision, purpose=body.purpose,
                max_prompt_tokens=body.max_prompt_tokens, grader=record.env_id if body.purpose == "eval" else None,
                read_object=read_object, load_tokenizer=tokenizer_loader, eval_store=eval_store,
                errors_sink=_SubnetErrors(eval_store))
        except uploads.UploadRefused as exc:
            raise HTTPException(422, str(exc)[:500]) from None


async def agentic_order_set(record, store, *, start: int | None, end: int | None) -> dict:
    """An evaluation's set on an agentic version: references to its frozen tasks ``[start, end)``, published to the
    subnet bucket (idempotent: the same range is the same set), and what its episode must pin. ValueError when the
    version's frozen tasks are missing or changed."""
    import asyncio
    import tempfile
    from pathlib import Path

    from reliquary.customer_env import parse_env_id
    from reliquary.customer_env.episode_source import CustomerEpisodeSource, gateway_env_package
    from reliquary.customer_env.registry import subnet_key
    from reliquary.eval.sets import build_source_set
    from reliquary.eval.storage import publish_set

    env = parse_env_id(record.env_id)
    record_body = await store.get_bytes(subnet_key(env, "record.json"))
    tasks_body = await store.get_bytes(subnet_key(env, "tasks.jsonl"))
    if record_body is None or tasks_body is None:
        raise ValueError("customer_env_tasks_unavailable: the frozen tasks are missing")
    frozen_record = json.loads(record_body)
    expected = (getattr(record, "prompt_set", None) or {}).get("excluded") or {}
    if expected != ((frozen_record.get("prompt_set") or {}).get("excluded") or {}):
        raise ValueError("customer_env_record_inconsistent: requalify as a new immutable version")
    source = CustomerEpisodeSource(record.env_id, frozen_record, tasks_body,
                                   env_package=gateway_env_package())
    low, high = start or 0, len(source) if end is None else end
    if not 0 <= low < high <= len(source):
        raise ValueError(f"rows_out_of_range: rows [{low}, {high}) of {len(source)}")
    # The sampled tasks qualification left out (harbor_qualify), those of this range.
    excluded = (json.loads(record_body).get("prompt_set") or {}).get("excluded") or {}
    in_range = {source.instance_id(i) for i in range(low, high)} if excluded else set()
    exclude = {key: why for key, why in excluded.items() if key in in_range}
    set_id = f"cust-{hashlib.sha256(record.env_id.encode()).hexdigest()[:16]}-r{low}-n{high - low}"
    with tempfile.TemporaryDirectory(prefix="customer-set-") as tmp:
        out = Path(tmp) / "set"
        card = await asyncio.to_thread(
            build_source_set, record.env_id, out=out, start=low, count=high - low, set_id=set_id,
            exclude=exclude or None,
            open_bridged=lambda *_: source, clock=lambda: float(record.qualified_at or record.created_at))
        await publish_set(out, platform=None, subnet=store)
    return {"schema": "reliquary/customer-env-episode-set/v1", "set_id": card["set_id"], "count": card["count"],
            "episode": {"env": {"package": "customer", "version": source.tasks_sha256, "split": source.split,
                                "num_images": 1},
                        "customer": {"env_id": record.env_id, "tasks_sha256": source.tasks_sha256,
                                     "image": source.image},
                        "sandbox": {"env": "customer", "env_package": source.identity}}}


class _SubnetErrors:
    """An order set's error lines (prompts over the model's limit) beside its sets in the subnet bucket: the
    platform bucket's sink takes only a batch file's errors."""

    def __init__(self, store) -> None:
        self._store = store

    async def put_bytes(self, key: str, body: bytes) -> None:
        create = getattr(self._store, "create_bytes", None) or self._store.put_bytes
        await create(f"reliquary/customer-envs/order-errors/{key}", body)


__all__ = ["CustomerEnvs", "MAX_IN_FLIGHT_PER_ACCOUNT", "OrderSets", "SubmitVersion", "Visibility", "add_routes",
           "from_environment", "order_resolver"]
