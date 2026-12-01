"""Catalog versions: Harbor datasets imported and qualified on a builder host, registered by the admin as public,
listed versions of the catalog account (docs/design/2026-11-30-catalog-at-scale.md).

The builder imports a dataset (``harbor_images``: its images mirrored or built into our registry, its tasks frozen
as declarations), then plays its sample on its own gateway as ``harbor_qualify`` does, and sends the result here.
The admin trusts the builder's episodes (they ran on our machine, signed by our admin secret) but checks everything
it can before the version is orderable:

* the declarations read as Harbor lines, and the version is the sha256 of ``tasks.jsonl``;
* every image a task names (and its verifier's) is one of our mirrored images, present in the registry;
* the report covers sampled tasks of this version only, and at least ``PASS_RATE`` of it passed: a verified
  version's passing rows graded their reference 1 and an idle agent 0, an unverified one's (a dataset without
  reference solutions) an idle agent 0;
* the license and the source (the upstream author, credited wherever the version is shown) are present.

The sampled tasks that failed are listed in the record (``prompt_set.excluded``) and its sets leave them out. A
verified version serves evaluations; an unverified one is listed but not orderable until agentic RL serves it
(``uses`` empty, ``prompt_set.verified`` false).

    python -m reliquary.customer_env.catalog_import <out dir> --dataset owner/name [--license X] --admin-url URL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reliquary.customer_env import env_id as make_env_id
from reliquary.customer_env.harbor import HARBOR_IMAGE_PREFIX
from reliquary.customer_env.harbor_qualify import PASS_RATE, read_declarations
from reliquary.customer_env.registry import Record, Registry, subnet_key

CATALOG_ACCOUNT = "reliquary-catalog"
_DIGEST = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
_MANIFEST_TYPES = ", ".join((
    "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json"))


class CatalogRefused(ValueError):
    """The version cannot be registered; the message says why."""


class CatalogVersion(BaseModel):
    """What the builder sends: the frozen declarations and the qualification report of their sample."""
    model_config = ConfigDict(extra="forbid")
    account: str = Field(default=CATALOG_ACCOUNT, min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=63)
    tasks_jsonl: str = Field(min_length=1, max_length=256 * 1024 * 1024)
    report: list[dict[str, Any]] = Field(min_length=1, max_length=200)
    verified: bool
    license: str = Field(min_length=1, max_length=100)
    source: dict[str, Any]


def images_of(tasks: list[dict]) -> set[str]:
    return {t["image"] for t in tasks} | {t["verifier_image"] for t in tasks if t.get("verifier_image")}


def _checked_report(rows: list[dict], keys: set[str], verified: bool) -> tuple[list[dict], dict[str, str]]:
    seen, report = set(), []
    for row in rows:
        key = row.get("key")
        if not isinstance(key, str) or key not in keys:
            raise CatalogRefused(f"the report names a task this version does not hold: {key!r}")
        if key in seen:
            raise CatalogRefused(f"the report names {key!r} twice")
        seen.add(key)
        score, idle, error = row.get("score"), row.get("idle_score"), row.get("error")
        if verified and score is None and error is None:
            raise CatalogRefused(f"{key}: a verified report grades each task's reference")
        if not verified and score is not None:
            raise CatalogRefused(f"{key}: an unverified version has no reference to grade")
        passed = idle == 0.0 and (score == 1.0 if verified else True)
        if bool(row.get("passed")) != passed:
            raise CatalogRefused(f"{key}: passed does not follow from its scores")
        report.append({"key": key, "expected_score": 1.0 if verified else None, "score": score,
                       "idle_score": idle, "error": error, "passed": passed})
    rate = sum(r["passed"] for r in report) / len(report)
    if rate < PASS_RATE:
        raise CatalogRefused(f"{rate:.0%} of {len(report)} sampled tasks passed (at least {PASS_RATE:.0%} needed)")
    excluded = {r["key"]: _reason(r, verified) for r in report if not r["passed"]}
    return report, excluded


def _reason(row: dict, verified: bool) -> str:
    """Why a sampled task is left out, for the record and the sets' cards."""
    if row["error"] and (row["score"] is None if verified else row["idle_score"] is None):
        return f"qualification: {row['error']}"[:300]
    if verified and row["score"] != 1.0:
        return f"qualification: the reference graded {row['score']}"
    return f"qualification: an idle agent graded {row['idle_score']}"


def register(registry: Registry, store, body: CatalogVersion, *, image_exists: Callable[[str], bool]) -> Record:
    """Checks the version and registers it qualified, public and listed (idempotent: a version already there is
    returned as it is). ``store.create_bytes(key, body)`` writes the subnet bucket; CatalogRefused when the
    version cannot be registered."""
    from reliquary.customer_env.package import PackageInvalid, _license, _source

    data = body.tasks_jsonl.encode()
    try:
        tasks = read_declarations(data)
        license_, source = _license(body.license, "license"), _source(body.source)
    except (ValueError, PackageInvalid) as exc:
        raise CatalogRefused(str(exc)[:500]) from None
    if any(t.get("format") != "harbor" for t in tasks):
        raise CatalogRefused("a catalog version holds Harbor declarations only")
    sha = hashlib.sha256(data).hexdigest()
    version = make_env_id(body.account, body.name, sha)
    existing = registry.get(str(version))
    if existing is not None and existing.status == "qualified":
        return existing
    images = images_of(tasks)
    foreign = sorted(i for i in images if not i.startswith(HARBOR_IMAGE_PREFIX) or not _DIGEST.fullmatch(i))
    if foreign:
        raise CatalogRefused(f"tasks name images outside our registry: {foreign[:3]}")
    missing = sorted(i for i in images if not image_exists(i))
    if missing:
        raise CatalogRefused(f"{len(missing)} of {len(images)} images are not in our registry: {missing[:3]}")
    report, excluded = _checked_report(body.report, {t["key"] for t in tasks}, body.verified)

    store.create_bytes(subnet_key(version, "tasks.jsonl"), data)
    if existing is None:
        registry.submit(version, f"catalog-imports/{body.account}/{body.name}/{sha}")
    registry.update(
        str(version), status="qualified", reason=None, detail=None, kind="agentic", format="harbor",
        uses=["eval"] if body.verified else [], verified=body.verified, examples=report, license=license_, source=source,
        prompt_set={"count": len(tasks), "sha256": sha, "refused": 0, "file": "tasks.jsonl",
                    "verified": body.verified, **({"excluded": excluded} if excluded else {})})
    final = registry.publish(str(version), account=body.account, public=True, listed=True)
    store.create_bytes(subnet_key(version, "record.json"), json.dumps(final.execution_view(), sort_keys=True).encode())
    return final


def registry_image_exists(base_url: str, user: str | None, password: str | None, *, http=None) -> Callable[[str], bool]:
    """``image_exists`` over our registry's API: the manifest of ``repo@sha256:...`` answers 200."""
    import httpx

    client = http or httpx.Client(timeout=30, auth=(user, password) if user and password else None,
                                  follow_redirects=False)
    host = re.sub(r"^https?://", "", base_url.rstrip("/"))

    def exists(ref: str) -> bool:
        if not ref.startswith(host + "/"):
            return False
        repo, _, digest = ref[len(host) + 1:].partition("@")
        response = client.head(f"{base_url.rstrip('/')}/v2/{repo}/manifests/{digest}",
                               headers={"Accept": _MANIFEST_TYPES})
        return response.status_code == 200

    return exists


def report_of(out: Path) -> tuple[list[dict], bool]:
    """The builder's per-task results (``one/<key>.json``) as a report, and whether the version is verified."""
    rows = [json.loads(p.read_text()) for p in sorted((out / "one").glob("*.json"))]
    if not rows:
        raise CatalogRefused(f"{out}: no qualification results")
    verified = all(r.get("has_solution") for r in rows)
    report = [{"key": r["key"], "score": r.get("gold") if verified else None, "idle_score": r.get("idle"),
               "error": r.get("gold_error") or r.get("idle_error"), "passed": bool(r.get("passed"))} for r in rows]
    return report, verified


def source_of(dataset: str, *, hub: str = "huggingface", url: str | None = None,
              revision: str | None = None, license: str) -> dict:
    """Attribute an import to its actual hub; Prime URLs are explicit, never guessed."""
    from urllib.parse import urlsplit
    from reliquary.customer_env.package import _source
    owner, sep, name = dataset.partition("/")
    if not sep or not owner or not name or "/" in name:
        raise CatalogRefused("dataset must be owner/name")
    hosts = {"huggingface": {"huggingface.co"},
             "prime_hub": {"app.primeintellect.ai", "hub.primeintellect.ai", "primeintellect.ai"}}
    if hub not in hosts or (hub == "prime_hub" and not url):
        raise CatalogRefused("Prime imports require --source-url pointing to the original environment")
    url = url or f"https://huggingface.co/datasets/{dataset}"
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in hosts[hub] or parsed.username or parsed.password or parsed.port:
        raise CatalogRefused("source URL must belong to the selected hub")
    return _source({"hub": hub, "owner": owner, "name": name, "url": url, "license": license,
                    **({"revision": revision} if revision else {})})


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - the builder's command
    from reliquary.eval.operator import AdminClient

    parser = argparse.ArgumentParser(prog="python -m reliquary.customer_env.catalog_import", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="the dataset's import directory (declarations.jsonl, one/)")
    parser.add_argument("--dataset", required=True, help="original owner/name on the selected hub")
    parser.add_argument("--hub", choices=("huggingface", "prime_hub"), default="huggingface")
    parser.add_argument("--source-url", help="original environment URL (required for Prime)")
    parser.add_argument("--revision", help="the dataset revision imported")
    parser.add_argument("--license", required=True, help="SPDX id or short name")
    parser.add_argument("--name", help="the version's name (default: from the dataset)")
    parser.add_argument("--admin-url", default=os.environ.get("RELIQUARY_ADMIN_URL"))
    ns = parser.parse_args(argv)
    owner, _, dataset = ns.dataset.partition("/")
    name = ns.name or re.sub(r"[^a-z0-9-]+", "-", dataset.lower()).strip("-")[:63]
    report, verified = report_of(ns.out)
    source = source_of(ns.dataset, hub=ns.hub, url=ns.source_url, revision=ns.revision, license=ns.license)
    body = {"name": name, "tasks_jsonl": (ns.out / "declarations.jsonl").read_text(), "report": report,
            "verified": verified, "license": ns.license, "source": source}
    secret = os.environ["RELIQUARY_ADMIN_SECRET"].encode()
    answer = AdminClient(ns.admin_url, secret, timeout=600).json("POST", "/admin/v1/customer-envs/catalog-versions", body)
    print(json.dumps({k: answer.get(k) for k in ("env_id", "status", "uses", "public", "listed")}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["CATALOG_ACCOUNT", "CatalogRefused", "CatalogVersion", "images_of", "register", "registry_image_exists",
           "report_of"]
