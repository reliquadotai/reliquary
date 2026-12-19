"""Publish the audit env (docker/Dockerfile.audit-env) and the boot script (docker/audit-boot.sh) to the public
Hugging Face repo an audit card boots from: one commit per Catalyst revision, tagged with it. Prints the pins the
platform sets: AUDIT_ENV_REVISION (the commit) and AUDIT_BOOT_SHA256.

    HF_TOKEN=... python scripts/audit_env_publish.py --tarball audit-env.tar.zst --tag <catalyst sha8>

A stack other than v1 (docker/Dockerfile.audit-env-<stack>) is tagged ``<sha8>-<stack>``: the platform's
``AUDIT_ENV_REVISIONS_JSON`` maps each stack to its revision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = "ReliquaryForge/reliquary-audit-env"
BOOT = Path(__file__).resolve().parents[1] / "docker" / "audit-boot.sh"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(64 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(tarball: Path, boot: Path, *, repo: str, revision_tag: str, api, stack: str = "v1") -> dict:
    from huggingface_hub import CommitOperationAdd

    if stack != "v1":
        revision_tag = f"{revision_tag}-{stack}"
    env_sha, boot_sha = sha256_of(tarball), sha256_of(boot)
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    commit = api.create_commit(
        repo, operations=[CommitOperationAdd("audit-env.tar.zst", str(tarball)),
                          CommitOperationAdd("audit-env.sha256", f"{env_sha}  audit-env.tar.zst\n".encode()),
                          CommitOperationAdd("audit-boot.sh", str(boot))],
        commit_message=f"audit env for Catalyst {revision_tag}", repo_type="model")
    api.create_tag(repo, tag=revision_tag, revision=commit.oid, repo_type="model")
    return {"repo": repo, "commit": commit.oid, "tag": revision_tag, "sha256": env_sha, "boot_sha256": boot_sha}


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tarball", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="the Catalyst revision the env was built from (sha8)")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--stack", default="v1", help="the software stack the env was built for")
    parser.add_argument("--boot", type=Path, default=BOOT)
    args = parser.parse_args()
    print(json.dumps(publish(args.tarball, args.boot, repo=args.repo, revision_tag=args.tag, api=HfApi(),
                             stack=args.stack), indent=1))


if __name__ == "__main__":
    main()
