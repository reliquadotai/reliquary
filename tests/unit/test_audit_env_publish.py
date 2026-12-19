"""scripts/audit_env_publish.py: the env, its digest and the boot script in one commit of the env repo, tagged with the
Catalyst revision; it returns the two pins the platform needs (the commit and the boot script's sha256)."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_env_publish", ROOT / "scripts" / "audit_env_publish.py")
publish_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish_module)


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))

    def create_commit(self, repo_id, operations, commit_message, **kw):
        self.calls.append(("create_commit", repo_id, operations, commit_message, kw))
        return SimpleNamespace(oid="c0ffee" * 6 + "abcd")

    def create_tag(self, repo_id, tag, revision=None, **kw):
        self.calls.append(("create_tag", repo_id, tag, revision))


def _files(tmp_path):
    tarball, boot = tmp_path / "audit-env.tar.zst", tmp_path / "audit-boot.sh"
    tarball.write_bytes(b"env" * 1000)
    boot.write_text("#!/bin/bash\necho boot\n")
    return tarball, boot


def test_publish_uploads_env_digest_and_boot_in_one_commit(tmp_path):
    tarball, boot = _files(tmp_path)
    api = FakeApi()
    publish_module.publish(tarball, boot, repo="ReliquaryForge/reliquary-audit-env", revision_tag="38864073", api=api)
    (commit,) = [c for c in api.calls if c[0] == "create_commit"]
    by_path = {op.path_in_repo: op for op in commit[2]}
    assert sorted(by_path) == ["audit-boot.sh", "audit-env.sha256", "audit-env.tar.zst"]
    digest = by_path["audit-env.sha256"].path_or_fileobj
    assert digest == f"{hashlib.sha256(tarball.read_bytes()).hexdigest()}  audit-env.tar.zst\n".encode()
    assert "38864073" in commit[3]


def test_publish_tags_the_commit(tmp_path):
    tarball, boot = _files(tmp_path)
    api = FakeApi()
    publish_module.publish(tarball, boot, repo="ReliquaryForge/reliquary-audit-env", revision_tag="38864073", api=api)
    assert ("create_tag", "ReliquaryForge/reliquary-audit-env", "38864073", "c0ffee" * 6 + "abcd") in api.calls


def test_publish_returns_the_pins(tmp_path):
    tarball, boot = _files(tmp_path)
    pins = publish_module.publish(tarball, boot, repo="ReliquaryForge/reliquary-audit-env", revision_tag="38864073",
                                  api=FakeApi())
    assert pins == {"repo": "ReliquaryForge/reliquary-audit-env", "commit": "c0ffee" * 6 + "abcd", "tag": "38864073",
                    "sha256": hashlib.sha256(tarball.read_bytes()).hexdigest(),
                    "boot_sha256": hashlib.sha256(boot.read_bytes()).hexdigest()}


def test_a_qwen4_env_is_tagged_with_its_stack(tmp_path):
    tarball, boot = _files(tmp_path)
    api = FakeApi()
    pins = publish_module.publish(tarball, boot, repo="r/e", revision_tag="abcd1234", stack="qwen4", api=api)
    assert pins["tag"] == "abcd1234-qwen4"
    assert ("create_tag", "r/e", "abcd1234-qwen4", "c0ffee" * 6 + "abcd") in api.calls
    assert publish_module.publish(tarball, boot, repo="r/e", revision_tag="abcd1234", stack="v1",
                                  api=FakeApi())["tag"] == "abcd1234"
