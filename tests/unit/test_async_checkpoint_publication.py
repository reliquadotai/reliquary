"""Async HF publication evidence stays bound to the saved checkpoint."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from reliquary.trainer.hf_backup import HfRepoPerBackup  # noqa: E402


class Api:
    def __init__(self, parent=None, revision="b" * 40, existing=(), extra_after_upload=()):
        self.parent, self.revision = parent, revision
        self.existing, self.extra_after_upload = existing, extra_after_upload
        self.created, self.uploaded = [], []

    def create_repo(self, repo, **kwargs):
        self.created.append((repo, kwargs))

    def model_info(self, repo):
        return SimpleNamespace(sha=self.parent)

    def upload_folder(self, **kwargs):
        self.uploaded.append((kwargs, {p.name: p.read_bytes() for p in Path(kwargs["folder_path"]).iterdir()}))
        return SimpleNamespace(oid=self.revision)

    def list_repo_files(self, repo, *, revision):
        if revision == self.parent:
            return list(self.existing)
        return [*self.uploaded[-1][1], *self.extra_after_upload]


def test_read_only_backup_lookup_does_not_require_a_receipt_directory():
    api = Api()
    repos = HfRepoPerBackup("example", "checkpoint", api)
    assert repos.repo_id(4) == "example/checkpoint-step-00000004"
    with pytest.raises(ValueError, match="receipt directory"):
        repos.upload(4, Path("unused"))
    assert api.created == []
