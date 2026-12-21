import io
import tarfile

import pytest

from reliquary.adapters.registry import AdapterEntry, AdapterRegistry, MemoryBlobs, ingest_upload
from reliquary.adapters.validate import AdapterRefused
from reliquary.models.registry import family_by_id
from tests.unit.test_adapters_validate import SHAPES, TARGETS, make

FAMILY = family_by_id("qwen4-35b-a3b")
REV = "a" * 40


def entry(sha="s" * 64, **over):
    base = dict(sha256=sha, family_id=FAMILY.id, base_repo="r/m", base_revision=REV, rank=4, targets=("q",),
                owner="acct", visibility="private", source="uploaded", status="ready", reason=None, created_at=1.0)
    return AdapterEntry(**{**base, **over})


@pytest.fixture
def reg():
    return AdapterRegistry(MemoryBlobs(), clock=lambda: 5.0)


def test_add_is_idempotent_by_sha(reg):
    first = reg.add(b"tar", "s" * 64, entry(status="validating"))
    again = reg.add(b"other", "s" * 64, entry(owner="someone", status="ready"))
    assert again == first and reg.get("s" * 64).owner == "acct"
    assert reg.store.get(f"adapters/{'s' * 64}.tar") == b"tar"
    assert AdapterEntry.from_dict(first.to_dict()) == first


def test_usable_refuses_private_adapter_of_another_account(reg):
    reg.add(b"t", "s" * 64, entry())
    assert reg.usable("s" * 64, account="acct", family_id=FAMILY.id, revision=REV).owner == "acct"
    with pytest.raises(AdapterRefused, match="adapter not yours"):
        reg.usable("s" * 64, account="other", family_id=FAMILY.id, revision=REV)
    reg.add(b"t", "p" * 64, entry("p" * 64, visibility="public"))
    assert reg.usable("p" * 64, account="other", family_id=FAMILY.id, revision=REV)
    with pytest.raises(AdapterRefused, match="adapter of another base"):
        reg.usable("p" * 64, account="other", family_id=FAMILY.id, revision="b" * 40)


def test_usable_refuses_validating(reg):
    reg.add(b"t", "s" * 64, entry(status="validating"))
    with pytest.raises(AdapterRefused, match="adapter not ready"):
        reg.usable("s" * 64, account="acct", family_id=FAMILY.id, revision=REV)
    with pytest.raises(AdapterRefused, match="adapter not ready"):
        reg.usable("0" * 64, account="acct", family_id=FAMILY.id, revision=REV)
    reg.mark("s" * 64, "ready")
    assert reg.usable("s" * 64, account="acct", family_id=FAMILY.id, revision=REV).status == "ready"
    assert reg.signed_url("s" * 64).endswith(".tar?ttl=3600")


def _tar(path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in sorted(path.iterdir()):
            tar.add(f, arcname=f.name)
    return buf.getvalue()


def _ingest(reg, data, shapes=SHAPES):
    return ingest_upload(reg, tar_or_dir_bytes=data, account="acct", family=FAMILY, base_shapes=shapes,
                         base_repo="r/m", base_revision=REV)


def test_ingest_valid_is_validating_and_stored(reg, tmp_path):
    got = _ingest(reg, _tar(make(tmp_path)))
    assert got.status == "validating" and got.rank == 4 and got.source == "uploaded"
    assert reg.store.exists(f"adapters/{got.sha256}.tar")
    assert _ingest(reg, make(tmp_path, name="b")).sha256 == got.sha256        # a folder gives the same bytes


def test_ingest_refused_keeps_reason(reg, tmp_path):
    got = _ingest(reg, _tar(make(tmp_path)), shapes={k: (1, 1) for k in SHAPES})
    assert got.status == "refused" and got.reason.startswith("shape mismatch")
    assert reg.get(got.sha256).reason == got.reason and not reg.store.exists(f"adapters/{got.sha256}.tar")
    junk = _ingest(reg, b"not a tar")
    assert (junk.status, junk.reason) == ("refused", "not a LoRA adapter")


def test_ingest_unexpected_error_is_refused(reg, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("truncated")

    monkeypatch.setattr("reliquary.adapters.registry.validate_adapter", boom)
    assert _ingest(reg, _tar(make(tmp_path))).reason == "not a LoRA adapter"


def test_refused_entry_replaced_by_new_upload(reg):
    reg.add(None, "s" * 64, entry(status="refused", reason="old"))
    got = reg.add(b"t", "s" * 64, entry(status="validating"))
    assert got.status == "validating" and reg.get("s" * 64).reason is None
    assert reg.store.exists(f"adapters/{'s' * 64}.tar")


def test_same_sha_other_base_refused(reg, tmp_path):
    first = _ingest(reg, _tar(make(tmp_path)))
    with pytest.raises(AdapterRefused, match="adapter registered for another base"):
        ingest_upload(reg, tar_or_dir_bytes=_tar(make(tmp_path, name="b")), account="acct", family=FAMILY,
                      base_shapes=SHAPES, base_repo="r/m", base_revision="b" * 40)
    assert reg.get(first.sha256).base_revision == REV


def test_same_sha_other_account_gets_access(reg, tmp_path):
    first = _ingest(reg, _tar(make(tmp_path)))
    reg.mark(first.sha256, "ready")
    again = ingest_upload(reg, tar_or_dir_bytes=_tar(make(tmp_path, name="b")), account="other", family=FAMILY,
                          base_shapes=SHAPES, base_repo="r/m", base_revision=REV)
    assert again.owner == "acct" and again.accounts == ("other",)
    assert reg.usable(first.sha256, account="other", family_id=FAMILY.id, revision=REV)
    with pytest.raises(AdapterRefused, match="adapter not yours"):
        reg.usable(first.sha256, account="third", family_id=FAMILY.id, revision=REV)
    legacy = {k: v for k, v in reg.get(first.sha256).to_dict().items() if k != "accounts"}
    assert AdapterEntry.from_dict(legacy).accounts == ()


def test_list_by_status(reg):
    reg.add(b"t", "a" * 64, entry("a" * 64, status="validating"))
    reg.add(b"t", "b" * 64, entry("b" * 64, status="ready"))
    reg.add(b"t", "c" * 64, entry("c" * 64, status="validating"))
    assert sorted(e.sha256 for e in reg.list("validating")) == ["a" * 64, "c" * 64]
    assert [e.sha256 for e in reg.list("ready")] == ["b" * 64]


def test_r2_blobs_list_pages_over_the_prefix():
    from reliquary.adapters.registry import R2Blobs

    class Client:
        def __init__(self):
            self.calls = []

        def list_objects_v2(self, **kw):
            self.calls.append(kw)
            if "ContinuationToken" not in kw:
                return {"Contents": [{"Key": "adapters/x.json"}, {"Key": "adapters/x.tar"}], "IsTruncated": True,
                        "NextContinuationToken": "t1"}
            return {"Contents": [{"Key": "adapters/y.json"}], "IsTruncated": False}

    client = Client()
    assert R2Blobs(client, "bkt").list("adapters/") == ["adapters/x.json", "adapters/x.tar", "adapters/y.json"]
    assert client.calls[0] == {"Bucket": "bkt", "Prefix": "adapters/"}
    assert client.calls[1]["ContinuationToken"] == "t1"
