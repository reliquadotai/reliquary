"""The probe the operator runs with each bucket identity: what it calls a read, a missing key and a refusal."""

from __future__ import annotations

import io
import json

import pytest
from botocore.exceptions import ClientError

from scripts import r2_closings_probe as probe

PRESENT = "reliquary/corpus-closings/order-gen-contract1.json"


def _error(code: str, status: int) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "names the account"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")


class Bucket:
    """R2 as one identity sees it: what it may list and get, and the keys that exist."""

    def __init__(self, *, keys=(PRESENT,), get=("reliquary/corpus-closings/",), list_=("reliquary/corpus-closings/",)):
        self.keys, self.get, self.list = set(keys), tuple(get), tuple(list_)
        self.calls: list[tuple[str, str]] = []

    def _listing(self, prefix):
        if not any(prefix.startswith(allowed) for allowed in self.list):
            raise _error("AccessDenied", 403)
        return {"Contents": [{"Key": key} for key in sorted(self.keys) if key.startswith(prefix)]}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        bucket = self

        class Pages:
            def paginate(self, Bucket, Prefix):
                bucket.calls.append(("list", Prefix))
                return [bucket._listing(Prefix)]

        return Pages()

    def list_objects_v2(self, Bucket, Prefix, MaxKeys):
        self.calls.append(("list", Prefix))
        return self._listing(Prefix)

    def get_object(self, Bucket, Key):
        self.calls.append(("get", Key))
        if not any(Key.startswith(allowed) for allowed in self.get):
            raise _error("AccessDenied", 403)
        if Key not in self.keys:
            raise _error("NoSuchKey", 404)
        return {"Body": io.BytesIO(b"{}")}


def _by_name(checks):
    return {c["check"]: c for c in checks}


def test_an_identity_scoped_to_the_closings_passes_every_check():
    checks = _by_name(probe.probe(Bucket(), "reliquary"))
    assert {name: c["got"] for name, c in checks.items()} == {
        "list": "read", "present": "read", "absent": "missing", "outside": "refused", "list-outside": "refused"}
    assert all(c["ok"] for c in checks.values())
    assert checks["present"]["target"] == PRESENT and checks["list"]["listed"] == 1


def test_a_refusal_of_a_key_under_the_prefix_is_not_taken_for_a_missing_one():
    # An identity that may list but not get: the absent key's 403 fails the check that tells them apart.
    checks = _by_name(probe.probe(Bucket(get=()), "reliquary"))
    assert checks["absent"]["got"] == "refused" and not checks["absent"]["ok"]
    assert checks["present"]["got"] == "refused" and not checks["present"]["ok"]


def test_an_identity_wider_than_the_closings_fails():
    checks = _by_name(probe.probe(Bucket(get=("reliquary/",), list_=("reliquary/",),
                                         keys=(PRESENT, probe.OUTSIDE_KEY)), "reliquary"))
    assert not checks["outside"]["ok"] and checks["outside"]["got"] == "read"
    assert not checks["list-outside"]["ok"] and checks["list-outside"]["got"] == "read"


def test_an_identity_that_cannot_list_the_closings_fails_the_listing():
    checks = _by_name(probe.probe(Bucket(list_=()), "reliquary", present_key=PRESENT))
    assert checks["list"]["got"] == "refused" and not checks["list"]["ok"]
    assert checks["present"]["ok"]


def test_with_no_closing_yet_the_present_read_is_skipped_and_said():
    checks = _by_name(probe.probe(Bucket(keys=()), "reliquary"))
    assert checks["present"]["got"] == "skipped" and "--present-key" in checks["present"]["note"]
    assert all(c["ok"] for c in checks.values())


def test_it_only_reads():
    bucket = Bucket()
    probe.probe(bucket, "reliquary")
    assert {call for call, _ in bucket.calls} == {"list", "get"}


def test_the_command_prints_codes_never_credentials_nor_answers(monkeypatch, capsys):
    bucket = Bucket()
    monkeypatch.setattr(probe, "_client", lambda: bucket)
    for name, value in (("R2_ACCESS_KEY_ID", "key-id-value"), ("R2_SECRET_ACCESS_KEY", "secret-value"),
                        ("R2_SESSION_TOKEN", "token-value"), ("R2_BUCKET_ID", "reliquary")):
        monkeypatch.setenv(name, value)
    assert probe.main([]) == 0
    out = capsys.readouterr().out
    lines = [json.loads(line) for line in out.splitlines()]
    assert lines[-1] == {"summary": "ok", "bucket": "reliquary", "temporary_credentials": True, "failed": []}
    assert not any(secret in out for secret in ("key-id-value", "secret-value", "token-value", "names the account"))


def test_a_failed_check_exits_1_and_an_incomplete_identity_2(monkeypatch, capsys):
    monkeypatch.setattr(probe, "_client", lambda: Bucket(get=()))
    assert probe.main([]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["failed"] == ["present", "absent"]
    monkeypatch.setattr(probe, "_client", lambda: None)
    assert probe.main([]) == 2


@pytest.mark.parametrize("missing", ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"])
def test_the_client_needs_a_whole_identity(monkeypatch, missing):
    for name in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv(missing, " ")
    assert probe._client() is None
