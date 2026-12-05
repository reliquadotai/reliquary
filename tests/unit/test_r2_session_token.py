"""Temporary R2 credentials through the common client: a key, its secret and a session token name one identity,
handed in or the environment's, and a token never crosses from one to the other. The collector's payer uses
two: one that publishes the index and the receipts, one that reads the registry and the archives. The bucket
here judges each request as R2 does, by the identity that signed it, its scope and its expiry: an expired token
is refused, the refusal is said, and no other credentials are tried."""

from __future__ import annotations

import asyncio
import gzip
import json
from datetime import datetime, timezone

import pytest
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from reliquary.infrastructure import storage
from reliquary.infrastructure.corpus_period_store import period_archive_key, read_period_archive
from reliquary.infrastructure import task_registry_store
from reliquary.infrastructure.task_registry_store import ADMISSION_KEY, ADMISSION_SCHEMA, REGISTRY_KEY, read_registry
from reliquary.ledger import cli, sources
from reliquary.ledger import payout as po
from reliquary.ledger import receipts as rc
from reliquary.shared.task_registry import MECHANISM_RL_DISCOVERED_PRICE, TaskEntry, render_registry

BUCKET = "reliquary"
ARCHIVES, TASKS = "reliquary/corpus-periods/", "reliquary/tasks/"
# The bucket's permanent key, with every right: what a pass must never fall back on.
WIDE = ("wide-id", "wide-secret", None)
PUBLISHER = ("publish-id", "publish-secret", "publish-token")
READER = ("read-id", "read-secret", "read-token")
ACCOUNT = "0123456789abcdef0123456789abcdef"


class R2:
    """A bucket that knows identities: each a key, its secret, its session token (None: a permanent key), the
    prefixes it may get, put and list, and whether it has expired. It keeps the credentials of every client
    built (``built``) and every request with its answer (``requests``)."""

    def __init__(self):
        self.identities: dict[str, dict] = {}
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.built: list[dict] = []
        self.requests: list[tuple] = []
        self.puts = 0
        # Called by the stand-in for the pass, once it has read: what happens while a pass runs.
        self.during_pass = None

    def issue(self, identity, *, get=(), put=(), list=(), expired=False):
        key, secret, token = identity
        self.identities[key] = {"secret": secret, "token": token, "expired": expired,
                                "get": tuple(get), "put": tuple(put), "list": tuple(list)}

    def expire(self, identity):
        self.identities[identity[0]]["expired"] = True

    def store(self, key, body: bytes):
        self.puts += 1
        self.objects[key] = (body, f'"{self.puts}"')

    # What ``aiobotocore``'s session is asked for.
    def create_client(self, service, **kwargs):
        assert service == "s3"
        given = {name: value for name, value in kwargs.items() if name.startswith("aws_")}
        self.built.append(given)
        return _Client(self, given)

    def keys_asked(self) -> list[str]:
        return [given["aws_access_key_id"] for given in self.built]


def _refusal(code: str, status: int, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": f"refused by https://{ACCOUNT}.r2.cloudflarestorage.com"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


class _Client:
    def __init__(self, r2: R2, given: dict):
        self.r2, self.given = r2, given

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __getattr__(self, name):
        raise AssertionError(f"the bucket was asked for {name}")

    def _judge(self, operation: str, action: str, name: str) -> None:
        key = self.given.get("aws_access_key_id")
        identity = self.r2.identities.get(key)
        token = self.given.get("aws_session_token")
        if identity is None:
            answer = ("InvalidAccessKeyId", 403)
        elif identity["secret"] != self.given.get("aws_secret_access_key"):
            answer = ("SignatureDoesNotMatch", 403)
        elif identity["token"] != token:
            # A temporary key with no token is a key R2 does not know; a token that is not its own does not read.
            answer = ("InvalidToken", 400) if token else ("InvalidAccessKeyId", 403)
        elif identity["expired"]:
            answer = ("ExpiredToken", 400)
        elif not any(name.startswith(prefix) for prefix in identity[action]):
            answer = ("AccessDenied", 403)
        else:
            answer = None
        self.r2.requests.append((key, operation, name, "ok" if answer is None else answer[0]))
        if answer is not None:
            raise _refusal(*answer, operation)

    async def get_object(self, Bucket, Key):
        assert Bucket == BUCKET
        self._judge("GetObject", "get", Key)
        if Key not in self.r2.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                              "GetObject")
        body, etag = self.r2.objects[Key]

        class _Body:
            async def read(self, *_):
                return body

            def close(self):
                pass

        return {"Body": _Body(), "ETag": etag}

    async def put_object(self, Bucket, Key, Body, ContentType=None, CacheControl=None, IfNoneMatch=None,
                         IfMatch=None):
        assert Bucket == BUCKET
        self._judge("PutObject", "put", Key)
        held = self.r2.objects.get(Key)
        if (IfNoneMatch == "*" and held is not None) or (IfMatch is not None and (held is None or held[1] != IfMatch)):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}},
                              "PutObject")
        self.r2.store(Key, bytes(Body))

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        client = self

        class _Pages:
            def paginate(self, Bucket, Prefix):
                assert Bucket == BUCKET

                async def pages():
                    client._judge("ListObjectsV2", "list", Prefix)
                    yield {"Contents": [{"Key": key, "LastModified": datetime(2026, 12, 4, tzinfo=timezone.utc)}
                                        for key in sorted(client.r2.objects) if key.startswith(Prefix)]}

                return pages()

        return _Pages()


@pytest.fixture
def r2(monkeypatch):
    """The bucket behind ``storage.get_s3_client``, with nothing in the environment that names an identity."""
    bucket = R2()
    monkeypatch.setattr(storage, "get_session", lambda: bucket)
    for name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", storage.SESSION_TOKEN_VARIABLE, "R2_ENDPOINT_URL",
                 *cli.PUBLISH_KEY_VARIABLES, cli.PUBLISH_TOKEN_VARIABLE, "AWS_ACCESS_KEY_ID",
                 "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("R2_ACCOUNT_ID", ACCOUNT)
    monkeypatch.setenv("R2_BUCKET_ID", BUCKET)
    return bucket


def _environment(monkeypatch, identity, names=("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_SESSION_TOKEN")):
    for name, value in zip(names, identity):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _publishing(monkeypatch, identity):
    _environment(monkeypatch, identity, (*cli.PUBLISH_KEY_VARIABLES, cli.PUBLISH_TOKEN_VARIABLE))


# -- one identity: handed in, or the environment's -----------------------------------------------------------------------


def test_the_variable_of_the_session_token_is_named_beside_the_key_and_the_secret():
    assert storage.SESSION_TOKEN_VARIABLE == "R2_SESSION_TOKEN"
    assert cli.PUBLISH_TOKEN_VARIABLE == "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN"
    assert cli.PUBLISH_KEY_VARIABLES == ("RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID",
                                         "RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY")
    assert cli.READ_KEY_VARIABLES == ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_SESSION_TOKEN")


def test_with_no_token_a_client_is_given_the_key_and_the_secret_alone_as_before(r2, monkeypatch):
    _environment(monkeypatch, WIDE)
    assert storage.r2_identity() == {"aws_access_key_id": "wide-id", "aws_secret_access_key": "wide-secret"}
    # An empty variable, or one of spaces, is no token: a secret that is not set reads so in a workflow.
    for empty in ("", "   ", "\n"):
        monkeypatch.setenv("R2_SESSION_TOKEN", empty)
        assert "aws_session_token" not in storage.r2_identity()
    assert "aws_session_token" not in storage.r2_identity("a", "b", "")
    assert "aws_session_token" not in storage.r2_identity("a", "b", None)
    storage.get_s3_client()
    assert r2.built == [{"aws_access_key_id": "wide-id", "aws_secret_access_key": "wide-secret"}]


def test_the_environments_token_goes_with_the_environments_key(r2, monkeypatch):
    _environment(monkeypatch, READER)
    monkeypatch.setenv("R2_SESSION_TOKEN", "  read-token\n")
    assert storage.r2_identity() == {"aws_access_key_id": "read-id", "aws_secret_access_key": "read-secret",
                                     "aws_session_token": "read-token"}
    storage.get_s3_client(bucket_name="elsewhere", max_pool_connections=4)
    assert r2.built == [{"aws_access_key_id": "read-id", "aws_secret_access_key": "read-secret",
                         "aws_session_token": "read-token"}]


def test_a_key_handed_in_never_takes_the_environments_token(r2, monkeypatch):
    _environment(monkeypatch, READER)
    assert storage.r2_identity("publish-id", "publish-secret") == {
        "aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret"}
    assert storage.r2_identity("publish-id", "publish-secret", " publish-token ") == {
        "aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret",
        "aws_session_token": "publish-token"}
    # Nor does a key handed in alone, or a secret alone: what is not handed in is the environment's as before,
    # and no token goes with a pair made of both.
    assert storage.r2_identity("publish-id") == {"aws_access_key_id": "publish-id",
                                                 "aws_secret_access_key": "read-secret"}
    assert storage.r2_identity(None, "publish-secret") == {"aws_access_key_id": "read-id",
                                                           "aws_secret_access_key": "publish-secret"}
    storage.get_s3_client(access_key_id="publish-id", secret_access_key="publish-secret",
                          session_token="publish-token")
    storage.get_s3_client(access_key_id="publish-id", secret_access_key="publish-secret")
    assert r2.built == [{"aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret",
                         "aws_session_token": "publish-token"},
                        {"aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret"}]


@pytest.mark.parametrize("key, secret", [(None, None), ("publish-id", None), (None, "publish-secret"), ("", "")])
def test_a_token_handed_in_without_its_key_and_its_secret_is_refused(r2, monkeypatch, key, secret):
    _environment(monkeypatch, WIDE)
    with pytest.raises(ValueError, match="a session token goes with the key and the secret it was issued with"):
        storage.r2_identity(key, secret, "publish-token")
    with pytest.raises(ValueError, match="hand in all three, or none"):
        storage.get_s3_client(access_key_id=key, secret_access_key=secret, session_token="publish-token")
    # No client was built with the environment's key and that token.
    assert r2.built == []


def test_a_client_is_built_for_r2_as_before_apart_from_its_credentials(monkeypatch):
    asked: list = []

    class Session:
        def create_client(self, service, **kwargs):
            asked.append((service, kwargs))
            return "the client"

    monkeypatch.setattr(storage, "get_session", Session)
    monkeypatch.setenv("R2_ACCOUNT_ID", ACCOUNT)
    monkeypatch.delenv("R2_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("R2_REGION", raising=False)
    _environment(monkeypatch, READER)
    assert storage.get_s3_client() == "the client"
    (service, kwargs), = asked
    assert service == "s3" and sorted(kwargs) == ["aws_access_key_id", "aws_secret_access_key", "aws_session_token",
                                                  "config", "endpoint_url", "region_name"]
    assert kwargs["endpoint_url"] == f"https://{ACCOUNT}.r2.cloudflarestorage.com" and kwargs["region_name"] == "us-east-1"
    assert (kwargs["config"].connect_timeout, kwargs["config"].read_timeout) == (15, 30)


def test_the_real_client_signs_with_the_identity_it_was_given_and_nothing_from_the_aws_environment(monkeypatch):
    """No bucket here: the real client signs a URL, which shows the key and the token it signs with."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "aws-env-" + name.lower())
    monkeypatch.setenv("R2_ACCOUNT_ID", ACCOUNT)
    monkeypatch.delenv("R2_ENDPOINT_URL", raising=False)
    _environment(monkeypatch, READER)

    async def signed(**identity) -> str:
        async with storage.get_s3_client(**identity) as client:
            return await client.generate_presigned_url("get_object", Params={"Bucket": BUCKET, "Key": REGISTRY_KEY})

    url = asyncio.run(signed())
    assert "read-id" in url and "read-token" in url and "aws-env" not in url
    url = asyncio.run(signed(**_handed_in(PUBLISHER)))
    assert "publish-id" in url and "publish-token" in url and "read-" not in url and "aws-env" not in url
    # A key with no token signs with none: not the environment's, not AWS's.
    url = asyncio.run(signed(access_key_id="publish-id", secret_access_key="publish-secret"))
    assert "publish-id" in url and "oken" not in url and "read-" not in url and "aws-env" not in url
    monkeypatch.delenv("R2_SESSION_TOKEN")
    url = asyncio.run(signed())
    assert "read-id" in url and "oken" not in url and "aws-env" not in url


# -- the two identities of the collector's payer ---------------------------------------------------------------------------


def _receipt(folder, name="payout-2026-12-06-execute.json"):
    """An executed receipt with one paid batch and no announcement: published with no read of the chain."""
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({
        "schema": po.PAYOUT_RECEIPT_SCHEMA, "mode": po.MODE_EXECUTE, "pass_day": "2026-12-06", "as_of": 1.0,
        "collector_coldkey": "5Collector", "payer": None, "stopped": None,
        "paid": {"transfers": 1, "rao": 7, "fee_tao": 0.0},
        "batches": [{"batch_id": "2026-12-06-aa", "state": po.BATCH_FINALIZED, "extrinsic_hash": "0x" + "ab" * 32,
                     "block_number": 9_700_000, "transfers": [{"coldkey": "5A", "amount_rao": 7}]}]}))
    return path


def _publisher_scope(r2, **kwargs):
    r2.issue(PUBLISHER, get=(rc.PUBLIC_PREFIX,), put=(rc.PUBLIC_PREFIX,), **kwargs)


def _reader_scope(r2, **kwargs):
    r2.issue(READER, get=(ARCHIVES, TASKS), list=(ARCHIVES,), **kwargs)


def _registry() -> bytes:
    return render_registry({"rl-a": TaskEntry(
        task_id="rl-a", profile_id="qwen3-4b-base-dapo-fill-closed-v6", profile_sha256="a" * 64,
        mechanism=MECHANISM_RL_DISCOVERED_PRICE, status="active", retired_at=None,
        params={"start": 1.0, "decay": 0.99, "rounds_per_step": 1000, "deadband": 0.80, "snap": 1.20, "floor": 0.05,
                "cap": 0.6, "median_rounds": 4800, "last_good_fills": 50})})


def _handed_in(identity) -> dict:
    return {"access_key_id": identity[0], "secret_access_key": identity[1], "session_token": identity[2]}


def test_temporary_credentials_limited_to_the_public_payouts_publish_the_receipts_and_the_index(r2, tmp_path):
    _publisher_scope(r2)
    path = _receipt(tmp_path / "receipts")
    results = asyncio.run(rc.publish([path], execute=True, **_handed_in(PUBLISHER)))
    key = f"{rc.PUBLIC_PREFIX}transfers/2026-12-06/{path.name}"
    assert [(r["action"], r["key"]) for r in results] == [("written", key)]
    assert r2.objects[key][0] == path.read_bytes()
    assert [e["key"] for e in json.loads(r2.objects[rc.INDEX_KEY][0])["receipts"]] == [key]
    # The index is read back with them too.
    assert asyncio.run(rc.published_batches(**_handed_in(PUBLISHER))) == {"0x" + "ab" * 32}
    # Every request was signed by that identity, and every one is inside the public payouts prefix.
    assert set(r2.keys_asked()) == {"publish-id"}
    assert all(given.get("aws_session_token") == "publish-token" for given in r2.built)
    assert {(who, answer) for who, _, _, answer in r2.requests} == {("publish-id", "ok")}
    assert all(name.startswith(rc.PUBLIC_PREFIX) for _, _, name, _ in r2.requests)
    assert {operation for _, operation, _, _ in r2.requests} == {"GetObject", "PutObject"}


def test_the_publishing_identity_cannot_read_the_registry_or_an_archive_nor_the_reading_one_publish(r2, tmp_path,
                                                                                                    monkeypatch):
    _publisher_scope(r2)
    _reader_scope(r2)
    with pytest.raises(ClientError) as refused:
        asyncio.run(read_registry(strict=False, **_handed_in(PUBLISHER)))
    assert refused.value.response["Error"]["Code"] == "AccessDenied"
    _environment(monkeypatch, READER)
    with pytest.raises(ClientError) as refused:
        asyncio.run(rc.publish([_receipt(tmp_path / "receipts")], execute=True))
    assert refused.value.response["Error"]["Code"] == "AccessDenied" and rc.INDEX_KEY not in r2.objects


def test_temporary_credentials_limited_to_get_and_list_read_the_registry_and_the_archives(r2, monkeypatch):
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    key = period_archive_key("order-gen-a", 23986, 23987)
    r2.store(key, gzip.compress(json.dumps({"task_id": "order-gen-a", "work_period": 23986}).encode()))
    r2.store(REGISTRY_KEY, _registry())
    r2.store(ADMISSION_KEY, json.dumps({"schema": ADMISSION_SCHEMA, "tasks": {}}).encode())
    assert [row[:3] for row in asyncio.run(sources.list_bucket_archives())] == [("order-gen-a", 23986, 23987)]
    assert asyncio.run(read_period_archive("order-gen-a", 23986, 23987)) == {"task_id": "order-gen-a",
                                                                               "work_period": 23986}
    entries, etag = asyncio.run(read_registry(strict=False))
    assert list(entries) == ["rl-a"] and etag is not None
    # What the registry's read asks next when it holds a generation task: who is admitted.
    assert asyncio.run(task_registry_store._read_admissions())[0] == {}
    assert set(r2.keys_asked()) == {"read-id"}
    assert all(given.get("aws_session_token") == "read-token" for given in r2.built)
    assert [(operation, name, answer) for _, operation, name, answer in r2.requests] == [
        ("ListObjectsV2", ARCHIVES, "ok"), ("GetObject", key, "ok"), ("GetObject", REGISTRY_KEY, "ok"),
        ("GetObject", ADMISSION_KEY, "ok")]
    # It writes nothing: a write is refused, whatever the prefix.
    for target in (key, REGISTRY_KEY, rc.INDEX_KEY):
        with pytest.raises(ClientError) as refused:
            asyncio.run(storage.upload_json(target, {"x": 1}))
        assert refused.value.response["Error"]["Code"] == "AccessDenied"


def test_a_temporary_key_without_its_token_is_a_key_the_bucket_does_not_know(r2, monkeypatch):
    _reader_scope(r2)
    _environment(monkeypatch, (READER[0], READER[1], None))
    with pytest.raises(ClientError) as refused:
        asyncio.run(sources.list_bucket_archives())
    assert refused.value.response["Error"]["Code"] == "InvalidAccessKeyId"
    assert cli.credentials_refused(refused.value) == "InvalidAccessKeyId, HTTP 403, on ListObjectsV2"


# -- an expired token ------------------------------------------------------------------------------------------------------


def test_an_expired_reading_token_is_refused_and_no_other_credentials_are_tried(r2, monkeypatch):
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _publisher_scope(r2)
    _reader_scope(r2, expired=True)
    _environment(monkeypatch, READER)
    # Other identities are in the environment, a wider one among them.
    _publishing(monkeypatch, PUBLISHER)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", WIDE[0])
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", WIDE[1])
    r2.store(REGISTRY_KEY, _registry())
    for read in (lambda: sources.list_bucket_archives(), lambda: read_registry(strict=False),
                 lambda: read_period_archive("order-gen-a", 1, 2)):
        with pytest.raises(ClientError) as refused:
            asyncio.run(read())
        assert refused.value.response["Error"]["Code"] == "ExpiredToken"
        assert cli.credentials_refused(refused.value).startswith("ExpiredToken, HTTP 400, on ")
    # One client for each read, each signed by the reading identity with its token: nothing else was asked.
    assert r2.built == [{"aws_access_key_id": "read-id", "aws_secret_access_key": "read-secret",
                         "aws_session_token": "read-token"}] * 3
    assert {(who, answer) for who, _, _, answer in r2.requests} == {("read-id", "ExpiredToken")}


def test_an_expired_publishing_token_is_refused_and_no_other_credentials_are_tried(r2, tmp_path, monkeypatch):
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _publisher_scope(r2, expired=True)
    _environment(monkeypatch, WIDE)                 # the bucket's own key is in the environment, and is valid
    path = _receipt(tmp_path / "receipts")
    with pytest.raises(ClientError) as refused:
        asyncio.run(rc.publish([path], execute=True, **_handed_in(PUBLISHER)))
    assert refused.value.response["Error"]["Code"] == "ExpiredToken"
    assert r2.objects == {} and set(r2.keys_asked()) == {"publish-id"}
    assert {(who, answer) for who, _, _, answer in r2.requests} == {("publish-id", "ExpiredToken")}


# -- the unattended pass ---------------------------------------------------------------------------------------------------


@pytest.fixture
def unattended(r2, monkeypatch, tmp_path):
    """``pay-auto`` with its real publication on the bucket, and a pass that reads the registry and the archives
    as the real one does (with the environment's identity) and writes one receipt. Returns (run, the calls)."""
    calls: list = []
    folder = tmp_path / "receipts"

    async def collect_payout(**kwargs):
        calls.append(kwargs)
        await read_registry(strict=False)
        await sources.list_bucket_archives()
        path = _receipt(folder)
        if r2.during_pass is not None:
            r2.during_pass()
        return json.loads(path.read_text()), path

    monkeypatch.setattr(cli, "collect_payout", collect_payout)
    monkeypatch.setattr(cli, "_standing_view", lambda network: None)
    monkeypatch.setattr(cli, "render_payout", lambda receipt: "the receipt")
    folder.mkdir()

    def run(*extra):
        return CliRunner().invoke(cli.ledger_app, [
            "pay-auto", "--collector-coldkey", "5Collector", "--collector-hotkey", "5Hot", "--payer", "5Payer",
            "--max-announce", "30", "--journal", str(tmp_path / "journal.sqlite"), "--receipts", str(folder), *extra])

    return run, calls


def test_the_unattended_pass_publishes_with_its_own_temporary_credentials_and_reads_with_the_others(
        r2, unattended, monkeypatch):
    run, calls = unattended
    _publisher_scope(r2)
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    result = run()
    assert result.exit_code == 0, result.output
    # The pass is handed the publishing identity whole, token included, for the index it reads.
    assert calls[0]["publish_with"] == {"access_key_id": "publish-id", "secret_access_key": "publish-secret",
                                        "session_token": "publish-token"}
    # Each request was signed by the identity whose scope holds it, and none was refused.
    assert {answer for _, _, _, answer in r2.requests} == {"ok"}
    for who, operation, name, _ in r2.requests:
        assert who == ("publish-id" if name.startswith(rc.PUBLIC_PREFIX) else "read-id"), (who, operation, name)
    assert {given["aws_access_key_id"]: given.get("aws_session_token") for given in r2.built} == {
        "publish-id": "publish-token", "read-id": "read-token"}
    assert rc.INDEX_KEY in r2.objects
    assert json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))["published"] == 1


def test_the_publishing_identity_has_no_token_unless_its_own_variable_holds_one(r2, unattended, monkeypatch):
    run, calls = unattended
    r2.issue(("publish-id", "publish-secret", None), get=(rc.PUBLIC_PREFIX,), put=(rc.PUBLIC_PREFIX,))
    _reader_scope(r2)
    _environment(monkeypatch, READER)               # the reading identity has a token; the publishing one none
    _publishing(monkeypatch, ("publish-id", "publish-secret", None))
    r2.store(REGISTRY_KEY, _registry())
    for empty in (None, "", "  "):
        if empty is not None:
            monkeypatch.setenv(cli.PUBLISH_TOKEN_VARIABLE, empty)
        result = run()
        assert result.exit_code == 0, result.output
        assert calls[-1]["publish_with"] == {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    assert all("aws_session_token" not in given for given in r2.built if given["aws_access_key_id"] == "publish-id")
    assert {answer for _, _, _, answer in r2.requests} == {"ok"}


PUBLISHING_REFUSED = ("pay-auto: the bucket refused the publishing credentials ({}): "
                      "RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID, RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY, "
                      "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN.")


def _said(result) -> str:
    return " ".join(result.output.split())


def test_an_expired_publishing_token_stops_the_unattended_pass_before_it_sends_anything(r2, unattended, monkeypatch):
    run, calls = unattended
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _publisher_scope(r2, expired=True)
    _environment(monkeypatch, WIDE)                 # wider rights are at hand, and valid
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    result = run()
    # Nothing was there to publish, and the pass still did not run: its index was read first, and refused.
    # The pass ends on its own exit, not on the bucket's error, whose text names the account.
    assert result.exit_code == 1 and calls == [] and isinstance(result.exception, SystemExit)
    assert PUBLISHING_REFUSED.format("ExpiredToken, HTTP 400, on GetObject") in _said(result)
    assert "No other credentials were tried, the bucket's reading ones included" in _said(result)
    # The account is not said: the bucket's answer names it.
    assert ACCOUNT not in result.output and "cloudflarestorage" not in result.output
    assert r2.requests == [("publish-id", "GetObject", rc.INDEX_KEY, "ExpiredToken")]
    assert set(r2.keys_asked()) == {"publish-id"} and list(r2.objects) == [REGISTRY_KEY]


def test_a_publishing_token_that_expires_during_the_pass_is_said_and_the_next_pass_publishes_first(
        r2, unattended, monkeypatch):
    run, calls = unattended
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _publisher_scope(r2)
    _environment(monkeypatch, WIDE)
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    r2.during_pass = lambda: r2.expire(PUBLISHER)
    result = run()
    assert result.exit_code == 1 and len(calls) == 1 and isinstance(result.exception, SystemExit)
    assert PUBLISHING_REFUSED.format("ExpiredToken, HTTP 400, on GetObject") in _said(result)
    # The receipt is on the disk, not in the bucket, and the wide key did not write it.
    assert rc.INDEX_KEY not in r2.objects and list(r2.objects) == [REGISTRY_KEY]
    assert [(who, operation) for who, operation, name, answer in r2.requests
            if name.startswith(rc.PUBLIC_PREFIX) and who != "publish-id"] == []
    # New credentials of the same scope: the next pass publishes what the last one wrote before it runs.
    fresh = ("publish-id-2", "publish-secret-2", "publish-token-2")
    r2.issue(fresh, get=(rc.PUBLIC_PREFIX,), put=(rc.PUBLIC_PREFIX,))
    _publishing(monkeypatch, fresh)
    r2.during_pass = lambda: calls.append(sorted(r2.objects))
    result = run()
    assert result.exit_code == 0, result.output
    key = f"{rc.PUBLIC_PREFIX}transfers/2026-12-06/payout-2026-12-06-execute.json"
    assert calls[-1] == sorted([REGISTRY_KEY, rc.INDEX_KEY, key])


def test_an_expired_reading_token_stops_the_unattended_pass_and_names_the_reading_credentials(
        r2, unattended, monkeypatch):
    run, calls = unattended
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _publisher_scope(r2)
    _reader_scope(r2, expired=True)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", WIDE[0])
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", WIDE[1])
    r2.store(REGISTRY_KEY, _registry())
    result = run()
    assert result.exit_code == 1 and len(calls) == 1 and isinstance(result.exception, SystemExit)
    said = _said(result)
    assert ("pay-auto: the bucket refused the credentials a request of the pass was signed with "
            "(ExpiredToken, HTTP 400, on GetObject). The registry and the archives are read with "
            "R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_SESSION_TOKEN; the index with "
            "RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID, RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY, "
            "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN.") in said
    assert "No other credentials were tried" in said and "pay-auto {" not in said
    # The registry was not read with the publishing identity, nor with the wide one.
    assert set(r2.keys_asked()) == {"publish-id", "read-id"}
    assert [(who, answer) for who, _, name, answer in r2.requests if name == REGISTRY_KEY] == [
        ("read-id", "ExpiredToken")]
    assert ACCOUNT not in result.output


def test_a_bucket_error_that_is_not_a_refusal_of_credentials_is_raised_as_it_is(r2, unattended, monkeypatch):
    run, calls = unattended
    _publisher_scope(r2)
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    # No registry: the stand-in's read of an absent one is not a refusal; a listing that fails is not one either.
    boom = ClientError({"Error": {"Code": "InternalError"}, "ResponseMetadata": {"HTTPStatusCode": 500}},
                       "ListObjectsV2")
    assert cli.credentials_refused(boom) is None and cli.credentials_refused(RuntimeError("AccessDenied")) is None
    r2.during_pass = lambda: (_ for _ in ()).throw(boom)
    r2.store(REGISTRY_KEY, _registry())
    result = run()
    assert result.exit_code == 1 and result.exception is boom
    assert "refused" not in result.output


@pytest.mark.parametrize("code, status, refused", [
    ("ExpiredToken", 400, True), ("InvalidToken", 400, True), ("TokenRefreshRequired", 400, True),
    ("InvalidAccessKeyId", 403, True), ("SignatureDoesNotMatch", 403, True), ("AccessDenied", 403, True),
    ("Unauthorized", 401, True), ("", 403, True), ("SomethingNew", 401, True), ("", None, False),
    # Each listed code is a refusal whatever status came with it.
    ("AccessDenied", None, True), ("ExpiredToken", None, True), ("InvalidAccessKeyId", None, True),
    ("InvalidToken", None, True), ("SignatureDoesNotMatch", None, True), ("TokenRefreshRequired", None, True),
    ("Unauthorized", None, True), ("SomethingNew", 400, False),
    ("NoSuchKey", 404, False), ("PreconditionFailed", 412, False), ("SlowDown", 503, False),
    ("InternalError", 500, False)])
def test_what_counts_as_a_refusal_of_credentials(code, status, refused):
    answer = ClientError({"Error": {"Code": code, "Message": f"account {ACCOUNT}"},
                          "ResponseMetadata": {"HTTPStatusCode": status}}, "PutObject")
    said = cli.credentials_refused(answer)
    assert (said is not None) is refused
    if refused:
        assert said == f"{code or 'no code'}, HTTP {status}, on PutObject" and ACCOUNT not in said
