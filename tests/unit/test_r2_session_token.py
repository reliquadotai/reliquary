"""Temporary R2 credentials through the common client: a key, its secret and a session token name one identity,
handed in whole or the environment's, and nothing crosses from one to the other. The collector's payer uses
two: one that publishes the index and the transfers' receipts, one that reads the registry and the archives.
The bucket here judges each request as R2 does, by the identity that signed it, its scope and its expiry: an
expired token is refused, the refusal is said, and no other credentials are tried."""

from __future__ import annotations

import asyncio
import collections
import gzip
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
import typer
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from reliquary.infrastructure import storage
from reliquary.infrastructure.corpus_closing_store import CLOSINGS_PREFIX, closing_key
from reliquary.infrastructure.corpus_period_store import period_archive_key, read_period_archive
from reliquary.infrastructure import task_registry_store
from reliquary.infrastructure.task_registry_store import ADMISSION_KEY, ADMISSION_SCHEMA, REGISTRY_KEY, read_registry
from reliquary.ledger import cli, sources
from reliquary.ledger import payout as po
from reliquary.ledger import receipts as rc
from reliquary.ledger.surplus import SURPLUS_RECEIPT_SCHEMA
from reliquary.shared.task_registry import MECHANISM_RL_DISCOVERED_PRICE, TaskEntry, render_registry

BUCKET = "reliquary"
ARCHIVES = "reliquary/corpus-periods/"
# What the timer's publishing delegation holds, to get and to put: the index, and the transfers' receipts.
PUBLISHED = (rc.INDEX_KEY, f"{rc.PUBLIC_PREFIX}transfers/")
# The bucket's permanent key, with every right: what a pass must never fall back on.
WIDE = ("wide-id", "wide-secret", None)
PUBLISHER = ("publish-id", "publish-secret", "publish-token")
READER = ("read-id", "read-secret", "read-token")
ACCOUNT = "0123456789abcdef0123456789abcdef"
# The account of the receipts' bucket, when it is not the archives' (RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID).
RECEIPTS_ACCOUNT = "fedcba9876543210fedcba9876543210"
# The receipts' bucket there (RELIQUARY_PAYOUT_PUBLISH_BUCKET).
RECEIPTS_BUCKET = "reliquary-payout-receipts"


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
        # The storage account and the bucket each request was sent to (its client's endpoint, its argument),
        # with the key that signed it: (account, bucket, key, operation, name, answer).
        self.accounts: list[tuple] = []

    def issue(self, identity, *, get=(), put=(), list=(), expired=False, account=ACCOUNT, bucket=BUCKET):
        """An identity of ``account``, a key R2 knows in that account alone, scoped to ``bucket`` there."""
        key, secret, token = identity
        self.identities[key] = {"secret": secret, "token": token, "expired": expired,
                                "get": tuple(get), "put": tuple(put), "list": tuple(list), "account": account,
                                "bucket": bucket}

    def expire(self, identity):
        self.identities[identity[0]]["expired"] = True

    def store(self, key, body: bytes):
        self.puts += 1
        self.objects[key] = (body, f'"{self.puts}"')

    # What ``aiobotocore``'s session is asked for.
    def register_component(self, name, component):
        assert name == "data_loader"

    def create_client(self, service, **kwargs):
        assert service == "s3"
        given = {name: value for name, value in kwargs.items() if name.startswith("aws_")}
        self.built.append(given)
        account = re.fullmatch(r"https://([^.]+)\.r2\.cloudflarestorage\.com", kwargs.get("endpoint_url") or "")
        return _Client(self, given, account and account.group(1))

    def keys_asked(self) -> list[str]:
        return [given["aws_access_key_id"] for given in self.built]


def _refusal(code: str, status: int, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": f"refused by https://{ACCOUNT}.r2.cloudflarestorage.com"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


class _Client:
    def __init__(self, r2: R2, given: dict, account: str | None = None):
        self.r2, self.given, self.account = r2, given, account

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __getattr__(self, name):
        raise AssertionError(f"the bucket was asked for {name}")

    def _judge(self, operation: str, action: str, name: str, bucket: str) -> None:
        key = self.given.get("aws_access_key_id")
        identity = self.r2.identities.get(key)
        token = self.given.get("aws_session_token")
        if identity is None or identity["account"] != self.account:
            # A key belongs to one account: sent to another, it is a key that account does not know.
            answer = ("InvalidAccessKeyId", 403)
        elif identity["secret"] != self.given.get("aws_secret_access_key"):
            answer = ("SignatureDoesNotMatch", 403)
        elif identity["token"] != token:
            # A temporary key with no token is a key R2 does not know; a token that is not its own does not read.
            answer = ("InvalidToken", 400) if token else ("InvalidAccessKeyId", 403)
        elif identity["expired"]:
            answer = ("ExpiredToken", 400)
        elif bucket != identity["bucket"] or not any(name.startswith(prefix) for prefix in identity[action]):
            answer = ("AccessDenied", 403)
        else:
            answer = None
        self.r2.requests.append((key, operation, name, "ok" if answer is None else answer[0]))
        self.r2.accounts.append((self.account, bucket, key, operation, name, "ok" if answer is None else answer[0]))
        if answer is not None:
            raise _refusal(*answer, operation)

    async def get_object(self, Bucket, Key):
        self._judge("GetObject", "get", Key, Bucket)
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
        self._judge("PutObject", "put", Key, Bucket)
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
                async def pages():
                    client._judge("ListObjectsV2", "list", Prefix, Bucket)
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
                 *cli.PUBLISH_KEY_VARIABLES, cli.PUBLISH_TOKEN_VARIABLE, cli.PUBLISH_ACCOUNT_VARIABLE,
                 cli.PUBLISH_BUCKET_VARIABLE, "AWS_ACCESS_KEY_ID",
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
    storage.get_s3_client(access_key_id="publish-id", secret_access_key="publish-secret",
                          session_token="publish-token")
    storage.get_s3_client(access_key_id="publish-id", secret_access_key="publish-secret")
    assert r2.built == [{"aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret",
                         "aws_session_token": "publish-token"},
                        {"aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret"}]


@pytest.mark.parametrize("token", [None, "", "publish-token"])
@pytest.mark.parametrize("key, secret", [("publish-id", None), (None, "publish-secret"), ("publish-id", ""),
                                         ("", "publish-secret")])
def test_a_key_handed_in_without_its_secret_or_a_secret_without_its_key_is_refused(r2, monkeypatch, key, secret,
                                                                                    token):
    """The half that is missing is never the environment's: an identity is handed in whole."""
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _reader_scope(r2)
    _environment(monkeypatch, READER)               # a whole identity is in the environment, token included
    with pytest.raises(ValueError, match="a key and its secret are handed in together"):
        storage.r2_identity(key, secret, token)
    with pytest.raises(ValueError, match="nothing of an identity that is handed in is taken from the environment"):
        storage.get_s3_client(access_key_id=key, secret_access_key=secret, session_token=token)
    with pytest.raises(ValueError, match="handed in together"):
        asyncio.run(sources.list_bucket_archives(access_key_id=key, secret_access_key=secret, session_token=token))
    # No client was built with a pair made of both, and nothing was asked of the bucket.
    assert r2.built == [] and r2.requests == []


@pytest.mark.parametrize("key, secret", [(None, None), ("", ""), ("  ", None), (None, "\n")])
def test_a_token_handed_in_without_its_key_and_its_secret_is_refused(r2, monkeypatch, key, secret):
    _environment(monkeypatch, WIDE)
    with pytest.raises(ValueError, match="a session token goes with the key and the secret it was issued with"):
        storage.r2_identity(key, secret, "publish-token")
    with pytest.raises(ValueError, match="hand in all three, or none"):
        storage.get_s3_client(access_key_id=key, secret_access_key=secret, session_token="publish-token")
    # No client was built with the environment's key and that token.
    assert r2.built == []


HALVED = "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are set together: the environment holds one without the other"
ALONE = ("R2_SESSION_TOKEN is set without R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY: a session token goes with "
         "the key and the secret it was issued with")
PARTS = [
    ((None, None, "read-token"), ALONE),            # a token alone
    (("", "  ", " read-token\n"), ALONE),           # empty, or only spaces, is not there
    (("read-id", None, None), HALVED),              # a key alone
    (("read-id", "", "read-token"), HALVED),        # a key and a token, with no secret
    ((None, "read-secret", None), HALVED),          # a secret alone
    (("  ", "read-secret", "read-token"), HALVED),
]


@pytest.mark.parametrize("environment, refusal", PARTS)
def test_an_environment_that_holds_a_part_of_an_identity_is_refused_before_a_client_is_built(r2, monkeypatch,
                                                                                            environment, refusal):
    """What is handed in whole is refused in parts; so is what the environment holds."""
    _reader_scope(r2)
    _environment(monkeypatch, environment)
    for build in (storage.r2_identity, storage.get_s3_client,
                  lambda: asyncio.run(sources.list_bucket_archives()),
                  lambda: asyncio.run(read_registry(strict=True))):
        with pytest.raises(ValueError) as refused:
            build()
        assert str(refused.value) == refusal
    # The refusal names the variables and nothing they hold.
    assert not any(value.strip() in refusal for value in environment if value and value.strip())
    # No client was built, and nothing was asked of the bucket.
    assert r2.built == [] and r2.requests == []


def test_an_environment_that_names_no_identity_or_a_whole_one_builds_a_client_as_before(r2, monkeypatch):
    """The two cases the refusal of a part leaves as they were: nothing at all, and a key with its secret and no
    token. A validator's client is this one too."""
    nothing = {"aws_access_key_id": "", "aws_secret_access_key": ""}
    assert storage.r2_identity() == nothing
    storage.get_s3_client()
    _environment(monkeypatch, ("", "", ""))         # variables set and empty: a workflow's unset secrets
    assert storage.r2_identity() == nothing
    storage.get_s3_client()
    _environment(monkeypatch, WIDE)
    pair = {"aws_access_key_id": "wide-id", "aws_secret_access_key": "wide-secret"}
    assert storage.r2_identity() == pair
    storage.get_s3_client()
    _environment(monkeypatch, ("wide-id", "wide-secret", "  "))
    assert storage.r2_identity() == pair
    storage.get_s3_client()
    assert r2.built == [nothing, nothing, pair, pair]
    # What is handed in is not judged by what the environment holds: a part of an identity there changes nothing.
    _environment(monkeypatch, (None, None, "read-token"))
    assert storage.r2_identity("publish-id", "publish-secret") == {
        "aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret"}
    _environment(monkeypatch, ("read-id", None, None))
    assert storage.r2_identity("publish-id", "publish-secret", "publish-token") == {
        "aws_access_key_id": "publish-id", "aws_secret_access_key": "publish-secret",
        "aws_session_token": "publish-token"}


@pytest.mark.parametrize("key, secret, token, refusal", [
    ("  ", "publish-secret", None, "a key and its secret are handed in together"),
    ("publish-id", " \n", "publish-token", "a key and its secret are handed in together"),
    ("  ", "  ", "publish-token", "a session token goes with the key and the secret it was issued with"),
])
def test_a_key_or_a_secret_of_spaces_that_is_handed_in_is_not_there(r2, monkeypatch, key, secret, token, refusal):
    _environment(monkeypatch, READER)
    with pytest.raises(ValueError, match=refusal):
        storage.get_s3_client(access_key_id=key, secret_access_key=secret, session_token=token)
    assert r2.built == []


ABSENT = (None, "", " \n")
NOTHING_HANDED = "an identity that is handed in holds a key and its secret, and this one holds nothing"


@pytest.mark.parametrize("handed", [three for three in itertools.product(ABSENT, repeat=3)
                                    if any(value is not None for value in three)])
def test_an_identity_handed_in_that_holds_nothing_is_refused_and_the_environments_does_not_stand_in(
        r2, monkeypatch, handed):
    """One argument that is not None makes the identity the one handed in. An empty key, a token of spaces:
    it holds nothing, and its caller is not given the environment's in its place."""
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _reader_scope(r2)
    _environment(monkeypatch, READER)               # a whole identity is in the environment, token included
    call = dict(zip(("access_key_id", "secret_access_key", "session_token"), handed))
    with pytest.raises(ValueError, match=NOTHING_HANDED):
        storage.r2_identity(*handed)
    with pytest.raises(ValueError, match="the environment's is used only when no identity is handed in at all"):
        storage.get_s3_client(**call)
    with pytest.raises(ValueError, match=NOTHING_HANDED):
        asyncio.run(sources.list_bucket_archives(**call))
    with pytest.raises(ValueError, match=NOTHING_HANDED):
        asyncio.run(rc.read_index(**call))
    # No client was built, with what was handed in or with the environment's, and nothing was asked.
    assert r2.built == [] and r2.requests == []


def _kind(three) -> str:
    """What three values are as an identity, one that is None, empty or of spaces not being there."""
    key, secret, token = (bool(value and value.strip()) for value in three)
    if not (key or secret or token):
        return "nothing"
    if key != secret:
        return "halved"
    if not key:
        return "alone"
    return "token" if token else "pair"


def test_the_table_of_every_identity_handed_in_and_of_every_one_the_environment_holds(r2, monkeypatch):
    """Each of the key, the secret and the token unset, empty, of spaces or there: the 64 identities handed
    in while a whole one stands in the environment, then the 64 the environment holds with nothing handed
    in. A part of an identity builds no client in either. One handed in is never completed or replaced by
    the environment's, which is read only when the three arguments are None."""
    there = ("table-id", "table-secret", "table-token")
    table = [tuple(there[place] if value is True else value for place, value in enumerate(three))
             for three in itertools.product((None, "", " \n", True), repeat=3)]
    names = ("access_key_id", "secret_access_key", "session_token")
    pair = {"aws_access_key_id": "table-id", "aws_secret_access_key": "table-secret"}
    whole = {**pair, "aws_session_token": "table-token"}
    assert len(set(table)) == 64

    _environment(monkeypatch, READER)
    credentials = {"pair": pair, "token": whole,
                   "environment": {"aws_access_key_id": "read-id", "aws_secret_access_key": "read-secret",
                                   "aws_session_token": "read-token"}}
    refusals = {"nothing": NOTHING_HANDED, "halved": "a key and its secret are handed in together",
                "alone": "a session token goes with the key and the secret it was issued with: hand in all three"}
    seen: collections.Counter = collections.Counter()
    for three in table:
        kind = "environment" if three == (None, None, None) else _kind(three)
        seen[kind] += 1
        built = len(r2.built)
        if kind in refusals:
            with pytest.raises(ValueError, match=refusals[kind]):
                storage.r2_identity(*three)
            with pytest.raises(ValueError, match=refusals[kind]):
                storage.get_s3_client(**dict(zip(names, three)))
            assert len(r2.built) == built
        else:
            assert storage.r2_identity(*three) == credentials[kind]
            storage.get_s3_client(**dict(zip(names, three)))
            assert r2.built[built:] == [credentials[kind]]
    assert seen == {"environment": 1, "nothing": 26, "halved": 24, "alone": 9, "pair": 3, "token": 1}

    credentials = {"pair": pair, "token": whole, "nothing": {"aws_access_key_id": "", "aws_secret_access_key": ""}}
    refusals = {"halved": HALVED, "alone": ALONE}
    seen = collections.Counter()
    for three in table:
        _environment(monkeypatch, three)
        kind = _kind(three)
        seen[kind] += 1
        built = len(r2.built)
        if kind in refusals:
            for build in (storage.r2_identity, storage.get_s3_client):
                with pytest.raises(ValueError) as refused:
                    build()
                assert str(refused.value) == refusals[kind]
            assert len(r2.built) == built
        else:
            assert storage.r2_identity() == credentials[kind]
            storage.get_s3_client()
            assert r2.built[built:] == [credentials[kind]]
    assert seen == {"nothing": 27, "halved": 24, "alone": 9, "pair": 3, "token": 1}


def test_a_client_is_built_for_r2_as_before_apart_from_its_credentials(monkeypatch):
    asked: list = []

    class Session:
        def register_component(self, name, component):
            assert name == "data_loader"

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


def _burn_receipt(folder, name="surplus-2026-12-06-execute.json"):
    """An executed burn's receipt: published under burns/, and a paid batch until it is public."""
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text(json.dumps({
        "schema": SURPLUS_RECEIPT_SCHEMA, "mode": po.MODE_EXECUTE, "pass_day": "2026-12-06", "as_of": 1.0,
        "burned": {"rao": 5}, "batches": [{"batch_id": "2026-12-06-burn", "state": po.BATCH_FINALIZED,
                                           "extrinsic_hash": "0x" + "cd" * 32, "block_number": 9_700_001}]}))
    return path


BURNER = ("burn-id", "burn-secret", "burn-token")


def _publisher_scope(r2, identity=PUBLISHER, **kwargs):
    """The timer's publishing delegation: GET and PUT on the index and on the transfers' receipts, no more."""
    r2.issue(identity, get=PUBLISHED, put=PUBLISHED, **kwargs)


def _reader_scope(r2, **kwargs):
    """The pass's reading delegation: LIST of the archives and of the closings, GET of an archive and of a
    closing, GET of the registry and of the admissions, each by its exact key. It writes nothing."""
    r2.issue(READER, get=(ARCHIVES, CLOSINGS_PREFIX, REGISTRY_KEY, ADMISSION_KEY), list=(ARCHIVES, CLOSINGS_PREFIX),
             **kwargs)


def _registry() -> bytes:
    return render_registry({"rl-a": TaskEntry(
        task_id="rl-a", profile_id="qwen3-4b-base-dapo-fill-closed-v6", profile_sha256="a" * 64,
        mechanism=MECHANISM_RL_DISCOVERED_PRICE, status="active", retired_at=None,
        params={"start": 1.0, "decay": 0.99, "rounds_per_step": 1000, "deadband": 0.80, "snap": 1.20, "floor": 0.05,
                "cap": 0.6, "median_rounds": 4800, "last_good_fills": 50})})


def _handed_in(identity) -> dict:
    return {"access_key_id": identity[0], "secret_access_key": identity[1], "session_token": identity[2]}


def test_temporary_credentials_limited_to_the_index_and_the_transfers_publish_the_receipts_and_the_index(
        r2, tmp_path):
    _publisher_scope(r2)
    path = _receipt(tmp_path / "receipts")
    results = asyncio.run(rc.publish([path], execute=True, **_handed_in(PUBLISHER)))
    key = f"{rc.PUBLIC_PREFIX}transfers/2026-12-06/{path.name}"
    assert [(r["action"], r["key"]) for r in results] == [("written", key)]
    assert r2.objects[key][0] == path.read_bytes()
    assert [e["key"] for e in json.loads(r2.objects[rc.INDEX_KEY][0])["receipts"]] == [key]
    # The index is read back with them too.
    assert asyncio.run(rc.published_batches(**_handed_in(PUBLISHER))) == {"0x" + "ab" * 32}
    # Every request was signed by that identity, and every one is the index or a receipt under transfers/.
    assert set(r2.keys_asked()) == {"publish-id"}
    assert all(given.get("aws_session_token") == "publish-token" for given in r2.built)
    assert {(who, answer) for who, _, _, answer in r2.requests} == {("publish-id", "ok")}
    assert all(name == rc.INDEX_KEY or name.startswith(f"{rc.PUBLIC_PREFIX}transfers/")
               for _, _, name, _ in r2.requests)
    assert {operation for _, operation, _, _ in r2.requests} == {"GetObject", "PutObject"}


def test_the_timers_publishing_delegation_does_not_reach_the_burns(r2, tmp_path):
    """A burn's receipt goes under burns/, which the timer's delegation does not hold: it is refused there, and
    said as a refusal of credentials. That path, once it runs, has a delegation of its own."""
    _publisher_scope(r2)
    path = _burn_receipt(tmp_path / "receipts")
    key = rc.receipt_key(json.loads(path.read_text()), path.name)
    assert key == f"{rc.PUBLIC_PREFIX}burns/2026-12-06/{path.name}"
    with pytest.raises(ClientError) as refused:
        asyncio.run(rc.publish([path], execute=True, **_handed_in(PUBLISHER)))
    assert cli.credentials_refused(refused.value) == "AccessDenied, HTTP 403, on GetObject"
    assert r2.requests == [("publish-id", "GetObject", rc.INDEX_KEY, "ok"),
                           ("publish-id", "GetObject", key, "AccessDenied")]
    assert r2.objects == {}
    # Nor anything else under the public prefix: the delegation names the index and transfers/, not the prefix.
    for other in (f"{rc.PUBLIC_PREFIX}notes.json", f"{rc.PUBLIC_PREFIX}burns/index.json"):
        with pytest.raises(ClientError) as refused:
            asyncio.run(storage.upload_json(other, {"x": 1}, **_handed_in(PUBLISHER)))
        assert refused.value.response["Error"]["Code"] == "AccessDenied"
    assert r2.objects == {}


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
    # Nor does it read another object beside the registry and the admissions.
    with pytest.raises(ClientError) as refused:
        asyncio.run(storage.download_json("reliquary/tasks/other.json", strict=True))
    assert refused.value.response["Error"]["Code"] == "AccessDenied"


def test_a_publication_told_its_kinds_leaves_the_other_receipts_and_asks_nothing_of_the_bucket_for_them(r2,
                                                                                                        tmp_path):
    _publisher_scope(r2)
    r2.issue(BURNER, get=(rc.INDEX_KEY, f"{rc.PUBLIC_PREFIX}burns/"), put=(rc.INDEX_KEY, f"{rc.PUBLIC_PREFIX}burns/"))
    folder = tmp_path / "receipts"
    paid, burn = _receipt(folder), _burn_receipt(folder)
    results = asyncio.run(rc.publish([paid, burn], execute=True, kinds=("transfers",), **_handed_in(PUBLISHER)))
    assert sorted((Path(r["path"]).name, r["action"], r.get("kind")) for r in results) == [
        (paid.name, "written", None), (burn.name, "left", "burns")]
    assert {answer for _, _, _, answer in r2.requests} == {"ok"}
    assert not any("burns/" in name for _, _, name, _ in r2.requests)
    # A dry run leaves it too, and a call told no kind of its own receipts asks nothing at all.
    assert [r["action"] for r in asyncio.run(rc.publish([burn], kinds=("transfers",)))] == ["left"]
    asked = len(r2.requests)
    assert [r["action"] for r in asyncio.run(rc.publish([burn], execute=True, kinds=(),
                                                        **_handed_in(PUBLISHER)))] == ["left"]
    assert len(r2.requests) == asked
    # The burn is a paid batch that is not public yet: what a pass stops on until its receipt is published.
    assert rc.local_paid_hashes(folder) - asyncio.run(rc.published_batches(**_handed_in(PUBLISHER))) == {
        "0x" + "cd" * 32}
    # The delegation that holds burns/ publishes it, and leaves the transfers' receipt in its turn.
    results = asyncio.run(rc.publish([paid, burn], execute=True, kinds=("burns",), **_handed_in(BURNER)))
    assert sorted((Path(r["path"]).name, r["action"]) for r in results) == [(paid.name, "left"),
                                                                            (burn.name, "written")]
    index = asyncio.run(rc.read_index(**_handed_in(BURNER)))
    assert sorted(line["kind"] for line in index["receipts"]) == ["burns", "transfers"]
    assert rc.index_problem(index) is None
    assert rc.local_paid_hashes(folder) == asyncio.run(rc.published_batches(**_handed_in(PUBLISHER)))
    # Told no kinds, a call publishes every kind, as before: here both are already there.
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    results = asyncio.run(rc.publish([paid, burn], execute=True, access_key_id=WIDE[0], secret_access_key=WIDE[1]))
    assert [r["action"] for r in results] == ["already_published", "already_published"]


ARCHIVE = {"task_id": "order-gen-a", "work_period": 23986}


def test_archives_given_an_identity_are_listed_and_read_with_it_and_with_nothing_of_the_environments(r2, monkeypatch):
    """The listing and each archive's read take the same identity: the one the reader was given."""
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _reader_scope(r2)
    _environment(monkeypatch, WIDE)                 # the bucket's own key is in the environment, and is valid
    key = period_archive_key("order-gen-a", 23986, 23987)
    r2.store(key, gzip.compress(json.dumps(ARCHIVE).encode()))
    refs = asyncio.run(sources.BucketArchives(**_handed_in(READER)).refs(work_from=0))
    assert [(ref.task_id, ref.work_period, ref.entry_period, ref.document) for ref in refs] == [
        ("order-gen-a", 23986, 23987, ARCHIVE)]
    assert r2.requests == [("read-id", "ListObjectsV2", ARCHIVES, "ok"), ("read-id", "GetObject", key, "ok")]
    whole = {"aws_access_key_id": "read-id", "aws_secret_access_key": "read-secret", "aws_session_token": "read-token"}
    assert r2.built == [whole, whole]
    # One archive, read with an identity handed in.
    assert asyncio.run(read_period_archive("order-gen-a", 23986, 23987, **_handed_in(READER))) == ARCHIVE
    assert r2.built == [whole] * 3
    # With none handed in, both are the environment's, as before.
    r2.built.clear()
    assert len(asyncio.run(sources.BucketArchives().refs(work_from=0))) == 1
    assert r2.built == [{"aws_access_key_id": "wide-id", "aws_secret_access_key": "wide-secret"}] * 2


def test_one_client_reads_all_the_archives_of_a_call(r2, monkeypatch):
    """Opening a client takes far longer than reading an archive, and there are more archives each day."""
    _reader_scope(r2)
    archives = {period_archive_key("order-gen-a", work, work + 1): {"task_id": "order-gen-a", "work_period": work}
                for work in range(23980, 24030)}
    for key, document in archives.items():
        r2.store(key, gzip.compress(json.dumps(document).encode()))
    refs = asyncio.run(sources.BucketArchives(**_handed_in(READER)).refs(work_from=0))
    assert [ref.document for ref in refs] == list(archives.values())
    assert len(r2.built) == 2 and len(r2.requests) == 1 + len(archives)
    # None to read: the listing's client alone.
    r2.built.clear()
    assert asyncio.run(sources.BucketArchives(**_handed_in(READER)).refs(work_from=99_999)) == [] and len(r2.built) == 1


def test_closings_are_listed_and_read_with_the_reading_identity_and_refused_without_its_scope(r2, monkeypatch):
    """A contract order's pay waits for its closing: the reading identity lists and reads the closings, and an
    identity without them is refused, with no fallback to the environment's key."""
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _reader_scope(r2)
    _environment(monkeypatch, WIDE)
    key = closing_key("order-gen-a")
    r2.store(key, b"{}")
    read = asyncio.run(sources.BucketArchives(**_handed_in(READER)).closings(["order-gen-a"]))
    assert read.found == {} and read.unreadable == ("order-gen-a",)       # read, and this body does not parse
    assert r2.requests == [("read-id", "ListObjectsV2", CLOSINGS_PREFIX, "ok"), ("read-id", "GetObject", key, "ok")]
    # The pass's reading identity as #677 issued it, before the closings: refused at the listing.
    r2.requests.clear()
    r2.issue(READER, get=(ARCHIVES, REGISTRY_KEY, ADMISSION_KEY), list=(ARCHIVES,))
    with pytest.raises(ClientError) as refused:
        asyncio.run(sources.BucketArchives(**_handed_in(READER)).closings(["order-gen-a"]))
    assert cli.credentials_refused(refused.value) == "AccessDenied, HTTP 403, on ListObjectsV2"
    assert set(r2.keys_asked()) == {"read-id"}
    # Listed but not readable: refused at the GET, never taken as absent.
    r2.requests.clear()
    r2.issue(READER, get=(ARCHIVES,), list=(ARCHIVES, CLOSINGS_PREFIX))
    with pytest.raises(ClientError) as refused:
        asyncio.run(sources.BucketArchives(**_handed_in(READER)).closings(["order-gen-a"]))
    assert cli.credentials_refused(refused.value) == "AccessDenied, HTTP 403, on GetObject"


def test_an_archive_whose_read_is_refused_to_the_identity_given_is_not_read_with_the_environments(r2, monkeypatch):
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    # An identity that may list the archives and get none: what a listing alone cannot show.
    r2.issue(READER, list=(ARCHIVES,))
    _environment(monkeypatch, WIDE)
    key = period_archive_key("order-gen-a", 23986, 23987)
    r2.store(key, gzip.compress(json.dumps(ARCHIVE).encode()))
    with pytest.raises(ClientError) as refused:
        asyncio.run(sources.BucketArchives(**_handed_in(READER)).refs(work_from=0))
    assert cli.credentials_refused(refused.value) == "AccessDenied, HTTP 403, on GetObject"
    assert r2.requests == [("read-id", "ListObjectsV2", ARCHIVES, "ok"), ("read-id", "GetObject", key, "AccessDenied")]
    assert set(r2.keys_asked()) == {"read-id"}
    # The same once its token has expired: refused at the listing, and the wide key is not asked.
    _reader_scope(r2, expired=True)
    with pytest.raises(ClientError) as refused:
        asyncio.run(sources.BucketArchives(**_handed_in(READER)).refs(work_from=0))
    assert refused.value.response["Error"]["Code"] == "ExpiredToken" and set(r2.keys_asked()) == {"read-id"}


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
    _publisher_scope(r2, ("publish-id", "publish-secret", None))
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


def said_plainly(result) -> str:
    """What the command printed, on one line, as plain words: a terminal that has colours (CI's) puts a usage
    error in a frame, and each option's name in colours of its own."""
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", re.sub(r"\x1b\[[0-9;]*m", "", result.output)).split())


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
    _publisher_scope(r2, fresh)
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


@pytest.mark.parametrize("environment, refusal", PARTS)
@pytest.mark.parametrize("publish", [True, False])
def test_a_part_of_a_reading_identity_stops_the_unattended_pass_before_it_does_anything(
        r2, unattended, monkeypatch, tmp_path, environment, refusal, publish):
    run, calls = unattended
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _publisher_scope(r2)
    _environment(monkeypatch, environment)
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    result = run() if publish else run("--no-publish")
    # A usage error, as for publishing credentials that are not set: the pass did not begin.
    assert result.exit_code == 2 and calls == [] and isinstance(result.exception, SystemExit)
    said = said_plainly(result)
    assert ("pay-auto reads the registry and the archives with R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, "
            f"R2_SESSION_TOKEN: {refusal}") in said
    assert not any(value.strip() in said for value in environment if value and value.strip())
    # Nothing was asked of the bucket, the index included, and the journal's lock was not taken.
    assert r2.built == [] and r2.requests == []
    assert not (tmp_path / "journal.sqlite.lock").exists()


LINE = {"key": f"{rc.PUBLIC_PREFIX}transfers/2026-12-05/payout-2026-12-05-execute.json", "as_of": 1.5,
        "paid_batches": ["0x" + "ab" * 32], "announced_batches": []}
ANNOUNCED = "0x" + "c1" * 32


def _announced(*listed):
    """A line that lists these announcements: (call hash, the block it landed in, the block its proof was read
    at or None)."""
    return {**LINE, "announced_batches": [{"call_hash": h, "announced_block": block, "listed_block": at}
                                          for h, block, at in listed]}


@pytest.mark.parametrize("index, problem", [
    # What the bucket holds before any receipt, what a publication writes, and what it writes again.
    ({"receipts": []}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": []}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, {"key": f"{rc.PUBLIC_PREFIX}burns/2026-12-05/surplus.json"}]},
     None),
    # A time and paid batches held as null count for nothing; announcements held as null do not read
    # (``announcements_problem``, below).
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": None, "paid_batches": None}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": 3}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": 0}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": -2.5}]}, None),
    # The largest whole number a float holds is a time merge_index sorts by; the next power of ten is not.
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": 10**308}]}, None),
    ([], "it is not a JSON object (list)"),
    (None, "it is not a JSON object (NoneType)"),
    ("index", "it is not a JSON object (str)"),
    ({}, "its receipts are not a list (NoneType)"),
    ({"schema": rc.INDEX_SCHEMA}, "its receipts are not a list (NoneType)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": {}}, "its receipts are not a list (dict)"),
    ({"schema": "reliquary/payout-receipt-index/v2", "receipts": []},
     "its schema is 'reliquary/payout-receipt-index/v2', not 'reliquary/payout-receipt-index/v1'"),
    ({"schema": None, "receipts": []}, "its schema is None, not 'reliquary/payout-receipt-index/v1'"),
    ({"receipts": [LINE]}, "its schema is None, not 'reliquary/payout-receipt-index/v1'"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": ["a line"]},
     "its line 0 names no receipt under reliquary/public/payouts/ (None)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, {"rao": 1}]},
     "its line 1 names no receipt under reliquary/public/payouts/ (None)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{"key": 7}]},
     "its line 0 names no receipt under reliquary/public/payouts/ (7)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{"key": "reliquary/tasks/registry.json"}]},
     "its line 0 names no receipt under reliquary/public/payouts/ ('reliquary/tasks/registry.json')"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{"key": rc.INDEX_KEY}]},
     "its line 0 names no receipt under reliquary/public/payouts/ ('reliquary/public/payouts/index.json')"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, dict(LINE)]}, f"it lists {LINE['key']} twice"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": "yesterday"}]},
     f"the time of {LINE['key']} is not a number ('yesterday')"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": True}]},
     f"the time of {LINE['key']} is not a number (True)"),
    # What JSON, as Python reads it, holds beside finite numbers: none of them is a time to sort by.
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": float("nan")}]},
     f"the time of {LINE['key']} is not a finite number (nan)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": float("inf")}]},
     f"the time of {LINE['key']} is not a finite number (inf)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": float("-inf")}]},
     f"the time of {LINE['key']} is not a finite number (-inf)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": 10**309}]},
     f"the time of {LINE['key']} is a whole number too large to be a time"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": -(10**400)}]},
     f"the time of {LINE['key']} is a whole number too large to be a time"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, {"key": LINE["key"] + ".later", "as_of": float("nan")}]},
     f"the time of {LINE['key']}.later is not a finite number (nan)"),
    # What a line paid: whole numbers, zero or more. What it leaves out, or holds as null, counts for nothing.
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "rao": 0, "transfers": 0}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "rao": 10**30, "transfers": 3, "burned_rao": None}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "rao": None, "transfers": None, "paid_batches": None}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "paid_batches": []}]}, None),
    *[({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, name: amount}]},
       f"the {name} of {LINE['key']} is not a whole number, zero or more ({amount!r})")
      for name in ("rao", "transfers") for amount in (True, False, "2", 2.0, 2.5, -1, [2], float("nan"))],
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, {"key": LINE["key"] + ".later", "transfers": -3}]},
     f"the transfers of {LINE['key']}.later is not a whole number, zero or more (-3)"),
    # A key that climbs out of a folder, or only holds the two dots, is no receipt's.
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{"key": f"{rc.PUBLIC_PREFIX}transfers/../../tasks/registry.json"}]},
     "the key of its line 0 holds '..' ('reliquary/public/payouts/transfers/../../tasks/registry.json')"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, {"key": f"{rc.PUBLIC_PREFIX}transfers/2026-12-05/a..json"}]},
     "the key of its line 1 holds '..' ('reliquary/public/payouts/transfers/2026-12-05/a..json')"),
    # A paid batch is the hash of its extrinsic: a string that is not empty.
    *[({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "paid_batches": ["0x" + "ab" * 32, paid]}]},
       f"the paid_batches of {LINE['key']} hold what is not the hash of an extrinsic ({paid!r})")
      for paid in (7, None, True, "", "  ", ["0xab"], {"extrinsic_hash": "0xab"})],
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "paid_batches": "0xab"}]},
     f"the paid_batches of {LINE['key']} are not a list (str)"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "announced_batches": {}}]},
     f"the announced_batches of {LINE['key']} are not a list (dict)"),
    # The announcements a line lists, as a pass writes them: the rule the watch reads them by
    # (``announcements_problem``). Each one once, whatever the case of its hash; a proof never read before the
    # block the announcement landed in; a list whenever the line has them.
    ({"schema": rc.INDEX_SCHEMA, "receipts": [_announced((ANNOUNCED, 7, None), (ANNOUNCED, 8, 8), ("0x" + "c2" * 32, 7, 9))]},
     None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{k: v for k, v in LINE.items() if k != "announced_batches"}]}, None),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [_announced((ANNOUNCED, 7, None), (ANNOUNCED.upper().replace("0X", "0x"), 7, 9))]},
     f"{LINE['key']} lists the announcement {ANNOUNCED} at block 7 more than once"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [_announced((ANNOUNCED, 7, 6))]},
     f"{LINE['key']} lists the announcement {ANNOUNCED} at block 7 with a proof read at block 6, before it landed"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "announced_batches": None}]},
     f"{LINE['key']} lists the announcements None, not a list"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "announced_batches": [{"call_hash": "0xab", "announced_block": 7}]}]},
     f"{LINE['key']} lists the announcement {{'call_hash': '0xab', 'announced_block': 7}}, not a call hash and the "
     "block it landed in"),
    ({"schema": rc.INDEX_SCHEMA, "receipts": [LINE, {**_announced((ANNOUNCED, 7, 6)), "key": LINE["key"] + ".later"}]},
     f"{LINE['key']}.later lists the announcement {ANNOUNCED} at block 7 with a proof read at block 6, before it "
     "landed"),
])
def test_what_reads_as_the_index_of_published_receipts(index, problem):
    assert rc.index_problem(index) == problem
    if problem is None:
        # What reads as an index is one a publication can add a line to and write again as one.
        merged = rc.merge_index(index, [{"key": f"{rc.PUBLIC_PREFIX}transfers/2026-12-06/new.json", "as_of": 2.0}])
        assert rc.index_problem(merged) is None and len(merged["receipts"]) == len(index["receipts"]) + 1
        # ... and written as JSON any reader takes: no NaN, no Infinity.
        assert json.loads(json.dumps(merged, allow_nan=False)) == merged


def test_the_index_a_publication_writes_reads_as_one(r2, tmp_path):
    _publisher_scope(r2)
    asyncio.run(rc.publish([_receipt(tmp_path / "receipts")], execute=True, **_handed_in(PUBLISHER)))
    index = asyncio.run(rc.read_index(**_handed_in(PUBLISHER)))
    assert index["schema"] == rc.INDEX_SCHEMA and len(index["receipts"]) == 1 and rc.index_problem(index) is None


def test_a_receipt_is_published_under_a_key_the_index_lists():
    receipt = {"schema": po.PAYOUT_RECEIPT_SCHEMA, "pass_day": "2026-12-06"}
    key = rc.receipt_key(receipt, "payout-2026-12-06-execute.json")
    assert key == f"{rc.PUBLIC_PREFIX}transfers/2026-12-06/payout-2026-12-06-execute.json"
    assert rc.index_problem(rc.merge_index(None, [{"key": key}])) is None
    for name in ("..json", "payout..json", "../payout.json", "payout.json/..", "payout.txt"):
        with pytest.raises(rc.ReceiptError, match="not a receipt file name"):
            rc.receipt_key(receipt, name)


UNREAD_JSON = "it is JSON that is not read here: a whole number too long, or values nested too deep"
UNSOUND = [
    (b"<html>not found</html>", "it is not JSON"),
    (b"\xff\xfe index", "it is not JSON"),
    # Bytes that are no text at all: Python's JSON says so with another error than for text it cannot parse.
    (b'{"receipts": "\x80"}', "it is not JSON"),
    (b'{"schema": "' + rc.INDEX_SCHEMA.encode() + b'", "receipts": [], "rao": ' + b"9" * 5000 + b"}", UNREAD_JSON),
    (b"[" * 100_000, UNREAD_JSON),
    (json.dumps({"receipts": [LINE]}).encode(), "its schema is None, not 'reliquary/payout-receipt-index/v1'"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "transfers": True}]}).encode(),
     f"the transfers of {LINE['key']} is not a whole number, zero or more (True)"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "rao": "7"}]}).encode(),
     f"the rao of {LINE['key']} is not a whole number, zero or more ('7')"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "paid_batches": ["0x" + "ab" * 32, 7]}]}).encode(),
     f"the paid_batches of {LINE['key']} hold what is not the hash of an extrinsic (7)"),
    (json.dumps({"schema": rc.INDEX_SCHEMA,
                 "receipts": [{"key": f"{rc.PUBLIC_PREFIX}transfers/../burns/x.json"}]}).encode(),
     "the key of its line 0 holds '..' ('reliquary/public/payouts/transfers/../burns/x.json')"),
    # An announcement listed twice in a line, or with a proof read before it landed: nothing is sent on it.
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [_announced((ANNOUNCED, 7, 9), (ANNOUNCED, 7, None))]}).encode(),
     f"{LINE['key']} lists the announcement {ANNOUNCED} at block 7 more than once"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [_announced((ANNOUNCED, 7, 6))]}).encode(),
     f"{LINE['key']} lists the announcement {ANNOUNCED} at block 7 with a proof read at block 6, before it landed"),
]


@pytest.mark.parametrize("body, problem", UNSOUND)
def test_what_does_not_read_as_the_index_proves_nothing_to_any_reader_and_nothing_is_published_into_it(
        r2, tmp_path, body, problem):
    """Every read of the index is checked, outside the unattended pass too: no batch paid, no transfer made
    and no announcement listed is taken from an object that does not read as the index, and a publication
    writes nothing beside it."""
    _publisher_scope(r2)
    r2.store(rc.INDEX_KEY, body)
    said = f"{rc.INDEX_KEY} does not read as the index of published receipts: {problem}"
    for read in (rc.read_index, rc.published_batches, rc.published_transfers, rc.published_announcements):
        with pytest.raises(rc.NotAnIndex) as refused:
            asyncio.run(read(**_handed_in(PUBLISHER)))
        assert str(refused.value) == said and refused.value.problem == problem
    with pytest.raises(rc.NotAnIndex) as refused:
        asyncio.run(rc.publish([_receipt(tmp_path / "receipts")], execute=True, **_handed_in(PUBLISHER)))
    assert str(refused.value) == said and isinstance(refused.value, rc.ReceiptError)
    # The receipt is not in the bucket, and the object is as it was.
    assert sorted(r2.objects) == [rc.INDEX_KEY] and r2.objects[rc.INDEX_KEY][0] == body
    assert not any(operation == "PutObject" for _, operation, _, _ in r2.requests)


def test_an_index_with_what_it_paid_read_as_one_is_what_its_readers_take(r2):
    _publisher_scope(r2)
    assert asyncio.run(rc.published_transfers(**_handed_in(PUBLISHER))) == 0        # no index yet
    assert asyncio.run(rc.published_batches(**_handed_in(PUBLISHER))) == set()
    later = {"key": LINE["key"] + ".later", "rao": 0, "transfers": 2, "paid_batches": ["0xCD", "0xef"]}
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [
        {**LINE, "rao": 7, "transfers": 1}, later, {"key": LINE["key"] + ".burn", "transfers": None}]}).encode())
    assert asyncio.run(rc.published_transfers(**_handed_in(PUBLISHER))) == 3
    assert asyncio.run(rc.published_batches(**_handed_in(PUBLISHER))) == {"0x" + "ab" * 32, "0xcd", "0xef"}


@pytest.mark.parametrize("after", ["the receipt", "the line"])
@pytest.mark.parametrize("line, problem", [
    ({**LINE, "transfers": -1}, f"the transfers of {LINE['key']} is not a whole number, zero or more (-1)"),
    (_announced((ANNOUNCED, 7, 9), (ANNOUNCED, 7, 8)),
     f"{LINE['key']} lists the announcement {ANNOUNCED} at block 7 more than once"),
])
def test_an_index_that_stops_reading_as_one_under_a_publication_is_not_merged_into_nor_a_proof_taken_from_it(
        r2, tmp_path, after, line, problem):
    """The index is read again before a line is merged into it, and again before a proof is taken from it:
    each read is checked. Another writer's object that does not read as the index is left as it is."""
    _publisher_scope(r2)
    path = _receipt(tmp_path / "receipts")
    key = rc.receipt_key(json.loads(path.read_text()), path.name)
    unsound = json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [line]}).encode()
    store = r2.store

    def stored(name, body):
        store(name, body)
        if (name == rc.INDEX_KEY) == (after == "the line") and body != unsound:
            store(rc.INDEX_KEY, unsound)            # another writer's, right after this publisher's

    r2.store = stored
    with pytest.raises(rc.NotAnIndex) as refused:
        asyncio.run(rc.publish([path], execute=True, **_handed_in(PUBLISHER)))
    assert refused.value.problem == problem
    puts = [name for _, operation, name, _ in r2.requests if operation == "PutObject"]
    assert puts == ([key] if after == "the receipt" else [key, rc.INDEX_KEY])
    assert r2.objects[rc.INDEX_KEY][0] == unsound


def test_the_commands_that_read_the_index_outside_the_unattended_pass_take_nothing_from_one_that_does_not_read(
        r2, monkeypatch, tmp_path):
    """A burn and a pass that execute stop on it, and their dry runs say they did not check, as for an index
    they cannot reach. ``journal-init`` is refused before it opens the chain or the journal."""
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _environment(monkeypatch, WIDE)
    body = json.dumps({"schema": rc.INDEX_SCHEMA,
                       "receipts": [{**LINE, "transfers": 1, "paid_batches": ["0x" + "ab" * 32, 7]}]}).encode()
    r2.store(rc.INDEX_KEY, body)
    problem = f"the paid_batches of {LINE['key']} hold what is not the hash of an extrinsic (7)"
    with pytest.raises(rc.NotAnIndex) as refused:
        asyncio.run(cli._published_transfers(strict=True))
    assert refused.value.problem == problem
    assert asyncio.run(cli._published_transfers(strict=False)) is None
    receipts = tmp_path / "receipts"
    _receipt(receipts)
    with pytest.raises(rc.NotAnIndex) as refused:
        asyncio.run(cli.unpublished_paid_batches(receipts, strict=True))
    assert refused.value.problem == problem
    assert asyncio.run(cli.unpublished_paid_batches(receipts, strict=False)) is None

    async def no_chain(*_, **__):
        raise AssertionError("the chain was opened")

    monkeypatch.setattr(cli, "_subtensor", no_chain)
    journal = tmp_path / "journal.sqlite"
    with pytest.raises(typer.BadParameter) as stopped:
        asyncio.run(cli.collect_journal_init(
            collector_coldkey="5Collector", collector_hotkey="5Hot", reason="a new journal", resync=False,
            journal_path=journal, receipts=receipts, network="test", netuid=81))
    assert stopped.value.message == (
        f"{rc.INDEX_KEY} does not read as the index of published receipts: {problem}. The paid batches it lists "
        f"are not known, so {journal} is not checked against them and is left as it is. A person reads that "
        "object first")
    assert not journal.exists() and r2.objects[rc.INDEX_KEY][0] == body
    assert {operation for _, operation, _, _ in r2.requests} == {"GetObject"}


NOT_AN_INDEX = ("pay-auto: reliquary/public/payouts/index.json in the bucket the pass publishes to does not read "
                "as the index of published receipts: {}. Nothing was announced, executed or published. A person "
                "reads that object before the pass runs again")


@pytest.mark.parametrize("body, problem", [
    (b"[]", "it is not a JSON object (list)"),
    (b"null", "it is not a JSON object (NoneType)"),
    (b"<html>not found</html>", "it is not JSON"),
    (b"\xff\xfe index", "it is not JSON"),
    (json.dumps({"schema": "something/else", "receipts": []}).encode(),
     "its schema is 'something/else', not 'reliquary/payout-receipt-index/v1'"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{"key": REGISTRY_KEY}]}).encode(),
     "its line 0 names no receipt under reliquary/public/payouts/ ('reliquary/tasks/registry.json')"),
    # A time Python's JSON reads and no publication can sort by: not a number, not finite, too large.
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": float("nan")}]}).encode(),
     f"the time of {LINE['key']} is not a finite number (nan)"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": float("-inf")}]}).encode(),
     f"the time of {LINE['key']} is not a finite number (-inf)"),
    (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{**LINE, "as_of": 10**400}]}).encode(),
     f"the time of {LINE['key']} is a whole number too large to be a time"),
    # What a line paid, the batches it paid and its key, as every reader of the index takes them.
    *UNSOUND[2:5], *UNSOUND[6:],
])
def test_an_index_that_does_not_read_as_one_stops_the_unattended_pass_before_it_sends_or_writes_anything(
        r2, unattended, monkeypatch, tmp_path, body, problem):
    run, calls = unattended
    _publisher_scope(r2)
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    r2.store(rc.INDEX_KEY, body)
    _receipt(tmp_path / "receipts")                 # an earlier pass's receipt waits to be published
    result = run()
    assert result.exit_code == 1 and calls == [] and isinstance(result.exception, SystemExit)
    assert NOT_AN_INDEX.format(problem) in _said(result)
    # One read, with the publishing identity; the object is as it was, and the receipt was not written.
    assert r2.requests == [("publish-id", "GetObject", rc.INDEX_KEY, "ok")]
    assert r2.objects[rc.INDEX_KEY][0] == body and sorted(r2.objects) == sorted([REGISTRY_KEY, rc.INDEX_KEY])


def test_the_unattended_pass_leaves_a_burns_receipt_to_the_credentials_that_hold_its_folder(
        r2, unattended, monkeypatch, tmp_path):
    run, calls = unattended
    _publisher_scope(r2)
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    burn = _burn_receipt(tmp_path / "receipts")
    result = run()
    assert result.exit_code == 0, result.output
    # The pass ran and published its own receipt; nothing was asked of the bucket under burns/, so nothing
    # was refused.
    assert len(calls) == 1 and {answer for _, _, _, answer in r2.requests} == {"ok"}
    assert not any("burns/" in name for _, _, name, _ in r2.requests)
    assert [line["kind"] for line in json.loads(r2.objects[rc.INDEX_KEY][0])["receipts"]] == ["transfers"]
    assert _said(result).count(f"pay-auto: {burn.name} is a receipt under burns/, which the pass does not "
                               "publish") == 1


def test_with_no_receipt_to_publish_the_index_is_still_read_in_the_bucket_the_pass_publishes_to(
        r2, unattended, monkeypatch):
    run, calls = unattended
    _publisher_scope(r2)
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    r2.store(REGISTRY_KEY, _registry())
    r2.during_pass = lambda: calls.append(list(r2.requests))
    assert run().exit_code == 0
    # Before the pass asked for anything, the index had been read with the publishing identity, and it alone.
    assert calls[1][0] == ("publish-id", "GetObject", rc.INDEX_KEY, "ok")
    assert [who for who, _, name, _ in calls[1] if name == rc.INDEX_KEY] == ["publish-id"]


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


# -- the receipts' bucket in a storage account of its own -----------------------------------------------------------


def _receipts_account(r2, monkeypatch, account=RECEIPTS_ACCOUNT, bucket=RECEIPTS_BUCKET, *, set_account=True,
                      set_bucket=True):
    """The publishing delegation issued for ``bucket`` in ``account``, the reading one for the archives' bucket in
    R2_ACCOUNT_ID's, both in the environment; the publishing account and bucket named by their variables, unless
    ``set_account`` or ``set_bucket`` is False."""
    _publisher_scope(r2, account=account, bucket=bucket)
    _reader_scope(r2)
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, PUBLISHER)
    if set_account:
        monkeypatch.setenv(cli.PUBLISH_ACCOUNT_VARIABLE, account)
    if set_bucket:
        monkeypatch.setenv(cli.PUBLISH_BUCKET_VARIABLE, bucket)
    r2.store(REGISTRY_KEY, _registry())


def test_the_publishing_account_publishes_the_receipts_and_reads_the_index_and_the_archives_stay_in_their_own(
        r2, unattended, monkeypatch):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    result = run()
    assert result.exit_code == 0, result.output
    # The pass is handed the account with the publishing identity, and the bucket, for the index it reads.
    assert calls[0]["publish_with"] == {"access_key_id": "publish-id", "secret_access_key": "publish-secret",
                                        "session_token": "publish-token", "account_id": RECEIPTS_ACCOUNT}
    assert calls[0]["bucket"] == RECEIPTS_BUCKET
    # The index and the receipts in the receipts' bucket and account, with the publishing identity, read and
    # written; the registry and the archives in R2_BUCKET_ID and R2_ACCOUNT_ID's, with the reading one.
    assert {answer for *_, answer in r2.accounts} == {"ok"}
    for account, bucket, who, operation, name, _ in r2.accounts:
        published = name.startswith(rc.PUBLIC_PREFIX)
        assert (account, bucket, who) == ((RECEIPTS_ACCOUNT, RECEIPTS_BUCKET, "publish-id") if published
                                          else (ACCOUNT, BUCKET, "read-id")), (account, bucket, who, operation, name)
    assert {(account, bucket, operation) for account, bucket, _, operation, name, _ in r2.accounts
            if name == rc.INDEX_KEY} == {(RECEIPTS_ACCOUNT, RECEIPTS_BUCKET, "GetObject"),
                                         (RECEIPTS_ACCOUNT, RECEIPTS_BUCKET, "PutObject")}
    assert {(account, bucket) for account, bucket, _, _, name, _ in r2.accounts
            if name.startswith(ARCHIVES) or name == REGISTRY_KEY} == {(ACCOUNT, BUCKET)}
    assert json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))["published"] == 1
    assert RECEIPTS_ACCOUNT not in result.output and ACCOUNT not in result.output


def test_the_index_a_pass_reads_with_its_publishing_identity_is_read_in_the_publishing_account(r2, monkeypatch):
    _receipts_account(r2, monkeypatch)
    credentials = cli._publish_credentials()
    assert credentials["account_id"] == RECEIPTS_ACCOUNT
    # As the pass reads it: what it paid, and its announcements, with the identity it publishes with.
    assert asyncio.run(rc.published_batches(bucket=RECEIPTS_BUCKET, **credentials)) == set()
    assert asyncio.run(rc.published_announcements(bucket=RECEIPTS_BUCKET, **credentials)) == set()
    assert {(a, b, w, operation, name) for a, b, w, operation, name, _ in r2.accounts} == {
        (RECEIPTS_ACCOUNT, RECEIPTS_BUCKET, "publish-id", "GetObject", rc.INDEX_KEY)}
    # The archives are read with the environment's identity, in R2_ACCOUNT_ID's account, whatever is set beside.
    r2.accounts.clear()
    asyncio.run(sources.list_bucket_archives())
    assert {(a, b, w) for a, b, w, *_ in r2.accounts} == {(ACCOUNT, BUCKET, "read-id")}


@pytest.mark.parametrize("value", [None, "", "   "])
def test_with_no_publishing_account_nor_bucket_everything_is_asked_as_before(r2, unattended, monkeypatch, value):
    run, calls = unattended
    _receipts_account(r2, monkeypatch, ACCOUNT, BUCKET, set_account=False, set_bucket=False)
    if value is not None:
        monkeypatch.setenv(cli.PUBLISH_ACCOUNT_VARIABLE, value)
        monkeypatch.setenv(cli.PUBLISH_BUCKET_VARIABLE, value)
    result = run()
    assert result.exit_code == 0, result.output
    assert "account_id" not in calls[0]["publish_with"] and calls[0]["bucket"] is None
    assert {(account, bucket) for account, bucket, *_ in r2.accounts} == {(ACCOUNT, BUCKET)}
    assert {a for *_, a in r2.accounts} == {"ok"}


def test_with_no_publishing_account_the_bucket_variable_is_the_default_of_the_bucket_option(
        r2, unattended, monkeypatch):
    run, calls = unattended
    _receipts_account(r2, monkeypatch, ACCOUNT, RECEIPTS_BUCKET, set_account=False)
    result = run()
    assert result.exit_code == 0, result.output
    assert calls[0]["bucket"] == RECEIPTS_BUCKET and "account_id" not in calls[0]["publish_with"]
    assert {(account, bucket) for account, bucket, _, _, name, _ in r2.accounts if name.startswith(rc.PUBLIC_PREFIX)
            } == {(ACCOUNT, RECEIPTS_BUCKET)}
    assert {a for *_, a in r2.accounts} == {"ok"}


@pytest.mark.parametrize("value", [None, "", "   "])
def test_a_publishing_account_with_no_bucket_named_is_refused_before_anything_is_asked(
        r2, unattended, monkeypatch, value):
    run, calls = unattended
    _receipts_account(r2, monkeypatch, set_bucket=False)
    if value is not None:
        monkeypatch.setenv(cli.PUBLISH_BUCKET_VARIABLE, value)
    result = run()
    assert result.exit_code == 2 and calls == [] and r2.built == [] and r2.requests == []
    said = said_plainly(result)
    assert (f"{cli.PUBLISH_ACCOUNT_VARIABLE} sends the publishing credentials to a storage account of their own: "
            f"name the receipts' bucket there, with --bucket or {cli.PUBLISH_BUCKET_VARIABLE}") in said
    assert RECEIPTS_ACCOUNT not in result.output and BUCKET not in said.replace("R2_BUCKET_ID", "")
    # Named on the command line, it is enough.
    result = run("--bucket", RECEIPTS_BUCKET)
    assert result.exit_code == 0, result.output
    assert calls[0]["bucket"] == RECEIPTS_BUCKET


def test_the_bucket_option_wins_over_the_bucket_variable(r2, unattended, monkeypatch):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    monkeypatch.setenv(cli.PUBLISH_BUCKET_VARIABLE, "another-bucket")
    result = run("--bucket", RECEIPTS_BUCKET)
    assert result.exit_code == 0, result.output
    assert calls[0]["bucket"] == RECEIPTS_BUCKET
    assert {bucket for _, bucket, _, _, name, _ in r2.accounts if name.startswith(rc.PUBLIC_PREFIX)} == {
        RECEIPTS_BUCKET}
    # The variable alone names a bucket the delegation does not hold: refused there, and nothing else tried.
    calls.clear()
    r2.accounts.clear()
    result = run()
    assert result.exit_code == 1 and calls == []
    assert r2.accounts == [(RECEIPTS_ACCOUNT, "another-bucket", "publish-id", "GetObject", rc.INDEX_KEY,
                            "AccessDenied")]


def test_a_publishing_identity_sent_to_the_wrong_account_is_refused_and_no_other_account_is_tried(
        r2, unattended, monkeypatch):
    run, calls = unattended
    # The delegation is the receipts' account's, and the account's variable is not set: the archives' account
    # does not know its key. The pass stops before it sends anything, and asks no other account.
    _receipts_account(r2, monkeypatch, set_account=False)
    result = run()
    assert result.exit_code == 1 and calls == [] and isinstance(result.exception, SystemExit)
    assert PUBLISHING_REFUSED.format("InvalidAccessKeyId, HTTP 403, on GetObject") in _said(result)
    assert r2.accounts == [(ACCOUNT, RECEIPTS_BUCKET, "publish-id", "GetObject", rc.INDEX_KEY, "InvalidAccessKeyId")]
    assert cli.PUBLISH_ACCOUNT_VARIABLE not in _said(result)
    # The variable names an account that is not the delegation's: refused there, and the variable is named,
    # never the account; R2_ACCOUNT_ID's is not tried in its place.
    r2.accounts.clear()
    monkeypatch.setenv(cli.PUBLISH_ACCOUNT_VARIABLE, "a" * 32)
    result = run()
    assert result.exit_code == 1 and calls == []
    assert PUBLISHING_REFUSED.format("InvalidAccessKeyId, HTTP 403, on GetObject") in _said(result)
    assert f"They were sent to the storage account {cli.PUBLISH_ACCOUNT_VARIABLE} names." in _said(result)
    assert r2.accounts == [("a" * 32, RECEIPTS_BUCKET, "publish-id", "GetObject", rc.INDEX_KEY, "InvalidAccessKeyId")]
    assert "a" * 32 not in result.output and ACCOUNT not in result.output


def test_a_refusal_inside_the_pass_names_the_publishing_account_by_its_variable(r2, unattended, monkeypatch):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    refusal = ClientError({"Error": {"Code": "ExpiredToken", "Message": f"https://{RECEIPTS_ACCOUNT}.r2"},
                           "ResponseMetadata": {"HTTPStatusCode": 400}}, "GetObject")
    r2.during_pass = lambda: (_ for _ in ()).throw(refusal)
    result = run()
    assert result.exit_code == 1 and len(calls) == 1
    assert (f"the index with RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID, RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY, "
            f"RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN, in the storage account {cli.PUBLISH_ACCOUNT_VARIABLE} names. "
            "Temporary credentials expire") in _said(result)
    assert RECEIPTS_ACCOUNT not in result.output


def _unreachable(operation: str) -> Exception:
    """What the client raises when the account's endpoint cannot be reached: its text names the account."""
    return ConnectionError(f"Could not connect to the endpoint URL: "
                           f"\"https://{RECEIPTS_ACCOUNT.upper()}.r2.cloudflarestorage.com/reliquary/{operation}\"")


def _quoted(address: str) -> Exception:
    """What ``sound_index`` raises for an index whose first line (line 0) has ``address`` for its key: its text
    quotes it."""
    return rc.NotAnIndex(f"its line 0 names no receipt under {rc.PUBLIC_PREFIX} ({address!r})")


# Errors whose text says something of the bucket, each masked: the publishing account's endpoint, an index
# quoting it, the archives' account's endpoint (in capitals), the archives' account alone, the endpoint of an
# account neither variable names, an index quoting an address of no account.
NAMING_THE_BUCKET = {
    "the publishing account's endpoint": lambda where: _unreachable(where),
    "an index quoting the publishing account": lambda where: _quoted(
        f"https://{RECEIPTS_ACCOUNT}.r2.cloudflarestorage.com/{where}"),
    "the archives' account's endpoint": lambda where: ConnectionError(
        f'Could not connect to the endpoint URL: "https://{ACCOUNT.upper()}.r2.cloudflarestorage.com/{where}"'),
    "the archives' account alone": lambda where: RuntimeError(f"no answer for account {ACCOUNT.upper()} ({where})"),
    "another account's endpoint": lambda where: ConnectionError(
        f"Connection reset by 9f9f9f9f.r2.cloudflarestorage.com while {where}"),
    "an index quoting another address": lambda where: _quoted(f"https://elsewhere.example/{where}"),
}
MASKS = ("<url>", "<endpoint>", "<account>")


def _nothing_of_the_bucket(*texts: str) -> None:
    for text in texts:
        lowered = text.lower()
        for said in (RECEIPTS_ACCOUNT, ACCOUNT, "cloudflarestorage", "elsewhere.example", "://"):
            assert said not in lowered, (said, text)


@pytest.mark.parametrize("where", ["the index read first", "publishing before the pass", "during the pass",
                                   "publishing after the pass"])
@pytest.mark.parametrize("kind", list(NAMING_THE_BUCKET))
def test_an_error_that_names_the_bucket_is_raised_without_it(r2, unattended, monkeypatch, where, kind):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    error = NAMING_THE_BUCKET[kind](where.replace(" ", "-"))
    if where == "during the pass":
        r2.during_pass = lambda: (_ for _ in ()).throw(error)
    else:
        name = "read_index" if where == "the index read first" else "publish"
        real = getattr(rc, name)

        async def failing(*args, **kwargs):
            if kwargs.get("account_id") == RECEIPTS_ACCOUNT and (
                    where == "the index read first" or bool(calls) == (where == "publishing after the pass")):
                raise error
            return await real(*args, **kwargs)

        monkeypatch.setattr(rc, name, failing)
    result = run()
    assert result.exit_code == 1 and len(calls) == (1 if where in ("during the pass", "publishing after the pass")
                                                    else 0)
    if where == "the index read first" and isinstance(error, rc.NotAnIndex):
        # Said on the way out, as an index that does not read: the pass does not run.
        assert isinstance(result.exception, SystemExit)
        assert "does not read as the index of published receipts: its line 0 names no receipt under " in _said(
            result) and "<url>" in result.output
        _nothing_of_the_bucket(result.output)
        return
    assert isinstance(result.exception, cli.MaskedError)
    said = str(result.exception)
    assert said.startswith(f"{type(error).__name__}: ") and any(mask in said for mask in MASKS)
    _nothing_of_the_bucket(said, result.output)
    assert "9f9f9f9f" not in said
    # Not raised from the error that names it: a traceback shows the masked one alone.
    assert result.exception.__cause__ is None and result.exception.__suppress_context__


@pytest.mark.parametrize("error", [
    ClientError({"Error": {"Code": "InternalError"}, "ResponseMetadata": {"HTTPStatusCode": 500}}, "ListObjectsV2"),
    ConnectionError("the chain at wss://entrypoint-finney.opentensor.ai:443 did not answer"),
], ids=["the bucket's own error", "the chain's address"])
def test_an_error_that_says_nothing_of_the_bucket_is_raised_as_it_is(r2, unattended, monkeypatch, error):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    r2.during_pass = lambda: (_ for _ in ()).throw(error)
    result = run()
    assert result.exit_code == 1 and result.exception is error


def test_an_error_that_names_the_host_r2_endpoint_url_names_is_raised_without_it(r2, monkeypatch):
    # No publishing account (it is refused beside R2_ENDPOINT_URL): the one endpoint every request goes to.
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://Storage.Internal.Example")
    error = ConnectionError("Could not connect to the endpoint URL: storage.internal.example:443")
    with pytest.raises(cli.MaskedError) as masked:
        cli._raise_unnamed(error)
    assert str(masked.value) == "ConnectionError: Could not connect to the endpoint URL: <endpoint>:443"
    monkeypatch.delenv("R2_ENDPOINT_URL")
    assert cli._raise_unnamed(error) is None


@pytest.mark.parametrize("key", [
    f"https://{RECEIPTS_ACCOUNT}.r2.cloudflarestorage.com/{RECEIPTS_BUCKET}/{rc.INDEX_KEY}",
    f"{RECEIPTS_ACCOUNT.upper()}.r2.cloudflarestorage.com/{rc.INDEX_KEY}",
    f"receipts/{RECEIPTS_ACCOUNT.upper()}/x.json",
    f"receipts/{ACCOUNT}/x.json",
], ids=["its address", "its endpoint", "the publishing account", "the archives' account"])
def test_an_index_that_does_not_read_is_said_before_the_pass_without_the_bucket_it_quotes(
        r2, unattended, monkeypatch, key):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [{"key": key}]}).encode())
    result = run()
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit) and calls == []
    assert not [request for request in r2.accounts if request[3] == "PutObject"]
    said = _said(result)
    assert (f"pay-auto: {rc.INDEX_KEY} in the bucket the pass publishes to does not read as the index of published "
            f"receipts: its line 0 names no receipt under {rc.PUBLIC_PREFIX} ") in said
    assert "Nothing was announced, executed or published" in said
    _nothing_of_the_bucket(result.output)
    assert any(mask in result.output for mask in ("<url>", "<endpoint>", "<account>"))


def test_a_refusal_s_code_is_said_without_the_bucket_it_names(r2, unattended, monkeypatch):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    refusal = ClientError({"Error": {"Code": f"https://{RECEIPTS_ACCOUNT}.r2.cloudflarestorage.com {ACCOUNT}"},
                           "ResponseMetadata": {"HTTPStatusCode": 403}}, "GetObject")
    assert cli.credentials_refused(refusal) == "<url> <account>, HTTP 403, on GetObject"
    r2.during_pass = lambda: (_ for _ in ()).throw(refusal)
    result = run()
    assert result.exit_code == 1 and len(calls) == 1
    assert "pay-auto: the bucket refused the credentials a request of the pass was signed with (<url> <account>, " \
           "HTTP 403, on GetObject)" in _said(result)
    _nothing_of_the_bucket(result.output)


def _journal_init_reading(monkeypatch, tmp_path, error):
    """``collect_journal_init`` whose read of the published index raises ``error``: what it raises."""
    async def published_batches(**kwargs):
        raise error

    monkeypatch.setattr(rc, "published_batches", published_batches)
    with pytest.raises(Exception) as raised:
        asyncio.run(cli.collect_journal_init(collector_coldkey="5Collector", collector_hotkey="5Hot", reason="a test",
                                             resync=False, journal_path=tmp_path / "journal.sqlite",
                                             receipts=tmp_path, network="finney", netuid=81))
    assert not (tmp_path / "journal.sqlite").exists()
    return raised.value


def test_journal_init_says_an_index_that_does_not_read_without_the_bucket_it_quotes(r2, monkeypatch, tmp_path):
    _receipts_account(r2, monkeypatch)
    refused = _journal_init_reading(monkeypatch, tmp_path, _quoted(
        f"https://{RECEIPTS_ACCOUNT.upper()}.r2.cloudflarestorage.com/x and {ACCOUNT}"))
    assert isinstance(refused, typer.BadParameter)
    said = str(refused)
    assert said.startswith(f"{rc.INDEX_KEY} does not read as the index of published receipts: its line 0 names no "
                           f"receipt under {rc.PUBLIC_PREFIX} ('<url> and <account>'). The paid batches it lists")
    _nothing_of_the_bucket(said)
    assert refused.__cause__ is None and refused.__suppress_context__


def test_journal_init_says_a_refusal_whose_code_names_the_bucket_without_it(r2, monkeypatch, tmp_path):
    _receipts_account(r2, monkeypatch)
    refused = _journal_init_reading(monkeypatch, tmp_path, ClientError(
        {"Error": {"Code": f"https://{RECEIPTS_ACCOUNT}.r2.cloudflarestorage.com"},
         "ResponseMetadata": {"HTTPStatusCode": 403}}, "GetObject"))
    assert isinstance(refused, typer.BadParameter)
    # The address takes the comma after it: a URL is masked up to the next space.
    assert str(refused).startswith("the bucket refused the credentials the published index was read with (<url> "
                                   "HTTP 403, on GetObject): R2_ACCESS_KEY_ID")
    _nothing_of_the_bucket(str(refused))


@pytest.mark.parametrize("kind", list(NAMING_THE_BUCKET))
def test_journal_init_raises_an_error_that_names_the_bucket_without_it(r2, monkeypatch, tmp_path, kind):
    _receipts_account(r2, monkeypatch)
    error = NAMING_THE_BUCKET[kind]("journal-init")
    raised = _journal_init_reading(monkeypatch, tmp_path, error)
    if isinstance(error, rc.NotAnIndex):
        assert isinstance(raised, typer.BadParameter)
    else:
        assert isinstance(raised, cli.MaskedError) and str(raised).startswith(f"{type(error).__name__}: ")
        assert raised.__cause__ is None and raised.__suppress_context__
    _nothing_of_the_bucket(str(raised))
    # An error that says nothing of the bucket is raised as it is.
    boom = ConnectionError("the chain at wss://entrypoint-finney.opentensor.ai:443 did not answer")
    assert _journal_init_reading(monkeypatch, tmp_path, boom) is boom


@pytest.mark.parametrize("kind", list(NAMING_THE_BUCKET))
def test_publish_raises_an_error_that_names_the_bucket_without_it(r2, monkeypatch, tmp_path, kind):
    _receipts_account(r2, monkeypatch)
    error = NAMING_THE_BUCKET[kind]("publish")

    async def publish(*args, **kwargs):
        raise error

    monkeypatch.setattr(rc, "publish", publish)
    result = CliRunner().invoke(cli.ledger_app, ["publish", "--receipts", str(tmp_path), "--execute"])
    assert result.exit_code == 1 and isinstance(result.exception, cli.MaskedError)
    said = str(result.exception)
    assert said.startswith(f"{type(error).__name__}: ") and any(mask in said for mask in MASKS)
    _nothing_of_the_bucket(said, result.output)
    assert result.exception.__cause__ is None and result.exception.__suppress_context__
    # An error that says nothing of the bucket is raised as it is.
    boom = ClientError({"Error": {"Code": "InternalError"}, "ResponseMetadata": {"HTTPStatusCode": 500}}, "GetObject")
    error = boom
    result = CliRunner().invoke(cli.ledger_app, ["publish", "--receipts", str(tmp_path), "--execute"])
    assert result.exit_code == 1 and result.exception is boom


@pytest.mark.parametrize("value", ["fedcba9876543210", "g" * 32, RECEIPTS_ACCOUNT + "0", f"{RECEIPTS_ACCOUNT[:31]}/",
                                   "https://" + RECEIPTS_ACCOUNT])
def test_a_publishing_account_that_is_not_an_r2_account_id_is_refused_before_anything_is_asked(
        r2, unattended, monkeypatch, value):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    monkeypatch.setenv(cli.PUBLISH_ACCOUNT_VARIABLE, value)
    result = run()
    assert result.exit_code == 2 and calls == [] and r2.built == [] and r2.requests == []
    assert f"{cli.PUBLISH_ACCOUNT_VARIABLE} names the storage account the receipts are published to" in said_plainly(
        result)
    assert value not in result.output


def test_an_endpoint_for_every_request_beside_a_publishing_account_is_refused_before_anything_is_asked(
        r2, unattended, monkeypatch):
    run, calls = unattended
    _receipts_account(r2, monkeypatch)
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://elsewhere.example")
    result = run()
    assert result.exit_code == 2 and calls == [] and r2.built == [] and r2.requests == []
    assert "R2_ENDPOINT_URL names one endpoint for every request" in said_plainly(result)
    # Without the publishing account, R2_ENDPOINT_URL is read as before.
    monkeypatch.delenv(cli.PUBLISH_ACCOUNT_VARIABLE)
    assert "account_id" not in cli._publish_credentials()


def test_the_watch_masks_either_storage_account_in_what_it_publishes(monkeypatch):
    from reliquary.ledger.plan_check import ACCOUNT_VARIABLES, redact

    assert cli.PUBLISH_ACCOUNT_VARIABLE in ACCOUNT_VARIABLES and "R2_ACCOUNT_ID" in ACCOUNT_VARIABLES
    monkeypatch.setenv("R2_ACCOUNT_ID", ACCOUNT)
    monkeypatch.setenv(cli.PUBLISH_ACCOUNT_VARIABLE, RECEIPTS_ACCOUNT)
    said = redact(f"account {ACCOUNT}, account {RECEIPTS_ACCOUNT.upper()}, at https://x.example/{ACCOUNT}")
    assert said == "account <account>, account <account>, at <url>"
    monkeypatch.delenv(cli.PUBLISH_ACCOUNT_VARIABLE)
    assert redact(f"account {RECEIPTS_ACCOUNT}") == f"account {RECEIPTS_ACCOUNT}"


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


# -- journal-init reads the index where the pass reads it -----------------------------------------------------------


def _init(monkeypatch, tmp_path, *extra, chain=True):
    """``journal-init`` on a new journal, on a chain whose payer is at nonce 0."""
    class _Subtensor:
        async def close(self):
            return None

    class _Chain:
        async def finalized_block(self):
            return 100

        async def payer_nonce(self, head):
            return 0

    async def subtensor(network):
        if not chain:
            raise AssertionError("the chain was opened")
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: _Chain())
    return CliRunner().invoke(cli.ledger_app, [
        "journal-init", "--collector-coldkey", "5Collector", "--collector-hotkey", "5Hot", "--reason", "a new journal",
        "--journal", str(tmp_path / "journal.sqlite"), "--receipts", str(tmp_path / "receipts"), *extra])


def _index_readers(r2) -> list[str]:
    return [who for who, _, name, _ in r2.requests if name == rc.INDEX_KEY]


def test_journal_init_reads_the_index_with_the_publishing_identity_as_the_pass_does(r2, monkeypatch, tmp_path):
    _publisher_scope(r2)
    _reader_scope(r2)
    _environment(monkeypatch, READER)               # it cannot read the index
    _publishing(monkeypatch, PUBLISHER)
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [LINE]}).encode())
    # The index lists a paid batch a new journal does not hold: it is not the journal that paid it.
    refused = _init(monkeypatch, tmp_path)
    assert refused.exit_code == 2, refused.output
    assert "1 paid batch(es) in the published or local receipts are not in" in said_plainly(refused)
    assert _index_readers(r2) == ["publish-id"]
    # With nothing paid there, the journal starts.
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": []}).encode())
    started = _init(monkeypatch, tmp_path)
    assert started.exit_code == 0 and "initialised at the collector's nonce 0" in started.output, started.output
    assert _index_readers(r2) == ["publish-id", "publish-id"]


def test_journal_init_with_no_publishing_identity_reads_with_the_environments_and_says_a_refusal(r2, monkeypatch,
                                                                                               tmp_path):
    _publisher_scope(r2)
    _reader_scope(r2)
    r2.issue(WIDE, get=("",), put=("",), list=("",))
    _environment(monkeypatch, READER)
    _publishing(monkeypatch, (None, None, None))
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [LINE]}).encode())
    result = _init(monkeypatch, tmp_path, chain=False)
    assert result.exit_code == 2, result.output
    said = said_plainly(result)
    assert "the bucket refused the credentials the published index was read with (AccessDenied" in said
    assert "R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_SESSION_TOKEN" in said and "No other credentials were tried" in said
    assert ACCOUNT not in said
    # Nothing else was tried, the publishing identity and the wide key included, and nothing was written.
    assert _index_readers(r2) == ["read-id"] and not (tmp_path / "journal.sqlite").exists()


@pytest.mark.parametrize("partial", [("publish-id", None, None), (None, "publish-secret", None),
                                     (None, None, "publish-token"), ("publish-id", None, "publish-token"),
                                     ("publish-id", "  ", None)])
def test_journal_init_refuses_a_part_of_the_publishing_identity(r2, monkeypatch, tmp_path, partial):
    _publisher_scope(r2)
    _environment(monkeypatch, PUBLISHER)            # whole in the environment's names: it does not stand in
    _publishing(monkeypatch, partial)
    result = _init(monkeypatch, tmp_path, chain=False)
    assert result.exit_code == 2, result.output
    assert ("journal-init reads the published index with the publishing identity once one of "
            "RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID") in said_plainly(result)
    assert r2.requests == [] and r2.built == [] and not (tmp_path / "journal.sqlite").exists()


def test_journal_init_reads_the_index_in_the_bucket_it_is_given(monkeypatch, tmp_path):
    asked = []

    async def published_batches(**kwargs):
        asked.append(kwargs)
        return set()

    monkeypatch.setattr(rc, "published_batches", published_batches)
    _publishing(monkeypatch, PUBLISHER)
    result = _init(monkeypatch, tmp_path, "--bucket", "payouts")
    assert result.exit_code == 0, result.output
    assert asked == [{"bucket": "payouts", "access_key_id": "publish-id", "secret_access_key": "publish-secret",
                      "session_token": "publish-token"}]
    _publishing(monkeypatch, (None, None, None))
    assert _init(monkeypatch, tmp_path, "--resync").exit_code == 0
    assert asked[-1] == {"bucket": None}


@pytest.mark.parametrize("value", [None, "", "   "])
def test_journal_init_beside_a_publishing_account_with_no_bucket_named_is_refused_before_it_reads_anything(
        r2, monkeypatch, tmp_path, value):
    _receipts_account(r2, monkeypatch, set_bucket=False)
    if value is not None:
        monkeypatch.setenv(cli.PUBLISH_BUCKET_VARIABLE, value)
    result = _init(monkeypatch, tmp_path, chain=False)
    assert result.exit_code == 2, result.output
    said = said_plainly(result)
    assert (f"{cli.PUBLISH_ACCOUNT_VARIABLE} sends the publishing credentials to a storage account of their own: "
            f"name the receipts' bucket there, with --bucket or {cli.PUBLISH_BUCKET_VARIABLE}") in said
    assert RECEIPTS_ACCOUNT not in result.output
    assert r2.requests == [] and r2.built == [] and not (tmp_path / "journal.sqlite").exists()
    # Named on the command line, it reads there.
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": []}).encode())
    result = _init(monkeypatch, tmp_path, "--bucket", RECEIPTS_BUCKET)
    assert result.exit_code == 0, result.output
    assert [(a, b, w, op) for a, b, w, op, name, _ in r2.accounts if name == rc.INDEX_KEY] == [
        (RECEIPTS_ACCOUNT, RECEIPTS_BUCKET, "publish-id", "GetObject")]


def test_journal_init_reads_the_index_in_the_bucket_and_the_account_the_pass_publishes_to(r2, monkeypatch, tmp_path):
    _receipts_account(r2, monkeypatch)
    r2.store(rc.INDEX_KEY, json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": [LINE]}).encode())
    # The index lists a paid batch a new journal does not hold: read where the pass publishes, it refuses.
    refused = _init(monkeypatch, tmp_path)
    assert refused.exit_code == 2, refused.output
    assert "1 paid batch(es) in the published or local receipts are not in" in said_plainly(refused)
    assert [(a, b, w, op, answer) for a, b, w, op, name, answer in r2.accounts] == [
        (RECEIPTS_ACCOUNT, RECEIPTS_BUCKET, "publish-id", "GetObject", "ok")]
    assert RECEIPTS_ACCOUNT not in refused.output


def test_journal_init_takes_the_bucket_option_over_the_bucket_variable(monkeypatch, tmp_path):
    asked = []

    async def published_batches(**kwargs):
        asked.append(kwargs["bucket"])
        return set()

    monkeypatch.setattr(rc, "published_batches", published_batches)
    monkeypatch.delenv(cli.PUBLISH_ACCOUNT_VARIABLE, raising=False)
    _publishing(monkeypatch, PUBLISHER)
    monkeypatch.setenv(cli.PUBLISH_BUCKET_VARIABLE, " receipts-bucket ")
    assert _init(monkeypatch, tmp_path).exit_code == 0
    assert _init(monkeypatch, tmp_path, "--resync", "--bucket", "payouts").exit_code == 0
    # Without a publishing account, the variable alone names it; neither, R2_BUCKET_ID's, as before.
    monkeypatch.delenv(cli.PUBLISH_BUCKET_VARIABLE)
    assert _init(monkeypatch, tmp_path, "--resync").exit_code == 0
    assert asked == ["receipts-bucket", "payouts", None]
