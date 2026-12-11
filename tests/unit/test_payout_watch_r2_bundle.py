"""The watch's bucket key from one secret, PAYOUT_WATCH_R2_BUNDLE (scripts/payout_watch_r2_bundle.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import bittensor as bt
import pytest

from reliquary.ledger import watch as w
from reliquary.ledger.plan_check import redact
from scripts import payout_watch_r2_bundle as b

ROOT = Path(__file__).resolve().parents[2]
ADDRESSES = [bt.Keypair.create_from_uri(f"//BundleTest{n}").ss58_address for n in range(3)]
NOW = datetime(2026, 12, 6, 18, 45, tzinfo=timezone.utc)

ACCOUNT = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
KEY = "5f1e9a7c" * 4
SECRET = "c0ffee42" * 8
TOKEN = "IQoJb3JpZ2luX2VjEJr+temporary/token/value=="
EXPIRES = "2026-12-07T18:45:00Z"
SOUND = {"account_id": ACCOUNT, "access_key_id": KEY, "secret_access_key": SECRET, "session_token": TOKEN,
         "expires_at": EXPIRES}
LOADED = {"R2_ACCOUNT_ID": ACCOUNT, "R2_ACCESS_KEY_ID": KEY, "R2_SECRET_ACCESS_KEY": SECRET,
          "R2_SESSION_TOKEN": TOKEN}
# The four former secrets, as the step sets them, and an endpoint beside them.
FORMER = {"R2_ACCOUNT_ID": "fedcba9876543210fedcba9876543210", "R2_ACCESS_KEY_ID": "0a1b2c3d" * 4,
          "R2_SECRET_ACCESS_KEY": "d00dfeed" * 8, "R2_SESSION_TOKEN": "FormerSessionToken+value/=="}
ENDPOINT = "https://fedcba9876543210fedcba9876543210.r2.cloudflarestorage.com"
DROP = object()


def _bundle(**changes) -> str:
    fields = {**SOUND, **changes}
    return json.dumps({name: value for name, value in fields.items() if value is not DROP})


def _argv(payer=True, **changes):
    values = {"--payer": ADDRESSES[0] if payer else None, "--collector-coldkey": ADDRESSES[1],
              "--collector-hotkey": ADDRESSES[2], "--base-url": "https://receipts.example/" if payer else None,
              "--max-open": "50" if payer else None, "--archives": "r2" if payer else None, **changes}
    return [part for name, value in values.items() if value is not None for part in (name, value)] + ["--json"]


@pytest.fixture
def step(monkeypatch, tmp_path):
    """The read step's environment, emptied of every variable the script reads or could write; restored after."""
    for name in (b.BUNDLE, *b.REPLACED):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_ENV", str(tmp_path / "github_env"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "github_output"))
    return tmp_path


def _former(monkeypatch, endpoint=True):
    for name, value in FORMER.items():
        monkeypatch.setenv(name, value)
    if endpoint:
        monkeypatch.setenv("R2_ENDPOINT_URL", ENDPOINT)


class Ran:
    """What the watch's run saw: its arguments, its environment, and what had been printed before it ran."""

    def __init__(self, capsys, result=None):
        self.capsys, self.result, self.args, self.env, self.printed, self.redacted = capsys, result, None, None, None, None

    async def __call__(self, args):
        self.args = args
        self.env = {name: os.environ.get(name) for name in (b.BUNDLE, *b.REPLACED)}
        self.printed = self.capsys.readouterr().out
        self.redacted = redact(f"Could not connect to the endpoint URL: \"https://{ACCOUNT}.r2.cloudflarestorage.com/"
                               f"reliquary?list-type=2\" with account {ACCOUNT.upper()}")
        return self.result if self.result is not None else w.Watch(head=12)


def _main(step, capsys, *, argv=None, result=None):
    ran = Ran(capsys, result)
    path = step / "watch.json"
    code = b.main([str(path), *(argv if argv is not None else _argv())], now=NOW, run=ran)
    after = capsys.readouterr()
    printed = (ran.printed or "") + after.out
    return code, ran, json.loads(path.read_text()), printed, after.err


def _says_no_value(*texts, values=()):
    for text in texts:
        for value in (*LOADED.values(), *FORMER.values(), ENDPOINT, EXPIRES, *values):
            assert value not in text, value


def _masks_only(printed):
    assert all(line.startswith("::add-mask::") for line in printed.splitlines()), printed


# --- a sound bundle ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("former", [True, False])
def test_a_sound_bundle_is_the_watchs_only_key(step, capsys, monkeypatch, former):
    # Beside the four former secrets and an endpoint, or alone: the watch's process holds the bundle's key, its
    # account and its token, none of the former, no endpoint, and not the bundle itself.
    if former:
        _former(monkeypatch)
    monkeypatch.setenv(b.BUNDLE, _bundle())
    code, ran, printed_json, printed, err = _main(step, capsys)
    assert code == w.EXIT_OK and printed_json["code"] == w.EXIT_OK and printed_json["unread"] == []
    assert ran.env == {b.BUNDLE: None, **LOADED, "R2_ENDPOINT_URL": None}
    assert ran.args.archives == "r2"
    # Nothing written for another step, and the script's own output is the masks.
    assert not (step / "github_env").exists() and not (step / "github_output").exists()
    _masks_only(printed)
    _says_no_value(err, json.dumps(printed_json))


def test_each_value_is_masked_before_the_watch_runs(step, capsys, monkeypatch):
    monkeypatch.setenv(b.BUNDLE, _bundle())
    code, ran, _, printed, _ = _main(step, capsys)
    assert ran.printed.splitlines() == [f"::add-mask::{value}" for value in SOUND.values()]
    assert printed == ran.printed, "the script prints nothing else, before or after the watch"


def test_the_watchs_own_redaction_masks_the_bundles_account(step, capsys, monkeypatch):
    # The watch masks the storage account in what it publishes (plan_check.redact, by R2_ACCOUNT_ID): the bundle's
    # account is that variable once loaded.
    _former(monkeypatch)
    monkeypatch.setenv(b.BUNDLE, _bundle())
    _, ran, _, _, _ = _main(step, capsys)
    assert ACCOUNT not in ran.redacted.lower() and "cloudflarestorage" not in ran.redacted


def test_an_expiry_with_a_fraction_or_an_offset_of_zero_is_read():
    for when in ("2026-12-07T18:45:00.123456789Z", "2026-12-07T18:45:00+00:00", "2026-12-06T18:45:01Z"):
        assert b.load(_bundle(expires_at=when), now=NOW) == (LOADED, None), when


def test_an_account_id_in_capitals_is_one():
    assert b.load(_bundle(account_id=ACCOUNT.upper()), now=NOW)[0]["R2_ACCOUNT_ID"] == ACCOUNT.upper()


# --- no bundle: the four former secrets, as before ----------------------------------------------------------------

@pytest.mark.parametrize("bundle", [None, ""])
def test_with_no_bundle_the_former_secrets_are_read_as_before(step, capsys, monkeypatch, bundle):
    _former(monkeypatch)
    if bundle is not None:
        monkeypatch.setenv(b.BUNDLE, bundle)
    code, ran, printed_json, printed, _ = _main(step, capsys)
    assert code == w.EXIT_OK and printed_json["unread"] == []
    assert ran.env == {b.BUNDLE: None, **FORMER, "R2_ENDPOINT_URL": ENDPOINT}
    assert ran.args.archives == "r2" and printed == ""


def test_with_no_bundle_and_no_former_secret_the_watch_runs_as_before(step, capsys):
    # No key at all: the watch runs as it did with the secrets unset (its bucket then refuses, and it cannot read).
    code, ran, _, printed, _ = _main(step, capsys)
    assert code == w.EXIT_OK and ran.args.archives == "r2" and printed == ""
    assert ran.env == {name: None for name in (b.BUNDLE, *b.REPLACED)}


# --- a bundle that is not sound: cannot read, no key, nothing of it said ----------------------------------------

NOT_SOUND = [
    ("{", "PAYOUT_WATCH_R2_BUNDLE is not JSON"),
    (f"account_id={ACCOUNT}", "PAYOUT_WATCH_R2_BUNDLE is not JSON"),
    ("   ", "PAYOUT_WATCH_R2_BUNDLE is not JSON"),
    ("[" * 100000, "PAYOUT_WATCH_R2_BUNDLE is not JSON"),
    (json.dumps([SOUND]), "PAYOUT_WATCH_R2_BUNDLE is not a JSON object"),
    (json.dumps(TOKEN), "PAYOUT_WATCH_R2_BUNDLE is not a JSON object"),
    ("null", "PAYOUT_WATCH_R2_BUNDLE is not a JSON object"),
    (_bundle()[:-1] + f', "account_id": "{ACCOUNT}"}}', "it names a field more than once"),
    (_bundle(endpoint_url=ENDPOINT), "it holds a field other than account_id, access_key_id, secret_access_key, "
                                     "session_token and expires_at"),
    (_bundle(account_id=DROP), "it has no account_id"),
    (_bundle(access_key_id=DROP), "it has no access_key_id"),
    (_bundle(secret_access_key=DROP), "it has no secret_access_key"),
    (_bundle(session_token=DROP), "it has no session_token"),
    (_bundle(expires_at=DROP), "it has no expires_at"),
    (_bundle(account_id=int("1" * 32)), "its account_id is not a text"),
    (_bundle(session_token=None), "its session_token is not a text"),
    (_bundle(access_key_id=[KEY]), "its access_key_id is not a text"),
    (_bundle(expires_at=1765046700), "its expires_at is not a text"),
    (_bundle(secret_access_key=""), "its secret_access_key is empty"),
    (_bundle(access_key_id=f"{KEY} "), "its access_key_id holds a space or a control character"),
    (_bundle(session_token=f"{TOKEN}\n"), "its session_token holds a space or a control character"),
    (_bundle(secret_access_key=f"{SECRET[:8]}\x00{SECRET[8:]}"),
     "its secret_access_key holds a space or a control character"),
    (_bundle(account_id=ACCOUNT[:-1]), "its account_id is not an R2 account id (32 hexadecimal characters)"),
    (_bundle(account_id=ACCOUNT + "0"), "its account_id is not an R2 account id (32 hexadecimal characters)"),
    (_bundle(account_id="g" + ACCOUNT[1:]), "its account_id is not an R2 account id (32 hexadecimal characters)"),
    (_bundle(account_id="0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"),
     "its account_id is not an R2 account id (32 hexadecimal characters)"),
    (_bundle(expires_at="tomorrow"), "its expires_at is not an ISO 8601 time in UTC"),
    (_bundle(expires_at="2026-12-07"), "its expires_at is not an ISO 8601 time in UTC"),
    (_bundle(expires_at="2026-12-07T18:45:00"), "its expires_at is not an ISO 8601 time in UTC"),
    (_bundle(expires_at="2026-12-08T01:45:00+07:00"), "its expires_at is not an ISO 8601 time in UTC"),
    (_bundle(expires_at="2026-12-06T18:44:59Z"), "it has expired: its expires_at is not in the future"),
    (_bundle(expires_at="2026-12-06T18:45:00Z"), "it has expired: its expires_at is not in the future"),
    (_bundle(expires_at="2025-01-01T00:00:00Z"), "it has expired: its expires_at is not in the future"),
]


@pytest.mark.parametrize("bundle, problem", NOT_SOUND)
def test_a_bundle_that_is_not_sound_is_said_and_no_key_is_read(step, capsys, monkeypatch, bundle, problem):
    # The four former secrets beside it are not read either: no fallback, and nothing reads the bucket.
    _former(monkeypatch)
    monkeypatch.setenv(b.BUNDLE, bundle)
    code, ran, printed_json, printed, err = _main(step, capsys)
    assert code == w.EXIT_UNREAD and printed_json["code"] == w.EXIT_UNREAD and not printed_json["ok"]
    assert ran.env == {name: None for name in (b.BUNDLE, *b.REPLACED)}
    assert ran.args.archives is None, "the plan is not recomputed: the bucket is not read"
    (said,) = printed_json["unread"]
    assert said.startswith("the bucket key cannot be loaded (") and problem in said
    assert said.endswith("the archives are not read and the plan is not recomputed, and no other key is tried")
    assert not (step / "github_env").exists() and not (step / "github_output").exists()
    _masks_only(printed)
    _says_no_value(said, err, json.dumps(printed_json), values=("tomorrow", "2026-12-0", "0f1e2d3c", "g" + ACCOUNT[1:]))


def _cannot_read(step, capsys, monkeypatch, bundle, problem):
    """The bundle, beside the four former secrets: CANNOT READ for ``problem``, no key of either kind, the bucket not
    read, nothing of the bundle said. What was printed before the watch ran."""
    _former(monkeypatch)
    monkeypatch.setenv(b.BUNDLE, bundle)
    code, ran, printed_json, printed, err = _main(step, capsys)
    assert code == w.EXIT_UNREAD and printed_json["code"] == w.EXIT_UNREAD
    assert ran.env == {name: None for name in (b.BUNDLE, *b.REPLACED)}
    assert ran.args.archives is None
    (said,) = printed_json["unread"]
    assert said.startswith("the bucket key cannot be loaded (") and problem in said
    _masks_only(printed)
    printed.encode("utf-8")
    _says_no_value(said, err, json.dumps(printed_json), values=("deep-secret-value",))
    return ran.printed.splitlines()


# Deeper than Python's recursion limit, and within what json.loads reads (it refuses some thousands of levels more).
DEEP, DEEPER = 3000, 100_000


def _nested(depth):
    return _bundle(account_id="NESTED").replace('"NESTED"', "[" * depth + '"deep-secret-value"' + "]" * depth)


def test_a_bundle_json_reads_but_nested_deeper_than_python_recurses_cannot_be_read(step, capsys, monkeypatch):
    # A walk by recursion overflowed here, before watch.json was written.
    text = _nested(DEEP)
    assert DEEP > sys.getrecursionlimit()
    json.loads(text)
    masked = _cannot_read(step, capsys, monkeypatch, text, "its account_id is not a text")
    assert "::add-mask::deep-secret-value" in masked, "the walk reaches the deepest text"


def test_a_bundle_nested_deeper_than_json_reads_cannot_be_read(step, capsys, monkeypatch):
    text = _nested(DEEPER)
    with pytest.raises(RecursionError):
        json.loads(text)
    assert _cannot_read(step, capsys, monkeypatch, text, "PAYOUT_WATCH_R2_BUNDLE is not JSON") == []


@pytest.mark.parametrize("bundle, problem, masked", [
    # A surrogate on its own, from a JSON escape: print could not write it, before watch.json was written.
    (_bundle(session_token=TOKEN[:6] + "\ud800" + TOKEN[6:]), "its session_token is not encodable in UTF-8",
     [f"::add-mask::{TOKEN[:6]}\\ud800{TOKEN[6:]}", f"::add-mask::{TOKEN[:6]}", f"::add-mask::{TOKEN[6:]}"]),
    (_bundle(secret_access_key="\udc80" * 64), "its secret_access_key is not encodable in UTF-8",
     ["::add-mask::" + "\\udc80" * 64]),
    (_bundle(account_id="\udfff" + ACCOUNT[1:]), "its account_id is not encodable in UTF-8",
     ["::add-mask::\\udfff" + ACCOUNT[1:], "::add-mask::" + ACCOUNT[1:]]),
    (_bundle(**{"note\ud800": "x\udfffnote-secret"}), "it holds a field other than",
     ["::add-mask::x\\udfffnote-secret", "::add-mask::note-secret"]),
])
def test_a_bundle_with_a_text_utf8_cannot_write_cannot_be_read(step, capsys, monkeypatch, bundle, problem, masked):
    printed = _cannot_read(step, capsys, monkeypatch, bundle, problem)
    assert all(line in printed for line in masked), printed


def test_in_its_own_process_a_bundle_utf8_cannot_write_cannot_be_read(tmp_path):
    # As the read step runs it: a real output, which the runner reads as UTF-8; the watch's run a stand-in.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("R2_", "PAYOUT_WATCH_", "GITHUB_", "PYTHONIOENCODING"))}
    env.update({b.BUNDLE: _bundle(session_token=TOKEN[:6] + "\ud800" + TOKEN[6:]), **FORMER, "PYTHONPATH": str(ROOT)})
    program = ("import os, sys\n"
               "from scripts import payout_watch_r2_bundle as b\n"
               "from reliquary.ledger import watch as w\n"
               "async def run(args):\n"
               "    assert args.archives is None and not any(os.environ.get(n) for n in b.REPLACED)\n"
               "    return w.Watch(head=12)\n"
               "sys.exit(b.main(sys.argv[1:], run=run))\n")
    path = tmp_path / "watch.json"
    done = subprocess.run([sys.executable, "-c", program, str(path), *_argv()], cwd=ROOT, env=env,
                          capture_output=True, timeout=120)
    assert done.returncode == w.EXIT_UNREAD, done.stderr.decode(errors="replace")
    out = done.stdout.decode("utf-8")
    assert out.splitlines() == [f"::add-mask::{value}" for value in (ACCOUNT, KEY, SECRET)] + [
        f"::add-mask::{TOKEN[:6]}\\ud800{TOKEN[6:]}", f"::add-mask::{TOKEN[:6]}", f"::add-mask::{TOKEN[6:]}",
        f"::add-mask::{EXPIRES}"]
    (said,) = json.loads(path.read_text())["unread"]
    assert "its session_token is not encodable in UTF-8" in said
    _says_no_value(said, done.stderr.decode("utf-8"))


def test_every_problem_of_a_bundle_is_said_at_once():
    _, problem = b.load(_bundle(account_id="x", session_token=DROP, expires_at="2026-12-01T00:00:00Z"), now=NOW)
    assert problem == ("PAYOUT_WATCH_R2_BUNDLE: its account_id is not an R2 account id (32 hexadecimal characters); "
                       "it has no session_token; it has expired: its expires_at is not in the future")


def test_an_alert_is_said_beside_a_bundle_that_is_not_sound(step, capsys, monkeypatch):
    # What the watch found wrong is said first, as for any read it could not make; the bundle is listed with it.
    monkeypatch.setenv(b.BUNDLE, _bundle(expires_at="2026-12-06T00:00:00Z"))
    found = w.Watch(head=12, unread=["the published receipts could not be read at https://receipts.example/: "
                                     "TimeoutError: no answer"])
    found.alert("the collector's coldkey holds 2 proxies", w.UNEXPECTED_PROXY)
    code, _, printed_json, _, _ = _main(step, capsys, result=found)
    assert code == w.EXIT_ALERT and printed_json["alerts"] == ["the collector's coldkey holds 2 proxies"]
    # The bundle first, then what else the watch could not read.
    assert printed_json["unread"][0].startswith("the bucket key cannot be loaded (PAYOUT_WATCH_R2_BUNDLE: it has "
                                                "expired")
    assert printed_json["unread"][1:] == ["the published receipts could not be read at https://receipts.example/: "
                                          "TimeoutError: no answer"]


def test_without_a_payer_a_bundle_that_is_not_sound_is_not_said_and_no_key_is_read(step, capsys, monkeypatch):
    # The watch then reads no bucket: there is nothing it cannot read, and still no key of either kind.
    _former(monkeypatch)
    monkeypatch.setenv(b.BUNDLE, "{")
    code, ran, printed_json, _, _ = _main(step, capsys, argv=_argv(payer=False))
    assert code == w.EXIT_OK and printed_json["unread"] == [] and ran.args.archives is None
    assert ran.env == {name: None for name in (b.BUNDLE, *b.REPLACED)}


def test_the_report_says_cannot_read_and_counts_no_observation(step, capsys, monkeypatch):
    spec = importlib.util.spec_from_file_location("payout_watch_report", ROOT / "scripts" / "payout_watch_report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    calls = []

    def gh(*args):
        calls.append(args)
        return "[]" if args[:2] == ("issue", "list") else ""

    monkeypatch.setattr(report, "_gh", gh)
    _former(monkeypatch)
    monkeypatch.setenv(b.BUNDLE, _bundle(account_id=ACCOUNT[:-1]))
    code, _, _, _, _ = _main(step, capsys)
    assert report.main([str(step / "watch.json"), str(code), "https://github.example/run/1"]) == 0
    (created,) = [c for c in calls if c[:2] == ("issue", "create")]
    title, text = created[created.index("--title") + 1], created[created.index("--body") + 1]
    assert title == "Payout watch: CANNOT READ at block 12"
    assert "- cannot read: the bucket key cannot be loaded (PAYOUT_WATCH_R2_BUNDLE: its account_id is not an R2 " \
           "account id" in text
    _says_no_value(title, text, values=(ACCOUNT[:-1],))
    assert (step / "github_output").read_text() == "observed=false\n"


# --- the masks ------------------------------------------------------------------------------------------------

def test_every_text_the_bundle_holds_is_masked_even_when_it_is_refused():
    # A field the bundle should not hold, a value of the wrong kind, a value with a line break: each text is
    # masked, escaped as the runner reads a command back, and each of its lines on its own.
    text = json.dumps({**SOUND, "endpoint_url": ENDPOINT, "access_key_id": [KEY, {"inner": "nested-value"}],
                       "session_token": "ab%cd\r\nef\ngh"})
    assert b.masks(text) == [
        f"::add-mask::{ACCOUNT}", f"::add-mask::{KEY}", "::add-mask::nested-value", f"::add-mask::{SECRET}",
        "::add-mask::ab%25cd%0D%0Aef%0Agh", "::add-mask::ab%25cd", "::add-mask::ef", "::add-mask::gh",
        # As JSON writes it, in the watch's result.
        "::add-mask::ab%25cd\\r\\nef\\ngh",
        f"::add-mask::{EXPIRES}", f"::add-mask::{ENDPOINT}"]
    # Named twice, both values.
    assert b.masks('{"session_token": "first-token", "session_token": "second-token"}') == [
        "::add-mask::first-token", "::add-mask::second-token"]


def test_a_text_is_masked_as_json_writes_it_too():
    # The watch's result is JSON printed in the log: what is not ASCII, a quote or a backslash is escaped there.
    assert b.masks(json.dumps({"session_token": 'café"x\\y'})) == [
        '::add-mask::café"x\\y', '::add-mask::caf\\u00e9\\"x\\\\y']


def test_a_text_utf8_cannot_write_is_masked_in_the_forms_it_can_reach_the_log():
    # A surrogate on its own: as Python writes it to stderr, in a repr or a traceback (backslashreplace), and each
    # piece around it, which any other way of writing it leaves as it is.
    assert b.masks('{"session_token": "IQoJb3\\ud800JpZ2lu\\udfff\\udc00X2VjEJr"}') == [
        "::add-mask::IQoJb3\\ud800JpZ2lu\\udfff\\udc00X2VjEJr", "::add-mask::IQoJb3", "::add-mask::JpZ2lu",
        "::add-mask::X2VjEJr"]
    for line in b.masks('{"session_token": "IQoJb3\\ud800JpZ2lu\\udfff\\udc00X2VjEJr"}'):
        line.encode("utf-8")


def test_the_masks_are_written_whatever_the_outputs_encoding(monkeypatch):
    import io

    out = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(sys, "stdout", out)
    b._write("::add-mask::café")
    out.seek(0)
    assert out.read() == "::add-mask::caf\\xe9\n"


@pytest.mark.parametrize("text", [None, "", "{", "   ", "12", "null", json.dumps({"account_id": "   "})])
def test_what_holds_no_text_masks_nothing(text):
    # Not JSON: the runner masks the whole secret, and no value of it is ever apart.
    assert b.masks(text) == []


# --- the command and the workflow ---------------------------------------------------------------------------

def test_the_exit_code_and_the_output_are_the_watchs(step, capsys, monkeypatch):
    # Refused before it runs (a payer without its ceiling): MISCONFIGURED, in watch.json, as the watch says it.
    monkeypatch.setenv(b.BUNDLE, _bundle())
    code, ran, printed_json, _, err = _main(step, capsys, argv=_argv(**{"--max-open": None}))
    assert code == w.EXIT_MISCONFIGURED == printed_json["code"] and ran.args is None
    assert "--max-open is required" in printed_json["alerts"][0] and "--max-open is required" in err


def test_with_no_result_path_nothing_runs(step, capsys, monkeypatch):
    monkeypatch.setenv(b.BUNDLE, _bundle())
    assert b.main([], run=Ran(capsys)) == b.EXIT_USAGE
    out = capsys.readouterr()
    assert out.out == "" and "usage" in out.err
    assert os.environ[b.BUNDLE] == _bundle(), "nothing is read"


def test_the_module_runs_from_the_checkout_and_prints_only_masks(tmp_path):
    # As the read step runs it: python -m from the checkout, its output the masks, the watch's in watch.json. A
    # payer without its ceiling stops the watch before it reads anything.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("R2_", "PAYOUT_WATCH_", "GITHUB_"))}
    env.update({b.BUNDLE: _bundle(), **FORMER, "PYTHONPATH": str(ROOT)})
    path = tmp_path / "watch.json"
    done = subprocess.run([sys.executable, "-m", "scripts.payout_watch_r2_bundle", str(path),
                           *_argv(**{"--max-open": None})], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == w.EXIT_MISCONFIGURED, done.stderr
    assert done.stdout.splitlines() == [f"::add-mask::{value}" for value in SOUND.values()]
    assert json.loads(path.read_text())["code"] == w.EXIT_MISCONFIGURED
    _says_no_value(done.stderr, path.read_text())


def test_the_key_in_the_second_archive_nodes_address_is_masked_on_its_own(step, capsys, monkeypatch):
    # The step's secret is the whole address: the runner masks it whole, not its key apart.
    monkeypatch.setenv(b.BUNDLE, _bundle())
    monkeypatch.setenv("PAYOUT_WATCH_ARCHIVE_BACKUP", "wss://node.example/ws?apikey=0f1e2d3c-4b5a")
    code, ran, *_ = _main(step, capsys)
    assert code == w.EXIT_OK and "::add-mask::0f1e2d3c-4b5a" in ran.printed.splitlines()
    _masks_only(ran.printed)


def test_the_read_step_loads_the_bundle_and_writes_none_of_it_for_another_step():
    import yaml

    steps = yaml.safe_load((ROOT / ".github" / "workflows" / "payout-watch.yml").read_text())["jobs"]["watch"]["steps"]
    (read,) = [s for s in steps if s.get("id") == "watch"]
    assert read["env"][b.BUNDLE] == "${{ secrets.PAYOUT_WATCH_R2_BUNDLE }}"
    assert {name: read["env"][name] for name in FORMER} == {
        name: f"${{{{ secrets.PAYOUT_WATCH_{name} }}}}" for name in FORMER}
    lines = [line.strip() for line in read["run"].splitlines()]
    assert 'python -m scripts.payout_watch_r2_bundle watch.json "${args[@]}"' in lines
    assert not any("reliquary.ledger.watch" in line for line in lines), "the watch runs only through the bundle"
    assert "GITHUB_ENV" not in read["run"]
    assert [line for line in lines if "GITHUB_OUTPUT" in line] == ['echo "code=$code" >> "$GITHUB_OUTPUT"']
    assert all(b.BUNDLE not in json.dumps(s) for s in steps if s is not read)
