"""The daily pass with no person: one at a time, confirmed by its ceiling, published before and after, and
not run at all when the bucket refuses its publishing credentials."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import sqlite3
import re
from datetime import date
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from reliquary.ledger import cli, sources
from reliquary.ledger import payout as po

COLLECTOR = "5CollectorColdkey"
COLLECTOR_HOT = "5CollectorHotkey"
PAYER = "5PayerOfTheCollector"
KEYS = {cli.PUBLISH_KEY_VARIABLES[0]: "publish-id", cli.PUBLISH_KEY_VARIABLES[1]: "publish-secret"}


def plain(output: str) -> str:
    """A command's output as plain words: a terminal that has colours (CI's) gets a refusal in a box, each
    option's name in colours of its own."""
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", re.sub(r"\x1b\[[0-9;]*m", "", output)).split())


def receipt(**changes) -> dict:
    values = {"mode": "execute", "pass_day": "2026-12-06", "collector_coldkey": COLLECTOR, "stopped": None,
              "confirmed_by": "rule", "auto_confirm_rao": 30 * 10**9, "plan_digest": "0123456789abcdef",
              "planned": {"transfers": 2, "rao": 12 * 10**9, "obligations": 2},
              "paid": {"transfers": 0, "rao": 0, "fee_tao": 0.0},
              "batches": [{"batch_id": "2026-12-06-0123456789ab", "state": po.BATCH_ANNOUNCED, "nonce": 4,
                           "block_number": 9_700_000, "detail": "announced"}]}
    values.update(changes)
    return values


@pytest.fixture
def world(monkeypatch, tmp_path):
    """What ``pay-auto`` calls, recorded in order: the pass, and each publication with its credentials."""
    calls: list = []
    state = {"receipt": receipt(), "error": None, "written": [1, 0], "held": [[], []], "views": [],
             # Each read of the public index before a pass: (what had been called by then, how it was read).
             "index": [], "index_error": None, "publish_error": [],
             # What the bucket's index object holds (a document, or its bytes as they are), the kinds each
             # publication was told to publish, and the receipts of another kind it then left.
             "index_doc": {"receipts": []}, "kinds": [], "left": []}

    async def read_index(**kwargs):
        """The bucket's read: an error of its own, or the object's bytes read as the index is."""
        from reliquary.ledger.receipts import sound_index

        state["index"].append(([name for name, _ in calls], kwargs))
        if state["index_error"] is not None:
            raise state["index_error"]
        held = state["index_doc"]
        return sound_index(held if isinstance(held, bytes) else json.dumps(held).encode())

    async def collect_payout(**kwargs):
        calls.append(("pass", kwargs))
        if state["error"] is not None:
            raise state["error"]
        return state["receipt"], tmp_path / "receipts" / "pass.json"

    async def publish(paths, *, execute=False, bucket=None, view=None, kinds=None, **credentials):
        calls.append(("publish", {"paths": [Path(p).name for p in paths], "execute": execute, "bucket": bucket,
                                  **credentials}))
        state["views"].append(view)
        state["kinds"].append(kinds)
        error = state["publish_error"].pop(0) if state["publish_error"] else None
        if error is not None:
            raise error
        written = state["written"].pop(0) if state["written"] else 0
        held = state["held"].pop(0) if state["held"] else []
        return ([{"action": "written", "path": "x"}] * written + [{"action": "already_published", "path": "y"}]
                + [{"action": "held", "path": f"/somewhere/{name}", "detail": "it still stands"} for name in held]
                + [{"action": "left", "path": f"/somewhere/{name}", "kind": "burns"} for name in state["left"]])

    monkeypatch.setattr(cli, "collect_payout", collect_payout)
    # The chain a publication reads first: named by the network the pass reads.
    monkeypatch.setattr(cli, "_standing_view", lambda network: ("the chain", network))
    monkeypatch.setattr("reliquary.ledger.receipts.publish", publish)
    monkeypatch.setattr("reliquary.ledger.receipts.read_index", read_index)
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(cli.PUBLISH_TOKEN_VARIABLE, raising=False)
    # No reading identity is named: the pass's reads are stand-ins here.
    for name in cli.READ_KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts" / "earlier.json").write_text("{}")
    return calls, state, tmp_path


def run(tmp_path, *extra):
    return CliRunner().invoke(cli.ledger_app, [
        "pay-auto", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--payer", PAYER,
        "--max-announce", "30", "--journal", str(tmp_path / "journal.sqlite"), "--receipts",
        str(tmp_path / "receipts"), *extra])


def test_the_unattended_pass_is_a_delayed_execution_through_the_signing_service_under_its_ceiling(world):
    calls, _, tmp_path = world
    result = run(tmp_path)
    assert result.exit_code == 0, result.output
    assert [name for name, _ in calls] == ["publish", "pass", "publish"]
    asked = calls[1][1]
    # An execution at the approved terms, from the bucket and the registry, as of now.
    assert (asked["execute"], asked["archives"], asked["prices"], asked["assume_collector"]) == (True, "r2", "registry", [])
    assert (asked["terms"].lag_days, asked["terms"].pay_at_seconds, asked["terms"].hold_seconds) == (1, 12 * 3600, 0.0)
    assert isinstance(asked["pay_day"], date) and asked["announce_lead_seconds"] == 0.0
    # Through the payer's key in the signing service, with the full delay, and no wallet on this machine.
    assert (asked["payer"], asked["payer_delay"], asked["signing_service"]) == (PAYER, po.PAYER_DELAY_BLOCKS, True)
    assert (asked["wallet_name"], asked["wallet_path"]) == (None, None)
    # Confirmed by the ceiling, in rao; a person's figures are not given.
    assert asked["auto_confirm_rao"] == 30 * 10**9
    assert "confirm_rao" not in asked and "confirm_plan" not in asked
    # Receipts are published before and after, with the publishing credentials and nothing else.
    for _, published in (calls[0], calls[2]):
        assert published == {"paths": ["earlier.json"], "execute": True, "bucket": None,
                             "access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    # Each publication reads the chain first, on the network the pass reads.
    assert world[1]["views"] == [("the chain", asked["network"])] * 2 and asked["network"] == "archive"
    # The pass reads the published index where it publishes, with the key that writes it.
    assert asked["bucket"] is None
    assert asked["publish_with"] == {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary == {"pass_day": "2026-12-06", "stopped": None, "confirmed_by": "rule", "planned_rao": 12 * 10**9,
                       "plan_digest": "0123456789abcdef", "paid_rao": 0, "batches": {"announced": 1},
                       "executed_elsewhere": [], "published": 1, "held_receipts": [], "announcements_rebuilt": [],
                       "suspended_batches": [], "receipt": str(tmp_path / "receipts" / "pass.json")}


def test_the_summary_names_the_receipts_still_held_after_the_pass(world):
    calls, state, tmp_path = world
    # Held before the pass and published after it (the pass removed the announcement): nothing is left held.
    state["held"] = [["payout-2026-12-05-execute.json"], []]
    result = run(tmp_path, "--network", "wss://a.node")
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["held_receipts"] == [] and state["views"] == [("the chain", "wss://a.node")] * 2
    # Still held after it: the summary names them, by file.
    state.update({"written": [0, 2], "held": [["b.json"], ["b.json", "a.json"]]})
    result = run(tmp_path)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["held_receipts"] == ["a.json", "b.json"] and summary["published"] == 2


def test_the_pass_reads_the_index_of_the_bucket_it_publishes_to(world):
    calls, _, tmp_path = world
    assert run(tmp_path, "--bucket", "payouts-public").exit_code == 0
    assert [name for name, _ in calls] == ["publish", "pass", "publish"]
    assert calls[0][1]["bucket"] == calls[2][1]["bucket"] == calls[1][1]["bucket"] == "payouts-public"
    assert calls[1][1]["publish_with"] == {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    # Left to another command, the pass publishes nothing itself, and still reads that bucket's index.
    calls.clear()
    assert run(tmp_path, "--bucket", "payouts-public", "--no-publish").exit_code == 0
    assert [name for name, _ in calls] == ["pass"]
    assert (calls[0][1]["bucket"], calls[0][1]["publish_with"]) == ("payouts-public", None)


def test_the_summary_names_the_announcement_receipts_rebuilt_from_the_journal(world):
    _, state, tmp_path = world
    name = "payout-2026-12-05-announcement-2026-12-05-aaaaaaaaaaaa.json"
    state["receipt"] = receipt(announcement_receipts={"rebuilt": [name], "published": 1})
    result = run(tmp_path)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    # One receipt published before the pass by the command, and the rebuilt one by the pass.
    assert summary["announcements_rebuilt"] == [name] and summary["published"] == 2


def test_the_summary_names_the_batches_another_account_executed(world):
    _, state, tmp_path = world
    state["receipt"] = receipt(recovered=[
        {"batch_id": "2026-12-05-aaaaaaaaaaaa", "state": po.BATCH_FINALIZED, "nonce": None, "block_number": 9_699_000,
         "detail": "its announcement was executed in block 9699000 by 5Stranger", "executed_by": "5Stranger"},
        {"batch_id": "2026-12-05-bbbbbbbbbbbb", "state": po.BATCH_FINALIZED, "nonce": 3, "block_number": 9_699_100,
         "detail": "included in block 9699100"}])
    result = run(tmp_path)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["executed_elsewhere"] == ["2026-12-05-aaaaaaaaaaaa"]


def test_the_summary_names_the_batches_that_wait_on_a_person_after_a_copy_of_their_announcement(world):
    _, state, tmp_path = world
    state["receipt"] = receipt(suspended_batches=[
        {"batch_id": "2026-12-05-cccccccccccc", "call_hash": "0x" + "ab" * 32, "transfers": 2, "rao": 5 * 10**9,
         "why": "a duplicate: its call stands announced 2 time(s)", "gone_block": 9_700_000}])
    result = run(tmp_path)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["suspended_batches"] == ["2026-12-05-cccccccccccc"]


def test_a_pass_that_stopped_exits_3_after_publishing_what_it_wrote(world):
    calls, state, tmp_path = world
    state["receipt"] = receipt(stopped="this pass would announce more than its ceiling", confirmed_by=None, batches=[])
    result = run(tmp_path)
    assert result.exit_code == cli.EXIT_STOPPED == 3
    assert [name for name, _ in calls] == ["publish", "pass", "publish"]
    assert "STOPPED: this pass would announce more than its ceiling" in result.output
    assert json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))["stopped"]


def test_an_error_still_publishes_what_the_pass_wrote_and_exits_1(world):
    calls, state, tmp_path = world
    state["error"] = po.PayoutError("the signing service refused to announce this batch")
    result = run(tmp_path)
    assert result.exit_code == 1 and isinstance(result.exception, po.PayoutError)
    assert [name for name, _ in calls] == ["publish", "pass", "publish"]


def test_one_pass_at_a_time_on_a_journal(world):
    calls, _, tmp_path = world
    lock = tmp_path / "journal.sqlite.lock"
    with open(lock, "a+") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = run(tmp_path)
        assert busy.exit_code == cli.EXIT_BUSY == 4 and "another pass holds" in busy.output
        assert calls == []
        # A person's execution waits on the same lock; a dry run takes none.
        person = CliRunner().invoke(cli.ledger_app, [
            "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal",
            str(tmp_path / "journal.sqlite"), "--receipts", str(tmp_path / "receipts"), "--execute",
            "--wallet-name", "collector"])
        assert person.exit_code == cli.EXIT_BUSY and calls == []
        dry = CliRunner().invoke(cli.ledger_app, [
            "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal",
            str(tmp_path / "journal.sqlite"), "--receipts", str(tmp_path / "receipts")])
        assert [name for name, _ in calls] == ["pass"] and calls[0][1]["execute"] is False, dry.output
    # Released, the pass runs, and releases it again.
    assert run(tmp_path).exit_code == 0 and run(tmp_path).exit_code == 0


@pytest.fixture
def real_journal(monkeypatch, tmp_path):
    """``pay-auto`` and ``pay --execute`` as they run, down to the real journal the pass writes: only the bucket,
    the chain, the signing service, the watch's proof and the pass itself are stand-ins. The pass, while it runs,
    records the journal it was handed and what another opening of the same journal gets."""
    seen: list = []
    path = tmp_path / "journal.sqlite"

    class Registry:
        ceilings, pay_ceilings, collector_from, present, contract_tasks, retired_tasks = {}, {}, {}, True, (), ()

    class Archives:
        async def refs(self, **kwargs):
            return []

        async def closings(self, tasks, **kwargs):
            return sources.ClosingsRead({})

    async def registry():
        return Registry()

    async def nothing(*args, **kwargs):
        return None

    async def standing(journal, receipts, **kwargs):
        return {"listed": [], "rebuilt": [], "published": 0}

    async def unpublished(receipts, **kwargs):
        return []

    async def run_pass(obligations, *, journal, execute, **kwargs):
        # The journal the command opened, writable, which the pass writes in a transaction.
        with journal._transaction() as db:
            db.execute("SELECT COUNT(*) FROM payout_batches").fetchone()
        # While it runs, no other opening of that journal gets it: not another command's pass (the scanner's
        # included, which goes through the same door), nor a journal opened directly.
        with cli.single_pass(path) as other:
            again = other
        try:
            po.Journal(path).close()
            direct = "opened"
        except po.JournalBusy as exc:
            direct = str(exc)
        seen.append({"journal": journal, "read_only": journal.read_only, "path": journal.path, "other": again,
                     "direct": direct, "execute": execute})
        return {**receipt(batches=[]), "as_of": 1_765_000_000.0, "reported_batch_ids": []}

    monkeypatch.setattr("reliquary.ledger.sources.read_registry_ceilings", registry)
    monkeypatch.setattr("reliquary.ledger.sources.BucketArchives", Archives)
    monkeypatch.setattr(cli, "_subtensor", nothing)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: object())
    monkeypatch.setattr(cli, "_remote_signer", lambda subtensor, **kwargs: object())
    monkeypatch.setattr(cli, "_wallet_signer", lambda subtensor, **kwargs: object())
    monkeypatch.setattr(cli, "standing_announcements", standing)
    monkeypatch.setattr(cli, "unpublished_paid_batches", unpublished)
    monkeypatch.setattr("reliquary.ledger.watch_proof.read", nothing)
    monkeypatch.setattr("reliquary.infrastructure.chain.close_subtensor", nothing)
    monkeypatch.setattr(po, "run_pass", run_pass)
    (tmp_path / "receipts").mkdir()
    return seen, path, tmp_path


@pytest.mark.parametrize("command", ["pay-auto", "pay --execute"])
def test_a_command_takes_the_journals_lock_once_and_hands_the_journal_to_its_pass(real_journal, command):
    # The review's regression: the command locked the journal, then the pass opened it again and found its own
    # command's lock, so that no execution ever ran.
    seen, path, tmp_path = real_journal
    if command == "pay-auto":
        result = run(tmp_path, "--no-publish")
    else:
        result = CliRunner().invoke(cli.ledger_app, [
            "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(path),
            "--receipts", str(tmp_path / "receipts"), "--execute", "--wallet-name", "collector"])
    assert result.exit_code == 0, (result.output, result.exception)
    (pass_,) = seen
    assert isinstance(pass_["journal"], po.Journal) and pass_["execute"] is True
    assert (pass_["read_only"], pass_["path"]) == (False, path)
    # While the pass held it, another pass would have done nothing, and a journal opened directly was refused.
    assert pass_["other"] is None and pass_["direct"] == f"another payer holds {path}"
    # Closed once the command is over: the next one opens it.
    po.Journal(path).close()
    with cli.single_pass(path) as journal:
        assert isinstance(journal, po.Journal) and not journal.read_only
    assert run(tmp_path, "--no-publish").exit_code == 0 and len(seen) == 2


def test_the_journal_stays_locked_while_the_command_publishes_what_its_pass_wrote(real_journal, monkeypatch):
    """The pass's receipts are published under the lock the command took: the journal handed to the pass is the
    command's to close, after the last publication, and the pass does not close it."""
    seen, path, tmp_path = real_journal
    publications: list = []

    def publish_receipts(receipts, bucket, credentials, *, network, say_left=False):
        try:
            po.Journal(path).close()
            publications.append("opened")
        except po.JournalBusy as exc:
            publications.append(str(exc))
        return 0, []

    monkeypatch.setattr(cli, "_publish_credentials", lambda: {"access_key_id": "id", "secret_access_key": "secret"})
    monkeypatch.setattr(cli, "_publishing_answers", lambda bucket, credentials: None)
    monkeypatch.setattr(cli, "_publish_receipts", publish_receipts)
    result = run(tmp_path)
    assert result.exit_code == 0, (result.output, result.exception)
    # Before the pass and after it, while the command publishes, the journal is held.
    assert len(seen) == 1 and publications == [f"another payer holds {path}"] * 2
    # Once the command is over it opens.
    po.Journal(path).close()


def test_a_lock_the_system_refuses_is_a_failure_not_another_pass(real_journal, monkeypatch):
    """Only a lock another process holds is ``JournalBusy`` (exit 4, which the timer counts as done). A lock the
    system cannot take is its own error: the command fails, and says so."""
    seen, path, tmp_path = real_journal
    flock = fcntl.flock

    def refused(file, operation):
        if operation & fcntl.LOCK_EX:
            raise OSError(errno.ENOLCK, "No locks available")
        return flock(file, operation)

    monkeypatch.setattr(po.fcntl, "flock", refused)
    with pytest.raises(OSError) as failure:
        po.Journal(path)
    assert failure.value.errno == errno.ENOLCK and not isinstance(failure.value, po.JournalBusy)
    with pytest.raises(OSError, match="No locks available"):
        with cli.single_pass(path):
            pass  # pragma: no cover - the journal does not open
    result = run(tmp_path, "--no-publish")
    assert result.exit_code not in (0, cli.EXIT_BUSY) and isinstance(result.exception, OSError)
    assert "another pass holds" not in result.output and seen == []
    monkeypatch.setattr(po.fcntl, "flock", flock)
    # Held by another process, it is still another pass.
    with open(f"{path}.lock", "a+") as other:
        flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(po.JournalBusy, match="another payer holds"):
            po.Journal(path)
        assert run(tmp_path, "--no-publish").exit_code == cli.EXIT_BUSY


@pytest.mark.parametrize("stage", ["connect", "pragma", "migrate"])
def test_a_journal_that_fails_to_open_releases_its_lock_before_the_error_goes_up(monkeypatch, tmp_path, stage):
    """An opening that fails after the lock was taken closes what it opened and releases the lock: the next one
    opens, while the error is still referenced."""
    path, opened = tmp_path / "journal.sqlite", []
    connect, migrate = po.sqlite3.connect, po._migrate

    class Connection:
        def __init__(self, *args, **kwargs):
            self.db = connect(*args, **kwargs)
            opened.append(self.db)

        def execute(self, sql, *args):
            if stage == "pragma" and sql.startswith("PRAGMA fullfsync"):
                raise sqlite3.OperationalError("disk I/O error")
            return self.db.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self.db, name)

    def failing_connect(*args, **kwargs):
        if stage == "connect":
            raise sqlite3.OperationalError("unable to open database file")
        return Connection(*args, **kwargs)

    def failing_migrate(db):
        raise sqlite3.OperationalError("database disk image is malformed")

    monkeypatch.setattr(po.sqlite3, "connect", failing_connect)
    if stage == "migrate":
        monkeypatch.setattr(po, "_migrate", failing_migrate)
    with pytest.raises(sqlite3.OperationalError) as failure:
        po.Journal(path)
    monkeypatch.setattr(po.sqlite3, "connect", connect)
    monkeypatch.setattr(po, "_migrate", migrate)
    # The connection it opened is closed, and the lock is free while the error is held here.
    for db in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")
    assert failure.value is not None and len(opened) == (stage != "connect")
    with open(f"{path}.lock", "a+") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(other, fcntl.LOCK_UN)
    journal = po.Journal(path)
    journal.close()


def test_a_dry_run_takes_no_lock_and_reads_a_copy_while_a_pass_holds_the_journal(real_journal):
    seen, path, tmp_path = real_journal
    with cli.single_pass(path) as held:
        assert held is not None
        dry = CliRunner().invoke(cli.ledger_app, [
            "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(path),
            "--receipts", str(tmp_path / "receipts")])
        assert dry.exit_code == 0, (dry.output, dry.exception)
        busy = run(tmp_path, "--no-publish")
        assert busy.exit_code == cli.EXIT_BUSY and "another pass holds" in busy.output
    (pass_,) = seen
    assert (pass_["read_only"], pass_["execute"]) == (True, False)


def test_a_journal_handed_to_the_pass_is_the_one_it_executes_on(tmp_path):
    for journal, execute, path in ((po.Journal(tmp_path / "a.sqlite", read_only=True), True, tmp_path / "a.sqlite"),
                                   (po.Journal(tmp_path / "b.sqlite"), False, tmp_path / "b.sqlite"),
                                   (po.Journal(tmp_path / "c.sqlite"), True, tmp_path / "other.sqlite")):
        try:
            with pytest.raises(ValueError, match="an execution writes the journal it was asked for"):
                asyncio.run(cli.collect_payout(
                    now=0.0, pay_day=date(2026, 12, 6), terms=None, archives="r2", prices="registry", api=None,
                    history_days=1, network="archive", netuid=81, collector_coldkey=COLLECTOR,
                    collector_hotkey=COLLECTOR_HOT, journal_path=path, receipts=tmp_path, batch_size=16,
                    era_period=64, reserve_rao=0, min_transfer_rao=None, assume_collector=[], execute=execute,
                    wallet_name=None, wallet_path=None, wait_seconds=0.0, journal=journal))
        finally:
            journal.close()


def test_the_lock_is_released_when_the_pass_fails(world):
    calls, state, tmp_path = world
    state["error"] = RuntimeError("the node went away")
    assert run(tmp_path).exit_code == 1
    state["error"], state["written"] = None, [0, 0]
    assert run(tmp_path).exit_code == 0


def refusal(code="ExpiredToken", status=400, operation="GetObject") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "the account is named here"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


PUBLISHING_REFUSED = ("pay-auto: the bucket refused the publishing credentials ({}): "
                      "RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID, RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY, "
                      "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN. Temporary credentials expire: issue new ones, for "
                      "the public index and the transfers' receipts alone, and run the pass again. No other "
                      "credentials were tried, "
                      "the bucket's reading ones included")


def test_the_index_is_read_with_the_publishing_credentials_before_anything_is_published_or_sent(world):
    calls, state, tmp_path = world
    assert run(tmp_path, "--bucket", "payouts-public").exit_code == 0
    assert state["index"] == [([], {"bucket": "payouts-public", "access_key_id": "publish-id",
                                    "secret_access_key": "publish-secret"})]
    # A pass that does not publish does not read it here: the pass itself reads what it needs.
    state["index"].clear()
    assert run(tmp_path, "--no-publish").exit_code == 0 and state["index"] == []
    # A pass that found the journal held did nothing, this read included.
    with open(tmp_path / "journal.sqlite.lock", "a+") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(tmp_path).exit_code == cli.EXIT_BUSY and state["index"] == []


@pytest.mark.parametrize("answer, said", [
    (refusal(), "ExpiredToken, HTTP 400, on GetObject"),
    (refusal("AccessDenied", 403), "AccessDenied, HTTP 403, on GetObject"),
    (refusal("", 401), "no code, HTTP 401, on GetObject")])
def test_a_pass_whose_publishing_credentials_the_bucket_refuses_sends_and_publishes_nothing(world, answer, said):
    calls, state, tmp_path = world
    state["index_error"] = answer
    result = run(tmp_path)
    assert result.exit_code == 1 and calls == [] and len(state["index"]) == 1
    # The pass ends on its own exit, not on the bucket's error, whose text can name the account.
    assert isinstance(result.exception, SystemExit)
    assert PUBLISHING_REFUSED.format(said) in plain(result.output)
    assert "the account is named here" not in result.output
    # The journal's lock is released: the next pass, with credentials the bucket takes, runs.
    state["index_error"] = None
    assert run(tmp_path).exit_code == 0 and [name for name, _ in calls] == ["publish", "pass", "publish"]


@pytest.mark.parametrize("error", [RuntimeError("the bucket went away"), refusal("InternalError", 500),
                                   refusal("SlowDown", 503)])
def test_an_index_that_cannot_be_read_before_the_pass_stops_it_as_the_error_it_is(world, error):
    calls, state, tmp_path = world
    state["index_error"] = error
    result = run(tmp_path)
    assert result.exit_code == 1 and result.exception is error and calls == []
    assert "refused" not in result.output


UNREAD_JSON = "it is JSON that is not read here: a whole number too long, or values nested too deep"
NOT_AN_INDEX = ("pay-auto: reliquary/public/payouts/index.json in the bucket the pass publishes to does not read "
                "as the index of published receipts: {}. Nothing was announced, executed or published. A person "
                "reads that object before the pass runs again")


@pytest.mark.parametrize("document, problem", [
    ([], "it is not a JSON object (list)"),
    ({"schema": "another/v1", "receipts": []}, "its schema is 'another/v1', not 'reliquary/payout-receipt-index/v1'"),
    ({"schema": "reliquary/payout-receipt-index/v1", "receipts": [{"key": "elsewhere/x.json"}]},
     "its line 0 names no receipt under reliquary/public/payouts/ ('elsewhere/x.json')"),
    (b"<html>not found</html>", "it is not JSON"),
    (b"\xff\xfe index", "it is not JSON"),
    # Numbers Python's JSON does not read: a whole number of more digits than it converts.
    (b'{"receipts": [], "schema": ' + b"9" * 5000 + b"}", UNREAD_JSON),
    (b"[" * 100_000, UNREAD_JSON),
])
def test_an_index_that_does_not_read_as_one_stops_the_pass_before_it_publishes_or_sends_anything(world, document,
                                                                                               problem):
    calls, state, tmp_path = world
    state["index_doc"] = document
    result = run(tmp_path)
    assert result.exit_code == 1 and calls == [] and len(state["index"]) == 1
    assert isinstance(result.exception, SystemExit)
    assert NOT_AN_INDEX.format(problem) in plain(result.output) and "pay-auto {" not in result.output
    # The journal's lock is released, and an index that reads as one lets the next pass run.
    state["index_error"], state["index_doc"] = None, {"schema": "reliquary/payout-receipt-index/v1", "receipts": [
        {"key": "reliquary/public/payouts/transfers/2026-12-05/payout.json", "as_of": 1.0}]}
    assert run(tmp_path).exit_code == 0 and [name for name, _ in calls] == ["publish", "pass", "publish"]


def test_the_pass_publishes_the_transfers_receipts_alone_and_names_once_what_it_left(world):
    calls, state, tmp_path = world
    state["left"] = ["surplus-2026-12-05-execute.json"]
    result = run(tmp_path)
    assert result.exit_code == 0, result.output
    # Both publications, before the pass and after it, are told the one kind the pass's credentials hold.
    assert cli.PASS_PUBLISHES == ("transfers",) and state["kinds"] == [("transfers",), ("transfers",)]
    said = plain(result.output)
    assert said.count("pay-auto: surplus-2026-12-05-execute.json is a receipt under burns/, which the pass does "
                      "not publish: publish it with `reliquary ledger publish --execute` and credentials that hold "
                      "that folder") == 1
    # What was left is neither published nor held.
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["published"] == 1 and summary["held_receipts"] == []
    # With nothing left, nothing is said of it.
    state["left"], state["written"] = [], [1, 0]
    assert "does not publish" not in plain(run(tmp_path).output)


def test_a_refusal_while_publishing_is_said_whether_before_the_pass_or_after_it(world):
    calls, state, tmp_path = world
    # Before the pass: what an earlier one wrote is not published, and the pass does not run.
    state["publish_error"] = [refusal("ExpiredToken", 400, "PutObject")]
    result = run(tmp_path)
    assert result.exit_code == 1 and [name for name, _ in calls] == ["publish"]
    assert isinstance(result.exception, SystemExit)
    assert PUBLISHING_REFUSED.format("ExpiredToken, HTTP 400, on PutObject") in plain(result.output)
    # After it (the token expired while the pass ran): the pass ran, and no summary line follows.
    calls.clear()
    state["publish_error"] = [None, refusal("ExpiredToken", 400, "PutObject")]
    result = run(tmp_path)
    assert result.exit_code == 1 and [name for name, _ in calls] == ["publish", "pass", "publish"]
    assert isinstance(result.exception, SystemExit)
    assert PUBLISHING_REFUSED.format("ExpiredToken, HTTP 400, on PutObject") in plain(result.output)
    assert "pay-auto {" not in result.output
    # Anything else a publication raises is raised as it is.
    calls.clear()
    state["publish_error"] = [refusal("InternalError", 500, "PutObject")]
    result = run(tmp_path)
    assert result.exit_code == 1 and isinstance(result.exception, ClientError) and "refused" not in result.output


def test_a_refusal_inside_the_pass_names_both_identities_after_publishing_what_the_pass_wrote(world):
    calls, state, tmp_path = world
    state["error"] = refusal("ExpiredToken", 400, "ListObjectsV2")
    result = run(tmp_path)
    assert result.exit_code == 1 and [name for name, _ in calls] == ["publish", "pass", "publish"]
    assert isinstance(result.exception, SystemExit)
    said = plain(result.output)
    assert ("pay-auto: the bucket refused the credentials a request of the pass was signed with (ExpiredToken, "
            "HTTP 400, on ListObjectsV2). The registry and the archives are read with R2_ACCESS_KEY_ID, "
            "R2_SECRET_ACCESS_KEY, R2_SESSION_TOKEN; the index with RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID, "
            "RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY, RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN. Temporary "
            "credentials expire: issue new ones, of the same scope, and run the pass again. No other credentials "
            "were tried") in said
    assert "pay-auto {" not in result.output and "the account is named here" not in result.output
    # A bucket error that is not a refusal is the error it was.
    state["error"] = refusal("InternalError", 500, "ListObjectsV2")
    result = run(tmp_path)
    assert result.exit_code == 1 and result.exception is state["error"] and "refused" not in result.output


def test_the_publishing_identity_carries_its_own_session_token_and_never_the_reading_one(world, monkeypatch):
    calls, state, tmp_path = world
    whole = {"access_key_id": "publish-id", "secret_access_key": "publish-secret", "session_token": "publish-token"}
    monkeypatch.setenv(cli.PUBLISH_TOKEN_VARIABLE, " publish-token\n")
    for name, value in zip(cli.READ_KEY_VARIABLES, ("read-id", "read-secret", "read-token")):
        monkeypatch.setenv(name, value)
    assert run(tmp_path).exit_code == 0
    assert state["index"][0][1] == {"bucket": None, **whole}
    assert calls[1][1]["publish_with"] == whole
    assert [{k: v for k, v in call.items() if k in whole} for name, call in calls if name == "publish"] == [whole] * 2
    # Without its own variable, or with an empty one, it has none: the reading identity's is not taken.
    for empty in (None, "", "  "):
        calls.clear()
        state["index"].clear()
        if empty is None:
            monkeypatch.delenv(cli.PUBLISH_TOKEN_VARIABLE)
        else:
            monkeypatch.setenv(cli.PUBLISH_TOKEN_VARIABLE, empty)
        assert run(tmp_path).exit_code == 0
        assert "session_token" not in state["index"][0][1] and "session_token" not in calls[1][1]["publish_with"]
        assert all("session_token" not in call for name, call in calls if name == "publish")
    # A token alone is not an identity: the key and the secret are still required.
    monkeypatch.setenv(cli.PUBLISH_TOKEN_VARIABLE, "publish-token")
    monkeypatch.delenv(cli.PUBLISH_KEY_VARIABLES[0])
    calls.clear()
    refused = run(tmp_path)
    assert refused.exit_code == 2 and calls == [] and cli.PUBLISH_TOKEN_VARIABLE in plain(refused.output)


@pytest.mark.parametrize("held, missing", [
    (("R2_SESSION_TOKEN",), "R2_SESSION_TOKEN is set without R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY"),
    (("R2_ACCESS_KEY_ID",), "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are set together"),
    (("R2_SECRET_ACCESS_KEY", "R2_SESSION_TOKEN"), "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are set together"),
])
def test_a_part_of_the_reading_identity_ends_the_pass_before_it_reads_its_index_or_runs(world, monkeypatch, held,
                                                                                       missing):
    calls, state, tmp_path = world
    for name in held:
        monkeypatch.setenv(name, "a-value-not-to-print")
    for extra in ((), ("--no-publish",)):
        refused = run(tmp_path, *extra)
        said = plain(refused.output)
        assert refused.exit_code == 2 and calls == [] and state["index"] == []
        assert f"pay-auto reads the registry and the archives with {', '.join(cli.READ_KEY_VARIABLES)}: {missing}" in said
        assert "a-value-not-to-print" not in said
    # With the whole identity, or none, the pass runs.
    for name in cli.READ_KEY_VARIABLES[:2]:
        monkeypatch.setenv(name, "a-value-not-to-print")
    assert run(tmp_path).exit_code == 0
    for name in cli.READ_KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert run(tmp_path).exit_code == 0


def test_publishing_needs_credentials_of_its_own_or_is_left_to_another_command(world, monkeypatch):
    calls, _, tmp_path = world
    monkeypatch.delenv(cli.PUBLISH_KEY_VARIABLES[1])
    # The bucket's reading credentials are not taken in their place.
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "read-id")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "read-secret")
    refused = run(tmp_path)
    assert refused.exit_code == 2 and "--no-publish" in plain(refused.output) and calls == []
    alone = run(tmp_path, "--no-publish")
    assert alone.exit_code == 0 and [name for name, _ in calls] == ["pass"]
    summary = json.loads(alone.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["published"] is None and summary["held_receipts"] is None


@pytest.mark.parametrize("extra, message", [
    (["--max-announce", "-1"], "--max-announce must be"),
    (["--max-announce", "nan"], "--max-announce must be"),
    (["--payer", COLLECTOR], "other than the collector"),
    (["--batch-size", "29"], "--batch-size is from 1 to 28"),
    (["--reserve", "-1"], "--reserve must be"),
])
def test_a_malformed_option_runs_nothing(world, extra, message):
    calls, _, tmp_path = world
    result = run(tmp_path, *extra)
    assert result.exit_code == 2 and message in plain(result.output) and calls == []


def test_the_command_has_no_way_to_confirm_by_hand_pay_at_once_or_use_a_wallet(world):
    _, _, tmp_path = world
    for option in ("--confirm-rao", "--confirm-plan", "--wallet-name", "--payer-delay", "--execute",
                   "--pay-day", "--as-of", "--archives", "--prices", "--assume-collector"):
        result = run(tmp_path, option, "1")
        assert result.exit_code == 2 and "No such option" in plain(result.output), option


def test_ledger_publish_reads_the_chain_before_it_writes_and_says_what_it_holds(monkeypatch, tmp_path):
    asked: list = []

    async def publish(paths, *, execute=False, bucket=None, view=None, **credentials):
        asked.append({"paths": [Path(p).name for p in paths], "execute": execute, "bucket": bucket, "view": view,
                      **credentials})
        if not execute:
            return [{"action": "would_write", "path": "a", "key": "k/a.json"}]
        return [{"action": "written", "path": "a", "key": "k/a.json", "proof": "in_time", "listed_block": 9},
                {"action": "held", "path": "b", "key": "k/b.json", "detail": "announcement 0xab still stands"},
                {"action": "written", "path": "c", "key": "k/c.json", "proof": "late", "listed_block": 700,
                 "detail": "announcement 0xcd was listed late"},
                {"action": "already_published", "path": "d", "key": "k/d.json", "proof": "missing",
                 "detail": "the chain was not read"},
                {"action": "already_published", "path": "e", "key": "k/e.json"},
                {"action": "skipped", "path": "f.json", "detail": "not a receipt"}]

    monkeypatch.setattr("reliquary.ledger.receipts.publish", publish)
    monkeypatch.setattr(cli, "_standing_view", lambda network: ("the chain", network))
    for name in ("b.json", "a.json"):
        (tmp_path / name).write_text("{}")
    result = CliRunner().invoke(cli.ledger_app, ["publish", "--receipts", str(tmp_path), "--execute", "--network",
                                                 "wss://a.node"])
    assert result.exit_code == 0, result.output
    assert asked == [{"paths": ["a.json", "b.json"], "execute": True, "bucket": None,
                      "view": ("the chain", "wss://a.node")}]
    lines = [" ".join(line.split()) for line in result.output.splitlines()]
    # What was held, and each proof that makes nothing executable, is said with its reason.
    assert lines == ["written k/a.json (proof in_time)", "held k/b.json: announcement 0xab still stands",
                     "written k/c.json (proof late): announcement 0xcd was listed late",
                     "already_published k/d.json (proof missing): the chain was not read",
                     "already_published k/e.json", "skipped f.json"]
    # By default the public network's finalized head is read. A dry run reads no chain.
    CliRunner().invoke(cli.ledger_app, ["publish", "--receipts", str(tmp_path), "--execute"])
    dry = CliRunner().invoke(cli.ledger_app, ["publish", "--receipts", str(tmp_path)])
    assert [a["view"] for a in asked[1:]] == [("the chain", "finney"), None] and "dry run" in dry.output


def test_a_publication_reads_the_chain_for_the_payer_and_the_collector_its_receipt_names(monkeypatch):
    opened: list = []
    closed: list = []
    state = {"fails": False}

    class Chain:
        def __init__(self, subtensor, **named):
            opened.append((subtensor, named))

        async def finalized_block(self):
            if state["fails"]:
                raise po.ChainReadError("the node gave no finalized head")
            return 9_000

        async def payer_announcements(self, block):
            return [{"real": COLLECTOR, "call_hash": "0xab", "height": block - 5}]

    async def subtensor(network):
        return f"a node of {network}"

    async def close(node):
        closed.append(node)

    monkeypatch.setattr(cli, "_subtensor", subtensor)
    monkeypatch.setattr(cli, "_payout_chain", Chain)
    monkeypatch.setattr("reliquary.infrastructure.chain.close_subtensor", close)
    view = cli._standing_view("wss://a.node")
    receipt = {"payer": PAYER, "collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT, "netuid": 81}
    # The finalized head, and what that payer holds there.
    assert asyncio.run(view(receipt)) == (9_000, [{"real": COLLECTOR, "call_hash": "0xab", "height": 8_995}])
    assert opened == [("a node of wss://a.node", {"netuid": 81, "collector_coldkey": COLLECTOR,
                                                  "collector_hotkey": COLLECTOR_HOT, "payer": PAYER})]
    assert closed == ["a node of wss://a.node"]
    # A receipt that names no payer or no collector has no chain to read: nothing is opened.
    for nameless in ({"collector_coldkey": COLLECTOR}, {"payer": PAYER}, {"payer": "", "collector_coldkey": COLLECTOR}):
        with pytest.raises(ValueError, match="names no payer or no collector"):
            asyncio.run(view(nameless))
    assert len(opened) == 1
    # A read that fails says so, and the node is closed all the same.
    state["fails"] = True
    with pytest.raises(po.ChainReadError):
        asyncio.run(view(receipt))
    assert closed == ["a node of wss://a.node"] * 2


def test_the_receipts_of_a_folder_are_published_with_the_chain_read_first_and_the_held_ones_named(monkeypatch,
                                                                                                 tmp_path, capsys):
    asked: list = []
    kinds_asked: list = []

    async def publish(paths, *, execute=False, bucket=None, view=None, kinds=None, **credentials):
        asked.append(([Path(p).name for p in paths], execute, bucket, view, credentials))
        kinds_asked.append(kinds)
        return [{"action": "written", "path": str(tmp_path / "a.json")},
                {"action": "held", "path": str(tmp_path / "c.json"), "detail": "it stands"},
                {"action": "already_published", "path": str(tmp_path / "b.json")},
                {"action": "left", "path": str(tmp_path / "e.json"), "kind": "burns"},
                {"action": "held", "path": str(tmp_path / "b2.json"), "detail": "it stands"},
                {"action": "written", "path": str(tmp_path / "d.json")}]

    monkeypatch.setattr("reliquary.ledger.receipts.publish", publish)
    monkeypatch.setattr(cli, "_standing_view", lambda network: ("the chain", network))
    for name in ("b.json", "a.json", "notes.txt"):
        (tmp_path / name).write_text("{}")
    assert cli._publish_receipts(tmp_path, "payouts-public", {"access_key_id": "id"}, network="archive") == (
        2, ["b2.json", "c.json"])
    assert asked == [(["a.json", "b.json"], True, "payouts-public", ("the chain", "archive"), {"access_key_id": "id"})]
    # It is told the one kind the pass publishes; what it leaves is neither written nor held, and is named
    # only when asked.
    assert kinds_asked == [cli.PASS_PUBLISHES]
    assert "e.json" not in capsys.readouterr().err
    assert cli._publish_receipts(tmp_path, "payouts-public", {"access_key_id": "id"}, network="archive",
                                 say_left=True) == (2, ["b2.json", "c.json"])
    assert capsys.readouterr().err.count("pay-auto: e.json is a receipt under burns/, which the pass does not") == 1


def test_the_timers_next_pass_runs_while_a_passs_announcements_can_still_be_listed_in_time():
    import re

    from reliquary.ledger.payout import PUBLICATION_GRACE_BLOCKS

    timer = (Path(__file__).resolve().parents[2] / "docker" / "reliquary-payout.timer").read_text()
    calendars = re.findall(r"^OnCalendar=(.*)$", timer, re.M)
    assert calendars == ["*-*-* 12..23:10:00 UTC"]
    first, last, minute = map(int, re.fullmatch(r"\*-\*-\* (\d\d)\.\.(\d\d):(\d\d):00 UTC", calendars[0]).groups())
    passes = [hour * 3600 + minute * 60 for hour in range(first, last + 1)]
    # Obligations are due at 12:00 UTC: the first pass begins after, and every pass of a day is on that UTC day.
    assert (passes[0], passes[-1], len(passes)) == (12 * 3600 + 10 * 60, 23 * 3600 + 10 * 60, 12)
    # An announcement a pass left with no published receipt is 300 blocks old at most when the next one begins:
    # it has 300 blocks left to publish one and read its proof.
    assert {(b - a) // 12 for a, b in zip(passes, passes[1:])} == {300} and PUBLICATION_GRACE_BLOCKS - 300 == 300
    # The night is the exception (the runbook says so): the next day's first pass comes 3,900 blocks after the
    # last one, too late to execute an announcement the last pass left with no published receipt.
    assert (24 * 3600 - passes[-1] + passes[0]) // 12 == 3_900 > PUBLICATION_GRACE_BLOCKS
    # Not persistent: a pass missed while the machine was down is not run at boot, before 12:10 UTC.
    assert re.findall(r"^Persistent=(.*)$", timer, re.M) == ["false"]


# --- the move of the collector's surplus to the burn account ----------------------------------


BURN = "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y"


def test_the_pass_moves_nothing_to_the_burn_account_unless_told_with_the_owners_figure(world, monkeypatch):
    from reliquary import constants

    calls, state, tmp_path = world
    assert run(tmp_path).exit_code == 0
    assert (calls[1][1]["burn_max_rao"], "burn" in json.loads(
        run(tmp_path).output.strip().splitlines()[-1].removeprefix("pay-auto "))) == (None, False)
    # No account pinned: --burn is refused before anything is read or published.
    calls.clear()
    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", None)
    refused = run(tmp_path, "--burn", "--max-burn", "5")
    assert refused.exit_code != 0 and "pins no burn account" in plain(refused.output) and calls == []
    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", BURN)
    for extra, why in ((("--burn",), "--burn needs --max-burn"), (("--burn", "--max-burn", "0"), "--burn needs"),
                       (("--burn", "--max-burn", "nan"), "--burn needs"), (("--max-burn", "5"), "goes with --burn"),
                       (("--burn", "--max-burn", "5", "--burn-day", "someday"), "--burn-day is a weekday")):
        result = run(tmp_path, *extra)
        assert result.exit_code != 0 and why in plain(result.output), (extra, plain(result.output))
    assert calls == []
    state["receipt"] = receipt(burn={"planned_rao": 4 * 10**9, "left_rao": 10**9, "held": None,
                                     "batch_id": "2026-12-06-burn-01", "surplus_rao": 9 * 10**9})
    result = run(tmp_path, "--burn", "--max-burn", "5.5")
    assert result.exit_code == 0, result.output
    asked = calls[1][1]
    # The owner's Monday unless told otherwise; daily only when named.
    assert (asked["burn_max_rao"], asked["burn_weekday"]) == (5_500_000_000, 0)
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary["burn"] == {"planned_rao": 4 * 10**9, "left_rao": 10**9, "held": None,
                               "batch_id": "2026-12-06-burn-01"}
    for word, weekday in (("Tuesday", 1), ("sunday", 6), ("daily", None)):
        calls.clear()
        assert run(tmp_path, "--burn", "--max-burn", "5.5", "--burn-day", word).exit_code == 0
        assert calls[1][1]["burn_weekday"] == weekday


def test_a_person_explains_signatures_of_the_burn_account_in_the_journal(tmp_path):
    journal_path = tmp_path / "journal.sqlite"
    journal = po.Journal(journal_path)
    journal.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    journal.close()
    missing = CliRunner().invoke(cli.ledger_app, ["burn-allow", "1", "--journal", str(journal_path)])
    assert missing.exit_code != 0
    blank = CliRunner().invoke(cli.ledger_app, ["burn-allow", "1", "--evidence", " ", "--journal", str(journal_path)])
    assert blank.exit_code != 0
    done = CliRunner().invoke(cli.ledger_app, ["burn-allow", "2", "--evidence", "blocks 9700001 and 9700420: two "
                                               "burn_alpha the chain refused", "--journal", str(journal_path)])
    assert done.exit_code == 0, done.output
    journal = po.Journal(journal_path)
    try:
        assert journal.burn_signatures_allowed() == 2
    finally:
        journal.close()


def test_the_pinned_burn_account_is_checked_when_the_release_is_imported():
    from reliquary import constants

    assert constants.payout_burn_setting(None, "5Hot", "5Cold") is None
    assert constants.payout_burn_setting(BURN, "5Hot", "5Cold") == BURN
    for account, why in ((BURN[:-1] + "Z", "valid checksum"), ("not an address", "valid checksum")):
        with pytest.raises(ValueError, match=why):
            constants.payout_burn_setting(account, "5Hot", "5Cold")
    for hotkey, coldkey in ((BURN, "5Cold"), ("5Hot", BURN)):
        with pytest.raises(ValueError, match="an account of its own"):
            constants.payout_burn_setting(BURN, hotkey, coldkey)
    from reliquary import payout_burn_account

    pinned = payout_burn_account.PAYOUT_BURN_COLDKEY
    assert isinstance(pinned, str)
    assert constants.PAYOUT_BURN_COLDKEY == pinned
    assert constants.payout_burn_setting(pinned, constants.PAYOUT_HOTKEY, constants.PAYOUT_COLDKEY) == pinned
