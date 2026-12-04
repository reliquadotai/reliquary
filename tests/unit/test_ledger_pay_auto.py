"""The daily pass with no person: one at a time, confirmed by its ceiling, published before and after."""

from __future__ import annotations

import fcntl
import json
import re
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from reliquary.ledger import cli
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
    state = {"receipt": receipt(), "error": None, "written": [1, 0]}

    async def collect_payout(**kwargs):
        calls.append(("pass", kwargs))
        if state["error"] is not None:
            raise state["error"]
        return state["receipt"], tmp_path / "receipts" / "pass.json"

    async def publish(paths, *, execute=False, bucket=None, **credentials):
        calls.append(("publish", {"paths": [Path(p).name for p in paths], "execute": execute, "bucket": bucket,
                                  **credentials}))
        written = state["written"].pop(0) if state["written"] else 0
        return [{"action": "written", "path": "x"}] * written + [{"action": "already_published"}]

    monkeypatch.setattr(cli, "collect_payout", collect_payout)
    monkeypatch.setattr("reliquary.ledger.receipts.publish", publish)
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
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
    assert (asked["terms"].lag_days, asked["terms"].pay_at_seconds, asked["terms"].hold_seconds) == (2, 12 * 3600, 0.0)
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
    # The pass reads the published index where it publishes, with the key that writes it.
    assert asked["bucket"] is None
    assert asked["publish_with"] == {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    summary = json.loads(result.output.strip().splitlines()[-1].removeprefix("pay-auto "))
    assert summary == {"pass_day": "2026-12-06", "stopped": None, "confirmed_by": "rule", "planned_rao": 12 * 10**9,
                       "plan_digest": "0123456789abcdef", "paid_rao": 0, "batches": {"announced": 1},
                       "executed_elsewhere": [], "published": 1, "announcements_rebuilt": [],
                       "receipt": str(tmp_path / "receipts" / "pass.json")}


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


def test_the_lock_is_released_when_the_pass_fails(world):
    calls, state, tmp_path = world
    state["error"] = RuntimeError("the node went away")
    assert run(tmp_path).exit_code == 1
    state["error"], state["written"] = None, [0, 0]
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
    assert json.loads(alone.output.strip().splitlines()[-1].removeprefix("pay-auto "))["published"] is None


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
