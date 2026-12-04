"""An unattended payout pass: only for a payer whose proxy has a day's delay, through the signing
service, run by a timer that publishes before and after each pass and never runs two at once."""

from __future__ import annotations

import fcntl
from pathlib import Path

import pytest

from reliquary.ledger import payout as po
from tests.unit.test_ledger_payout import (
    DAY_BLOCKS, OWNERS, PAID, PAYER, DelayChain, FakeDelaySigner, _config, _ledger, _pass,
)
from tests.unit.test_ledger_payout import payer_journal  # noqa: F401  (fixture)

from scripts import payout_pass

COLD, HOT = "5ColdCollectorAddressLongEnoughForTheContract1", "5HotCollectorAddressLongEnoughForTheContract1"


# -- the pass ------------------------------------------------------------------------------------------------


def test_an_unattended_pass_announces_its_plan_and_records_it_as_its_own_confirmation(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    first = _pass(obligations, payer_journal, chain, config=config, signer=FakeDelaySigner(),
                  confirm=None, plan=None, unattended=True)
    (batch,) = first["batches"]
    assert first["stopped"] is None and batch["state"] == po.BATCH_ANNOUNCED and first["unattended"] is True
    assert (first["confirmed_rao"], first["confirmed_plan"]) == (first["planned"]["rao"], first["plan_digest"])
    # Nothing moved: the plan stands a day on the chain before a later pass executes it.
    assert chain.stake == 10**12 and first["paid"]["rao"] == 0
    chain.head += DAY_BLOCKS
    paid = _pass(obligations, payer_journal, chain, config=config, signer=FakeDelaySigner(),
                 confirm=None, plan=None, unattended=True)
    assert paid["stopped"] is None and [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    # Hourly runs after it find nothing to do.
    again = _pass(obligations, payer_journal, chain, config=config, signer=FakeDelaySigner(),
                  confirm=None, plan=None, unattended=True)
    assert again["batches"] == [] and again["planned"]["transfers"] == 0


def test_without_unattended_the_same_pass_still_waits_for_a_person(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, payer_journal, chain, config=_config(payer=PAYER, payer_delay=DAY_BLOCKS),
                    signer=FakeDelaySigner(), confirm=None, plan=None)
    assert "--confirm-rao" in receipt["stopped"] and receipt["unattended"] is False and chain.submitted == []


@pytest.mark.parametrize("config, extra", [
    ({}, {}),                                                         # the collector's coldkey signs
    ({"payer": PAYER, "payer_delay": 0}, {}),                         # a payer with no delay pays at once
    ({"payer": PAYER, "payer_delay": DAY_BLOCKS - 1}, {}),            # less than a day
    ({"payer": PAYER, "payer_delay": DAY_BLOCKS}, {"confirm": 1}),    # a confirmation and no person
])
def test_an_unattended_pass_is_refused_without_a_days_delay_or_with_a_confirmation(payer_journal, config, extra):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS, delay=config.get("payer_delay", 0) or 1)
    with pytest.raises(po.PayoutError, match="unattended"):
        _pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain, config=_config(**config),
              signer=FakeDelaySigner(), confirm=extra.get("confirm"), plan=None, unattended=True)
    assert chain.submitted == []


# -- the command ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [
    [],                                                                             # a dry run
    ["--execute", "--payer", PAYER, "--payer-delay", "7200", "--wallet-name", "w"],  # a wallet, not the service
    ["--execute", "--signing-service", "--payer", PAYER, "--payer-delay", "7199"],
    ["--execute", "--signing-service", "--payer", PAYER, "--payer-delay", "7200", "--confirm-rao", "1"],
])
def test_ledger_pay_runs_unattended_only_through_the_service_for_a_days_delay(extra):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    result = CliRunner().invoke(cli.ledger_app, ["pay", "--collector-coldkey", COLD, "--collector-hotkey", HOT,
                                                 "--unattended", *extra])
    # Rich colours and wraps the usage panel when it thinks it has a terminal (GITHUB_ACTIONS does).
    from rich.text import Text

    plain = "".join(Text.from_ansi(result.output).plain.replace("│", " ").split())
    assert result.exit_code == 2 and "--unattended" in plain


# -- the timer's runner --------------------------------------------------------------------------------------


def _env(tmp_path, **changes):
    env = {"PAYOUT_STATE_DIR": str(tmp_path), "PAYOUT_COLLECTOR_COLDKEY": COLD,
           "PAYOUT_COLLECTOR_HOTKEY": HOT, "PAYOUT_PAYER": PAYER, "RELIQUARY_LEDGER_CMD": "reliquary --x"}
    env.update(changes)
    return {k: v for k, v in env.items() if v is not None}


class Calls:
    def __init__(self, codes=None):
        self.codes, self.seen = dict(codes or {}), []

    def __call__(self, argv):
        verb = argv[argv.index("ledger") + 1]
        self.seen.append(argv)
        return self.codes.get((verb, sum(1 for a in self.seen if a[a.index("ledger") + 1] == verb)), 0)


def test_the_runner_publishes_pays_unattended_then_publishes(tmp_path):
    calls = Calls()
    assert payout_pass.run(_env(tmp_path), call=calls) == 0
    verbs = [argv[argv.index("ledger") + 1] for argv in calls.seen]
    assert verbs == ["publish", "pay", "publish"]
    pay = calls.seen[1]
    assert pay[:2] == ["reliquary", "--x"]
    for flag in ("--execute", "--unattended", "--signing-service"):
        assert flag in pay
    assert pay[pay.index("--payer-delay") + 1] == "7200" and pay[pay.index("--payer") + 1] == PAYER
    assert not any(a.startswith("--confirm") or a == "--wallet-name" for a in pay)
    assert pay[pay.index("--journal") + 1] == str(tmp_path / "payout.sqlite")
    assert calls.seen[0][-2:] == ["--receipts", str(tmp_path / "receipts")] and "--execute" in calls.seen[0]


def test_a_stopped_pass_is_still_published_and_reported(tmp_path):
    calls = Calls({("pay", 1): 3})
    assert payout_pass.run(_env(tmp_path), call=calls) == 3
    assert [a[a.index("ledger") + 1] for a in calls.seen] == ["publish", "pay", "publish"]


def test_no_pass_runs_while_earlier_receipts_are_unpublished(tmp_path):
    calls = Calls({("publish", 1): 1})
    assert payout_pass.run(_env(tmp_path), call=calls) == 1
    assert [a[a.index("ledger") + 1] for a in calls.seen] == ["publish"]


def test_a_failed_publication_after_the_pass_fails_the_run(tmp_path):
    assert payout_pass.run(_env(tmp_path), call=Calls({("publish", 2): 1})) == 1


def test_two_runs_never_overlap(tmp_path):
    (tmp_path / "receipts").mkdir()
    with open(tmp_path / "pass.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls = Calls()
        assert payout_pass.run(_env(tmp_path), call=calls) == 0
        assert calls.seen == []


@pytest.mark.parametrize("changes", [
    {"PAYOUT_PAYER": None}, {"PAYOUT_STATE_DIR": ""}, {"PAYOUT_PAYER_DELAY": "7199"}, {"PAYOUT_PAYER_DELAY": "x"},
])
def test_the_runner_refuses_missing_settings_or_less_than_a_days_delay(tmp_path, changes):
    with pytest.raises(SystemExit) as stopped:
        payout_pass.run(_env(tmp_path, **changes), call=Calls())
    assert stopped.value.code == payout_pass.EXIT_SETTINGS


def test_the_timer_starts_the_runner_every_hour_and_catches_up():
    root = Path(__file__).resolve().parents[2] / "docker"
    timer = (root / "payout-pass.timer").read_text()
    service = (root / "payout-pass.service").read_text()
    assert "OnCalendar=*-*-* *:05:00 UTC" in timer and "Persistent=true" in timer
    assert "Type=oneshot" in service and "scripts/payout_pass.py" in service
    assert "EnvironmentFile=/etc/reliquary/payout-pass.env" in service
