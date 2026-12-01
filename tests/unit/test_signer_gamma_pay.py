"""Contract of the signer's scheduled gamma payments: pinned, bounded, never paid twice."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient

from reliquary.signer.backend import ChainResult, GammaChainState
from reliquary.signer.gamma_pay import (
    DAY_BLOCKS,
    ERA_PERIOD,
    FIRST_PASS_DELAY_SECONDS,
    FOLLOW_UP_SECONDS,
    GAMMA_RAO,
    GammaPayConfig,
    GammaPayer,
    _cli,
    format_gamma,
    gamma_pay_config_from_env,
    parse_gamma,
    plan_payment,
    resolve_open_payment,
)
from reliquary.signer.journal import JournalConflict, SignerJournal
from reliquary.signer.service import SignerPolicy, create_signer_app


HOTKEY = "5FakeSignerHotkeyAddressLongEnoughForContract"
SERVICE = "5GammaServiceHotkeyAddressUsedByTheseTestsXXXX1"
OTHER_SERVICE = "5AnotherServiceHotkeyAddressUsedByTheseTestsX2"
URL = "https://provider.example/api/gamma/service.json"
PREFIX = "RELIQUARY_SIGNER_GAMMA_PAY_"


def gamma(amount: str) -> int:
    return parse_gamma(amount, "amount")


def config(**changes) -> GammaPayConfig:
    values = dict(
        mode="live",
        netuid=51,
        service=SERVICE,
        service_url=URL,
        max_per_day_rao=gamma("300"),
        max_per_spend_rao=gamma("200"),
        min_spend_rao=gamma("1"),
        keep_rao=0,
        interval_seconds=3600.0,
    )
    values.update(changes)
    return GammaPayConfig(**values)


@dataclass
class FakeChain:
    """One deposit and one service. ``behaviour`` says what the next spend does."""

    hotkey_address: str = HOTKEY
    block: int = 1_000_000
    balance: int | None = 500 * GAMMA_RAO
    cap: int | None = None
    spent: int = 0
    url: str | None = URL
    # land: included. lost: answer lost, never lands. late: answer lost, lands later.
    # unsigned: fails before signing. silent: answers without reporting a signature.
    behaviour: str = "land"
    spend_calls: list = field(default_factory=list)
    state_calls: int = 0
    pending: list = field(default_factory=list)

    async def gamma_state(self, *, netuid: int, service: str) -> GammaChainState:
        self.state_calls += 1
        return GammaChainState(
            block_number=self.block,
            block_hash="0x" + "11" * 32,
            service_url=self.url,
            balance_rao=self.balance,
            daily_spend_cap_rao=self.cap,
            spent_rao=self.spent,
        )

    async def gamma_spend(
        self, *, netuid, service, amount_rao, era_period, era_current, on_signed
    ) -> ChainResult:
        self.spend_calls.append(
            dict(netuid=netuid, service=service, amount_rao=amount_rao,
                 era_period=era_period, era_current=era_current)
        )
        if self.behaviour == "unsigned":
            raise ConnectionError("node unreachable")
        if self.behaviour == "silent":
            return ChainResult(accepted=True, message="included")
        on_signed("0x" + "ab" * 32)
        if self.behaviour == "land":
            self.apply(amount_rao)
            return ChainResult(accepted=True, message="included")
        if self.behaviour == "late":
            self.pending.append(amount_rao)
        raise TimeoutError("inclusion response lost")

    def apply(self, amount_rao: int) -> None:
        self.balance -= amount_rao
        self.spent += amount_rao


@pytest.fixture
def journal(tmp_path):
    journal = SignerJournal(str(tmp_path / "journal" / "signer.sqlite3"))
    yield journal
    journal.close()


def payer(chain: FakeChain, journal: SignerJournal, **changes) -> GammaPayer:
    return GammaPayer(
        config=config(**changes), backend=chain, journal=journal, chain_lock=asyncio.Lock()
    )


def states(journal: SignerJournal) -> list[tuple[str, str | None]]:
    return [(p.state, p.detail) for p in reversed(journal.gamma_recent_payments(20))]


# --- configuration ----------------------------------------------------------------------------


def live_env(**changes) -> dict[str, str]:
    env = {
        PREFIX + "MODE": "live",
        PREFIX + "NETUID": "51",
        PREFIX + "SERVICE": SERVICE,
        PREFIX + "SERVICE_URL": URL,
        PREFIX + "MAX_PER_DAY": "600",
    }
    env.update({PREFIX + key: value for key, value in changes.items()})
    return env


def test_payments_are_disabled_unless_the_environment_enables_them():
    assert gamma_pay_config_from_env({}) is None
    assert gamma_pay_config_from_env({PREFIX + "MODE": "disabled"}) is None
    # Disabled wins over the rest: nothing else is even read.
    assert gamma_pay_config_from_env({PREFIX + "MODE": "", PREFIX + "NETUID": "x"}) is None

    loaded = gamma_pay_config_from_env(live_env())
    assert loaded == GammaPayConfig(
        mode="live", netuid=51, service=SERVICE, service_url=URL,
        max_per_day_rao=gamma("600"), max_per_spend_rao=gamma("600"),
        min_spend_rao=gamma("1"), keep_rao=0, interval_seconds=3600.0,
    )
    assert gamma_pay_config_from_env(live_env(MODE="observe")).mode == "observe"
    assert loaded.public()["max_per_day_gamma"] == "600.000000000"


@pytest.mark.parametrize(
    "changes",
    [
        {"MODE": "on"},
        {"NETUID": ""},
        {"NETUID": "70000"},
        {"NETUID": "-1"},
        {"SERVICE": ""},
        {"SERVICE": "not-an-address"},
        {"SERVICE_URL": ""},
        {"SERVICE_URL": "ftp://provider.example/service.json"},
        {"SERVICE_URL": "https://provider.example/a b"},
        {"MAX_PER_DAY": ""},
        {"MAX_PER_DAY": "-5"},
        {"MAX_PER_DAY": "1e3"},
        {"MAX_PER_DAY": "1.0000000001"},
        {"MIN_SPEND": "0.05"},
        {"MAX_PER_SPEND": "700"},
        {"MAX_PER_SPEND": "0.5"},
        {"KEEP": "abc"},
        {"INTERVAL_SECONDS": "5"},
        {"INTERVAL_SECONDS": "hourly"},
    ],
)
def test_a_malformed_payment_configuration_stops_the_signer(changes):
    with pytest.raises(RuntimeError):
        gamma_pay_config_from_env(live_env(**changes))


def test_amounts_are_exact_gamma_rao():
    assert gamma("408.834300821") == 408_834_300_821
    assert gamma("0.1") == GAMMA_RAO // 10
    assert format_gamma(408_834_300_821) == "408.834300821"
    assert format_gamma(5) == "0.000000005"
    for bad in ("", "abc", "-1", "1e3", "1.0000000001", "1,5", " ", "0x10"):
        with pytest.raises(RuntimeError):
            parse_gamma(bad, "amount")


# --- the plan ---------------------------------------------------------------------------------


def chain_state(**changes) -> GammaChainState:
    values = dict(
        block_number=1_000_000, block_hash="0x" + "11" * 32, service_url=URL,
        balance_rao=gamma("500"), daily_spend_cap_rao=None, spent_rao=0,
    )
    values.update(changes)
    return GammaChainState(**values)


def test_the_plan_takes_the_smallest_of_every_limit():
    assert plan_payment(config(), chain_state(), 0).amount_rao == gamma("200")
    assert plan_payment(config(), chain_state(), gamma("150")).amount_rao == gamma("150")
    assert plan_payment(config(), chain_state(balance_rao=gamma("40")), 0).amount_rao == gamma("40")
    kept = plan_payment(config(keep_rao=gamma("10")), chain_state(balance_rao=gamma("40")), 0)
    assert kept.amount_rao == gamma("30")
    capped = plan_payment(config(), chain_state(daily_spend_cap_rao=gamma("50")), 0)
    assert capped.amount_rao == gamma("50")


@pytest.mark.parametrize(
    ("state", "used", "reason"),
    [
        (chain_state(service_url=None), 0, "service_not_registered"),
        (chain_state(service_url=URL + "?v=2"), 0, "service_url_mismatch"),
        (chain_state(balance_rao=None), 0, "no_deposit"),
        (chain_state(balance_rao=gamma("0.5")), 0, "deposit_below_minimum"),
        (chain_state(), gamma("299.5"), "daily_ceiling_reached"),
        (chain_state(), gamma("300"), "daily_ceiling_reached"),
        (chain_state(daily_spend_cap_rao=0), 0, "daily_ceiling_reached"),
        (chain_state(daily_spend_cap_rao=gamma("50")), gamma("50"), "daily_ceiling_reached"),
    ],
)
def test_the_plan_pays_nothing_when_a_condition_fails(state, used, reason):
    plan = plan_payment(config(), state, used)
    assert (plan.amount_rao, plan.reason) == (None, reason)


# --- passes -----------------------------------------------------------------------------------


async def test_a_live_pass_pays_once_and_settles_from_the_counter(journal):
    chain = FakeChain()
    runner = payer(chain, journal)

    assert await runner.run_once() == "submitted"
    assert chain.spend_calls == [
        dict(netuid=51, service=SERVICE, amount_rao=gamma("200"),
             era_period=ERA_PERIOD, era_current=1_000_000)
    ]
    opened = journal.gamma_open_payment()
    assert (opened.state, opened.amount_rao, opened.spent_before_rao) == (
        "submitting", gamma("200"), 0,
    )
    assert opened.expires_block == 1_000_000 + ERA_PERIOD
    assert opened.extrinsic_hash == "0x" + "ab" * 32

    # The counter confirms it; what is left of the day's ceiling is paid in the same pass.
    chain.block += 5
    assert await runner.run_once() == "submitted"
    assert chain.spend_calls[-1]["amount_rao"] == gamma("100")
    chain.block += 5
    assert await runner.run_once() == "daily_ceiling_reached"
    assert states(journal) == [("finalized", "counter_confirmed")] * 2
    assert chain.spent == gamma("300") and len(chain.spend_calls) == 2

    # The ceiling is a window of blocks: it reopens a day after the last block the first
    # payment could have landed in, and not before.
    chain.block = 1_000_000 + DAY_BLOCKS + ERA_PERIOD - 1
    assert await runner.run_once() == "daily_ceiling_reached"
    chain.block = 1_000_000 + DAY_BLOCKS + ERA_PERIOD
    assert await runner.run_once() == "submitted"
    assert chain.spend_calls[-1]["amount_rao"] == gamma("200")
    assert runner.status()["last_pass"]["outcome"] == "submitted"


async def test_a_spend_holds_the_lock_of_every_chain_write_and_reads_do_not(journal):
    lock = asyncio.Lock()
    seen: dict[str, bool] = {}

    class Watching(FakeChain):
        async def gamma_state(self, **kwargs):
            seen["read"] = lock.locked()
            return await super().gamma_state(**kwargs)

        async def gamma_spend(self, **kwargs):
            seen["spend"] = lock.locked()
            return await super().gamma_spend(**kwargs)

    runner = GammaPayer(config=config(), backend=Watching(), journal=journal, chain_lock=lock)
    assert await runner.run_once() == "submitted"
    assert seen == {"read": False, "spend": True}
    assert not lock.locked()


async def test_an_unknown_outcome_blocks_every_payment_until_the_chain_decides(journal):
    chain = FakeChain(behaviour="lost")
    runner = payer(chain, journal)
    assert await runner.run_once() == "submitted_outcome_unknown"
    expires = journal.gamma_open_payment().expires_block

    chain.behaviour = "land"
    for block in (1_000_001, expires - 1, expires):
        chain.block = block
        assert await runner.run_once() == "waiting_for_open_payment"
    assert len(chain.spend_calls) == 1

    # Past its era in finalized blocks with the counter unmoved: it never landed. The pass
    # that learns it pays nothing, so a chain that keeps refusing is retried once an interval.
    chain.block = expires + 1
    assert await runner.run_once() == "previous_payment_not_included"
    assert len(chain.spend_calls) == 1 and journal.gamma_open_payment() is None
    assert states(journal) == [("failed", "expired_without_inclusion")]
    assert await runner.run_once() == "submitted"
    assert len(chain.spend_calls) == 2
    # The failed payment does not use the day's ceiling.
    assert chain.spend_calls[-1]["amount_rao"] == gamma("200")
    assert chain.spent == gamma("200")


async def test_a_payment_that_landed_after_a_lost_answer_is_not_paid_again(journal):
    chain = FakeChain(behaviour="late")
    runner = payer(chain, journal, max_per_day_rao=gamma("200"))
    assert await runner.run_once() == "submitted_outcome_unknown"
    assert chain.spent == 0

    chain.apply(chain.pending.pop())  # the block that held it is finalized
    chain.behaviour = "land"
    chain.block += 3
    assert await runner.run_once() == "daily_ceiling_reached"
    assert states(journal) == [("finalized", "counter_confirmed")]
    assert len(chain.spend_calls) == 1 and chain.spent == gamma("200")


async def test_a_partial_counter_move_waits_for_an_operator(journal, monkeypatch, capsys, tmp_path):
    chain = FakeChain(behaviour="lost")
    runner = payer(chain, journal)
    assert await runner.run_once() == "submitted_outcome_unknown"

    chain.spent += gamma("50")  # somebody else spent with this hotkey meanwhile
    chain.block = journal.gamma_open_payment().expires_block + 1
    chain.behaviour = "land"
    assert await runner.run_once() == "review_required"
    reads = chain.state_calls
    for _ in range(3):
        assert await runner.run_once() == "review_required"
    assert chain.state_calls == reads and len(chain.spend_calls) == 1
    assert states(journal) == [("review", f"partial_counter_delta_rao={gamma('50')}")]

    # Only a local operator command settles it, and only that payment.
    monkeypatch.setenv("RELIQUARY_SIGNER_JOURNAL", str(tmp_path / "journal" / "signer.sqlite3"))
    assert _cli(["resolve", "--payment", "7", "--as", "failed", "--note", "x"]) == 2
    assert _cli(["resolve", "--payment", "1", "--as", "failed", "--note", "checked the chain"]) == 0
    printed = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert printed["recent_payments"][0]["detail"] == "operator:checked the chain"
    assert await runner.run_once() == "submitted"
    assert len(chain.spend_calls) == 2


async def test_a_counter_that_goes_back_needs_review(journal):
    chain = FakeChain(behaviour="lost", spent=gamma("10"))
    runner = payer(chain, journal)
    assert await runner.run_once() == "submitted_outcome_unknown"
    chain.spent = 0
    assert await runner.run_once() == "review_required"
    assert states(journal) == [("review", "spent_counter_went_back")]


async def test_a_crash_before_signing_leaves_nothing_to_wait_for(journal):
    journal.gamma_prepare(
        netuid=51, service=SERVICE, amount_rao=gamma("200"), spent_before_rao=0,
        block_number=999_990,
    )
    chain = FakeChain()
    assert await payer(chain, journal).run_once() == "submitted"
    assert states(journal)[0] == ("failed", "never_signed")
    assert len(chain.spend_calls) == 1


async def test_a_failure_before_signing_is_definite(journal):
    chain = FakeChain(behaviour="unsigned")
    runner = payer(chain, journal)
    assert await runner.run_once() == "signing_failed"
    assert journal.gamma_open_payment() is None
    assert states(journal) == [("failed", "not_signed:ConnectionError")]
    chain.behaviour = "land"
    assert await runner.run_once() == "submitted"
    # A payment that was never signed does not use the day's ceiling.
    assert chain.spend_calls[-1]["amount_rao"] == gamma("200")


async def test_a_backend_that_reports_no_signature_is_not_trusted(journal):
    chain = FakeChain(behaviour="silent")
    runner = payer(chain, journal)
    assert await runner.run_once() == "review_required"
    assert states(journal) == [("review", "backend_returned_without_signature")]
    assert await runner.run_once() == "review_required"
    assert len(chain.spend_calls) == 1


async def test_observe_mode_reads_and_never_signs(journal):
    chain = FakeChain()
    runner = payer(chain, journal, mode="observe")
    assert await runner.run_once() == "observed"
    assert chain.spend_calls == [] and journal.gamma_recent_payments() == []
    assert runner.status()["last_pass"]["finalized_block"] == 1_000_000


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"url": None}, "service_not_registered"),
        ({"url": "https://attacker.example/service.json"}, "service_url_mismatch"),
        ({"balance": None}, "no_deposit"),
        ({"cap": 0}, "daily_ceiling_reached"),
    ],
)
async def test_nothing_is_signed_when_the_chain_does_not_match_the_pin(journal, changes, reason):
    chain = FakeChain(**changes)
    assert await payer(chain, journal).run_once() == reason
    assert chain.spend_calls == [] and journal.gamma_recent_payments() == []


async def test_the_chain_cap_lowers_the_ceiling(journal):
    chain = FakeChain(cap=gamma("50"))
    runner = payer(chain, journal)
    assert await runner.run_once() == "submitted"
    assert chain.spend_calls[-1]["amount_rao"] == gamma("50")
    chain.block += 5
    assert await runner.run_once() == "daily_ceiling_reached"


async def test_the_pinned_service_cannot_change_under_an_open_payment(journal):
    chain = FakeChain(behaviour="lost")
    assert await payer(chain, journal).run_once() == "submitted_outcome_unknown"
    reads = chain.state_calls

    moved = payer(chain, journal, service=OTHER_SERVICE)
    assert await moved.run_once() == "review_required"
    assert chain.state_calls == reads and len(chain.spend_calls) == 1
    assert states(journal) == [("review", "service_changed_while_open")]


async def test_a_read_failure_starts_no_payment(journal):
    chain = FakeChain()

    async def unreachable(**_kwargs):
        raise ConnectionError("node unreachable")

    chain.gamma_state = unreachable
    runner = payer(chain, journal)
    with pytest.raises(ConnectionError):
        await runner.run_once()
    assert chain.spend_calls == [] and journal.gamma_recent_payments() == []
    assert runner.status()["last_pass"]["outcome"] == "error"


def test_the_signer_cannot_pay_itself(journal):
    with pytest.raises(RuntimeError, match="own hotkey"):
        payer(FakeChain(hotkey_address=SERVICE), journal)


async def test_the_loop_looks_again_soon_after_a_submission(journal):
    chain = FakeChain()
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)
        if len(delays) == 4:
            raise asyncio.CancelledError

    runner = GammaPayer(
        config=config(max_per_day_rao=gamma("200")), backend=chain, journal=journal,
        chain_lock=asyncio.Lock(), sleep=sleep,
    )
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever()
    # First pass after a short start delay, a follow-up after the submission, then the interval.
    assert delays == [FIRST_PASS_DELAY_SECONDS, FOLLOW_UP_SECONDS, 3600.0, 3600.0]
    assert len(chain.spend_calls) == 1


async def test_the_loop_survives_a_failed_pass(journal):
    chain = FakeChain()
    calls = 0

    async def flaky(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("node unreachable")
        return await FakeChain.gamma_state(chain, **kwargs)

    chain.gamma_state = flaky
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)
        if len(delays) == 3:
            raise asyncio.CancelledError

    runner = GammaPayer(
        config=config(), backend=chain, journal=journal, chain_lock=asyncio.Lock(), sleep=sleep,
    )
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever()
    assert delays == [FIRST_PASS_DELAY_SECONDS, 3600.0, FOLLOW_UP_SECONDS]
    assert len(chain.spend_calls) == 1


# --- journal ----------------------------------------------------------------------------------


def test_only_one_payment_can_be_open_and_it_survives_a_restart(tmp_path):
    path = str(tmp_path / "journal.sqlite3")
    first = SignerJournal(path)
    prepared = first.gamma_prepare(
        netuid=51, service=SERVICE, amount_rao=gamma("10"), spent_before_rao=0, block_number=100,
    )
    with pytest.raises(JournalConflict):
        first.gamma_prepare(
            netuid=51, service=SERVICE, amount_rao=gamma("10"), spent_before_rao=0,
            block_number=101,
        )
    first.gamma_mark_submitting(prepared, extrinsic_hash="0x" + "cd" * 32, expires_block=164)
    with pytest.raises(JournalConflict):
        first.gamma_mark_submitting(prepared, extrinsic_hash="0x" + "cd" * 32, expires_block=164)
    first.close()

    second = SignerJournal(path)
    reopened = second.gamma_open_payment()
    assert (reopened.payment_id, reopened.state, reopened.expires_block) == (prepared, "submitting", 164)
    assert second.gamma_window_used_rao(after_block=99) == gamma("10")
    assert second.gamma_window_used_rao(after_block=100) == 0
    second.gamma_resolve(prepared, state="failed", detail="expired_without_inclusion")
    assert second.gamma_window_used_rao(after_block=0) == 0
    with pytest.raises(JournalConflict):
        second.gamma_resolve(prepared, state="finalized", detail="late")
    second.gamma_prepare(
        netuid=51, service=SERVICE, amount_rao=gamma("10"), spent_before_rao=0, block_number=200,
    )
    second.close()


def test_an_operator_command_does_not_fail_operations_in_progress(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "journal.sqlite3")
    running = SignerJournal(path)
    running.reserve(operation_id="a" * 64, kind="checkpoint-sign", payload_digest="a" * 64)
    monkeypatch.setenv("RELIQUARY_SIGNER_JOURNAL", path)
    assert _cli(["status"]) == 0
    assert json.loads(capsys.readouterr().out) == {"recent_payments": []}
    running.complete("a" * 64, {"ok": True})  # still pending for the running signer
    running.close()


def test_settling_follows_the_counter_and_the_era():
    journal_row = dict(
        payment_id=1, netuid=51, service=SERVICE, amount_rao=gamma("10"), spent_before_rao=gamma("5"),
        block_number=100, extrinsic_hash="0x" + "ab" * 32, expires_block=164, detail=None,
        created_at=0.0, updated_at=0.0,
    )
    from reliquary.signer.journal import GammaPayment

    submitting = GammaPayment(state="submitting", **journal_row)
    assert resolve_open_payment(submitting, chain_state(block_number=164, spent_rao=gamma("5"))) is None
    assert resolve_open_payment(submitting, chain_state(block_number=120, spent_rao=gamma("15"))) == (
        "finalized", "counter_confirmed",
    )
    assert resolve_open_payment(submitting, chain_state(block_number=120, spent_rao=gamma("17"))) == (
        "finalized", f"counter_confirmed;other_spends_rao={gamma('2')}",
    )
    assert resolve_open_payment(submitting, chain_state(block_number=165, spent_rao=gamma("5"))) == (
        "failed", "expired_without_inclusion",
    )
    # Before the era has passed, a partial move is not a verdict yet.
    assert resolve_open_payment(submitting, chain_state(block_number=120, spent_rao=gamma("8"))) is None
    prepared = GammaPayment(state="prepared", **{**journal_row, "expires_block": None})
    assert resolve_open_payment(prepared, chain_state()) == ("failed", "never_signed")


# --- the API ----------------------------------------------------------------------------------


def app_client(tmp_path, gamma_pay):
    journal = SignerJournal(str(tmp_path / "journal" / "signer.sqlite3"))
    app = create_signer_app(
        policy=SignerPolicy(network="finney", netuid=81, repo_id="org/repo"),
        backend=FakeChain(),
        journal=journal,
        gamma_pay=gamma_pay,
    )
    return app, journal


def test_no_route_starts_or_shapes_a_payment(tmp_path):
    app, journal = app_client(tmp_path, config(mode="observe"))
    with TestClient(app) as client:
        status = client.get("/v1/gamma/pay/status").json()
        assert status["config"]["mode"] == "observe"
        assert status["config"]["service"] == SERVICE
        assert status["open_payment"] is None and status["recent_payments"] == []
        for path in ("/v1/gamma/pay", "/v1/gamma/pay/spend", "/v1/gamma/spend", "/v1/gamma/pay/status"):
            assert client.post(path, json={"amount": "1"}).status_code in (404, 405)
        assert client.delete("/v1/gamma/pay/status").status_code == 405
    journal.close()


def test_the_status_route_says_when_payments_are_disabled(tmp_path):
    app, journal = app_client(tmp_path, None)
    with TestClient(app) as client:
        assert client.get("/v1/gamma/pay/status").json() == {"config": {"mode": "disabled"}}
    assert app.state.gamma_payer is None
    journal.close()


# --- the wallet-owning backend ----------------------------------------------------------------


class FakeScale:
    def __init__(self, value):
        self.value = value


class FakeReceipt:
    def __init__(self, success: bool, error=None):
        self._success, self._error = success, error

    @property
    async def is_success(self):
        return self._success

    @property
    async def error_message(self):
        return self._error


class FakeSubstrate:
    def __init__(self):
        self.events: list = []
        self.storage = {
            "GammaDeposits": {"coldkey": "5Cold", "balance": 432_599_050_926, "daily_spend_cap": None},
            "GammaSpent": 0,
            "Services": {"url": URL},
        }
        self.receipt = FakeReceipt(True)
        self.submit_error: Exception | None = None

    async def get_chain_finalised_head(self):
        return "0x" + "22" * 32

    async def get_block_number(self, block_hash):
        assert block_hash == "0x" + "22" * 32
        return 9_625_814

    async def query(self, module, name, params, block_hash=None):
        self.events.append(("query", module, name, tuple(params), block_hash))
        return FakeScale(self.storage[name])

    async def compose_call(self, call_module, call_function, call_params):
        self.events.append(("compose", call_module, call_function, dict(call_params)))
        return "call"

    async def create_signed_extrinsic(self, call, keypair, era):
        self.events.append(("sign", call, keypair.ss58_address, dict(era)))

        class Extrinsic:
            extrinsic_hash = bytes.fromhex("ef" * 32)

        return Extrinsic()

    async def submit_extrinsic(self, extrinsic, wait_for_inclusion, wait_for_finalization):
        self.events.append(("submit", wait_for_inclusion, wait_for_finalization))
        if self.submit_error is not None:
            raise self.submit_error
        return self.receipt


@pytest.fixture
def wallet_backend(tmp_path, monkeypatch):
    import bittensor as bt

    from reliquary.signer.backend import BittensorSignerBackend

    wallet = bt.Wallet(name="validator", hotkey="test", path=str(tmp_path))
    wallet.create_new_hotkey(n_words=12, use_password=False, overwrite=True, suppress=True)
    backend = BittensorSignerBackend(
        wallet_name="validator", hotkey_name="test", wallet_path=str(tmp_path),
        network="finney", expected_hotkey=wallet.hotkey.ss58_address,
    )
    substrate = FakeSubstrate()

    class FakeSubtensor:
        async def close(self):
            substrate.events.append(("close",))

    FakeSubtensor.substrate = substrate

    async def subtensor():
        return FakeSubtensor()

    monkeypatch.setattr(backend, "_subtensor", subtensor)
    return backend, substrate


async def test_the_backend_reads_everything_at_one_finalized_block(wallet_backend):
    backend, substrate = wallet_backend
    state = await backend.gamma_state(netuid=51, service=SERVICE)
    assert state == GammaChainState(
        block_number=9_625_814, block_hash="0x" + "22" * 32, service_url=URL,
        balance_rao=432_599_050_926, daily_spend_cap_rao=None, spent_rao=0,
    )
    head = "0x" + "22" * 32
    assert substrate.events == [
        ("query", "SubtensorModule", "GammaDeposits", (51, backend.hotkey_address), head),
        ("query", "SubtensorModule", "GammaSpent", (51, SERVICE, backend.hotkey_address), head),
        ("query", "SubtensorModule", "Services", (51, SERVICE), head),
        ("close",),
    ]

    substrate.storage.update(GammaDeposits=None, Services=None, GammaSpent=None)
    empty = await backend.gamma_state(netuid=51, service=SERVICE)
    assert (empty.balance_rao, empty.service_url, empty.spent_rao) == (None, None, 0)

    substrate.storage.update(
        GammaDeposits={"coldkey": "5Cold", "balance": 7, "daily_spend_cap": 0},
        Services={"url": "0x" + URL.encode().hex()},
    )
    capped = await backend.gamma_state(netuid=51, service=SERVICE)
    assert (capped.daily_spend_cap_rao, capped.service_url) == (0, URL)

    for broken in ({"balance": "12"}, {"balance": -1}, {"balance": True}, "deposit"):
        substrate.storage["GammaDeposits"] = broken
        with pytest.raises(RuntimeError, match="unreadable"):
            await backend.gamma_state(netuid=51, service=SERVICE)


async def test_the_backend_signs_a_mortal_spend_with_the_hotkey_and_reports_before_sending(
    wallet_backend,
):
    backend, substrate = wallet_backend
    reported: list[str] = []

    def on_signed(extrinsic_hash: str) -> None:
        reported.append(extrinsic_hash)
        substrate.events.append(("journalled",))

    result = await backend.gamma_spend(
        netuid=51, service=SERVICE, amount_rao=gamma("200"), era_period=64,
        era_current=9_625_814, on_signed=on_signed,
    )
    assert result == ChainResult(accepted=True, message="included")
    assert reported == ["0x" + "ef" * 32]
    assert substrate.events == [
        ("compose", "SubtensorModule", "spend_gamma",
         {"service": SERVICE, "netuid": 51, "amount": gamma("200")}),
        ("sign", "call", backend.hotkey_address, {"period": 64, "current": 9_625_814}),
        ("journalled",),
        ("submit", True, False),
        ("close",),
    ]

    substrate.receipt = FakeReceipt(False, {"name": "GammaDepositDailySpendCapExceeded"})
    refused = await backend.gamma_spend(
        netuid=51, service=SERVICE, amount_rao=gamma("200"), era_period=64,
        era_current=9_625_814, on_signed=on_signed,
    )
    assert refused.accepted is False and "DailySpendCapExceeded" in refused.message

    substrate.submit_error = TimeoutError("lost")
    with pytest.raises(TimeoutError):
        await backend.gamma_spend(
            netuid=51, service=SERVICE, amount_rao=gamma("200"), era_period=64,
            era_current=9_625_814, on_signed=on_signed,
        )
    assert len(reported) == 3  # signed and journalled each time, before the send
