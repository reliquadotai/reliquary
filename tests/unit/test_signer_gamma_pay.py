"""Contract of the signer's scheduled gamma payments: pinned, bounded, never paid twice."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from reliquary.signer.backend import GAMMA_REFILL_BLOCKS, ChainResult, GammaChainState, _stored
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
    # What the cap allowed at ``bucket_block``, as the chain keeps it. None is a full bucket.
    bucket: int | None = None
    bucket_block: int = 1_000_000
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
            spend_allowance_rao=self.allowance(),
            spent_rao=self.spent,
        )

    def allowance(self) -> int | None:
        """What the cap allows at the current block, by the chain's own rule."""
        if self.cap is None:
            return None
        allowed = self.cap if self.bucket is None else self.bucket
        refill = self.cap * max(0, self.block - self.bucket_block) // GAMMA_REFILL_BLOCKS
        return min(self.cap, allowed + refill)

    async def gamma_spend(
        self, *, netuid, service, amount_rao, era_period, era_current, on_signed
    ) -> ChainResult:
        self.spend_calls.append(
            dict(netuid=netuid, service=service, amount_rao=amount_rao,
                 era_period=era_period, era_current=era_current)
        )
        # The chain refuses a spend above the allowance: the payer must never ask for one.
        assert self.cap is None or amount_rao <= self.allowance()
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
        if self.cap is not None:
            self.bucket, self.bucket_block = self.allowance() - amount_rao, self.block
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
        balance_rao=gamma("500"), daily_spend_cap_rao=None, spend_allowance_rao=None,
        spent_rao=0,
    )
    values.update(changes)
    return GammaChainState(**values)


def capped_state(cap: str, allowance: str | None = None) -> GammaChainState:
    """A deposit with a daily spend cap, and what it allows now (all of it by default)."""
    return chain_state(
        daily_spend_cap_rao=gamma(cap),
        spend_allowance_rao=gamma(cap if allowance is None else allowance),
    )


def test_the_plan_takes_the_smallest_of_every_limit():
    assert plan_payment(config(), chain_state(), 0).amount_rao == gamma("200")
    assert plan_payment(config(), chain_state(), gamma("150")).amount_rao == gamma("150")
    assert plan_payment(config(), chain_state(balance_rao=gamma("40")), 0).amount_rao == gamma("40")
    kept = plan_payment(config(keep_rao=gamma("10")), chain_state(balance_rao=gamma("40")), 0)
    assert kept.amount_rao == gamma("30")
    assert plan_payment(config(), capped_state("50"), 0).amount_rao == gamma("50")
    # The cap is above every limit of the signer, but its bucket allows 25 now.
    assert plan_payment(config(), capped_state("600", "25"), 0).amount_rao == gamma("25")
    assert plan_payment(config(), capped_state("600", "1"), 0).amount_rao == gamma("1")
    assert plan_payment(config(), capped_state("600"), 0).amount_rao == gamma("200")


@pytest.mark.parametrize(
    ("state", "used", "reason"),
    [
        (chain_state(service_url=None), 0, "service_not_registered"),
        (chain_state(service_url=URL + "?v=2"), 0, "service_url_mismatch"),
        (chain_state(balance_rao=None), 0, "no_deposit"),
        (chain_state(balance_rao=gamma("0.5")), 0, "deposit_below_minimum"),
        (chain_state(), gamma("299.5"), "daily_ceiling_reached"),
        (chain_state(), gamma("300"), "daily_ceiling_reached"),
        (capped_state("0"), 0, "daily_ceiling_reached"),
        (capped_state("50"), gamma("50"), "daily_ceiling_reached"),
        (capped_state("600", "0.999999999"), 0, "deposit_cap_reached"),
        (capped_state("600", "0"), 0, "deposit_cap_reached"),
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


async def test_a_payment_fits_what_the_chain_cap_allows_now(journal):
    # 600 a day on the chain, of which 25 are allowed now: the signer's own limits allow 200.
    chain = FakeChain(cap=gamma("600"), bucket=gamma("25"))
    runner = payer(chain, journal)
    assert await runner.run_once() == "submitted"
    assert chain.spend_calls[-1]["amount_rao"] == gamma("25")
    # Five blocks refill 0.41 gamma, below the smallest payment: nothing is signed.
    chain.block += 5
    assert await runner.run_once() == "deposit_cap_reached"
    assert len(chain.spend_calls) == 1
    # An hour of blocks later the bucket holds 30.41 gamma, and that is what is paid.
    chain.block += 360
    assert await runner.run_once() == "submitted"
    assert chain.spend_calls[-1]["amount_rao"] == gamma("600") * 365 // GAMMA_REFILL_BLOCKS
    assert chain.spend_calls[-1]["amount_rao"] == 30_416_666_666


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


HEAD = "0x" + "22" * 32
# Gamma's storage as the runtime declares it: a deposit and a service may be unset, a spent
# total reads as zero when it is.
GAMMA_ITEMS = {"GammaDeposits": "Optional", "GammaSpent": "Default", "Services": "Optional"}
RATE_LIMITED = "Historical work rate limit exceeded"


class _Item:
    """A storage item as the runtime's metadata describes it."""

    def __init__(self, name: str, modifier: str):
        self.name = name
        self.value = {"modifier": modifier}
        self.value_object = {"default": SimpleNamespace(value_object="0x" + b"default".hex())}

    def get_value_type_string(self) -> str:
        return f"Value<{self.name}>"


class FakeSubstrate:
    """A node holding ``storage`` at the finalized head ``HEAD``. ``errors`` makes it answer a read
    with an error; ``answer`` makes it answer something else than the stored value."""

    def __init__(self):
        self.events: list = []
        self.storage = {
            "GammaDeposits": {"coldkey": "5Cold", "balance": 432_599_050_926, "daily_spend_cap": None},
            "GammaSpent": 0,
            "Services": {"url": URL},
        }
        self.block = 9_625_814
        # What the node answers for its finalized head; storage it holds at its best block.
        self.head: object = HEAD
        self.best: dict | None = None
        self.errors: dict[str, Exception] = {}
        self.answer: dict[str, object] = {}
        self.items = set(GAMMA_ITEMS)
        self.answered: list = []
        self.receipt = FakeReceipt(True)
        self.submit_error: Exception | None = None

    async def get_chain_finalised_head(self):
        return self.head

    async def get_block_number(self, block_hash):
        # Given no hash, a node answers for its best block.
        assert block_hash in (HEAD, None)
        return self.block + 2 if block_hash is None else self.block

    async def init_runtime(self, block_hash=None):
        assert block_hash in (HEAD, None)
        self.events.append(("runtime", block_hash))
        items = {name: _Item(name, GAMMA_ITEMS[name]) for name in self.items}
        pallet = SimpleNamespace(get_storage_function=items.get)
        return SimpleNamespace(metadata=SimpleNamespace(
            get_metadata_pallet=lambda module: pallet if module == "SubtensorModule" else None,
        ))

    async def query(self, *args, **kwargs):
        raise AssertionError("gamma storage is read with state_getStorage, never with query")

    async def create_storage_key(self, module, function, params, block_hash=None):
        assert module == "SubtensorModule" and block_hash in (HEAD, None)
        return SimpleNamespace(to_hex=lambda: json.dumps([function, list(params)]))

    async def rpc_request(self, method, params):
        assert method == "state_getStorage"
        function, keyed = json.loads(params[0])
        self.events.append(("read", function, tuple(keyed), params[1]))
        if function in self.errors:
            raise self.errors[function]
        if function in self.answer:
            return self.answer[function]
        value = (self.storage if params[1] is not None or self.best is None else self.best)[function]
        if value is None:
            return {"jsonrpc": "2.0", "id": 1, "result": None}
        self.answered.append(value)
        return {"jsonrpc": "2.0", "id": 1, "result": "0x" + (len(self.answered) - 1).to_bytes(4, "big").hex()}

    async def decode_scale(self, type_string, data, runtime=None):
        assert runtime is not None
        if data == b"default":
            assert type_string == "Value<GammaSpent>"
            return FakeScale(0)
        if len(data) != 4 or int.from_bytes(data, "big") >= len(self.answered):
            raise ValueError(f"{data!r} does not decode as {type_string}")
        return FakeScale(self.answered[int.from_bytes(data, "big")])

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
        balance_rao=432_599_050_926, daily_spend_cap_rao=None, spend_allowance_rao=None,
        spent_rao=0,
    )
    assert substrate.events == [
        ("runtime", HEAD),
        ("read", "GammaDeposits", (51, backend.hotkey_address), HEAD),
        ("read", "GammaSpent", (51, SERVICE, backend.hotkey_address), HEAD),
        ("read", "Services", (51, SERVICE), HEAD),
        ("close",),
    ]

    substrate.storage.update(GammaDeposits=None, Services=None, GammaSpent=None)
    empty = await backend.gamma_state(netuid=51, service=SERVICE)
    assert (empty.balance_rao, empty.service_url, empty.spent_rao) == (None, None, 0)

    substrate.storage.update(
        GammaDeposits={
            "coldkey": "5Cold", "balance": 7, "daily_spend_cap": {"cap": 0, "bucket": (0, 9_625_000)},
        },
        Services={"url": "0x" + URL.encode().hex()},
    )
    paused = await backend.gamma_state(netuid=51, service=SERVICE)
    assert (paused.daily_spend_cap_rao, paused.spend_allowance_rao, paused.service_url) == (0, 0, URL)

    for broken in ({"balance": "12"}, {"balance": -1}, {"balance": True}, "deposit"):
        substrate.storage["GammaDeposits"] = broken
        with pytest.raises(RuntimeError, match="unreadable"):
            await backend.gamma_state(netuid=51, service=SERVICE)


def _node_errors():
    from async_substrate_interface.errors import StateDiscardedError, SubstrateRequestException

    return [SubstrateRequestException(RATE_LIMITED), StateDiscardedError("0x" + "ee" * 32)]


async def test_an_unset_item_reads_as_the_runtimes_default_or_as_nothing_without_one():
    """``null`` is the only answer read as unset: the spent total as the runtime's default (zero),
    a deposit or a service as nothing, as ``query`` read them."""
    substrate = FakeSubstrate()
    substrate.storage.update(GammaDeposits=None, GammaSpent=None, Services=None)
    runtime = await substrate.init_runtime(block_hash=HEAD)
    spent = await _stored(substrate, runtime, "SubtensorModule", "GammaSpent", [51, SERVICE, HOTKEY], HEAD)
    assert isinstance(spent, FakeScale) and spent.value == 0
    for name, params in (("GammaDeposits", [51, HOTKEY]), ("Services", [51, SERVICE])):
        assert await _stored(substrate, runtime, "SubtensorModule", name, params, HEAD) is None


@pytest.mark.parametrize("name", list(GAMMA_ITEMS))
async def test_the_backend_refuses_what_the_node_does_not_answer_as_a_value(wallet_backend, name):
    """``query`` decoded a node's error as the item's default: no deposit, nothing spent, no
    service. Each item must be answered null or as prefixed hex of whole bytes."""
    backend, substrate = wallet_backend

    async def refused(pattern: str) -> None:
        substrate.events.clear()
        with pytest.raises(RuntimeError, match=pattern):
            await backend.gamma_state(netuid=51, service=SERVICE)
        assert substrate.events[-1] == ("close",)

    for error in _node_errors():
        substrate.errors = {name: error}
        await refused(rf"^gamma {name} could not be read at the finalized head: the node answered an error \(")
    substrate.errors = {}
    for odd in ({"jsonrpc": "2.0", "id": 1}, {"jsonrpc": "2.0", "id": 1, "result": None, "error": {"code": -1}},
                {"jsonrpc": "2.0", "id": 1, "error": {"code": -32999, "message": RATE_LIMITED}}, None, "0x00"):
        substrate.answer = {name: odd}
        await refused(rf"^gamma {name} could not be read at the finalized head: the node answered "
                      rf"{re.escape(repr(odd))}$")
    for value in ([], [0, 0, 0, 0], 0, 5, True, {}, "", "00000000", "0x000", "0xzz", "0x 00", " 0x00", "0X00"):
        substrate.answer = {name: {"jsonrpc": "2.0", "id": 1, "result": value}}
        await refused(rf"^gamma {name} could not be read at the finalized head: the node answered "
                      rf"{re.escape(repr(value))} as its value, not null or hex$")
    substrate.answer = {name: {"jsonrpc": "2.0", "id": 1, "result": "0xffffffff"}}
    await refused(rf"^gamma {name} at the finalized head does not decode as Value<{name}>$")
    substrate.answer = {}
    substrate.items.discard(name)
    await refused(rf"^the runtime at the finalized head has no storage SubtensorModule\.{name}$")


BAD_HEADS = [None, "", "0x", "0x12", "0x" + "zz" * 32, "22" * 32, "0x" + "22" * 33, 5, b"\x22" * 32]


@pytest.mark.parametrize("head", BAD_HEADS, ids=lambda head: repr(head)[:12])
async def test_the_backend_reads_nothing_without_a_finalized_hash(wallet_backend, head):
    """Given no hash, the SDK reads the block number, the runtime and storage at the node's best block, which may
    not be finalized. Anything but a block hash for the finalized head is refused before any read."""
    backend, substrate = wallet_backend
    substrate.head = head
    with pytest.raises(RuntimeError, match=rf"^the node gave no finalized head: it answered {re.escape(repr(head))}$"):
        await backend.gamma_state(netuid=51, service=SERVICE)
    assert substrate.events == [("close",)]


async def test_an_open_payment_stays_as_it_is_while_the_node_gives_no_finalized_hash(wallet_backend, journal):
    """The spend is in the node's best block, not yet finalized. Read there, the payment would be settled as
    finalized and the rest of the day's ceiling paid on a block that may not stay."""
    backend, substrate = wallet_backend
    runner = GammaPayer(config=config(), backend=backend, journal=journal, chain_lock=asyncio.Lock())
    substrate.submit_error = TimeoutError("inclusion response lost")
    assert await runner.run_once() == "submitted_outcome_unknown"
    payment = journal.gamma_open_payment()
    substrate.submit_error = None
    substrate.best = {**substrate.storage, "GammaSpent": gamma("200")}
    for head in BAD_HEADS:
        substrate.head = head
        substrate.events.clear()
        with pytest.raises(RuntimeError, match="the node gave no finalized head"):
            await runner.run_once()
        assert journal.gamma_open_payment() == payment
        assert states(journal) == [("submitting", None)]
        assert substrate.events == [("close",)]
    # With the finalized hash, the spend is not there yet: the payment waits, within its era.
    substrate.head = HEAD
    assert await runner.run_once() == "waiting_for_open_payment"
    assert journal.gamma_open_payment() == payment
    assert [e[0] for e in substrate.events].count("sign") == 0


@pytest.mark.parametrize("landed", [False, True], ids=["never-included", "included"])
async def test_an_open_payment_stays_as_it_is_while_the_node_does_not_answer_a_value(
    wallet_backend, journal, landed,
):
    """Past its era, an open payment is settled from the spent counter. Read as zero, an error
    would settle a payment that landed as failed, and the next pass would pay it again. A read the
    node does not answer as a value stops the pass: the payment stays open, nothing is signed,
    and the next pass reads again. A payment never included is never finalized on such a read."""
    backend, substrate = wallet_backend
    runner = GammaPayer(config=config(), backend=backend, journal=journal, chain_lock=asyncio.Lock())
    substrate.submit_error = TimeoutError("inclusion response lost")
    assert await runner.run_once() == "submitted_outcome_unknown"
    payment = journal.gamma_open_payment()
    assert (payment.state, payment.amount_rao, payment.spent_before_rao) == ("submitting", gamma("200"), 0)
    substrate.submit_error = None
    substrate.block = payment.expires_block + 1
    if landed:
        substrate.storage["GammaSpent"] = gamma("200")

    unanswered = [{"errors": {item: error}} for item in GAMMA_ITEMS for error in _node_errors()]
    unanswered += [{"answer": {"GammaSpent": {"jsonrpc": "2.0", "id": 1, "result": value}}}
                   for value in ([0], [0xFF] * 16, 0, 200 * GAMMA_RAO, "00", "0x000", "0xzz")]
    unanswered += [{"answer": {"GammaSpent": {"jsonrpc": "2.0", "id": 1, "error": {"message": RATE_LIMITED}}}}]
    for failure in unanswered:
        substrate.errors, substrate.answer = failure.get("errors", {}), failure.get("answer", {})
        with pytest.raises(RuntimeError, match="could not be read at the finalized head"):
            await runner.run_once()
        assert journal.gamma_open_payment() == payment
        assert states(journal) == [("submitting", None)]
        assert runner.status()["last_pass"]["outcome"] == "error"
    assert [e[0] for e in substrate.events].count("sign") == 1

    substrate.errors, substrate.answer = {}, {}
    if landed:
        assert await runner.run_once() == "submitted"
        assert states(journal)[0] == ("finalized", "counter_confirmed")
        assert journal.gamma_open_payment().amount_rao == gamma("100")
    else:
        assert await runner.run_once() == "previous_payment_not_included"
        assert states(journal) == [("failed", "expired_without_inclusion")]
    assert [e[0] for e in substrate.events].count("sign") == 1 + landed


@pytest.mark.parametrize(
    ("cap", "allowance"),
    [
        # A deposit as Finney returns it: 0.25 gamma a day, emptied long ago, refilled since.
        ({"cap": 250_000_000, "bucket": [0, 9_498_538]}, 250_000_000),
        # 600 a day with 100 left 720 blocks ago: a tenth of the cap came back.
        ({"cap": gamma("600"), "bucket": (gamma("100"), 9_625_814 - 720)}, gamma("160")),
        # Spent in full at this very block, then one block later.
        ({"cap": gamma("600"), "bucket": (0, 9_625_814)}, 0),
        ({"cap": gamma("600"), "bucket": (0, 9_625_813)}, 83_333_333),
        # A bucket never above the cap, and never refilled from a block that is not past.
        ({"cap": gamma("600"), "bucket": (gamma("600"), 9_000_000)}, gamma("600")),
        ({"cap": gamma("600"), "bucket": (gamma("7"), 9_625_900)}, gamma("7")),
        # Values still wrapped by the chain client.
        ({"cap": FakeScale(gamma("5")), "bucket": FakeScale((FakeScale(gamma("2")), 9_625_814))},
         gamma("2")),
    ],
)
async def test_the_backend_reads_what_a_daily_spend_cap_allows(wallet_backend, cap, allowance):
    backend, substrate = wallet_backend
    substrate.storage["GammaDeposits"] = {"coldkey": "5Cold", "balance": 7, "daily_spend_cap": cap}
    state = await backend.gamma_state(netuid=51, service=SERVICE)
    assert state.block_number == 9_625_814
    assert state.daily_spend_cap_rao == getattr(cap["cap"], "value", cap["cap"])
    assert state.spend_allowance_rao == allowance


@pytest.mark.parametrize(
    "cap",
    [
        600_000_000_000,
        0,
        {"cap": 5},
        {"bucket": (0, 1)},
        {"cap": 5, "bucket": (1,)},
        {"cap": 5, "bucket": (1, 2, 3)},
        {"cap": 5, "bucket": "12"},
        {"cap": -1, "bucket": (0, 1)},
        {"cap": True, "bucket": (0, 1)},
        {"cap": 5, "bucket": (-1, 1)},
        {"cap": 5, "bucket": (1, "9")},
        "600",
    ],
)
async def test_the_backend_stops_on_a_cap_it_cannot_read(wallet_backend, cap):
    backend, substrate = wallet_backend
    substrate.storage["GammaDeposits"] = {"coldkey": "5Cold", "balance": 7, "daily_spend_cap": cap}
    with pytest.raises(RuntimeError, match="gamma daily spend cap is unreadable"):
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


# --- linking the hotkey to the provider's account -----------------------------------------------

ACCOUNT = "0f0f6e1a-0000-4000-8000-000000000001"
TEMPLATE = "Link hotkey {hotkey} to Example account {account} for SN{netuid} gamma credits at {timestamp}"
NOW = 1_796_000_000.0


def link_config(**changes) -> GammaPayConfig:
    return config(mode="observe", link_account=ACCOUNT, link_template=TEMPLATE, **changes)


def link_message(hotkey: str, *, account: str = ACCOUNT, netuid: int = 51, at: int = int(NOW) - 30) -> str:
    return f"Link hotkey {hotkey} to Example account {account} for SN{netuid} gamma credits at {at}"


@dataclass
class LinkBackend:
    """A real key, so that signatures are checked for what they sign."""

    keypair: object
    payloads: list = field(default_factory=list)

    @property
    def hotkey_address(self) -> str:
        return self.keypair.ss58_address

    def sign_gamma_link(self, payload: bytes) -> bytes:
        self.payloads.append(payload)
        return bytes(self.keypair.sign(payload))


@pytest.fixture
def keypair():
    import bittensor as bt

    return bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())


def link_request(message: str) -> dict:
    from reliquary.signer.protocol import gamma_link_operation_id

    return {"protocol_version": 1, "operation_id": gamma_link_operation_id(message), "message": message}


def link_app(tmp_path, keypair, gamma_pay):
    backend = LinkBackend(keypair)
    journal = SignerJournal(str(tmp_path / "journal" / "signer.sqlite3"))
    app = create_signer_app(
        policy=SignerPolicy(network="finney", netuid=81, repo_id="org/repo"),
        backend=backend, journal=journal, clock=lambda: NOW, gamma_pay=gamma_pay,
    )
    return app, backend, journal


@pytest.mark.parametrize(
    "template",
    [
        "Link hotkey {hotkey} to Example account {account} for SN{netuid} gamma credits",
        "Link {hotkey} and {hotkey} to account {account} for SN{netuid} at {timestamp}",
        "Link hotkey {hotkey} to Example account {account} for subnet {netuid}{timestamp}",
        "Link hotkey {hotkey} to Example account {account} for SN{netuid} at {timestamp} {anything}",
        "Link hotkey {hotkey} to Example {account} for SN{netuid} gamma credits at {timestamp} }",
        "{hotkey} {account} {netuid} {timestamp}",
        "Link hotkey {hotkey} to account {account} for SN{netuid} at {timestamp}" + " padding" * 40,
    ],
)
def test_a_link_template_must_fix_everything_but_four_fields(template):
    from reliquary.signer.gamma_pay import link_pattern

    with pytest.raises(RuntimeError, match="LINK_TEMPLATE"):
        link_pattern(template)
    with pytest.raises(RuntimeError):
        gamma_pay_config_from_env(live_env(LINK_ACCOUNT=ACCOUNT, LINK_TEMPLATE=template))


def test_link_settings_go_together():
    loaded = gamma_pay_config_from_env(live_env(LINK_ACCOUNT=ACCOUNT, LINK_TEMPLATE=TEMPLATE))
    assert (loaded.link_account, loaded.link_template) == (ACCOUNT, TEMPLATE)
    assert loaded.public()["link_account"] == ACCOUNT
    assert gamma_pay_config_from_env(live_env()).link_account is None
    for changes in ({"LINK_ACCOUNT": ACCOUNT}, {"LINK_TEMPLATE": TEMPLATE},
                    {"LINK_ACCOUNT": "two words", "LINK_TEMPLATE": TEMPLATE}):
        with pytest.raises(RuntimeError):
            gamma_pay_config_from_env(live_env(**changes))


def test_only_the_link_to_the_pinned_account_passes(keypair):
    from reliquary.signer.gamma_pay import LINK_MAX_AGE_SECONDS, LINK_MAX_SKEW_SECONDS, LinkRefused

    own = keypair.ss58_address
    cfg = link_config()

    def reason(message: str, configuration: GammaPayConfig = cfg) -> str | None:
        try:
            configuration.check_link_message(message, signer_hotkey=own, now=NOW)
        except LinkRefused as refused:
            return refused.reason
        return None

    assert reason(link_message(own)) is None
    assert reason(link_message(own, at=int(NOW) - LINK_MAX_AGE_SECONDS)) is None
    assert reason(link_message(own, at=int(NOW) + LINK_MAX_SKEW_SECONDS)) is None
    assert reason(link_message(own, at=int(NOW) - LINK_MAX_AGE_SECONDS - 1)) == "link_message_stale"
    assert reason(link_message(own, at=int(NOW) + LINK_MAX_SKEW_SECONDS + 1)) == "link_message_stale"
    assert reason(link_message(SERVICE)) == "link_hotkey_denied"
    assert reason(link_message(own, account="0f0f6e1a-0000-4000-8000-000000000002")) == "link_account_denied"
    assert reason(link_message(own, netuid=81)) == "link_netuid_denied"
    for malformed in (
        link_message(own) + " and sign in",
        "Please " + link_message(own),
        link_message(own).replace("Link hotkey", "Unlink hotkey"),
        link_message(own).replace(" gamma credits", "  gamma credits"),
        link_message(own).lower(),
        link_message(own) + "\n",
        f"Sign in to Example as hotkey {own} at {int(NOW)}",
        f"Link hotkey {own} to Example account {ACCOUNT} for SN51 gamma credits at soon",
    ):
        assert reason(malformed) == "link_message_malformed", malformed
    assert reason(link_message(own), config(mode="observe")) == "gamma_link_operation_disabled"


def test_the_link_route_signs_the_checked_message_once(tmp_path, keypair):
    app, backend, journal = link_app(tmp_path, keypair, link_config())
    message = link_message(keypair.ss58_address)
    with TestClient(app) as client:
        first = client.post("/v1/gamma/pay/link/sign", json=link_request(message))
        assert first.status_code == 200
        body = first.json()
        assert body["signer_hotkey"] == keypair.ss58_address and body["cached"] is False
        assert keypair.verify(data=message.encode(), signature=bytes.fromhex(body["signature_hex"]))
        assert backend.payloads == [message.encode()]

        again = client.post("/v1/gamma/pay/link/sign", json=link_request(message)).json()
        assert again["cached"] is True and again["signature_hex"] == body["signature_hex"]
        assert len(backend.payloads) == 1

        for refused, detail in (
            (link_message(SERVICE), "link_hotkey_denied"),
            (link_message(keypair.ss58_address, account="another-account"), "link_account_denied"),
            (link_message(keypair.ss58_address, netuid=81), "link_netuid_denied"),
            (link_message(keypair.ss58_address, at=int(NOW) - 3600), "link_message_stale"),
            (f"Sign in to Example as hotkey {keypair.ss58_address} at {int(NOW)}", "link_message_malformed"),
        ):
            answer = client.post("/v1/gamma/pay/link/sign", json=link_request(refused))
            assert (answer.status_code, answer.json()["detail"]) == (403, detail)

        unbound = link_request(message)
        unbound["operation_id"] = "0" * 64
        assert client.post("/v1/gamma/pay/link/sign", json=unbound).status_code == 422
        extra = {**link_request(message), "payload": "00"}
        assert client.post("/v1/gamma/pay/link/sign", json=extra).status_code == 422
        unicode_request = link_request(message + " ✓")
        assert client.post("/v1/gamma/pay/link/sign", json=unicode_request).status_code == 422
        assert len(backend.payloads) == 1
    journal.close()


@pytest.mark.parametrize("gamma_pay", [None, config(mode="observe")])
def test_no_link_is_signed_unless_an_account_is_pinned(tmp_path, keypair, gamma_pay):
    app, backend, journal = link_app(tmp_path, keypair, gamma_pay)
    with TestClient(app) as client:
        answer = client.post(
            "/v1/gamma/pay/link/sign", json=link_request(link_message(keypair.ss58_address)),
        )
        assert (answer.status_code, answer.json()["detail"]) == (403, "gamma_link_operation_disabled")
    assert backend.payloads == []
    journal.close()


def test_a_link_signature_lost_to_a_restart_can_be_asked_again(tmp_path):
    from reliquary.signer.protocol import gamma_link_operation_id

    path = str(tmp_path / "journal.sqlite3")
    operation = gamma_link_operation_id("a link message of sufficient length")
    first = SignerJournal(path)
    first.reserve(operation_id=operation, kind="gamma-link-sign", payload_digest=operation)
    first.close()
    second = SignerJournal(path)
    assert second.reserve(
        operation_id=operation, kind="gamma-link-sign", payload_digest=operation,
    ).cached_response is None
    second.close()


class _Routed:
    """``httpx.Client`` stand-in that sends the client's requests to the signer app."""

    def __init__(self, app):
        self.app = app

    def __call__(self, **_kwargs):
        return self

    def __enter__(self):
        self.client = TestClient(self.app).__enter__()
        return self

    def __exit__(self, *exc):
        self.client.__exit__(*exc)

    def post(self, url, json):
        return self.client.post(url.removeprefix("https://signer.test"), json=json)


def remote_client(monkeypatch, app, hotkey: str):
    import reliquary.signer.client as client_module
    from reliquary.signer.client import RemoteSignerClient

    monkeypatch.setattr(client_module.httpx, "Client", _Routed(app))
    client = RemoteSignerClient.__new__(RemoteSignerClient)
    client.base_url, client._tls_context, client.netuid = "https://signer.test", None, 81
    client.expected_hotkey, client.repo_id = hotkey, "org/repo"
    return client


def test_the_client_returns_a_link_signature_it_has_checked(monkeypatch, tmp_path, keypair):
    import bittensor as bt

    app, _backend, journal = link_app(tmp_path, keypair, link_config())
    message = link_message(keypair.ss58_address)
    signature = remote_client(monkeypatch, app, keypair.ss58_address).sign_gamma_link(message)
    assert keypair.verify(data=message.encode(), signature=signature)
    journal.close()

    # A signer holding another key answers for its own hotkey: the client refuses it.
    other = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    other_app, _other_backend, other_journal = link_app(tmp_path / "other", other, link_config())
    client = remote_client(monkeypatch, other_app, keypair.ss58_address)
    with pytest.raises(RuntimeError, match="unexpected hotkey"):
        client.sign_gamma_link(link_message(other.ss58_address))
    other_journal.close()


def test_the_operator_command_signs_a_link_with_the_same_rule(tmp_path, monkeypatch, capsys):
    import time

    import bittensor as bt

    wallet = bt.Wallet(name="validator", hotkey="test", path=str(tmp_path))
    wallet.create_new_hotkey(n_words=12, use_password=False, overwrite=True, suppress=True)
    own = wallet.hotkey.ss58_address
    for name, value in {
        **live_env(MODE="observe", LINK_ACCOUNT=ACCOUNT, LINK_TEMPLATE=TEMPLATE),
        "BT_WALLET_NAME": "validator", "BT_HOTKEY": "test", "BT_WALLET_PATH": str(tmp_path),
        "BT_NETWORK": "finney", "RELIQUARY_SIGNER_EXPECTED_HOTKEY": own,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RELIQUARY_SIGNER_JOURNAL", raising=False)  # the link needs no journal

    message = link_message(own, at=int(time.time()) - 5)
    assert _cli(["link", "--message", message]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["hotkey"], printed["message"]) == (own, message)
    assert wallet.hotkey.verify(data=message.encode(), signature=bytes.fromhex(printed["signature_hex"]))

    for refused, reason in (
        (link_message(own, account="another-account", at=int(time.time())), "link_account_denied"),
        (link_message(SERVICE, at=int(time.time())), "link_hotkey_denied"),
        (link_message(own, at=int(time.time()) - 3600), "link_message_stale"),
        (f"Sign in to Example as hotkey {own} at {int(time.time())}", "link_message_malformed"),
    ):
        assert _cli(["link", "--message", refused]) == 2
        assert json.loads(capsys.readouterr().out) == {"error": reason}

    monkeypatch.setenv(PREFIX + "MODE", "disabled")
    assert _cli(["link", "--message", message]) == 2
    assert json.loads(capsys.readouterr().out) == {"error": "gamma_link_operation_disabled"}
