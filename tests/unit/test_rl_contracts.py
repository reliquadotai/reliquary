"""RL tasks priced by contract (docs/design/2026-11-27-order-contracts-design.md section 8): one sealed window before
the training, the same miners the whole training, replacements from the waitlist on exit, the debt capped by the
leaver's unsettled accruals, every lease paid its holder's own contract price."""
from __future__ import annotations

import random
import uuid

import pytest

from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.order_contracts import ENDED, EXIT_NOTICE_SECONDS, REPLACEMENT_WINDOW_SECONDS, OrderContracts
from reliquary.corpus.token_auction import AuctionParams, TokenAuction
from reliquary.validator.rl_auction import DEFAULT_GROUP_TOKENS, RlAuctions
from reliquary.validator.rl_ledger import LedgerConfig, RlPayLedger
from reliquary.validator.rl_leases import LeaseBook, LeaseBookConfig, LeaseRequest
from tests.unit.test_rl_submit import ENV, NOW, RIGHT, group, service, small_cap  # noqa: F401

CEILING = 1e-6                                  # pool share per token: 1 alpha per million at 1 alpha per period
WINDOW = 120
GROUP_TOKENS = 16 * len(RIGHT.tokens)


class Clock:
    def __init__(self, t: float = NOW) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def contracts_for(clock, *, pricing="contract", standing=None, limits=None, waiting=lambda: 0.0):
    # batch 4, lag 2, prior yield 1/2: the env needs 16 slots.
    out = RlAuctions(AuctionParams(ceiling=CEILING, miner_alpha_per_period=1.0), {ENV: 1.0}, batch_groups=4,
                     lag=2, task_id=f"rl-test-{uuid.uuid4().hex[:8]}", clock=clock, state_dir_job=lambda job: None,
                     pricing=pricing, standing=standing or Standing(None, clock=clock), trainer_waiting=waiting,
                     window_seconds=WINDOW)
    out.limits = dict(limits or {})
    return out


def book_for(tmp_path, clock, auctions):
    book = LeaseBook(tmp_path / "leases.sqlite3", LeaseBookConfig(expiry_s={ENV: 600.0}, cooldown_of=lambda env: 2),
                     quota=None, clock=clock, rng=random.Random(7), auctions=auctions)
    book.adopt_checkpoint(0)
    return book


@pytest.fixture
def contracted(tmp_path):
    clock = Clock()
    auctions = contracts_for(clock)
    book = book_for(tmp_path, clock, auctions)
    yield book, auctions, clock
    book.close()


def ask(hotkey, prompts):
    return LeaseRequest(hotkey=hotkey, environment=ENV, prompt_ids=tuple(prompts), checkpoint=0)


def close_window(auctions, clock):
    clock.t += WINDOW + 1
    auctions.view()                                       # a read ticks the window shut


def test_rl_contract_window_then_same_miners(contracted):
    book, auctions, clock = contracted
    assert isinstance(auctions.auction(ENV), OrderContracts)
    assert auctions.post_ask(ENV, "A", 0.5, 8) is None
    assert book.grant([ask("A", [1])])[0].refused == {1: "bidding"}          # no lease while the window is open
    close_window(auctions, clock)
    lease = book.grant([ask("A", [1])])[0].leases[0]
    assert book.lease_price(lease.lease_id) == pytest.approx(0.5e-6)         # its own frozen offer
    # After the close nobody new enters: a late bid is refused, a hotkey without a contract leases nothing.
    assert auctions.post_ask(ENV, "B", 0.1, 8) == "window_closed"
    assert book.grant([ask("B", [2])])[0].refused == {2: "not_contracted"}
    view = auctions.view("A")
    assert view["pricing"] == "contract"
    assert view["environments"][ENV]["contract"]["price_alpha_per_mtoken"] == pytest.approx(0.5)


def test_rl_contract_market_spans_tasks():
    clock = Clock()
    standing = Standing(None, clock=clock)
    standing.post_standing("S", "hotkey:S", f"rl|{ENV}", 0.4, 4)
    auctions = contracts_for(clock, standing=standing)
    close_window(auctions, clock)
    view = auctions.view("S")["environments"][ENV]
    assert view["contract"] is not None and view["contract"]["price_alpha_per_mtoken"] == pytest.approx(0.4)


def test_rl_exit_replaced_from_waitlist(contracted):
    book, auctions, clock = contracted
    auctions.post_ask(ENV, "A", 0.3, 16)
    auctions.post_ask(ENV, "B", 0.5, 8)
    close_window(auctions, clock)
    assert book.grant([ask("A", [1])])[0].leases
    assert book.grant([ask("B", [2])])[0].refused == {2: "not_contracted"}   # waitlisted
    assert auctions.view("B")["environments"][ENV]["waitlisted"] is True
    assert auctions.exit(ENV, "A") is None
    assert book.grant([ask("A", [3])])[0].refused == {3: "exiting"}
    clock.t += EXIT_NOTICE_SECONDS + 1
    auctions.view()                                       # the notice is over: A's hole goes to the waitlist
    lease = book.grant([ask("B", [4])])[0].leases[0]
    assert book.lease_price(lease.lease_id) == pytest.approx(0.5e-6)         # B at its own price
    assert auctions.view("A")["environments"][ENV]["contract"] is None
    assert auctions.exit(ENV, "nobody") == "not_contracted"


def test_rl_debt_capped_by_unsettled_accruals(contracted):
    book, auctions, clock = contracted
    RlPayLedger(book, service(book, probation_groups=0), None, LedgerConfig(task_id="rl-test", cap=0.5),
                clock=clock)                              # its tables
    auctions.post_ask(ENV, "A", 0.3, 16)
    auctions.post_ask(ENV, "B", 0.9, 8)
    close_window(auctions, clock)
    held = book.grant([ask("A", [1])])[0].leases[0]
    book.submit(held.lease_id, "A", in_zone=True)         # delivered: no lapse charge, only the exit's debt
    with book.transaction():
        for seq, (amount, status) in enumerate([(2e-4, "accrued"), (1e-4, "accrued"), (5.0, "settled")]):
            book.db.execute("INSERT INTO rl_accruals(seq, lease_id, hotkey, environment, kind, at, period, "
                            "matched_tokens, token_price, amount, status, budget_tokens) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (seq, f"l{seq}", "A", ENV, "trained", NOW, 0, 100, 3e-7, amount, status, 100.0))
        book.db.execute("INSERT INTO rl_accruals(seq, lease_id, hotkey, environment, kind, at, period, "
                        "matched_tokens, token_price, amount, status, budget_tokens) VALUES(9,'x','B',?,?,?,0,1,1,7,"
                        "'accrued',1)", (ENV, "trained", NOW))
    assert auctions.exit(ENV, "A") is None
    clock.t += EXIT_NOTICE_SECONDS + 1
    auctions.view()
    assert book.grant([ask("B", [2])])[0].leases
    clock.t += REPLACEMENT_WINDOW_SECONDS + 1
    auctions.view()
    # The replacement costs far more than A held; its debt is A's accrued and unsettled pay on the task.
    assert auctions.auction(ENV).debt_alpha("A") == pytest.approx(3e-4)


@pytest.fixture
def paid_book(tmp_path):
    clock = Clock()
    standing = Standing(None, clock=clock)
    auctions = contracts_for(clock, standing=standing)
    book = book_for(tmp_path, clock, auctions)
    yield book, auctions, clock, standing
    book.close()


def test_rl_pays_contract_price(paid_book):
    from reliquary.validator.rl_submit import RlSubmissions

    book, auctions, clock, standing = paid_book
    subs = service(book, probation_groups=0)
    subs = RlSubmissions(book, subs.grader, config=subs.config, clock=clock, rng=random.Random(0))
    ledger = RlPayLedger(book, subs, None, LedgerConfig(task_id="rl-test", cap=0.5), clock=clock)
    auctions.post_ask(ENV, "A", 0.5, 8)
    auctions.post_ask(ENV, "B", 0.2, 8)
    close_window(auctions, clock)
    lease = book.grant([ask("A", [1])])[0].leases[0]
    subs.submit(lease.lease_id, "A", group(8))
    subs.report_training(lease.lease_id, rollout_match=[1.0] * 16, accepted=True)
    assert ledger.ingest() == 1
    tokens, price = book.db.execute("SELECT matched_tokens, token_price FROM rl_accruals").fetchone()
    assert (tokens, price) == (GROUP_TOKENS, pytest.approx(0.5e-6))         # A's own offer, not B's cheaper one
    # A submitted group counts its tokens toward A's reliability (never a count of 1).
    assert standing._read()["ops"]["hotkey:A"]["d"] == pytest.approx(16 * len(RIGHT.tokens))
    assert ledger.board(clock.t)["pricing"] == "contract"


def test_rl_delivery_without_tokens_counts_a_default_group(contracted):
    book, auctions, clock = contracted
    auctions.post_ask(ENV, "A", 0.5, 8)
    close_window(auctions, clock)
    lease = book.grant([ask("A", [1])])[0].leases[0]
    book.submit(lease.lease_id, "A", in_zone=True)
    assert auctions.auction(ENV).view("A")["contract"] is not None
    assert auctions.standing._read()["ops"]["hotkey:A"]["d"] == pytest.approx(DEFAULT_GROUP_TOKENS)


@pytest.mark.parametrize("end", ["retire", "deadline"])
def test_training_end_ends_contracts_without_debt(tmp_path, end):
    clock = Clock()
    auctions = contracts_for(clock, limits={"deadline_at": NOW + 10_000})
    book = book_for(tmp_path, clock, auctions)
    try:
        auctions.post_ask(ENV, "A", 0.3, 16)
        auctions.post_ask(ENV, "B", 0.9, 8)
        close_window(auctions, clock)
        assert book.grant([ask("A", [1])])[0].leases
        assert auctions.standing.held(f"rl|{ENV}") == 16
        assert auctions.exit(ENV, "A") is None
        if end == "retire":
            auctions.retire()
        else:
            clock.t = NOW + 10_001
            assert auctions.stopped() == "deadline"
        assert auctions.auction(ENV).phase == ENDED
        assert auctions.standing.held(f"rl|{ENV}") == 0                     # every reservation released
        clock.t += EXIT_NOTICE_SECONDS + REPLACEMENT_WINDOW_SECONDS + 10
        auctions.view()
        assert auctions.auction(ENV).debt_alpha("A") == 0.0                  # its notice never ran out: no claim
        # Over for good: no contract any more, which the refusal says (the miner looks for another task).
        assert book.grant([ask("B", [2])])[0].refused == {2: "not_contracted"}
    finally:
        book.close()


def test_a_passing_fence_is_our_outage_and_holds_the_leases(contracted):
    book, auctions, clock = contracted
    fence = ["trainer_starting"]
    auctions.admission = lambda: fence[0]
    auctions.post_ask(ENV, "A", 0.5, 8)
    close_window(auctions, clock)
    # The window closed while the trainer started: A is contracted all the same, but leases nothing yet.
    assert auctions.view("A")["environments"][ENV]["contract"]["slots"] == 8
    assert book.grant([ask("A", [1])])[0].refused == {1: "full"}
    assert auctions._outage() is True
    fence[0] = None
    assert auctions._outage() is False
    assert book.grant([ask("A", [1])])[0].leases


def test_a_dead_trainer_is_our_outage(contracted):
    from reliquary.validator.rl_buffer import STARVATION_DEAD_GAP_S, TrainingBuffer

    book, auctions, clock = contracted
    TrainingBuffer(book, clock=clock)
    assert auctions._outage() is False                     # no take yet: not down
    with book.transaction():
        book.db.execute("INSERT INTO rl_trainer_poll(id, at) VALUES(0, ?)", (clock.t,))
    assert auctions._outage() is False
    clock.t += STARVATION_DEAD_GAP_S + 1
    assert auctions._outage() is True


def test_rl_auction_task_unchanged(tmp_path):
    clock = Clock()
    auctions = contracts_for(clock, pricing="auction")
    book = book_for(tmp_path, clock, auctions)
    try:
        assert isinstance(auctions.auction(ENV), TokenAuction)
        assert "pricing" not in auctions.view()            # an auction task's view as before
        seen = []
        auctions.auction(ENV).observe_delivery = lambda *a, **kw: seen.append(kw.get("tokens"))
        auctions.delivered(ENV, "A", 1.0, None, tokens=999)
        assert seen == [1]                                 # the merit order still counts groups
        assert auctions.exit(ENV, "A") == "not_contract_priced"
        assert auctions.post_standing(ENV, "A", 0.5, 4, NOW) == "not_contract_priced"
        auctions.retire()                                  # no contract to end
        assert auctions.stopped() == "retired"
    finally:
        book.close()


def test_build_rl_async_wires_contracts(tmp_path, monkeypatch):
    from reliquary.validator.rl_async_service import build_rl_async, rl_async_settings
    from tests.unit.test_rl_auction import _auctioned, _rl_entry

    entry, env = _rl_entry()
    declared = _auctioned(entry, pricing="contract", contract_window_seconds=300)
    settings = rl_async_settings(declared, 0.4, max_tokens=lambda e: 4000)
    rl = build_rl_async(settings, path=tmp_path / "rl.sqlite3", grader=None, coldkey_of=lambda h: "COLD")
    try:
        contracts = rl.book.auctions.auction(env)
        assert isinstance(contracts, OrderContracts)
        assert rl.book.auctions.pricing == "contract" and rl.book.auctions.coldkey_of("x") == "COLD"
        assert contracts._market == f"rl|{env}" and contracts._window_seconds == 300
        assert contracts._demand.waiting_seconds(NOW) == 0.0          # no trainer wait open
        assert rl.book.auctions._db_path == str(tmp_path / "rl.sqlite3")
    finally:
        rl.close()


def test_a_passing_fence_still_names_the_window_or_a_missing_contract(contracted):
    book, auctions, clock = contracted
    auctions.admission = lambda: "trainer_starting"
    auctions.post_ask(ENV, "A", 0.5, 8)
    assert book.grant([ask("A", [1])])[0].refused == {1: "bidding"}          # the window, not "full"
    close_window(auctions, clock)
    assert book.grant([ask("B", [2])])[0].refused == {2: "not_contracted"}
    assert book.grant([ask("A", [3])])[0].refused == {3: "full"}             # contracted: the fence holds it


def test_an_unreadable_lease_book_is_logged_and_unknown(tmp_path, caplog):
    clock = Clock()
    auctions = contracts_for(clock)
    auctions._db_path = str(tmp_path / "missing.sqlite3")                    # read-only open of no file fails
    with caplog.at_level("WARNING", logger="reliquary.validator.rl_auction"):
        assert auctions._unsettled("A") is None                               # unknown, never a cap of 0
    assert "lease book read failed" in caplog.text
