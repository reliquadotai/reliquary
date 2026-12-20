"""The independent watch on the payer's announcements, on fabricated cases: the announcements stand on the
fake delayed chain after a real pass, and its receipt is published as ``ledger publish`` would put it."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import bittensor as bt
import pytest
from async_substrate_interface.errors import SubstrateRequestException

from reliquary.ledger import archive_node, payout_chain, plan_check
from reliquary.ledger import watch as w
from reliquary.ledger.payout_chain import ProxySigner
from reliquary.ledger.receipts import INDEX_KEY, PUBLIC_PREFIX, index_entry, merge_index
from reliquary.ledger.verify import public_url
from tests.unit.test_ledger_payout import COLLECTOR, OWNERS, PAID, PAYER, DelayChain, _delay_pass, _ledger
from tests.unit.test_ledger_payout import payer_journal  # noqa: F401  (fixture)

BASE = "https://receipts.example"
DAY = w.PAYER_DELAY_BLOCKS


async def compose(transfers):
    """The fake chain's composition (``FakeDelaySigner.inner_call``): the hash of the transfers."""
    body = json.dumps([0] + [[coldkey, amount] for coldkey, amount in transfers]).encode()
    return "0x" + hashlib.blake2b(body, digest_size=32).hexdigest()


def _standing(payer_journal):
    """A pass that announced one batch: the chain where it stands, and the published receipt and index."""
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    announced = _delay_pass(obligations, payer_journal, chain)
    key = f"{PUBLIC_PREFIX}transfers/{announced['pass_day']}/announce.json"
    receipts = {key: json.loads(json.dumps(announced))}
    index = merge_index(None, [index_entry(r, k) for k, r in receipts.items()])
    (standing,) = chain.announcements
    return chain, index, receipts, standing, sum(o.amount_rao for o in obligations)


def _fetch(index, receipts):
    published = {public_url(BASE, INDEX_KEY): index, **{public_url(BASE, k): r for k, r in receipts.items()}}

    def fetch(url):
        if url not in published:
            raise OSError(f"404 {url}")
        return copy.deepcopy(published[url])
    return fetch


def _nothing_published(url):
    raise OSError(f"404 {url}")


def _watch(chain, fetch, **kwargs):
    return asyncio.run(w.watch(base_url=BASE, chain=chain, compose=compose, payer=PAYER,
                               collector_coldkey=COLLECTOR, fetch=fetch, **kwargs))


def test_a_published_announcement_checks_out(payer_journal):
    chain, index, receipts, standing, owed = _standing(payer_journal)
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_OK, (result.alerts, result.unread)
    assert result.announcements == 1 and result.open_rao == owed and result.head == chain.head


@pytest.mark.parametrize("funds", [147_000_000, 146_999_999, None])
def test_payer_funds_are_an_advisory_and_preserve_the_payment_verdict(funds):
    chain = DelayChain(stake_rao=0, owners={})

    async def fee_headroom(block, additional):
        assert (block, additional) == (chain.head, 2)
        if funds is None:
            raise OSError("balance read failed")
        return funds, 136_000_000

    chain.payer_announcement_funds = fee_headroom
    result = _watch(chain, _fetch(merge_index(None, []), {}), payer_fee_announcements=2,
                    payer_fee_buffer_rao=11_000_000)
    assert not result.unread and result.verdict() == "allowed"
    if funds == 147_000_000:
        assert result.code == w.EXIT_OK
    else:
        assert result.code == w.EXIT_ALERT
        assert result.alerts[0].startswith("payer fee headroom")


def test_an_announcement_no_receipt_names_is_an_alert_once_the_grace_is_over(payer_journal):
    chain, index, receipts, _, _ = _standing(payer_journal)
    stranger = "0x" + "ab" * 32
    chain.announcements.append({"real": COLLECTOR, "call_hash": stranger, "height": chain.head})
    # Its pass has not published yet: noted, not an alert.
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_OK and any(stranger in n and "not published yet" in n for n in result.notes)
    chain.head += w.GRACE_BLOCKS
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT
    (alert,) = result.alerts
    assert stranger in alert and "in no published receipt" in alert and "reject_announcement" in alert


def test_an_announcement_whose_published_amounts_are_not_what_was_announced_is_an_alert(payer_journal):
    chain, index, receipts, standing, _ = _standing(payer_journal)
    (receipt,) = receipts.values()
    batch = next(b for b in receipt["batches"] if b.get("announcement"))
    batch["transfers"][0]["amount_rao"] += 1
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT
    assert any(standing["call_hash"] in a and "not to the announced hash" in a for a in result.alerts)
    # Nothing it cannot vouch for is counted open.
    assert result.open_rao == 0


@pytest.mark.parametrize("later", [0, 3])
def test_one_call_listed_twice_is_an_alert_at_once(payer_journal, later):
    # An execution removes every copy whose delay has passed: copies from two blocks can pay twice, copies from one
    # block once. Said from the block the second lands, with no grace, either way.
    chain, index, receipts, standing, owed = _standing(payer_journal)
    chain.head += later
    chain.announcements.append({**standing, "height": standing["height"] + later})
    result = _watch(chain, _fetch(index, receipts), max_open_rao=10 * owed)
    assert result.code == w.EXIT_ALERT
    (alert,) = [a for a in result.alerts if "listed 2 times" in a]
    assert standing["call_hash"] in alert and f"block {standing['height'] + DAY}" in alert
    assert ("paid up to 2 times" in alert) if later else ("pays once" in alert)
    # Both copies are counted open: at most, both can be executed.
    assert result.open_rao == 2 * owed


def test_an_announcement_for_another_account_is_an_alert(payer_journal):
    chain, index, receipts, standing, _ = _standing(payer_journal)
    standing_elsewhere = {**standing, "real": "5SomeoneElse"}
    chain.announcements = [standing_elsewhere]
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT and any("not the collector's coldkey" in a for a in result.alerts)


@pytest.mark.parametrize("proxies, alert", [
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY},
      {"delegate": "5Other", "proxy_type": "Any", "delay": 0}], "a proxy this watch does not expect"),
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY - 1}], "not Transfer with at least"),
    ([{"delegate": PAYER, "proxy_type": "Any", "delay": DAY}], "not Transfer with at least"),
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY},
      {"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}], "2 proxies"),
])
def test_a_proxy_that_could_skip_the_announcements_is_an_alert(payer_journal, proxies, alert):
    chain, index, receipts, _, _ = _standing(payer_journal)
    chain.proxies = proxies
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT and any(alert in a for a in result.alerts), result.alerts


def test_no_proxy_is_noted_not_alerted(payer_journal):
    # The collector's coldkey took the proxy back (the veto): nothing announced can be executed.
    chain, index, receipts, _, _ = _standing(payer_journal)
    chain.proxies = []
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_OK and any("holds no proxy" in n for n in result.notes)


def test_an_announcement_left_standing_past_its_delay_is_an_alert(payer_journal):
    chain, index, receipts, standing, _ = _standing(payer_journal)
    chain.head = standing["height"] + DAY + w.LATE_BLOCKS - 1
    assert _watch(chain, _fetch(index, receipts)).code == w.EXIT_OK
    chain.head += 1
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT and any("still not executed" in a for a in result.alerts)


def test_more_alpha_open_than_allowed_is_an_alert(payer_journal):
    chain, index, receipts, _, owed = _standing(payer_journal)
    assert _watch(chain, _fetch(index, receipts), max_open_rao=owed).code == w.EXIT_OK
    result = _watch(chain, _fetch(index, receipts), max_open_rao=owed - 1)
    assert result.code == w.EXIT_ALERT and any("open at once" in a for a in result.alerts)


def test_a_receipt_that_does_not_add_up_is_an_alert(payer_journal):
    chain, index, receipts, _, _ = _standing(payer_journal)
    (receipt,) = receipts.values()
    receipt["paid"]["rao"] += 1
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT and any(a.startswith("receipts:") for a in result.alerts)


@pytest.mark.parametrize("published", [
    lambda index, receipts: {},                                         # nothing at the address
    lambda index, receipts: {INDEX_KEY: "<html>not json</html>"},       # not the plan
    lambda index, receipts: {INDEX_KEY: index},                         # the index, its receipt missing
])
def test_a_plan_that_cannot_be_read_is_reported_never_silent(payer_journal, published):
    chain, index, receipts, standing, _ = _standing(payer_journal)
    pages = {public_url(BASE, k): v for k, v in published(index, receipts).items()}

    def fetch(url):
        if url not in pages:
            raise OSError(f"404 {url}")
        return pages[url]

    result = _watch(chain, fetch)
    assert result.code == w.EXIT_UNREAD and any("receipts could not be read" in u for u in result.unread)
    # What stands on the chain is still said.
    assert result.announcements == 1 and any(standing["call_hash"] in n for n in result.notes)


# --- what an observation leaves the payer's pass free to announce ----------------------------------------------------

def _alerts_of_each_kind():
    """Each change to a standing, published batch, with the verdict the watch gives the payer's pass."""
    def proxies(*held):
        def change(chain, index, receipts, standing, owed):
            chain.proxies = list(held)
        return change

    def listed_twice(chain, index, receipts, standing, owed):
        chain.announcements.append(dict(standing))

    def for_another_account(chain, index, receipts, standing, owed):
        chain.announcements = [{**standing, "real": "5SomeoneElse"}]

    def in_no_receipt(chain, index, receipts, standing, owed):
        chain.announcements.append({"real": COLLECTOR, "call_hash": "0x" + "ab" * 32, "height": chain.head})
        chain.head += w.GRACE_BLOCKS

    def at_another_block(chain, index, receipts, standing, owed):
        standing["height"] += 1
        chain.head = standing["height"] + w.GRACE_BLOCKS

    def recipients_swapped(chain, index, receipts, standing, owed):
        (receipt,) = receipts.values()
        first, second = next(b for b in receipt["batches"] if b.get("announcement"))["transfers"][:2]
        first["coldkey"], second["coldkey"] = second["coldkey"], first["coldkey"]

    def transfers_unreadable(chain, index, receipts, standing, owed):
        (receipt,) = receipts.values()
        next(b for b in receipt["batches"] if b.get("announcement"))["transfers"][0]["amount_rao"] = "a lot"

    def no_transfers(chain, index, receipts, standing, owed):
        (receipt,) = receipts.values()
        next(b for b in receipt["batches"] if b.get("announcement"))["transfers"] = []

    def receipt_does_not_add_up(chain, index, receipts, standing, owed):
        (receipt,) = receipts.values()
        receipt["paid"]["rao"] += 1

    def attributed_differently(chain, index, receipts, standing, owed):
        # A second receipt of the same announcement, its transfers each naming the other's obligations, published
        # later, so listed first: read last, the first alone once left this "allowed".
        ((key, receipt),) = receipts.items()
        divergent = copy.deepcopy(receipt)
        divergent["as_of"] = receipt["as_of"] + 60
        first, second = next(b for b in divergent["batches"] if b.get("announcement"))["transfers"][:2]
        first["obligation_ids"], second["obligation_ids"] = second["obligation_ids"], first["obligation_ids"]
        again = key.replace("announce.json", "announce-again.json")
        receipts.clear()
        receipts.update({again: divergent, key: receipt})
        merged = merge_index(None, [index_entry(r, k) for k, r in receipts.items()])
        index.clear()
        index.update(merged)

    def late_in_its_execution(chain, index, receipts, standing, owed):
        chain.head = standing["height"] + DAY + w.LATE_BLOCKS

    other = {"delegate": "5Other", "proxy_type": "Any", "delay": 0}
    payer = {"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY}
    return [
        ("clear", None, {}, "allowed"),
        ("another delegate's proxy", proxies(payer, other), {}, "blocked (unexpected proxy)"),
        ("the payer's proxy too short", proxies({**payer, "delay": DAY - 1}), {}, "blocked (unexpected proxy)"),
        ("two proxies of the payer", proxies(payer, {**payer, "delay": 0}), {}, "blocked (unexpected proxy)"),
        ("listed twice", listed_twice, {}, "blocked (duplicate announcement)"),
        ("for another account", for_another_account, {}, "blocked (unknown announcement)"),
        ("in no receipt", in_no_receipt, {}, "blocked (unknown announcement)"),
        ("published at another block", at_another_block, {}, "blocked (unknown announcement)"),
        ("transfers that compose to another call", recipients_swapped, {}, "blocked (reconciliation)"),
        ("receipts that do not add up", receipt_does_not_add_up, {}, "blocked (receipts)"),
        ("two receipts that attribute it differently", attributed_differently, {}, "blocked (receipts)"),
        # Unreadable: taken out before anything reads it, a receipt problem.
        ("transfers that cannot be read", transfers_unreadable, {}, "blocked (receipts)"),
        # Well formed, but announcing nothing to pay: what it pays is not known.
        ("an announced batch with no transfers", no_transfers, {}, "blocked (reconciliation)"),
        ("above the open ceiling", None, {"max_open_rao": "owed - 1"}, "blocked (open cap)"),
        # Two classes, in their order: listed twice, so twice as much open as allowed.
        ("listed twice and above the ceiling", listed_twice, {"max_open_rao": "owed"},
         "blocked (duplicate announcement, open cap)"),
        # A batch every check bore out, only late in its execution: an alert that does not block.
        ("late in its execution", late_in_its_execution, {}, "allowed"),
    ]


@pytest.mark.parametrize("name, change, kwargs, verdict", _alerts_of_each_kind(),
                         ids=[case[0] for case in _alerts_of_each_kind()])
def test_each_alert_says_whether_it_blocks_new_announcements(payer_journal, name, change, kwargs, verdict):
    chain, index, receipts, standing, owed = _standing(payer_journal)
    if change is not None:
        change(chain, index, receipts, standing, owed)
    kwargs = {key: eval(value, {"owed": owed}) for key, value in kwargs.items()}  # noqa: S307 - the test's own
    result = _watch(chain, _fetch(index, receipts), **kwargs)
    assert not result.unread, result.unread
    assert (result.code == w.EXIT_OK) == (name == "clear"), result.alerts
    assert result.verdict() == verdict, result.alerts
    assert result.to_dict()["new_announcements"] == verdict


def test_two_receipts_of_one_late_announcement_say_it_late_once(payer_journal):
    chain, index, receipts, standing, owed = _standing(payer_journal)
    changes = {case[0]: case[1] for case in _alerts_of_each_kind()}
    changes["two receipts that attribute it differently"](chain, index, receipts, standing, owed)
    chain.head = standing["height"] + DAY + w.LATE_BLOCKS
    result = _watch(chain, _fetch(index, receipts))
    assert result.verdict() == "blocked (receipts)", result.alerts
    assert sum("still not executed" in a for a in result.alerts) == 1, result.alerts
    assert result.open_rao == owed


def test_an_alert_said_without_its_class_leaves_no_verdict():
    result = w.Watch(head=1)
    result.alert("owed and in no batch: 1 alpha", None)
    assert result.verdict() == "allowed"
    result.alerts.append("something said without its class")
    assert result.verdict() is None and result.to_dict()["new_announcements"] is None
    # A class that blocks says so, whatever else was said.
    result.alert("the payer holds 2 proxies", w.UNEXPECTED_PROXY)
    assert result.verdict() == "blocked (unexpected proxy)"
    with pytest.raises(ValueError, match="not a class that blocks"):
        result.alert("x", "something else")


@pytest.mark.parametrize("failure", ["raises", "hangs"])
def test_a_silent_node_is_reported_never_silent(payer_journal, failure):
    chain, index, receipts, _, _ = _standing(payer_journal)

    async def finalized_block():
        if failure == "raises":
            raise ConnectionError("node went away")
        await asyncio.sleep(10)

    chain.finalized_block = finalized_block
    result = _watch(chain, _fetch(index, receipts), timeout=0.05)
    assert result.code == w.EXIT_UNREAD and any("chain could not be read" in u for u in result.unread)
    assert result.head is None


def test_the_collectors_proxies_are_checked_when_the_payer_cannot_be_read(payer_journal):
    # The payer's account is not there (a wrong variable, a key not funded yet): its announcements cannot be read,
    # and a proxy that should not be on the collector's coldkey is still seen, and said first.
    chain, index, receipts, _, _ = _standing(payer_journal)

    async def payer_announcements(block):
        raise RuntimeError("the signing account reads {}: not an existing account")

    chain.payer_announcements = payer_announcements
    assert _watch(chain, _fetch(index, receipts)).code == w.EXIT_UNREAD
    chain.proxies = [*chain.proxies, {"delegate": "5Other", "proxy_type": "Any", "delay": 0}]
    result = _watch(chain, _fetch(index, receipts))
    assert result.code == w.EXIT_ALERT and any("does not expect: 5Other" in a for a in result.alerts)
    assert any("payer's announcements" in u for u in result.unread)


def test_with_its_receipts_unread_an_announcement_for_another_account_stays_an_alert(payer_journal):
    chain, _, _, standing, _ = _standing(payer_journal)
    chain.announcements = [{**standing, "real": "5SomeoneElse"}]
    result = _watch(chain, _nothing_published)
    assert result.code == w.EXIT_ALERT and any("not the collector's coldkey" in a for a in result.alerts)
    assert any("receipts could not be read" in u for u in result.unread)


def test_with_its_receipts_unread_an_announcement_left_standing_is_an_alert(payer_journal):
    chain, _, _, standing, _ = _standing(payer_journal)
    chain.head = standing["height"] + DAY + w.LATE_BLOCKS - 1
    result = _watch(chain, _nothing_published)
    assert result.code == w.EXIT_UNREAD and any("stands, unchecked" in n for n in result.notes)
    chain.head += 1
    result = _watch(chain, _nothing_published)
    assert result.code == w.EXIT_ALERT and any("still standing" in a for a in result.alerts)
    # Late in its execution only, which does not block; with its receipts unread, the observation is incomplete
    # anyway, and has no verdict step.
    assert result.verdict() == "allowed" and result.unread


def test_with_no_payer_only_the_collectors_proxies_are_read_and_any_is_an_alert(payer_journal):
    chain, _, _, _, _ = _standing(payer_journal)

    async def not_read(*args):
        raise AssertionError("with no payer, no announcement is read")

    def not_fetched(url):
        raise AssertionError("with no address, no receipt is read")

    chain.payer_announcements = not_read

    def look():
        return asyncio.run(w.watch(base_url=None, chain=chain, compose=not_read, payer=None,
                                   collector_coldkey=COLLECTOR, fetch=not_fetched))

    chain.proxies = []
    result = look()
    assert result.code == w.EXIT_OK and result.head == chain.head and any("holds no proxy" in n for n in result.notes)
    # Today's state, until the payer exists: any proxy, the payer's own included, is an alert.
    chain.proxies = [{"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY}]
    result = look()
    assert result.code == w.EXIT_ALERT and any(f"knows no payer yet: {PAYER}" in a for a in result.alerts)


def test_a_call_that_cannot_be_composed_is_unread(payer_journal):
    chain, index, receipts, _, _ = _standing(payer_journal)

    async def broken(transfers):
        raise ConnectionError("metadata unavailable")

    result = asyncio.run(w.watch(base_url=BASE, chain=chain, compose=broken, payer=PAYER,
                                 collector_coldkey=COLLECTOR, fetch=_fetch(index, receipts)))
    assert result.code == w.EXIT_UNREAD and any("could not be composed" in u for u in result.unread)


def test_the_watch_composes_a_batch_as_the_ledger_does():
    """The same SDK calls, in the same order, with the same arguments, and the same hash, as the payer's
    own ``ProxySigner.inner_call``."""
    calls: dict[str, list] = {"watch": [], "ledger": []}
    encoded = b"\x0b\x02the batch"

    class Subtensor:
        def __init__(self, who):
            self.who, self.substrate = who, self

        async def compose_call(self, module, function, params):
            calls[self.who].append((module, function, params))
            if function == "batch_all":
                return SimpleNamespace(data=SimpleNamespace(data=bytearray(encoded)),
                                       call_hash=hashlib.blake2b(encoded, digest_size=32).digest())
            return (module, function, json.dumps(params, sort_keys=True))

    transfers = [("5ColdA", 7), ("5ColdB", 11)]
    wallet = SimpleNamespace(coldkeypub=SimpleNamespace(ss58_address=PAYER))
    signer = ProxySigner(Subtensor("ledger"), wallet, netuid=81, collector_coldkey=COLLECTOR,
                         collector_hotkey="5CollectorHot")
    _, ledger_hash = asyncio.run(signer.inner_call([SimpleNamespace(coldkey=c, amount_rao=a) for c, a in transfers]))
    watch_hash = asyncio.run(w.batch_composer(Subtensor("watch"), netuid=81, collector_hotkey="5CollectorHot")(transfers))
    assert watch_hash == ledger_hash and calls["watch"] == calls["ledger"] and len(calls["watch"]) == 3


ADDRESSES = [bt.Keypair.create_from_uri(f"//WatchTest{n}").ss58_address for n in range(3)]


def _argv(**changes):
    values = {"--payer": ADDRESSES[0], "--collector-coldkey": ADDRESSES[1], "--collector-hotkey": ADDRESSES[2],
              "--base-url": BASE, "--max-open": "50", "--archives": "r2", **changes}
    return [part for name, value in values.items() if value is not None for part in (name, value)]


@pytest.mark.parametrize("result, code, complete", [
    (w.Watch(head=1), w.EXIT_OK, True),
    (w.Watch(head=1, alerts=["x"]), w.EXIT_ALERT, True),
    (w.Watch(unread=["y"]), w.EXIT_UNREAD, False),
    # The head read, not the rest: an incomplete observation.
    (w.Watch(head=1, unread=["y"]), w.EXIT_UNREAD, False),
    # Something found wrong is said first, whatever else could not be read; still incomplete.
    (w.Watch(alerts=["x"], unread=["y"]), w.EXIT_ALERT, False),
    (w.Watch(head=1, alerts=["x"], unread=["y"]), w.EXIT_ALERT, False),
])
def test_the_command_exits_with_what_it_found(result, code, complete, capsys):
    async def run(args):
        assert (args.payer, args.network, args.netuid, args.max_open) == (ADDRESSES[0], "finney", 81, 50.0)
        return result

    assert w.main([*_argv(), "--json"], run=run) == code
    printed = json.loads(capsys.readouterr().out)
    assert printed["code"] == code and printed["ok"] == (code == w.EXIT_OK)
    # What the report counts as an observation, read from what the command prints (the heartbeat's input).
    assert _report().complete(printed, code) is complete


@pytest.mark.parametrize("changes", [
    {"--payer": "not-an-address"},
    {"--collector-hotkey": ADDRESSES[0]},
])
def test_the_command_refuses_addresses_it_cannot_tell_apart(changes):
    async def run(args):
        raise AssertionError("nothing is read")

    assert w.main(_argv(**changes), run=run) == 64


def test_the_command_runs_with_no_payer_on_the_collectors_addresses_alone(capsys):
    async def run(args):
        assert (args.payer, args.base_url, args.max_open) == (None, None, None)
        return w.Watch(head=1)

    argv = _argv(**{"--payer": None, "--base-url": None, "--max-open": None, "--archives": None})
    assert w.main([*argv, "--json"], run=run) == w.EXIT_OK
    assert json.loads(capsys.readouterr().out)["code"] == w.EXIT_OK


@pytest.mark.parametrize("changes, said", [
    ({"--max-open": None}, "--max-open is required with --payer"),
    ({"--max-open": "0"}, "--max-open is required with --payer"),
    ({"--max-open": "a lot"}, "invalid float value"),
    ({"--base-url": None}, "--base-url is required with --payer"),
    # The plan the watch checks against is its own, recomputed from the archives: a payer without it is refused.
    ({"--archives": None}, "--archives is required with --payer"),
    ({"--collector-coldkey": None}, "--collector-coldkey"),
])
def test_a_payer_watched_without_its_receipts_or_its_ceiling_is_refused_and_said(changes, said, capsys):
    async def run(args):
        raise AssertionError("nothing is read")

    assert w.main([*_argv(**changes), "--json"], run=run) == w.EXIT_MISCONFIGURED
    printed = json.loads(capsys.readouterr().out)
    assert printed["code"] == w.EXIT_MISCONFIGURED and any(said in a for a in printed["alerts"]), printed


# --- the archive node, which may not have the head yet ------------------------------------------------------------------

GIVEN = "0x" + "cd" * 32
SECOND_KEY = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
SECOND = f"wss://bittensor.provider.example/ws?apikey={SECOND_KEY}"


SILENT = object()


class _ArchiveNode:
    """The archive node as the SDK reads it: each ask for a block's hash takes the next of ``answers`` (an exception
    is raised, ``SILENT`` is never answered), the last one from then on."""

    def __init__(self, answers):
        self.answers, self.asked, self.times_at, self.substrate = list(answers), [], [], self
        self.ws = SimpleNamespace(send=None, send_batch=None, retrieve=None)

    async def initialize(self):
        pass

    close = initialize

    async def get_block_hash(self, number):
        self.asked.append(number)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        if answer is SILENT:
            await asyncio.Event().wait()
        return answer

    async def get_timestamp(self, block_hash=None):
        self.times_at.append(block_hash)
        return datetime.fromtimestamp(1_795_000_000, tz=timezone.utc)


def _run_with_archive(monkeypatch, tmp_path, answers, *, second=None, recompute=None):
    """The command's own run (``_run``), with nothing owed or standing: what it found, the archive node, the blocks the
    plan was recomputed at and the pauses taken. The plan's first read is the real one, the head's time. ``second``:
    the node the second archive node's address opens; None: no address is set."""
    from reliquary import constants

    monkeypatch.setattr(constants, "PAYOUT_BURN_COLDKEY", None)
    head, node, recomputed, pauses, sleep = 9_668_721, _ArchiveNode(answers), [], [], asyncio.sleep
    live = SimpleNamespace(initialize=node.initialize, close=node.close)
    chain = DelayChain(stake_rao=0, owners={})
    chain.head = head

    async def recorded(*, head, chain, **reads):
        at = await chain.block_time(head)
        recomputed.append(head)
        return plan_check.Plan(obligations={}, rails={}, owners={}, subnet_owner=None, head=head, head_time=at)

    async def pause(seconds, result=None):
        if seconds:
            pauses.append(seconds)
        return await sleep(0, result)

    nodes = {"finney": live, "archive": node}
    if second is None:
        monkeypatch.delenv(archive_node.ARCHIVE_BACKUP_VARIABLE, raising=False)
    else:
        nodes[SECOND] = second
        monkeypatch.setenv(archive_node.ARCHIVE_BACKUP_VARIABLE, SECOND + "\n")
    monkeypatch.setattr(bt, "AsyncSubtensor", lambda network: nodes[network])
    monkeypatch.setattr(payout_chain, "SubtensorPayoutChain", lambda *args, **kwargs: chain)
    monkeypatch.setattr(plan_check, "recompute", recompute or recorded)
    monkeypatch.setattr(w, "read_public", lambda base_url, fetch: (merge_index(None, []), {}))
    monkeypatch.setattr(asyncio, "sleep", pause)
    args = w._parser().parse_args(["--payer", PAYER, "--collector-coldkey", COLLECTOR, "--collector-hotkey", "5Hot",
                                   "--base-url", BASE, "--max-open", "50", "--archives", str(tmp_path)])
    result = asyncio.run(w._run(args))
    assert result.head == head and set(node.asked) == {head}
    return result, node, recomputed, pauses


@pytest.mark.parametrize("empty", [0, 1, w.ARCHIVE_ASKS])
def test_the_plan_waits_for_the_archive_node_to_have_the_head(monkeypatch, tmp_path, empty):
    result, node, recomputed, pauses = _run_with_archive(monkeypatch, tmp_path, [None] * empty + [GIVEN])
    assert (result.code, result.unread, result.alerts) == (w.EXIT_OK, [], [])
    # At the head the watch read, by the hash the archive node gave for it.
    assert recomputed == [result.head] and node.times_at == [GIVEN]
    assert pauses == [w.ARCHIVE_PAUSE_SECONDS] * empty


def test_an_archive_node_that_never_has_the_head_leaves_the_plan_unread(monkeypatch, tmp_path):
    result, node, recomputed, pauses = _run_with_archive(monkeypatch, tmp_path, [None])
    assert result.code == w.EXIT_UNREAD and result.alerts == []
    assert result.unread == ["the plan could not be recomputed from the archives: ChainReadError: the node has no hash "
                             f"for block {result.head}"]
    assert recomputed == [] and node.times_at == []
    # The last ask, after the last pause, is the plan's own.
    assert len(node.asked) == w.ARCHIVE_ASKS + 1 and pauses == [w.ARCHIVE_PAUSE_SECONDS] * w.ARCHIVE_ASKS
    # More than two blocks' time, and far from the time the plan has.
    assert 2 * payout_chain.BLOCK_SECONDS < sum(pauses) <= 60 < w.PLAN_TIMEOUT_SECONDS / 5


@pytest.mark.parametrize("empty", [0, 1])
@pytest.mark.parametrize("error, said", [
    (SubstrateRequestException("Internal error"), "SubstrateRequestException: Internal error"),
    (SubstrateRequestException("Historical work rate limit exceeded"), "ChainRateLimited: the node refused the read"),
    (ConnectionError("closed"), "ConnectionError: closed"),
])
def test_an_error_of_the_archive_node_is_said_at_once_never_asked_again(monkeypatch, tmp_path, error, said, empty):
    result, node, recomputed, pauses = _run_with_archive(monkeypatch, tmp_path, [None] * empty + [error, GIVEN])
    assert result.code == w.EXIT_UNREAD and recomputed == []
    (unread,) = result.unread
    assert unread.startswith(f"the plan could not be recomputed from the archives: {said}")
    assert len(node.asked) == empty + 1 and len(pauses) == empty


# --- the second archive node ---------------------------------------------------------------------------------------------

def test_the_first_archive_node_alone_is_asked_when_it_gives_the_plan(monkeypatch, tmp_path):
    second = _ArchiveNode([GIVEN])
    result, node, recomputed, pauses = _run_with_archive(monkeypatch, tmp_path, [GIVEN], second=second)
    assert (result.code, result.unread, result.alerts) == (w.EXIT_OK, [], [])
    assert recomputed == [result.head] and node.times_at == [GIVEN] and second.asked == [] and pauses == []
    assert not any("second archive node" in note for note in result.notes)


@pytest.mark.parametrize("answer, said", [
    (None, "archive did not give it (ChainReadError: the node has no hash for block 9668721)"),
    (SubstrateRequestException("Internal error"), "archive did not give it (SubstrateRequestException: Internal error)"),
    (ConnectionError(), "archive did not give it (ConnectionError: no message)"),
])
def test_a_late_or_failing_archive_node_leaves_the_plan_to_the_second(monkeypatch, tmp_path, answer, said):
    second = _ArchiveNode([None, GIVEN])
    result, node, recomputed, pauses = _run_with_archive(monkeypatch, tmp_path, [answer], second=second)
    assert (result.code, result.unread, result.alerts) == (w.EXIT_OK, [], [])
    # The whole plan is the second's, at the same head, waited for there as on the first.
    assert recomputed == [result.head] and node.times_at == [] and second.times_at == [GIVEN]
    assert set(second.asked) == {result.head} and w.ARCHIVE_PAUSE_SECONDS in pauses
    (note,) = [note for note in result.notes if "second archive node" in note]
    assert said in note


def test_a_silent_archive_node_leaves_the_second_its_own_time(monkeypatch, tmp_path):
    second, watch, given = _ArchiveNode([GIVEN]), w.watch, []

    async def timed(**kwargs):
        given.append(kwargs["plan_timeout"])
        return await watch(**kwargs)
    monkeypatch.setattr(w, "PLAN_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(w, "watch", timed)
    result, node, recomputed, _ = _run_with_archive(monkeypatch, tmp_path, [SILENT], second=second)
    assert (result.code, result.unread, recomputed) == (w.EXIT_OK, [], [result.head])
    assert given == [0.4] and len(node.asked) == 1 and second.times_at == [GIVEN]
    assert any("archive did not give it (TimeoutError: no message)" in note for note in result.notes)


def test_the_second_archive_node_reuses_the_archives_the_first_read(monkeypatch, tmp_path):
    # The archives are the bucket's, not the node's: a plan the first node could not finish does not read them again.
    from reliquary.ledger import sources

    read, real = [], sources.DirectoryArchives

    class Counted(real):
        async def refs(self, **kwargs):
            read.append("refs")
            return await super().refs(**kwargs)

        async def closings(self, tasks, **kwargs):
            read.append("closings")
            return await super().closings(tasks, **kwargs)

    monkeypatch.setattr(sources, "DirectoryArchives", Counted)
    tried = []

    async def recompute(*, head, chain, archives, **reads):
        await archives.refs(work_from=0, full_tasks={})
        await archives.closings([], as_of=1.0)
        tried.append(head)
        if len(tried) == 1:
            raise ConnectionError("the first node dropped")
        at = await chain.block_time(head)
        return plan_check.Plan(obligations={}, rails={}, owners={}, subnet_owner=None, head=head, head_time=at)

    second = _ArchiveNode([GIVEN])
    result, _, _, _ = _run_with_archive(monkeypatch, tmp_path, [GIVEN], second=second, recompute=recompute)
    assert result.code == w.EXIT_OK and len(tried) == 2
    assert read == ["refs", "closings"]


def test_two_archive_nodes_that_fail_are_both_said_without_the_address_or_its_key(monkeypatch, tmp_path):
    second = _ArchiveNode([ConnectionError(f"refused at {SECOND} (path /ws?apikey={SECOND_KEY})")])
    result, _, recomputed, _ = _run_with_archive(monkeypatch, tmp_path, [None], second=second)
    assert result.code == w.EXIT_UNREAD and recomputed == []
    assert result.unread == [
        "the plan could not be recomputed from the archives: LookupError: neither archive node gave it. archive: "
        f"ChainReadError: the node has no hash for block {result.head}. The second: ConnectionError: refused at <the "
        "second archive node> (path /ws?apikey=<key>)"]
    assert SECOND_KEY not in json.dumps(result.to_dict()) and SECOND_KEY not in w.render(result)


def test_the_sdk_keeps_no_empty_hash_so_asking_again_asks_the_node(monkeypatch):
    from async_substrate_interface.async_substrate import AsyncSubstrateInterface

    given, requests, sleep = [None, None, GIVEN], [], asyncio.sleep

    async def wait():
        substrate = AsyncSubstrateInterface("ws://127.0.0.1:1", _mock=True)

        async def rpc_request(method, params, *args, **kwargs):
            requests.append((method, params))
            return {"result": given[len(requests) - 1]}

        substrate.rpc_request = rpc_request
        chain = plan_check.ArchiveChain(SimpleNamespace(substrate=substrate), netuid=81, collector_coldkey=COLLECTOR,
                                        collector_hotkey="5Hot", payer=PAYER)
        await w.archive_reaches(chain, 42)
        # The hash it gave is kept: the plan's reads are at it.
        return await chain.block_hash(42)

    monkeypatch.setattr(asyncio, "sleep", lambda seconds, result=None: sleep(0, result))
    assert asyncio.run(wait()) == GIVEN and requests == [("chain_getBlockHash", [42])] * 3


# --- the report: one issue, no repeat, a run that fails while something is wrong ----------------------------------

def _report():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "payout_watch_report.py"
    spec = importlib.util.spec_from_file_location("payout_watch_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = "https://github.example/run/1"


def test_an_alert_opens_one_issue_then_comments_only_what_changed():
    report = _report()
    wrong = {"head": 9, "announcements": 1, "alerts": ["announcement 0xab is in no published receipt"]}
    ((kind, title, text),) = report.plan(wrong, 1, RUN, None)
    assert kind == "create" and "ALERT" in title and "reject_announcement" in text and RUN in text
    issue = {"number": 7, "body": text, "comments": []}
    # The same alert an hour later: said already, nothing repeated (the run still fails).
    assert report.plan({**wrong, "head": 300}, 1, RUN, issue) == []
    worse = {**wrong, "alerts": [*wrong["alerts"], "the payer holds 2 proxies"]}
    ((kind, number, again),) = report.plan(worse, 1, RUN, issue)
    assert (kind, number) == ("comment", 7) and "2 proxies" in again


def test_a_watch_that_cannot_read_is_reported_and_clear_is_said_once():
    report = _report()
    ((kind, title, text),) = report.plan({"unread": ["the chain could not be read"]}, 2, RUN, None)
    assert kind == "create" and "CANNOT READ" in title and "cannot read: the chain" in text
    issue = {"number": 7, "body": text, "comments": []}
    ((kind, number, clear),) = report.plan({"head": 12}, 0, RUN, issue)
    assert kind == "comment" and clear.startswith("Clear")
    assert report.plan({"head": 13}, 0, RUN, {**issue, "comments": [{"body": clear}]}) == []
    # Nothing open and nothing wrong: nothing to say.
    assert report.plan({"head": 13}, 0, RUN, None) == []


def test_a_watch_that_did_not_run_says_why_in_its_issue():
    report = _report()
    ((kind, title, text),) = report.plan({"alerts": ["the watch is not configured to run: --max-open is required"]},
                                         64, RUN, None)
    assert kind == "create" and title == "Payout watch: MISCONFIGURED" and "PAYOUT_WATCH_MAX_OPEN" in text


def _gh_recorder(report, monkeypatch, calls):
    def gh(*args):
        calls.append(args)
        return "[]" if args[:2] == ("issue", "list") else ""

    monkeypatch.setattr(report, "_gh", gh)


@pytest.mark.parametrize("code", ["", "1", "0"])
def test_a_run_whose_watch_printed_nothing_cannot_read_whatever_its_code(code, tmp_path, monkeypatch):
    # No code: the install failed. 1 and nothing printed: a crash (an import that fails), not an alert found.
    report, calls = _report(), []
    _gh_recorder(report, monkeypatch, calls)
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert report.main([str(tmp_path / "missing.json"), code, RUN]) == 0
    created = next(c for c in calls if c[:2] == ("issue", "create"))
    assert created[created.index("--title") + 1] == "Payout watch: CANNOT READ"
    assert "the run printed no result" in created[-1]
    # Its report is written, but it observed nothing: the heartbeat does not count it.
    assert outputs.read_text() == "observed=false\n"


WATCHED = {"collector_coldkey": ADDRESSES[1], "payer": ADDRESSES[0]}


@pytest.mark.parametrize("result, code, observed", [
    # A complete observation, whatever it found, named with what was watched.
    ({"head": 12, **WATCHED}, "0", f"Observed: collector {ADDRESSES[1]} payer {ADDRESSES[0]} block 12"),
    ({"head": 12, **WATCHED, "alerts": ["the payer holds 2 proxies"]}, "1",
     f"Observed: collector {ADDRESSES[1]} payer {ADDRESSES[0]} block 12"),
    ({"head": 12, "collector_coldkey": ADDRESSES[1], "payer": None}, "0",
     f"Observed: collector {ADDRESSES[1]} payer none block 12"),
    # Incomplete: the head read, not the rest. Reported, never counted as an observation.
    ({"head": 12, **WATCHED, "unread": ["the chain could not be read (the payer's announcements): timeout"]}, "2",
     None),
    ({"head": 12, **WATCHED, "unread": ["the receipts' index could not be read: HTTP 404"]}, "2", None),
    ({"head": 12, **WATCHED, "alerts": ["the payer holds 2 proxies"],
      "unread": ["the receipts' index could not be read: HTTP 404"]}, "1", None),
    ({"head": None, **WATCHED, "unread": ["the chain could not be read (head): timeout"]}, "2", None),
    ({"head": None, **WATCHED, "alerts": ["the watch is not configured to run: --max-open is required"]}, "64", None),
    # Nothing says what was watched, or not an address: no name to give, not counted.
    ({"head": 12}, "0", None),
    ({"head": 12, "collector_coldkey": ADDRESSES[1], "payer": "x y"}, "0", None),
])
def test_the_report_says_whether_the_watch_observed_once_the_issue_is_written(result, code, observed, tmp_path,
                                                                             monkeypatch):
    report, calls = _report(), []
    _gh_recorder(report, monkeypatch, calls)
    path, outputs = tmp_path / "watch.json", tmp_path / "outputs"
    path.write_text(json.dumps(result))
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    # It exits 0 once the issue says what it must: the workflow's last step fails the run while something is wrong.
    assert report.main([str(path), code, RUN]) == 0
    assert outputs.read_text() == (f"observed=true\nobserved_name={observed}\n" if observed else "observed=false\n")


VERDICTS = [
    ("allowed", "New announcements: allowed"),
    ("blocked (open cap)", "New announcements: blocked (open cap)"),
    ("blocked (duplicate announcement, open cap, receipts, reconciliation, unexpected proxy, unknown announcement)",
     "New announcements: blocked (duplicate announcement, open cap, receipts, reconciliation, unexpected proxy, "
     "unknown announcement)"),
    # Anything else names no step: the pass then announces nothing.
    (None, None), (1, None), ("", None), ("allowed ", None), ("Allowed", None), ("blocked ()", None),
    ("blocked", None), ("blocked (open cap, duplicate announcement)", None), ("blocked (open cap, open cap)", None),
    ("blocked (a debt late)", None), ("blocked (open cap)\nobserved=true", None),
    # The classes right, the form not.
    ("blocked (open cap]", None), ("blockedX(open cap)", None), ("blocked  (open cap)", None),
]


@pytest.mark.parametrize("said, name", VERDICTS)
def test_the_verdict_step_is_named_only_with_a_verdict_of_the_contracts_form(said, name):
    report = _report()
    assert report.verdict_name({"head": 12, **WATCHED, "new_announcements": said}) == name
    if name is not None:
        assert report.VERDICT_NAME.fullmatch(name)


def test_the_report_and_the_watch_hold_the_same_classes_in_the_same_order():
    assert _report().VERDICT_CLASSES == w.BLOCKING_CLASSES == tuple(sorted(w.BLOCKING_CLASSES))
    assert len(set(w.BLOCKING_CLASSES)) == 6


@pytest.mark.parametrize("result, code, verdict", [
    # A complete observation: the verdict step beside the Observed step, blocked or not.
    ({"head": 12, **WATCHED, "new_announcements": "allowed"}, "0", "New announcements: allowed"),
    ({"head": 12, **WATCHED, "alerts": ["owed and in no batch: 1 alpha"], "new_announcements": "allowed"}, "1",
     "New announcements: allowed"),
    ({"head": 12, **WATCHED, "alerts": ["the payer holds 2 proxies"],
      "new_announcements": "blocked (unexpected proxy)"}, "1", "New announcements: blocked (unexpected proxy)"),
    # No verdict, or one not of the contract's form: observed, and no verdict step.
    ({"head": 12, **WATCHED, "alerts": ["x"], "new_announcements": None}, "1", None),
    ({"head": 12, **WATCHED}, "0", None),
    ({"head": 12, **WATCHED, "new_announcements": "blocked (late)"}, "1", None),
])
def test_the_report_names_the_verdict_step_beside_a_complete_observation(result, code, verdict, tmp_path,
                                                                        monkeypatch):
    report, calls = _report(), []
    _gh_recorder(report, monkeypatch, calls)
    path, outputs = tmp_path / "watch.json", tmp_path / "outputs"
    path.write_text(json.dumps(result))
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert report.main([str(path), code, RUN]) == 0
    observed = f"observed=true\nobserved_name=Observed: collector {ADDRESSES[1]} payer {ADDRESSES[0]} block 12\n"
    assert outputs.read_text() == observed + (f"verdict_name={verdict}\n" if verdict else "")


@pytest.mark.parametrize("result, code", [
    # An incomplete read gives no verdict step, whatever verdict it carries: an announcement late with its receipts
    # unread is an alert that does not block, but nothing else was checked.
    ({"head": 12, **WATCHED, "alerts": ["announcement 0x01 (block 1): executable since block 7201 and still standing"],
      "unread": ["the published receipts could not be read"], "new_announcements": "allowed"}, "1"),
    ({"head": None, **WATCHED, "new_announcements": "allowed"}, "2"),
    ({"head": 12, "collector_coldkey": ADDRESSES[1], "payer": "x y", "new_announcements": "allowed"}, "0"),
])
def test_an_incomplete_observation_has_no_verdict_step(result, code, tmp_path, monkeypatch):
    report, calls = _report(), []
    _gh_recorder(report, monkeypatch, calls)
    path, outputs = tmp_path / "watch.json", tmp_path / "outputs"
    path.write_text(json.dumps(result))
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert report.main([str(path), code, RUN]) == 0
    assert outputs.read_text() == "observed=false\n"


def test_the_command_prints_the_verdict_the_report_names(capsys):
    async def run(args):
        result = w.Watch(head=12)
        result.alert("owed and in no batch: 1 alpha", None)
        result.alert("3 alpha announced and open at once, above the 2 alpha this watch allows", w.OPEN_CAP)
        return result

    assert w.main([*_argv(), "--json"], run=run) == w.EXIT_ALERT
    printed = json.loads(capsys.readouterr().out)
    assert printed["new_announcements"] == "blocked (open cap)"
    named = {**printed, "collector_coldkey": ADDRESSES[1], "payer": ADDRESSES[0]}
    assert _report().verdict_name(named) == "New announcements: blocked (open cap)"


def test_a_report_that_cannot_write_its_issue_fails_and_says_nothing_observed(tmp_path, monkeypatch):
    report = _report()

    def gh(*args):
        raise subprocess.CalledProcessError(1, ["gh", *args], stderr="issues are disabled")

    monkeypatch.setattr(report, "_gh", gh)
    path, outputs = tmp_path / "watch.json", tmp_path / "outputs"
    path.write_text(json.dumps({"head": 12, "alerts": ["the payer holds 2 proxies"]}))
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    with pytest.raises(subprocess.CalledProcessError):
        report.main([str(path), "1", RUN])
    assert not outputs.exists()


def test_the_verdict_step_stands_beside_the_observed_step_under_its_condition():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    steps = yaml.safe_load((root / ".github" / "workflows" / "payout-watch.yml").read_text())["jobs"]["watch"]["steps"]
    names = [str(step.get("name")) for step in steps]
    observed = names.index("${{ steps.report.outputs.observed_name || 'Observed' }}")
    verdict = steps[observed + 1]
    assert verdict["name"] == "${{ steps.report.outputs.verdict_name || 'New announcements' }}"
    # On the Observed step's own success, not on what made it run: a step that ran and failed leaves no verdict.
    assert steps[observed]["id"] == "observed"
    assert " ".join(verdict["if"].split()) == (
        "${{ always() && steps.observed.outcome == 'success' && steps.report.outputs.verdict_name != '' }}")
    # Unnamed by the report, the step is skipped, and its bare name is no verdict.
    assert not _report().VERDICT_NAME.fullmatch("New announcements")


# --- what the workflows run is what was reviewed ------------------------------------------------------------------

def test_the_watch_runs_on_actions_pinned_by_commit_and_dependencies_pinned_by_hash():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for name in ("payout-watch.yml", "payout-watch-heartbeat.yml"):
        uses = re.findall(r"uses:\s*(\S+)", (root / ".github" / "workflows" / name).read_text())
        assert uses and all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses), (name, uses)
    locked = (root / "scripts" / "payout_watch_requirements.txt").read_text()
    # The bucket's client, for the archives the watch recomputes the plan from.
    assert re.search(r"^aiobotocore==", locked, re.MULTILINE)
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==(\S+) \\\n((?:\s+--hash=sha256:[0-9a-f]{64}(?: \\)?\n)+)", locked, re.MULTILINE)
    assert len(pins) == len(re.findall(r"^[A-Za-z0-9_.-]+==", locked, re.MULTILINE)) > 10
    # The same SDK as the package itself.
    (pinned,) = re.findall(r'"bittensor==([^"]+)"', (root / "pyproject.toml").read_text())
    assert ("bittensor", pinned) in {(name, version) for name, version, _ in pins}


def test_only_the_watchs_read_step_holds_the_bucket_key_and_its_session_token():
    # A temporary key comes with its session token: the read step passes it beside the key, as the bucket's client
    # reads it (R2_SESSION_TOKEN), and no other step holds any secret.
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "payout-watch.yml").read_text()
    steps = re.split(r"\n      - (?=name: )", text)
    (read,) = [s for s in steps if s.startswith("name: Read the chain and the receipts")]
    assert re.findall(r"^          (\w+): \$\{\{ secrets\.(\w+) \}\}$", read, re.MULTILINE) == [
        ("PAYOUT_WATCH_R2_BUNDLE", "PAYOUT_WATCH_R2_BUNDLE"), ("R2_ACCOUNT_ID", "PAYOUT_WATCH_R2_ACCOUNT_ID"), ("R2_ACCESS_KEY_ID", "PAYOUT_WATCH_R2_ACCESS_KEY_ID"),
        ("R2_SECRET_ACCESS_KEY", "PAYOUT_WATCH_R2_SECRET_ACCESS_KEY"),
        ("R2_SESSION_TOKEN", "PAYOUT_WATCH_R2_SESSION_TOKEN"),
        ("PAYOUT_ARCHIVE_BACKUP", "PAYOUT_WATCH_ARCHIVE_BACKUP")]
    assert all("secrets." not in s for s in steps if s is not read)
    # The second archive node's rate is no secret, and comes with its address.
    rate = f"          {archive_node.BACKUP_RATE_VARIABLE}: ${{{{ vars.PAYOUT_WATCH_ARCHIVE_BACKUP_RATE }}}}\n"
    assert rate in read and archive_node.ARCHIVE_BACKUP_VARIABLE == "PAYOUT_ARCHIVE_BACKUP"
