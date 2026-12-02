"""Scheduled gamma payments from the signer hotkey's own deposit to one pinned service.

No request can start a payment. The signer decides alone, from three things: its
configuration, the chain at a finalized block, and its journal.

- The destination is fixed by configuration: one subnet, one service hotkey, and the url the
  chain must hold for that hotkey. A changed registry entry stops the payments.
- The amount is bounded per payment and per day of blocks, and by the deposit's own daily
  spend cap when the coldkey has set one.
- A spend cannot be undone, so its outcome is never guessed. Each payment is journalled before
  it is signed, and settled only by the chain's cumulative ``GammaSpent`` counter read at a
  finalized block. The extrinsic is mortal: once its era has passed in finalized blocks and
  the counter has not moved, it is known not to have landed. Until then nothing else is paid.

The mode is ``disabled`` unless the environment says otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Mapping

from reliquary.signer.backend import GammaChainState, SignerBackend
from reliquary.signer.journal import GammaPayment, JournalConflict, SignerJournal

logger = logging.getLogger(__name__)

GAMMA_RAO = 10**9
# The chain refuses a spend below 0.1 gamma unless it empties the deposit.
CHAIN_MIN_SPEND_RAO = GAMMA_RAO // 10
# A daily spend cap refills over this many blocks; the signer's own ceiling uses the same window.
DAY_BLOCKS = 7200
# Mortality of the spend extrinsic, in blocks. A power of two: the era encoding rounds up to one.
ERA_PERIOD = 64
# A payment counts against the ceiling from the block it was planned at until a day after the
# last block it could have landed in.
WINDOW_BLOCKS = DAY_BLOCKS + ERA_PERIOD
# After a submission, look again soon instead of waiting a whole interval.
FOLLOW_UP_SECONDS = 120.0
FIRST_PASS_DELAY_SECONDS = 30.0

# A link message is signed for ten minutes after the provider issued it.
LINK_MAX_AGE_SECONDS = 600
LINK_MAX_SKEW_SECONDS = 300
# What each placeholder of the link template may hold.
_LINK_FIELDS = {
    "hotkey": r"[1-9A-HJ-NP-Za-km-z]{46,50}",
    "account": r"[A-Za-z0-9._-]{1,80}",
    "netuid": r"[0-9]{1,5}",
    "timestamp": r"[0-9]{9,11}",
}

MODES = ("disabled", "observe", "live")
_SS58 = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{46,50}$")
_AMOUNT = re.compile(r"^[0-9]{1,10}(\.[0-9]{1,9})?$")
_PREFIX = "RELIQUARY_SIGNER_GAMMA_PAY_"


def parse_gamma(text: str, name: str) -> int:
    """A decimal string of gamma (at most nine decimals) as an exact number of gamma-rao."""
    text = str(text).strip()
    if not _AMOUNT.fullmatch(text):
        raise RuntimeError(f"{name} must be a decimal amount of gamma, at most nine decimals")
    try:
        return int(Decimal(text) * GAMMA_RAO)
    except InvalidOperation as exc:  # pragma: no cover - the pattern already excludes it
        raise RuntimeError(f"{name} is not a number") from exc


def format_gamma(rao: int) -> str:
    whole, part = divmod(int(rao), GAMMA_RAO)
    return f"{whole}.{part:09d}"


def link_pattern(template: str) -> re.Pattern:
    """The exact shape of the provider's link message, from a template with four placeholders.

    ``{hotkey}``, ``{account}``, ``{netuid}`` and ``{timestamp}`` appear once each, separated
    by literal text. Nothing else in a message may vary.
    """
    parts = re.split(r"\{([a-z]+)\}", str(template))
    literals, names = parts[0::2], parts[1::2]
    text = "".join(literals)
    if (
        sorted(names) != sorted(_LINK_FIELDS)
        or len(str(template)) > 300
        or not re.fullmatch(r"[ -z|~]*", text)  # printable ASCII without braces
        or len(text) < 20
        or not all(literals[1:-1])
    ):
        raise RuntimeError(
            f"{_PREFIX}LINK_TEMPLATE must hold {{hotkey}}, {{account}}, {{netuid}} and "
            "{timestamp} once each, separated by text"
        )
    pattern = re.escape(literals[0])
    for name, literal in zip(names, literals[1:]):
        pattern += f"(?P<{name}>{_LINK_FIELDS[name]})" + re.escape(literal)
    return re.compile(pattern)


class LinkRefused(Exception):
    """A link message the signer will not sign. ``reason`` is safe to return to the caller."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class GammaPayConfig:
    mode: str
    netuid: int
    service: str
    service_url: str
    max_per_day_rao: int
    max_per_spend_rao: int
    min_spend_rao: int
    keep_rao: int
    interval_seconds: float
    # The provider account the hotkey may be linked to, and the provider's link message.
    # Both unset: the signer signs no link message.
    link_account: str | None = None
    link_template: str | None = None

    def check_link_message(self, message: str, *, signer_hotkey: str, now: float) -> None:
        """Raise ``LinkRefused`` unless ``message`` links this hotkey to the pinned account."""
        if self.link_account is None or self.link_template is None:
            raise LinkRefused("gamma_link_operation_disabled")
        match = link_pattern(self.link_template).fullmatch(str(message))
        if match is None:
            raise LinkRefused("link_message_malformed")
        if match["hotkey"] != signer_hotkey:
            raise LinkRefused("link_hotkey_denied")
        if match["account"] != self.link_account:
            raise LinkRefused("link_account_denied")
        if int(match["netuid"]) != self.netuid:
            raise LinkRefused("link_netuid_denied")
        age = float(now) - int(match["timestamp"])
        if age > LINK_MAX_AGE_SECONDS or age < -LINK_MAX_SKEW_SECONDS:
            raise LinkRefused("link_message_stale")

    def public(self) -> dict:
        return {
            "link_account": self.link_account,
            "mode": self.mode,
            "netuid": self.netuid,
            "service": self.service,
            "service_url": self.service_url,
            "max_per_day_gamma": format_gamma(self.max_per_day_rao),
            "max_per_spend_gamma": format_gamma(self.max_per_spend_rao),
            "min_spend_gamma": format_gamma(self.min_spend_rao),
            "keep_gamma": format_gamma(self.keep_rao),
            "interval_seconds": self.interval_seconds,
        }


def gamma_pay_config_from_env(env: Mapping[str, str]) -> GammaPayConfig | None:
    """None when payments are disabled, which is the default. Anything malformed stops the signer."""

    def raw(name: str, default: str = "") -> str:
        value = str(env.get(_PREFIX + name) or "").strip()
        return value or default

    mode = raw("MODE", "disabled").lower()
    if mode not in MODES:
        raise RuntimeError(f"{_PREFIX}MODE must be one of {', '.join(MODES)}")
    if mode == "disabled":
        return None

    def required(name: str) -> str:
        value = raw(name)
        if not value:
            raise RuntimeError(f"{_PREFIX}{name} is required when gamma payments are not disabled")
        return value

    netuid_text = required("NETUID")
    if not netuid_text.isdigit() or int(netuid_text) > 65535:
        raise RuntimeError(f"{_PREFIX}NETUID must be a subnet number")
    service = required("SERVICE")
    if not _SS58.fullmatch(service):
        raise RuntimeError(f"{_PREFIX}SERVICE must be the ss58 address of the service hotkey")
    service_url = required("SERVICE_URL")
    if not re.fullmatch(r"https?://[!-~]{1,248}", service_url):
        raise RuntimeError(f"{_PREFIX}SERVICE_URL must be the http(s) url the chain holds")
    max_per_day = parse_gamma(required("MAX_PER_DAY"), _PREFIX + "MAX_PER_DAY")
    max_per_spend = (
        parse_gamma(raw("MAX_PER_SPEND"), _PREFIX + "MAX_PER_SPEND")
        if raw("MAX_PER_SPEND")
        else max_per_day
    )
    min_spend = parse_gamma(raw("MIN_SPEND", "1"), _PREFIX + "MIN_SPEND")
    keep = parse_gamma(raw("KEEP", "0"), _PREFIX + "KEEP")
    if min_spend < CHAIN_MIN_SPEND_RAO:
        raise RuntimeError(f"{_PREFIX}MIN_SPEND is below the chain's 0.1 gamma minimum")
    if max_per_spend < min_spend or max_per_day < max_per_spend:
        raise RuntimeError(
            f"{_PREFIX} limits must satisfy MIN_SPEND <= MAX_PER_SPEND <= MAX_PER_DAY"
        )
    interval_text = raw("INTERVAL_SECONDS", "3600")
    if not interval_text.isdigit() or not 60 <= int(interval_text) <= 86400:
        raise RuntimeError(f"{_PREFIX}INTERVAL_SECONDS must be between 60 and 86400")
    link_account, link_template = raw("LINK_ACCOUNT") or None, raw("LINK_TEMPLATE") or None
    if (link_account is None) != (link_template is None):
        raise RuntimeError(f"{_PREFIX}LINK_ACCOUNT and {_PREFIX}LINK_TEMPLATE go together")
    if link_account is not None:
        if not re.fullmatch(_LINK_FIELDS["account"], link_account):
            raise RuntimeError(f"{_PREFIX}LINK_ACCOUNT must be the provider's account identifier")
        link_pattern(link_template)
    return GammaPayConfig(
        mode=mode,
        netuid=int(netuid_text),
        service=service,
        service_url=service_url,
        max_per_day_rao=max_per_day,
        max_per_spend_rao=max_per_spend,
        min_spend_rao=min_spend,
        keep_rao=keep,
        interval_seconds=float(int(interval_text)),
        link_account=link_account,
        link_template=link_template,
    )


@dataclass(frozen=True)
class PaymentPlan:
    # None: nothing is paid in this pass, and ``reason`` says why.
    amount_rao: int | None
    reason: str


def plan_payment(config: GammaPayConfig, state: GammaChainState, used_rao: int) -> PaymentPlan:
    """What may be paid now. ``used_rao`` is what the journal already commits in the window."""
    if state.service_url is None:
        return PaymentPlan(None, "service_not_registered")
    if state.service_url != config.service_url:
        return PaymentPlan(None, "service_url_mismatch")
    if state.balance_rao is None:
        return PaymentPlan(None, "no_deposit")
    ceiling = config.max_per_day_rao
    if state.daily_spend_cap_rao is not None:
        ceiling = min(ceiling, state.daily_spend_cap_rao)
    budget = ceiling - int(used_rao)
    available = state.balance_rao - config.keep_rao
    if available < config.min_spend_rao:
        return PaymentPlan(None, "deposit_below_minimum")
    if budget < config.min_spend_rao:
        return PaymentPlan(None, "daily_ceiling_reached")
    amount = min(available, config.max_per_spend_rao, budget)
    if state.spend_allowance_rao is not None:
        # The chain refuses a spend above what the deposit's cap allows at this block. That
        # allowance refills with every block, so a later pass pays the rest.
        if state.spend_allowance_rao < config.min_spend_rao:
            return PaymentPlan(None, "deposit_cap_reached")
        amount = min(amount, state.spend_allowance_rao)
    return PaymentPlan(amount, "pay")


def resolve_open_payment(
    payment: GammaPayment, state: GammaChainState
) -> tuple[str, str] | None:
    """Settle an open payment from the finalized chain, or None while it may still land.

    ``state`` must be read for the payment's own subnet and service.
    """
    if payment.state == "prepared":
        # Recorded before signing, and marked ``submitting`` before sending: nothing left.
        return "failed", "never_signed"
    delta = state.spent_rao - payment.spent_before_rao
    if delta < 0:
        return "review", "spent_counter_went_back"
    if delta >= payment.amount_rao:
        extra = delta - payment.amount_rao
        return "finalized", "counter_confirmed" + (f";other_spends_rao={extra}" if extra else "")
    if payment.expires_block is None or state.block_number <= payment.expires_block:
        return None
    if delta == 0:
        return "failed", "expired_without_inclusion"
    return "review", f"partial_counter_delta_rao={delta}"


def _payment_public(payment: GammaPayment) -> dict:
    return {
        "payment_id": payment.payment_id,
        "netuid": payment.netuid,
        "service": payment.service,
        "amount_gamma": format_gamma(payment.amount_rao),
        "state": payment.state,
        "block_number": payment.block_number,
        "expires_block": payment.expires_block,
        "extrinsic_hash": payment.extrinsic_hash,
        "detail": payment.detail,
        "created_at": payment.created_at,
        "updated_at": payment.updated_at,
    }


class GammaPayer:
    """Runs the payment passes. ``chain_lock`` is the lock every chain write of the signer takes."""

    def __init__(
        self,
        *,
        config: GammaPayConfig,
        backend: SignerBackend,
        journal: SignerJournal,
        chain_lock: asyncio.Lock,
        clock=time.time,
        sleep=asyncio.sleep,
    ) -> None:
        if config.service == backend.hotkey_address:
            raise RuntimeError("the gamma payment service cannot be the signer's own hotkey")
        self.config = config
        self.backend = backend
        self.journal = journal
        self.chain_lock = chain_lock
        self._clock = clock
        self._sleep = sleep
        self._pass_lock = asyncio.Lock()
        self._last: dict | None = None

    def status(self) -> dict:
        open_payment = self.journal.gamma_open_payment()
        return {
            "config": self.config.public(),
            "signer_hotkey": self.backend.hotkey_address,
            "last_pass": self._last,
            "open_payment": None if open_payment is None else _payment_public(open_payment),
            "recent_payments": [_payment_public(p) for p in self.journal.gamma_recent_payments()],
        }

    async def run_once(self) -> str:
        """One pass. Returns a short outcome; never raises for a payment that may have landed."""
        async with self._pass_lock:
            try:
                outcome, block = await self._pass()
            except Exception as exc:
                self._last = {"at": self._clock(), "outcome": "error", "error": type(exc).__name__}
                raise
            self._last = {"at": self._clock(), "outcome": outcome, "finalized_block": block}
            return outcome

    async def _pass(self) -> tuple[str, int | None]:
        config = self.config
        open_payment = self.journal.gamma_open_payment()
        if open_payment is not None and open_payment.state == "review":
            return "review_required", None
        if open_payment is not None and open_payment.state != "prepared" and (
            open_payment.netuid != config.netuid or open_payment.service != config.service
        ):
            # Its counter is at another service: this configuration cannot settle it.
            self.journal.gamma_resolve(
                open_payment.payment_id, state="review", detail="service_changed_while_open"
            )
            logger.error(
                "gamma payment %d needs review: the pinned service changed while it was open",
                open_payment.payment_id,
            )
            return "review_required", None

        state = await self.backend.gamma_state(netuid=config.netuid, service=config.service)
        if open_payment is not None:
            verdict = resolve_open_payment(open_payment, state)
            if verdict is None:
                logger.info(
                    "gamma payment %d still open at block %d (expires after %s)",
                    open_payment.payment_id, state.block_number, open_payment.expires_block,
                )
                return "waiting_for_open_payment", state.block_number
            new_state, detail = verdict
            self.journal.gamma_resolve(open_payment.payment_id, state=new_state, detail=detail)
            log = logger.error if new_state == "review" else logger.info
            log(
                "gamma payment %d settled as %s (%s) amount=%s block=%d",
                open_payment.payment_id, new_state, detail,
                format_gamma(open_payment.amount_rao), state.block_number,
            )
            if new_state == "review":
                return "review_required", state.block_number
            if open_payment.state != "prepared" and new_state == "failed":
                # Sent and never included: whatever refused it is given a whole interval.
                return "previous_payment_not_included", state.block_number

        used = self.journal.gamma_window_used_rao(after_block=state.block_number - WINDOW_BLOCKS)
        plan = plan_payment(config, state, used)
        if plan.amount_rao is None:
            if plan.reason in ("service_not_registered", "service_url_mismatch"):
                logger.error(
                    "gamma payments stopped: %s for service %s on subnet %d",
                    plan.reason, config.service, config.netuid,
                )
            return plan.reason, state.block_number
        if config.mode != "live":
            logger.info(
                "gamma payment observed, nothing signed: amount=%s balance=%s used_in_window=%s",
                format_gamma(plan.amount_rao), format_gamma(state.balance_rao or 0),
                format_gamma(used),
            )
            return "observed", state.block_number

        try:
            payment_id = self.journal.gamma_prepare(
                netuid=config.netuid,
                service=config.service,
                amount_rao=plan.amount_rao,
                spent_before_rao=state.spent_rao,
                block_number=state.block_number,
            )
        except JournalConflict:
            return "waiting_for_open_payment", state.block_number
        signed = False

        def on_signed(extrinsic_hash: str) -> None:
            nonlocal signed
            self.journal.gamma_mark_submitting(
                payment_id,
                extrinsic_hash=extrinsic_hash,
                expires_block=state.block_number + ERA_PERIOD,
            )
            signed = True

        try:
            async with self.chain_lock:
                result = await self.backend.gamma_spend(
                    netuid=config.netuid,
                    service=config.service,
                    amount_rao=plan.amount_rao,
                    era_period=ERA_PERIOD,
                    era_current=state.block_number,
                    on_signed=on_signed,
                )
        except Exception as exc:
            if not signed:
                self.journal.gamma_resolve(
                    payment_id,
                    state="failed",
                    detail=f"not_signed:{type(exc).__name__}",
                    from_states=("prepared",),
                )
                logger.exception("gamma payment %d failed before signing", payment_id)
                return "signing_failed", state.block_number
            # It may have landed. The counter decides at a later pass; nothing else is paid.
            logger.exception("gamma payment %d outcome unknown after submission", payment_id)
            return "submitted_outcome_unknown", state.block_number
        if not signed:
            # The backend answered without reporting a signature: assume the worst.
            self.journal.gamma_resolve(
                payment_id, state="review", detail="backend_returned_without_signature"
            )
            logger.error("gamma payment %d needs review: no signature was reported", payment_id)
            return "review_required", state.block_number
        logger.info(
            "gamma payment %d submitted amount=%s service=%s subnet=%d included=%s message=%s",
            payment_id, format_gamma(plan.amount_rao), config.service, config.netuid,
            result.accepted, result.message,
        )
        return "submitted", state.block_number

    async def run_forever(self) -> None:
        delay = min(FIRST_PASS_DELAY_SECONDS, self.config.interval_seconds)
        while True:
            await self._sleep(delay)
            try:
                outcome = await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("gamma payment pass failed; no payment was started")
                outcome = "error"
            follow_up = outcome in (
                "submitted", "submitted_outcome_unknown", "waiting_for_open_payment",
            )
            delay = (
                min(FOLLOW_UP_SECONDS, self.config.interval_seconds)
                if follow_up
                else self.config.interval_seconds
            )


def _cli_link(message: str) -> int:
    """Sign a link message with the rule of the API route, from inside the signer container."""
    config = gamma_pay_config_from_env(os.environ)
    if config is None:
        print(json.dumps({"error": "gamma_link_operation_disabled"}))
        return 2
    from reliquary.signer.backend import BittensorSignerBackend

    def required(name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            raise SystemExit(f"{name} is required")
        return value

    backend = BittensorSignerBackend(
        wallet_name=required("BT_WALLET_NAME"),
        hotkey_name=required("BT_HOTKEY"),
        wallet_path=required("BT_WALLET_PATH"),
        network=required("BT_NETWORK"),
        expected_hotkey=required("RELIQUARY_SIGNER_EXPECTED_HOTKEY"),
    )
    try:
        config.check_link_message(message, signer_hotkey=backend.hotkey_address, now=time.time())
    except LinkRefused as refused:
        print(json.dumps({"error": refused.reason}))
        return 2
    signature = backend.sign_gamma_link(message.encode("utf-8"))
    print(
        json.dumps(
            {"hotkey": backend.hotkey_address, "message": message, "signature_hex": signature.hex()}
        )
    )
    return 0


def _cli(argv: list[str] | None = None) -> int:
    """Operator commands, run inside the signer container against its journal."""
    parser = argparse.ArgumentParser(prog="python -m reliquary.signer.gamma_pay")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="print the latest gamma payments of the journal")
    resolve = commands.add_parser(
        "resolve", help="settle a payment that needs review, after checking the chain yourself"
    )
    resolve.add_argument("--payment", type=int, required=True)
    resolve.add_argument("--as", dest="state", choices=("finalized", "failed"), required=True)
    resolve.add_argument("--note", required=True, help="what was checked, for the journal")
    link = commands.add_parser(
        "link", help="sign the provider's link message for the pinned account, on the signer host"
    )
    link.add_argument("--message", required=True)
    args = parser.parse_args(argv)

    if args.command == "link":
        return _cli_link(args.message)
    path = os.environ.get("RELIQUARY_SIGNER_JOURNAL", "").strip()
    if not path:
        parser.error("RELIQUARY_SIGNER_JOURNAL is required")
    journal = SignerJournal(path, recover_pending=False)
    try:
        if args.command == "resolve":
            payment = journal.gamma_open_payment()
            if payment is None or payment.payment_id != args.payment or payment.state != "review":
                print(json.dumps({"error": "that payment is not the one waiting for review"}))
                return 2
            journal.gamma_resolve(
                payment.payment_id,
                state=args.state,
                detail=f"operator:{args.note}",
                from_states=("review",),
            )
        print(
            json.dumps(
                {"recent_payments": [_payment_public(p) for p in journal.gamma_recent_payments(20)]},
                indent=2,
            )
        )
        return 0
    finally:
        journal.close()


if __name__ == "__main__":
    raise SystemExit(_cli())
