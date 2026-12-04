"""One unattended collector payout pass: publish, pay, publish. No person in the loop.

Run by ``docker/payout-pass.timer`` every hour (``docker/payout-pass.service``). Each run:

1. publishes the receipts of earlier passes that are not public yet (a pass refuses to run while
   an executed receipt that paid is unpublished);
2. runs ``reliquary ledger pay --execute --unattended --signing-service``: obligations due at the
   day's pass (J+2 12:00 UTC) are announced by the payer, and batches announced a day earlier
   whose delay has passed are executed. A pass that finds nothing new plans nothing, so hourly
   runs announce once a day and execute each batch as soon as its 7,200 blocks have passed;
3. publishes the receipt it just wrote, whatever the pass's outcome.

Only one run at a time: a run that finds the lock held exits at once and does nothing.
The payer's key is in the payout signing service; this runner holds no key and no ceiling of its
own: the service's ceilings and the proxy's delay bound what a pass can move.

Settings, from the environment (``docker/.env.example.payout-pass``)::

    RELIQUARY_LEDGER_CMD       the command that runs ``reliquary`` (default: reliquary)
    PAYOUT_STATE_DIR           the journal, the receipts and the lock live here
    PAYOUT_COLLECTOR_COLDKEY   the collector's coldkey (SS58)
    PAYOUT_COLLECTOR_HOTKEY    the collector's hotkey (SS58)
    PAYOUT_PAYER               the payer (SS58), whose key the signing service holds
    PAYOUT_PAYER_DELAY         its proxy's delay in blocks (default 7200, never less)
    PAYOUT_NETWORK             an archive node (default: archive)
    PAYOUT_NETUID              default 81

plus what the ledger reads itself: R2 read access to the archives and the registry, R2 write
access to the public receipts prefix, and ``RELIQUARY_PAYOUT_SIGNER_URL``/``_CA``/``_CERT``/``_KEY``.

Exit codes: 0 the pass ran and its receipt is public; 3 the pass stopped (its receipt says why,
and is public if it settled anything); 1 publishing failed; 64 a setting is missing.
"""

from __future__ import annotations

import fcntl
import os
import shlex
import subprocess
import sys
from pathlib import Path

MIN_DELAY_BLOCKS = 7_200
EXIT_STOPPED, EXIT_PUBLISH, EXIT_SETTINGS = 3, 1, 64


def _refuse(message: str):
    print(f"payout-pass: {message}", file=sys.stderr, flush=True)
    raise SystemExit(EXIT_SETTINGS)


def _settings(env) -> dict:
    missing = [name for name in ("PAYOUT_STATE_DIR", "PAYOUT_COLLECTOR_COLDKEY", "PAYOUT_COLLECTOR_HOTKEY",
                                 "PAYOUT_PAYER") if not str(env.get(name) or "").strip()]
    if missing:
        _refuse(f"{', '.join(missing)} required")
    delay = str(env.get("PAYOUT_PAYER_DELAY") or MIN_DELAY_BLOCKS).strip()
    if not delay.isdigit() or int(delay) < MIN_DELAY_BLOCKS:
        _refuse(f"PAYOUT_PAYER_DELAY must be a number of blocks >= {MIN_DELAY_BLOCKS}")
    state = Path(str(env["PAYOUT_STATE_DIR"]).strip())
    return {
        "ledger": shlex.split(str(env.get("RELIQUARY_LEDGER_CMD") or "reliquary")),
        "state": state,
        "receipts": state / "receipts",
        "journal": state / "payout.sqlite",
        "coldkey": str(env["PAYOUT_COLLECTOR_COLDKEY"]).strip(),
        "hotkey": str(env["PAYOUT_COLLECTOR_HOTKEY"]).strip(),
        "payer": str(env["PAYOUT_PAYER"]).strip(),
        "delay": delay,
        "network": str(env.get("PAYOUT_NETWORK") or "archive").strip(),
        "netuid": str(env.get("PAYOUT_NETUID") or "81").strip(),
    }


def pay_command(s: dict) -> list[str]:
    return [*s["ledger"], "ledger", "pay", "--execute", "--unattended", "--signing-service",
            "--collector-coldkey", s["coldkey"], "--collector-hotkey", s["hotkey"],
            "--payer", s["payer"], "--payer-delay", s["delay"],
            "--journal", str(s["journal"]), "--receipts", str(s["receipts"]),
            "--network", s["network"], "--netuid", s["netuid"]]


def publish_command(s: dict) -> list[str]:
    return [*s["ledger"], "ledger", "publish", "--execute", "--receipts", str(s["receipts"])]


def run(env=None, *, call=subprocess.call) -> int:
    s = _settings(os.environ if env is None else env)
    s["receipts"].mkdir(parents=True, exist_ok=True)
    with open(s["state"] / "pass.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("payout-pass: another pass holds the lock; nothing done", flush=True)
            return 0
        if call(publish_command(s)) != 0:
            print("payout-pass: publishing earlier receipts failed; no pass", file=sys.stderr, flush=True)
            return EXIT_PUBLISH
        paid = call(pay_command(s))
        published = call(publish_command(s))
    if published != 0:
        print("payout-pass: publishing this pass's receipt failed", file=sys.stderr, flush=True)
        return EXIT_PUBLISH
    if paid != 0:
        print(f"payout-pass: the pass exited {paid}; its receipt says why", file=sys.stderr, flush=True)
        return EXIT_STOPPED if paid == EXIT_STOPPED else paid
    return 0


if __name__ == "__main__":
    sys.exit(run())
