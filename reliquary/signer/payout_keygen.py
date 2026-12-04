"""Create the payer's key on the host that will hold it.

Run once, on the signing host, with the service's wallet folder writable:

    python -m reliquary.signer.payout_keygen

It writes the key file the payout service loads (``BT_WALLET_PATH``/``BT_WALLET_NAME``/
``hotkeys``/``RELIQUARY_PAYOUT_SIGNER_KEY_NAME``), readable by its owner alone, and prints the
key's address on one line. Nothing else is printed or written: no seed, no phrase, no copy.
The key never leaves the host and has no backup. A lost key is replaced by a new one and two
signatures of the collector's coldkey (``Proxy.remove_proxy``, ``Proxy.add_proxy``).

A key file that exists is never replaced: its address is printed again.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def create_payer_key(*, wallet_path: str, wallet_name: str, key_name: str) -> tuple[str, bool]:
    """(the key's address, whether this call created it)."""
    from bittensor_wallet import Keypair, Wallet

    for label, name in (("the wallet's name", wallet_name), ("the key's name", key_name)):
        if not _NAME.fullmatch(name):
            raise RuntimeError(f"{label} must be 1 to 64 letters, digits, dots, dashes or underscores")
    folder = Path(wallet_path).expanduser() / wallet_name / "hotkeys"
    key_file = folder / key_name
    wallet = Wallet(name=wallet_name, hotkey=key_name, path=str(Path(wallet_path).expanduser()))
    if key_file.exists():
        return str(wallet.hotkey.ss58_address), False
    folder.mkdir(parents=True, exist_ok=True)
    for directory in (folder.parent, folder):
        os.chmod(directory, 0o700)
    # The seed exists in this process and in the key file, nowhere else.
    keypair = Keypair.create_from_seed("0x" + os.urandom(32).hex())
    wallet.set_hotkey(keypair, encrypt=False, overwrite=False)
    os.chmod(key_file, 0o600)
    # Read back from the file: the address printed is the one the service will load.
    loaded = Wallet(name=wallet_name, hotkey=key_name, path=str(Path(wallet_path).expanduser())).hotkey
    if str(loaded.ss58_address) != str(keypair.ss58_address):
        raise RuntimeError("the key file does not read back as the key that was written")
    return str(loaded.ss58_address), True


def main() -> None:
    values = {}
    for name in ("BT_WALLET_PATH", "BT_WALLET_NAME", "RELIQUARY_PAYOUT_SIGNER_KEY_NAME"):
        values[name] = os.environ.get(name, "").strip()
        if not values[name]:
            raise SystemExit(f"{name} is required")
    try:
        address, created = create_payer_key(
            wallet_path=values["BT_WALLET_PATH"],
            wallet_name=values["BT_WALLET_NAME"],
            key_name=values["RELIQUARY_PAYOUT_SIGNER_KEY_NAME"],
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print("created" if created else "already there", file=sys.stderr)
    print(address)


if __name__ == "__main__":
    main()
