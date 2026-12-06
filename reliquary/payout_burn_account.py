"""The account the collector's surplus is burned through (docs/runbooks/collector-payouts.md, "Automatic burn").

One address for the whole system, written here alone: ``reliquary.constants.PAYOUT_BURN_COLDKEY`` reads it, and so
do the payer's signing service and the burner (``reliquary.signer.payout_sign``, ``reliquary.signer.payout_burn``),
whose image carries the signer's package and this module, not the constants. It imports nothing.

The payer moves the surplus there with one announced ``transfer_stake`` of the collector's stake, on the collector's
hotkey and subnet; the burner on the signing host, the only holder of this account's key, burns what each such
transfer credited. It is code, never the environment. None, the default: no burn transfer is planned, signed or
burned. Set by a release once the account exists on the signing host and its address was read there.
"""

PAYOUT_BURN_COLDKEY: str | None = None
