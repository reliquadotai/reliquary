"""The payer's signing service: a process of its own, with its own listener and client CA.

It serves the payout operation (``reliquary.signer.payout_sign``) and nothing else. The signer
that holds the validator hotkey does not serve it, and does not hold the payer's key: the two
run from the same image, each with its own key, journal, certificates and system user.

Admission is by certificate authority. A client is let in when its certificate is signed by
this service's client CA, so that CA signs the certificate of the machine that runs
``reliquary ledger pay`` and no other. A certificate of the signer's CA does not connect here,
and one of this CA does not connect to the signer.
"""

from __future__ import annotations

import json
import logging
import os
import ssl
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from reliquary.signer.payout_sign import (
    PayoutRefused,
    PayoutSigner,
    payout_sign_config_from_env,
)
from reliquary.signer.protocol import PayoutSignRequest, PayoutSignResponse

logger = logging.getLogger(__name__)

_PREFIX = "RELIQUARY_PAYOUT_SIGNER_"
DEFAULT_PORT = 8445
DEFAULT_HEALTH_FILE = "/tmp/reliquary-payout-signer-health.json"
MAX_STATUS_ROWS = 100


def create_payout_app(payout: PayoutSigner | None) -> FastAPI:
    """The payout operation's two routes. ``payout`` is None while the service is disabled."""
    app = FastAPI(
        title="Reliquary payout signer", docs_url=None, redoc_url=None, openapi_url=None,
    )

    @app.get("/v1/payout/sign/status")
    async def payout_sign_status(limit: int = Query(default=10, ge=1, le=MAX_STATUS_ROWS)) -> dict:
        """Read-only: the pinned collector, the limits and the latest announcements."""
        if payout is None:
            return {"config": {"mode": "disabled"}, "recent": []}
        return payout.status(limit)

    @app.post("/v1/payout/sign")
    async def sign_payout(request: PayoutSignRequest) -> PayoutSignResponse:
        """The payer's signature for one batch: its announcement, its execution or its removal."""
        if payout is None:
            raise HTTPException(status_code=403, detail="payout_operation_disabled")
        try:
            return await payout.sign(request)
        except PayoutRefused as exc:
            raise HTTPException(status_code=exc.status, detail=exc.reason) from exc
        except Exception as exc:
            logger.exception("payout signing failed operation=%s", request.operation_id[:12])
            raise HTTPException(status_code=503, detail="payout_signing_failed") from exc

    return app


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper())
    from reliquary.signer.journal import SignerJournal

    # Read first: a malformed configuration must stop the service before it serves.
    config = payout_sign_config_from_env(os.environ)
    network = _required("BT_NETWORK")
    bind_ip = _required(_PREFIX + "HOST")
    port = int(os.environ.get(_PREFIX + "PORT", str(DEFAULT_PORT)))
    cert = _required(_PREFIX + "TLS_CERT")
    key = _required(_PREFIX + "TLS_KEY")
    client_ca = _required(_PREFIX + "CLIENT_CA")

    payout = None
    if config is not None:
        from reliquary.signer.payout_sign import BittensorPayoutBackend

        # A key file that is not the configured payer stops the service here.
        payout = PayoutSigner(
            config=config,
            backend=BittensorPayoutBackend(
                wallet_name=_required("BT_WALLET_NAME"),
                wallet_path=_required("BT_WALLET_PATH"),
                network=network,
                config=config,
            ),
            journal=SignerJournal(_required(_PREFIX + "JOURNAL")),
        )
    logger.info(
        "payout signatures: %s",
        "disabled" if config is None else json.dumps(config.public(), sort_keys=True),
    )

    health_file = Path(os.environ.get(_PREFIX + "HEALTH_FILE", DEFAULT_HEALTH_FILE))
    health_tmp = health_file.with_suffix(".tmp")
    health_tmp.write_text(
        json.dumps(
            {
                "status": "ready",
                "protocol_version": 1,
                "network": network,
                "payout_sign_mode": "disabled" if config is None else config.mode,
                "payer": None if config is None else config.payer,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    os.chmod(health_tmp, 0o600)
    os.replace(health_tmp, health_file)

    import uvicorn

    uvicorn.run(
        create_payout_app(payout),
        host=bind_ip,
        port=port,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
        access_log=False,
        server_header=False,
        ws="none",
        ssl_certfile=cert,
        ssl_keyfile=key,
        ssl_ca_certs=client_ca,
        ssl_cert_reqs=ssl.CERT_REQUIRED,
    )


if __name__ == "__main__":
    main()
