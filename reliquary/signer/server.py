"""Production entry point for signer-01."""

from __future__ import annotations

import logging
import json
import os
import ssl
from pathlib import Path


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def main() -> None:
    logging.basicConfig(
        level=getattr(
            logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO
        ),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    from reliquary.signer.backend import BittensorSignerBackend
    from reliquary.signer.gamma_pay import gamma_pay_config_from_env
    from reliquary.signer.journal import SignerJournal
    from reliquary.signer.payout_sign import (
        BittensorPayoutBackend,
        PayoutSigner,
        payout_sign_config_from_env,
    )
    from reliquary.signer.service import SignerPolicy, create_signer_app

    # Read first: a malformed payment configuration must stop the signer before it serves.
    gamma_pay = gamma_pay_config_from_env(os.environ)
    payout_config = payout_sign_config_from_env(os.environ)
    network = _required("BT_NETWORK")
    netuid = int(_required("BT_NETUID"))
    expected_hotkey = _required("RELIQUARY_SIGNER_EXPECTED_HOTKEY")
    policy = SignerPolicy(
        network=network,
        netuid=netuid,
        repo_id=_required("RELIQUARY_SIGNER_REPO_ID"),
        axon_ip=os.environ.get("RELIQUARY_SIGNER_AXON_IP", "").strip() or None,
        axon_port=(
            int(os.environ["RELIQUARY_SIGNER_AXON_PORT"])
            if os.environ.get("RELIQUARY_SIGNER_AXON_PORT", "").strip()
            else None
        ),
        rl_run=os.environ.get("RELIQUARY_SIGNER_RL_RUN", "").strip() or None,
    )
    if (policy.axon_ip is None) != (policy.axon_port is None):
        raise RuntimeError("axon IP and port must be configured together")
    backend = BittensorSignerBackend(
        wallet_name=_required("BT_WALLET_NAME"),
        hotkey_name=_required("BT_HOTKEY"),
        wallet_path=_required("BT_WALLET_PATH"),
        network=network,
        expected_hotkey=expected_hotkey,
    )
    journal = SignerJournal(_required("RELIQUARY_SIGNER_JOURNAL"))
    # The payer's key is a second file in the signer's wallet folder; a wrong one stops the signer.
    payout = (
        None
        if payout_config is None
        else PayoutSigner(
            config=payout_config,
            backend=BittensorPayoutBackend(
                wallet_name=_required("BT_WALLET_NAME"),
                wallet_path=_required("BT_WALLET_PATH"),
                network=network,
                config=payout_config,
            ),
            journal=journal,
        )
    )
    app = create_signer_app(
        policy=policy, backend=backend, journal=journal, gamma_pay=gamma_pay, payout=payout,
    )
    logging.getLogger(__name__).info(
        "gamma payments: %s",
        "disabled"
        if gamma_pay is None
        else json.dumps(gamma_pay.public(), sort_keys=True),
    )
    logging.getLogger(__name__).info(
        "payout signatures: %s",
        "disabled"
        if payout_config is None
        else json.dumps(payout_config.public(), sort_keys=True),
    )

    bind_ip = _required("RELIQUARY_SIGNER_HOST")
    port = int(os.environ.get("RELIQUARY_SIGNER_PORT", "8444"))
    cert = _required("RELIQUARY_SIGNER_TLS_CERT")
    key = _required("RELIQUARY_SIGNER_TLS_KEY")
    client_ca = _required("RELIQUARY_SIGNER_CLIENT_CA")

    health_file = Path(
        os.environ.get(
            "RELIQUARY_SIGNER_HEALTH_FILE",
            "/tmp/reliquary-signer-health.json",
        )
    )
    health_tmp = health_file.with_suffix(".tmp")
    health_tmp.write_text(
        json.dumps(
            {
                "status": "ready",
                "protocol_version": 1,
                "signer_hotkey": backend.hotkey_address,
                "network": network,
                "netuid": netuid,
                "gamma_pay_mode": "disabled" if gamma_pay is None else gamma_pay.mode,
                "payout_sign_mode": "disabled" if payout_config is None else payout_config.mode,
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
        app,
        host=bind_ip,
        port=port,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
        access_log=False,
        server_header=False,
        ssl_certfile=cert,
        ssl_keyfile=key,
        ssl_ca_certs=client_ca,
        ssl_cert_reqs=ssl.CERT_REQUIRED,
    )


if __name__ == "__main__":
    main()
