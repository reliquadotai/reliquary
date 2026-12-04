"""Real TLS: the payout service lets in a certificate of its own client CA, and no other.

Two certificate authorities stand for the two services of the signing host: the validator
signer's and the payout service's. A certificate of one does not connect to the other, in
either direction. The payout client then asks for a signature over the real handshake.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import ipaddress
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

pytest.importorskip("cryptography")
bt = pytest.importorskip("bittensor")

from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID  # noqa: E402

from reliquary.signer.journal import SignerJournal  # noqa: E402
from reliquary.signer.payout_client import PayoutSignerClient, PayoutSignerRefused  # noqa: E402
from reliquary.signer.payout_server import create_payout_app  # noqa: E402
from reliquary.signer.payout_sign import (  # noqa: E402
    DAY_BLOCKS,
    PayoutChainView,
    PayoutSignConfig,
    PayoutSignature,
    PayoutSigner,
)
from reliquary.signer.service import SignerPolicy, create_signer_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ALPHA = 10**9
PAYER = bt.Keypair.create_from_uri("//MtlsPayer").ss58_address
COLLECTOR = bt.Keypair.create_from_uri("//MtlsCollector").ss58_address
COLLECTOR_HOT = bt.Keypair.create_from_uri("//MtlsCollectorHot").ss58_address
MINER = bt.Keypair.create_from_uri("//MtlsMiner").ss58_address
HEAD = 2_000_000
CALL_HASH = "0x" + "5a" * 32


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _certificate(subject, issuer, public_key, signing_key, *, ca: bool, usage=None):
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject).issuer_name(issuer).public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True)
    )
    if usage is not None:
        builder = builder.add_extension(x509.ExtendedKeyUsage([usage]), critical=False)
    if usage == ExtendedKeyUsageOID.SERVER_AUTH:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
    return builder.sign(signing_key, hashes.SHA256())


def _pem_key(key) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    )


def make_pki(folder: Path, label: str) -> SimpleNamespace:
    """One authority with a server certificate for 127.0.0.1 and one client certificate."""
    folder.mkdir(parents=True)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = _certificate(_name(f"{label} CA"), _name(f"{label} CA"), ca_key.public_key(), ca_key, ca=True)
    paths = {"ca": folder / "ca.crt"}
    paths["ca"].write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    for role, usage in (("server", ExtendedKeyUsageOID.SERVER_AUTH), ("client", ExtendedKeyUsageOID.CLIENT_AUTH)):
        key = ec.generate_private_key(ec.SECP256R1())
        certificate = _certificate(_name(f"{label} {role}"), ca.subject, key.public_key(), ca_key,
                                   ca=False, usage=usage)
        paths[f"{role}_cert"], paths[f"{role}_key"] = folder / f"{role}.crt", folder / f"{role}.key"
        paths[f"{role}_cert"].write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        paths[f"{role}_key"].write_bytes(_pem_key(key))
        os.chmod(paths[f"{role}_key"], 0o600)
    return SimpleNamespace(**{name: str(path) for name, path in paths.items()})


def client_context(server_pki, client_pki=None) -> ssl.SSLContext:
    """Trusts ``server_pki``'s authority; presents ``client_pki``'s client certificate, if any."""
    context = ssl.create_default_context(cafile=server_pki.ca)
    if client_pki is not None:
        context.load_cert_chain(certfile=client_pki.client_cert, keyfile=client_pki.client_key)
    return context


def get(port: int, path: str, context: ssl.SSLContext) -> httpx.Response:
    return httpx.get(f"https://127.0.0.1:{port}{path}", verify=context, timeout=5.0, trust_env=False)


def turned_away(port: int, path: str, context: ssl.SSLContext) -> bool:
    """The handshake did not complete: no HTTP answer of any kind came back."""
    try:
        get(port, path, context)
    except httpx.TransportError:
        return True
    return False


@contextlib.contextmanager
def serving(app, pki):
    """``app`` behind TLS on a free local port, admitting ``pki``'s client certificates only."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    server = uvicorn.Server(uvicorn.Config(
        app, log_level="error", access_log=False, server_header=False, ws="none",
        ssl_certfile=pki.server_cert, ssl_keyfile=pki.server_key, ssl_ca_certs=pki.ca,
        ssl_cert_reqs=ssl.CERT_REQUIRED,
    ))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    try:
        yield listener.getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()
    assert not thread.is_alive()


class FakeChain:
    """A payer with its proxy and a chain that composes one call."""

    payer_address = PAYER

    def __init__(self) -> None:
        self.signed = []

    @contextlib.asynccontextmanager
    async def payout_session(self):
        yield self

    async def view(self) -> PayoutChainView:
        return PayoutChainView(
            block_number=HEAD,
            proxies=({"delegate": PAYER, "proxy_type": "Transfer", "delay": DAY_BLOCKS},),
        )

    async def call_hash(self, transfers) -> str:
        return CALL_HASH

    async def sign(self, action, *, transfers, call_hash, nonce, era_block, era_period):
        self.signed.append(action)
        return PayoutSignature(extrinsic_hash="0x" + "cd" * 32, signature=bytes(64))


def payout_signer(journal) -> tuple[PayoutSigner, FakeChain]:
    chain = FakeChain()
    config = PayoutSignConfig(
        netuid=81, collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT, payer=PAYER,
        key_name="payer", min_delay_blocks=DAY_BLOCKS, max_per_day_rao=20 * ALPHA,
        max_per_batch_rao=20 * ALPHA, max_transfers=16,
    )
    return PayoutSigner(config=config, backend=chain, journal=journal), chain


def test_each_service_admits_its_own_authority_and_the_client_signs_over_real_tls(tmp_path):
    payout_pki = make_pki(tmp_path / "payout-pki", "payout")
    signer_pki = make_pki(tmp_path / "signer-pki", "signer")
    payout_journal = SignerJournal(str(tmp_path / "payout.sqlite3"))
    signer_journal = SignerJournal(str(tmp_path / "signer.sqlite3"))
    payer, chain = payout_signer(payout_journal)
    validators = create_signer_app(
        policy=SignerPolicy(network="test", netuid=81, repo_id="owner/repo"),
        backend=SimpleNamespace(hotkey_address=bt.Keypair.create_from_uri("//MtlsHotkey").ss58_address),
        journal=signer_journal,
    )
    status = "/v1/payout/sign/status"
    try:
        with serving(create_payout_app(payer), payout_pki) as payout_port, \
                serving(validators, signer_pki) as signer_port:
            # The payout service: its own client certificate is let in ...
            assert get(payout_port, status, client_context(payout_pki, payout_pki)).status_code == 200
            # ... the validator signer's client certificate is not, and neither is no certificate.
            assert turned_away(payout_port, status, client_context(payout_pki, signer_pki))
            assert turned_away(payout_port, status, client_context(payout_pki))
            # The validator's signer: the payout service's client certificate is turned away,
            # and its own reaches a service that has no payout route.
            assert turned_away(signer_port, status, client_context(signer_pki, payout_pki))
            assert get(signer_port, status, client_context(signer_pki, signer_pki)).status_code == 404

            # The payout client, as `reliquary ledger pay --signing-service` builds it.
            client = PayoutSignerClient(
                base_url=f"https://127.0.0.1:{payout_port}", ca_path=payout_pki.ca,
                cert_path=payout_pki.client_cert, key_path=payout_pki.client_key, expected_payer=PAYER,
            )
            ask = dict(netuid=81, call_hash=CALL_HASH, transfers=[(MINER, 10 * ALPHA)], era_block=HEAD,
                       era_period=64)
            announced = asyncio.run(client.sign(action="announce", nonce=0, batch_id="2026-12-04-0123456789ab",
                                                plan_digest="0123456789abcdef", **ask))
            assert (announced.payer, announced.action, announced.call_hash) == (PAYER, "announce", CALL_HASH)
            executed = asyncio.run(client.sign(action="execute", nonce=1, **ask))
            assert executed.action == "execute" and chain.signed == ["announce", "execute"]
            # A refusal comes back as the service's own reason.
            with pytest.raises(PayoutSignerRefused) as caught:
                asyncio.run(client.sign(action="announce", nonce=2, batch_id="2026-12-04-ba9876543210",
                                        plan_digest="0123456789abcdef",
                                        **{**ask, "transfers": [(MINER, 21 * ALPHA)]}))
            assert (caught.value.status, caught.value.reason) == (403, "batch_ceiling_exceeded")
            shown = asyncio.run(client.status(limit=5))["recent"]
            assert [(row["batch_id"], row["state"], row["transfers"]) for row in shown] == [
                ("2026-12-04-0123456789ab", "signed", [{"coldkey": MINER, "amount_rao": 10 * ALPHA}])]
            # The same client with the validator signer's certificate gets nothing.
            stranger = PayoutSignerClient(
                base_url=f"https://127.0.0.1:{payout_port}", ca_path=payout_pki.ca,
                cert_path=signer_pki.client_cert, key_path=signer_pki.client_key, expected_payer=PAYER,
            )
            with pytest.raises(httpx.TransportError):
                asyncio.run(stranger.sign(action="execute", nonce=3, **ask))
            assert chain.signed == ["announce", "execute"]
    finally:
        payout_journal.close()
        signer_journal.close()


def test_the_service_starts_disabled_from_its_entry_point_and_admits_its_authority_only(tmp_path):
    """``python -m reliquary.signer.payout_server`` with no payer configured: it serves over
    mTLS, says it is disabled, signs nothing, and needs no key."""
    payout_pki = make_pki(tmp_path / "payout-pki", "payout")
    signer_pki = make_pki(tmp_path / "signer-pki", "signer")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    health = tmp_path / "health.json"
    env = {name: value for name, value in os.environ.items() if not name.startswith("RELIQUARY_")}
    env.update({
        "BT_NETWORK": "test",
        "RELIQUARY_PAYOUT_SIGNER_HOST": "127.0.0.1",
        "RELIQUARY_PAYOUT_SIGNER_PORT": str(port),
        "RELIQUARY_PAYOUT_SIGNER_TLS_CERT": payout_pki.server_cert,
        "RELIQUARY_PAYOUT_SIGNER_TLS_KEY": payout_pki.server_key,
        "RELIQUARY_PAYOUT_SIGNER_CLIENT_CA": payout_pki.ca,
        "RELIQUARY_PAYOUT_SIGNER_HEALTH_FILE": str(health),
        "LOG_LEVEL": "WARNING",
    })
    process = subprocess.Popen([sys.executable, "-m", "reliquary.signer.payout_server"], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        own = client_context(payout_pki, payout_pki)
        deadline = time.monotonic() + 90
        answer = None
        while answer is None:
            assert process.poll() is None, process.stdout.read()[-2000:]
            assert time.monotonic() < deadline, "the payout service did not start"
            try:
                answer = get(port, "/v1/payout/sign/status", own)
            except httpx.TransportError:
                time.sleep(0.2)
        assert answer.status_code == 200 and answer.json() == {"config": {"mode": "disabled"}, "recent": []}
        assert '"payout_sign_mode":"disabled"' in health.read_text() and (health.stat().st_mode & 0o777) == 0o600
        refusal = httpx.post(f"https://127.0.0.1:{port}/v1/payout/sign", json={}, verify=own, timeout=5.0,
                             trust_env=False)
        assert refusal.status_code == 422
        assert turned_away(port, "/v1/payout/sign/status", client_context(payout_pki, signer_pki))
        assert turned_away(port, "/v1/payout/sign/status", client_context(payout_pki))
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
