"""mTLS client of the payout signing service: what ``reliquary ledger pay`` asks the payer's key for."""

from __future__ import annotations

import os
import ssl
from collections.abc import Sequence

import httpx

from reliquary.signer.protocol import (
    PayoutSignRequest,
    PayoutSignResponse,
    PayoutTransfer,
    payout_operation_id,
)


class PayoutSignerRefused(RuntimeError):
    """The signer answered, and gave no signature. ``reason`` is its own word for why."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(f"{status} {reason}")
        self.status, self.reason = int(status), reason


class PayoutSignerClient:
    def __init__(
        self,
        *,
        base_url: str,
        ca_path: str,
        cert_path: str,
        key_path: str,
        expected_payer: str,
    ) -> None:
        if not base_url.startswith("https://"):
            raise ValueError("the signing service requires an https:// URL")
        self.base_url = base_url.rstrip("/")
        self.expected_payer = expected_payer
        self._tls_context = ssl.create_default_context(cafile=ca_path)
        self._tls_context.minimum_version = ssl.TLSVersion.TLSv1_2
        self._tls_context.load_cert_chain(certfile=cert_path, keyfile=key_path)

    @classmethod
    def from_environment(cls, *, expected_payer: str) -> "PayoutSignerClient":
        """The payout service's own four variables: not the ones of the validator's signer."""
        required = {
            "base_url": "RELIQUARY_PAYOUT_SIGNER_URL",
            "ca_path": "RELIQUARY_PAYOUT_SIGNER_CA",
            "cert_path": "RELIQUARY_PAYOUT_SIGNER_CERT",
            "key_path": "RELIQUARY_PAYOUT_SIGNER_KEY",
        }
        values: dict[str, str] = {}
        for field, name in required.items():
            value = os.environ.get(name, "").strip()
            if not value:
                raise RuntimeError(f"{name} is required to sign through the signing service")
            values[field] = value
        return cls(expected_payer=expected_payer, **values)

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            verify=self._tls_context,
            timeout=httpx.Timeout(timeout, connect=10.0),
            trust_env=False,
        )

    async def status(self, limit: int = 10) -> dict:
        async with self._client(30.0) as client:
            response = await client.get(
                f"{self.base_url}/v1/payout/sign/status", params={"limit": int(limit)},
            )
            response.raise_for_status()
        return dict(response.json())

    async def sign(
        self,
        *,
        netuid: int,
        action: str,
        call_hash: str,
        transfers: Sequence[tuple[str, int]],
        nonce: int,
        era_block: int,
        era_period: int,
        batch_id: str | None = None,
        plan_digest: str | None = None,
    ) -> PayoutSignResponse:
        """The payer's signature for one batch. A refusal raises ``PayoutSignerRefused``.

        An announcement names its batch and its plan (``batch_id``, ``plan_digest``), as the
        payer's journal and receipts do; an execution and a removal do not.
        """
        pairs = [(str(coldkey), int(amount)) for coldkey, amount in transfers]
        operation = payout_operation_id(
            netuid=netuid, action=action, call_hash=call_hash, transfers=pairs, nonce=nonce,
            era_block=era_block, era_period=era_period, batch_id=batch_id,
            plan_digest=plan_digest,
        )
        request = PayoutSignRequest(
            operation_id=operation,
            netuid=int(netuid),
            action=action,
            call_hash=call_hash,
            transfers=[PayoutTransfer(coldkey=coldkey, amount_rao=amount) for coldkey, amount in pairs],
            batch_id=batch_id,
            plan_digest=plan_digest,
            nonce=int(nonce),
            era_block=int(era_block),
            era_period=int(era_period),
        )
        # The signer opens its own connection to the chain for each request.
        async with self._client(250.0) as client:
            response = await client.post(
                f"{self.base_url}/v1/payout/sign", json=request.model_dump(),
            )
        if response.status_code != 200:
            try:
                reason = str(response.json().get("detail"))[:200]
            except Exception:  # noqa: BLE001 - whatever answered, it was not a signature
                reason = "unreadable answer"
            raise PayoutSignerRefused(response.status_code, reason)
        result = PayoutSignResponse.model_validate(response.json())
        if (
            result.operation_id != operation
            or result.payer != self.expected_payer
            or result.action != action
            or result.call_hash != call_hash
        ):
            raise RuntimeError("the signer's answer is not bound to this payout request")
        return result
