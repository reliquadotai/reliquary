"""Trusted control-plane client for the semantic signer API."""

from __future__ import annotations

import logging
import os
import ssl
from dataclasses import dataclass

import httpx

from reliquary.signer.protocol import (
    SIGNER_PROTOCOL_VERSION,
    CheckpointSignRequest,
    CheckpointSignResponse,
    GammaLinkSignRequest,
    GammaLinkSignResponse,
    RlIndexSignRequest,
    RlIndexSignResponse,
    RlObservationSignRequest,
    RlObservationSignResponse,
    ServeAxonRequest,
    ServeAxonResponse,
    SetWeightsRequest,
    SetWeightsResponse,
    SignerHealth,
    WeightSubmissionStatus,
    axon_operation_id,
    checkpoint_operation_id,
    checkpoint_payload,
    gamma_link_operation_id,
    rl_index_operation_id,
    rl_observation_operation_id,
    weights_operation_id,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PublicHotkey:
    ss58_address: str

    def sign(self, _data: bytes) -> bytes:
        raise RuntimeError("private signing is available only through signer-01")


@dataclass(frozen=True)
class PublicWalletIdentity:
    hotkey: _PublicHotkey

    @classmethod
    def from_address(cls, address: str) -> "PublicWalletIdentity":
        return cls(hotkey=_PublicHotkey(ss58_address=address))


class RemoteSignerClient:
    def __init__(
        self,
        *,
        base_url: str,
        ca_path: str,
        cert_path: str,
        key_path: str,
        expected_hotkey: str,
        network: str,
        netuid: int,
        repo_id: str,
    ) -> None:
        if not base_url.startswith("https://"):
            raise ValueError("remote signer requires an https:// URL")
        self.base_url = base_url.rstrip("/")
        self.ca_path = ca_path
        self.cert = (cert_path, key_path)
        self.expected_hotkey = expected_hotkey
        self.network = network
        self.netuid = int(netuid)
        self.repo_id = repo_id
        self.public_wallet = PublicWalletIdentity.from_address(expected_hotkey)
        self._tls_context = ssl.create_default_context(cafile=ca_path)
        self._tls_context.minimum_version = ssl.TLSVersion.TLSv1_2
        self._tls_context.load_cert_chain(certfile=cert_path, keyfile=key_path)

    @classmethod
    def from_environment(
        cls, *, network: str, netuid: int, repo_id: str
    ) -> "RemoteSignerClient":
        required = {
            "base_url": "RELIQUARY_SIGNER_URL",
            "ca_path": "RELIQUARY_SIGNER_CA",
            "cert_path": "RELIQUARY_SIGNER_CERT",
            "key_path": "RELIQUARY_SIGNER_KEY",
            "expected_hotkey": "RELIQUARY_SIGNER_EXPECTED_HOTKEY",
        }
        values: dict[str, str] = {}
        for field, environment_name in required.items():
            value = os.environ.get(environment_name, "").strip()
            if not value:
                raise RuntimeError(
                    f"{environment_name} is required for remote signer mode"
                )
            values[field] = value
        return cls(network=network, netuid=netuid, repo_id=repo_id, **values)

    def _check_hotkey(self, actual: str) -> None:
        if actual != self.expected_hotkey:
            raise RuntimeError("signer response came from an unexpected hotkey")

    def assert_ready(self) -> SignerHealth:
        with httpx.Client(
            verify=self._tls_context,
            timeout=10.0,
            trust_env=False,
        ) as client:
            response = client.get(f"{self.base_url}/readyz")
            response.raise_for_status()
        health = SignerHealth.model_validate(response.json())
        self._check_hotkey(health.signer_hotkey)
        if (
            health.protocol_version != SIGNER_PROTOCOL_VERSION
            or health.network != self.network
            or health.netuid != self.netuid
            or health.repo_id != self.repo_id
        ):
            raise RuntimeError(
                "signer readiness contract does not match control configuration"
            )
        return health

    def sign_checkpoint(
        self, *, checkpoint_n: int, repo_id: str, revision: str
    ) -> bytes:
        if repo_id != self.repo_id:
            raise ValueError("checkpoint repository differs from signer policy")
        operation = checkpoint_operation_id(
            netuid=self.netuid,
            checkpoint_n=checkpoint_n,
            repo_id=repo_id,
            revision=revision,
        )
        request = CheckpointSignRequest(
            operation_id=operation,
            netuid=self.netuid,
            checkpoint_n=checkpoint_n,
            repo_id=repo_id,
            revision=revision,
        )
        with httpx.Client(
            verify=self._tls_context,
            timeout=15.0,
            trust_env=False,
        ) as client:
            response = client.post(
                f"{self.base_url}/v1/checkpoints/sign",
                json=request.model_dump(),
            )
            response.raise_for_status()
        result = CheckpointSignResponse.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        if result.operation_id != operation:
            raise RuntimeError("signer checkpoint response is not bound to the request")
        signature = bytes.fromhex(result.signature_hex)
        import bittensor as bt

        verifier = bt.Keypair(ss58_address=self.expected_hotkey)
        if not verifier.verify(
            data=checkpoint_payload(checkpoint_n, revision),
            signature=signature,
        ):
            raise RuntimeError("remote checkpoint signature verification failed")
        return signature

    def sign_rl_index(self, index: dict) -> bytes:
        """The hotkey's signature of the async RL checkpoint index (``shared/ckpt_index``)."""
        from reliquary.shared.ckpt_index import index_signing_payload

        index = dict(index)
        operation = rl_index_operation_id(netuid=self.netuid, index=index)
        request = RlIndexSignRequest(
            operation_id=operation, netuid=self.netuid, index=index,
        )
        with httpx.Client(
            verify=self._tls_context,
            timeout=15.0,
            trust_env=False,
        ) as client:
            response = client.post(
                f"{self.base_url}/v1/rl/index/sign",
                json=request.model_dump(),
            )
            response.raise_for_status()
        result = RlIndexSignResponse.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        if result.operation_id != operation:
            raise RuntimeError("signer index response is not bound to the request")
        signature = bytes.fromhex(result.signature_hex)
        import bittensor as bt

        verifier = bt.Keypair(ss58_address=self.expected_hotkey)
        if not verifier.verify(data=index_signing_payload(index), signature=signature):
            raise RuntimeError("remote index signature verification failed")
        return signature

    def sign_rl_observation(self, document: dict) -> bytes:
        """The hotkey's signature of a head or closed page of the async scan log (``services/publication``)."""
        from reliquary.services.publication import document_signing_payload

        document = dict(document)
        operation = rl_observation_operation_id(netuid=self.netuid, document=document)
        request = RlObservationSignRequest(
            operation_id=operation, netuid=self.netuid, document=document,
        )
        with httpx.Client(
            verify=self._tls_context,
            timeout=15.0,
            trust_env=False,
        ) as client:
            response = client.post(
                f"{self.base_url}/v1/rl/observations/sign",
                json=request.model_dump(),
            )
            response.raise_for_status()
        result = RlObservationSignResponse.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        if result.operation_id != operation:
            raise RuntimeError("signer observation response is not bound to the request")
        signature = bytes.fromhex(result.signature_hex)
        import bittensor as bt

        verifier = bt.Keypair(ss58_address=self.expected_hotkey)
        if not verifier.verify(data=document_signing_payload(document), signature=signature):
            raise RuntimeError("remote observation signature verification failed")
        return signature

    def sign_gamma_link(self, message: str) -> bytes:
        """The hotkey's signature of a provider's link message, for the signer's pinned account."""
        operation = gamma_link_operation_id(message)
        request = GammaLinkSignRequest(operation_id=operation, message=message)
        with httpx.Client(
            verify=self._tls_context,
            timeout=15.0,
            trust_env=False,
        ) as client:
            response = client.post(
                f"{self.base_url}/v1/gamma/pay/link/sign",
                json=request.model_dump(),
            )
            response.raise_for_status()
        result = GammaLinkSignResponse.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        if result.operation_id != operation:
            raise RuntimeError("signer link response is not bound to the request")
        signature = bytes.fromhex(result.signature_hex)
        import bittensor as bt

        verifier = bt.Keypair(ss58_address=self.expected_hotkey)
        if not verifier.verify(data=message.encode("utf-8"), signature=signature):
            raise RuntimeError("remote link signature verification failed")
        return signature

    async def last_weight_epoch(self) -> int | None:
        async with httpx.AsyncClient(
            verify=self._tls_context, timeout=10.0, trust_env=False,
        ) as client:
            response = await client.get(f"{self.base_url}/v1/weights/status")
            response.raise_for_status()
        result = WeightSubmissionStatus.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        return result.last_attempt_epoch

    async def set_weights(
        self,
        *,
        epoch_id: int,
        netuid: int,
        uids: list[int],
        weights: list[float],
    ) -> bool:
        if int(netuid) != self.netuid:
            raise ValueError("weight netuid differs from signer policy")
        ordered = sorted(zip(uids, weights), key=lambda item: int(item[0]))
        ordered_uids = [int(uid) for uid, _ in ordered]
        ordered_weights = [float(weight) for _, weight in ordered]
        operation = weights_operation_id(
            netuid=netuid,
            epoch_id=epoch_id,
            uids=ordered_uids,
            weights=ordered_weights,
        )
        request = SetWeightsRequest(
            operation_id=operation,
            netuid=netuid,
            epoch_id=epoch_id,
            uids=ordered_uids,
            weights=ordered_weights,
        )
        timeout = httpx.Timeout(250.0, connect=10.0)
        async with httpx.AsyncClient(
            verify=self._tls_context,
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = await client.post(
                f"{self.base_url}/v1/weights/set", json=request.model_dump()
            )
            response.raise_for_status()
        result = SetWeightsResponse.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        if result.operation_id != operation:
            raise RuntimeError("signer weight response is not bound to the request")
        logger.log(
            logging.INFO if result.accepted else logging.WARNING,
            "Signer weights: epoch=%d accepted=%s cached=%s message=%s",
            epoch_id, result.accepted, result.cached, result.message,
        )
        return result.accepted

    async def serve_axon(self, *, netuid: int, ip: str, port: int) -> bool:
        if int(netuid) != self.netuid:
            raise ValueError("axon netuid differs from signer policy")
        operation = axon_operation_id(netuid=netuid, ip=ip, port=port)
        request = ServeAxonRequest(
            operation_id=operation,
            netuid=netuid,
            ip=ip,
            port=port,
        )
        timeout = httpx.Timeout(250.0, connect=10.0)
        async with httpx.AsyncClient(
            verify=self._tls_context,
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = await client.post(
                f"{self.base_url}/v1/axon/serve", json=request.model_dump()
            )
            response.raise_for_status()
        result = ServeAxonResponse.model_validate(response.json())
        self._check_hotkey(result.signer_hotkey)
        if result.operation_id != operation:
            raise RuntimeError("signer axon response is not bound to the request")
        return result.accepted
