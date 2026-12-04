"""mTLS-only semantic signer API. No endpoint accepts arbitrary bytes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException

from reliquary.signer.backend import SignerBackend
from reliquary.signer.gamma_pay import GammaPayConfig, GammaPayer, LinkRefused
from reliquary.signer.journal import (
    JournalConflict,
    JournalReplay,
    JournalUncertain,
    SignerJournal,
)
from reliquary.signer.payout_sign import PayoutRefused, PayoutSigner
from reliquary.signer.protocol import (
    CheckpointSignRequest,
    CheckpointSignResponse,
    GammaLinkSignRequest,
    GammaLinkSignResponse,
    PayoutSignRequest,
    PayoutSignResponse,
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
    checkpoint_payload,
)
from reliquary.services.publication import document_signing_payload
from reliquary.shared.ckpt_index import index_signing_payload

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignerPolicy:
    network: str
    netuid: int
    repo_id: str
    axon_ip: str | None = None
    axon_port: int | None = None
    # The async RL run whose checkpoint index and scan log it signs (None: both operations disabled).
    rl_run: str | None = None


def _reserve_or_http(journal: SignerJournal, **kwargs):
    try:
        return journal.reserve(**kwargs)
    except JournalReplay as exc:
        raise HTTPException(status_code=409, detail="monotonic_replay_denied") from exc
    except JournalUncertain as exc:
        raise HTTPException(
            status_code=409, detail="operation_outcome_uncertain"
        ) from exc
    except JournalConflict as exc:
        raise HTTPException(status_code=409, detail="operation_conflict") from exc


# How far in the future a scan log head may be dated (clock skew): no head is signed ahead of time.
MAX_OBSERVATION_HEAD_SKEW_S = 300.0


def create_signer_app(
    *,
    policy: SignerPolicy,
    backend: SignerBackend,
    journal: SignerJournal,
    clock=time.time,
    gamma_pay: GammaPayConfig | None = None,
    payout: PayoutSigner | None = None,
) -> FastAPI:
    chain_lock = asyncio.Lock()
    # Gamma payments run on the signer's own schedule: no route starts or shapes one.
    gamma_payer = (
        GammaPayer(config=gamma_pay, backend=backend, journal=journal, chain_lock=chain_lock)
        if gamma_pay is not None
        else None
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = (
            asyncio.create_task(gamma_payer.run_forever(), name="gamma-pay")
            if gamma_payer is not None
            else None
        )
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(
        title="Reliquary semantic signer",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.gamma_payer = gamma_payer

    def enforce_common(netuid: int) -> None:
        if int(netuid) != int(policy.netuid):
            raise HTTPException(status_code=403, detail="netuid_denied")

    @app.get("/livez")
    async def livez() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> SignerHealth:
        return SignerHealth(
            signer_hotkey=backend.hotkey_address,
            network=policy.network,
            netuid=policy.netuid,
            repo_id=policy.repo_id,
            axon_ip=policy.axon_ip,
            axon_port=policy.axon_port,
        )

    @app.get("/v1/weights/status")
    async def weight_status() -> WeightSubmissionStatus:
        return WeightSubmissionStatus(
            signer_hotkey=backend.hotkey_address,
            last_attempt_epoch=journal.last_weight_epoch(),
        )

    @app.get("/v1/gamma/pay/status")
    async def gamma_pay_status() -> dict:
        """Read-only: the pinned destination, the limits, the last pass and recent payments."""
        if gamma_payer is None:
            return {"config": {"mode": "disabled"}}
        return gamma_payer.status()

    @app.post("/v1/gamma/pay/link/sign")
    async def sign_gamma_link(request: GammaLinkSignRequest) -> GammaLinkSignResponse:
        """Sign the provider's message that links this hotkey to the one pinned account."""
        if gamma_pay is None:
            raise HTTPException(status_code=403, detail="gamma_link_operation_disabled")
        try:
            gamma_pay.check_link_message(
                request.message, signer_hotkey=backend.hotkey_address, now=clock(),
            )
        except LinkRefused as exc:
            raise HTTPException(status_code=403, detail=exc.reason) from exc
        reservation = _reserve_or_http(
            journal,
            operation_id=request.operation_id,
            kind="gamma-link-sign",
            payload_digest=request.operation_id,
        )
        if reservation.cached_response is not None:
            cached = dict(reservation.cached_response)
            cached["cached"] = True
            return GammaLinkSignResponse.model_validate(cached)
        try:
            signature = await asyncio.to_thread(
                backend.sign_gamma_link, request.message.encode("utf-8"),
            )
            response = GammaLinkSignResponse(
                operation_id=request.operation_id,
                signer_hotkey=backend.hotkey_address,
                signature_hex=signature.hex(),
            )
            journal.complete(request.operation_id, response.model_dump())
            logger.info(
                "gamma link signed operation=%s account=%s subnet=%d",
                request.operation_id[:12], gamma_pay.link_account, gamma_pay.netuid,
            )
            return response
        except Exception as exc:
            journal.fail_definite(request.operation_id, type(exc).__name__)
            logger.exception("gamma link signing failed operation=%s", request.operation_id[:12])
            raise HTTPException(status_code=503, detail="gamma_link_signing_failed") from exc

    @app.get("/v1/payout/sign/status")
    async def payout_sign_status() -> dict:
        """Read-only: the pinned collector, the limits and the recent announcements."""
        if payout is None:
            return {"config": {"mode": "disabled"}}
        return payout.status()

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

    @app.post("/v1/checkpoints/sign")
    async def sign_checkpoint(request: CheckpointSignRequest) -> CheckpointSignResponse:
        enforce_common(request.netuid)
        if request.repo_id != policy.repo_id:
            raise HTTPException(status_code=403, detail="repository_denied")
        reservation = _reserve_or_http(
            journal,
            operation_id=request.operation_id,
            kind="checkpoint-sign",
            payload_digest=request.operation_id,
            cursor_name="checkpoint_n",
            cursor_value=request.checkpoint_n,
        )
        if reservation.cached_response is not None:
            cached = dict(reservation.cached_response)
            cached["cached"] = True
            return CheckpointSignResponse.model_validate(cached)
        try:
            signature = await asyncio.to_thread(
                backend.sign_checkpoint,
                checkpoint_payload(request.checkpoint_n, request.revision),
            )
            response = CheckpointSignResponse(
                operation_id=request.operation_id,
                signer_hotkey=backend.hotkey_address,
                signature_hex=signature.hex(),
            )
            journal.complete(request.operation_id, response.model_dump())
            logger.info(
                "checkpoint signed operation=%s checkpoint=%d revision=%s",
                request.operation_id[:12],
                request.checkpoint_n,
                request.revision[:12],
            )
            return response
        except HTTPException:
            raise
        except Exception as exc:
            journal.fail_definite(request.operation_id, type(exc).__name__)
            logger.exception(
                "checkpoint signing failed operation=%s", request.operation_id[:12]
            )
            raise HTTPException(
                status_code=503, detail="checkpoint_signing_failed"
            ) from exc

    @app.post("/v1/rl/index/sign")
    async def sign_rl_index(request: RlIndexSignRequest) -> RlIndexSignResponse:
        enforce_common(request.netuid)
        if policy.rl_run is None:
            raise HTTPException(status_code=403, detail="rl_index_operation_disabled")
        if request.run != policy.rl_run:
            raise HTTPException(status_code=403, detail="rl_run_denied")
        # The latest version may repeat (pruning, new cumulative deltas), never go back.
        reservation = _reserve_or_http(
            journal,
            operation_id=request.operation_id,
            kind="rl-index-sign",
            payload_digest=request.operation_id,
            cursor_name="rl_index_version",
            cursor_value=request.version,
            cursor_strict=False,
        )
        if reservation.cached_response is not None:
            cached = dict(reservation.cached_response)
            cached["cached"] = True
            return RlIndexSignResponse.model_validate(cached)
        try:
            signature = await asyncio.to_thread(
                backend.sign_rl_index, index_signing_payload(request.index)
            )
            response = RlIndexSignResponse(
                operation_id=request.operation_id,
                signer_hotkey=backend.hotkey_address,
                signature_hex=signature.hex(),
            )
            journal.complete(request.operation_id, response.model_dump())
            logger.info(
                "rl index signed operation=%s run=%s version=%d",
                request.operation_id[:12],
                request.run,
                request.version,
            )
            return response
        except Exception as exc:
            journal.fail_definite(request.operation_id, type(exc).__name__)
            logger.exception(
                "rl index signing failed operation=%s", request.operation_id[:12]
            )
            raise HTTPException(
                status_code=503, detail="rl_index_signing_failed"
            ) from exc

    @app.post("/v1/rl/observations/sign")
    async def sign_rl_observation(
        request: RlObservationSignRequest,
    ) -> RlObservationSignResponse:
        enforce_common(request.netuid)
        if policy.rl_run is None:
            raise HTTPException(status_code=403, detail="rl_observation_operation_disabled")
        if request.run != policy.rl_run:
            raise HTTPException(status_code=403, detail="rl_run_denied")
        if request.document["validator"] != backend.hotkey_address:
            raise HTTPException(status_code=403, detail="validator_denied")
        if (
            request.kind == "head"
            and float(request.document["generated_at"]) > clock() + MAX_OBSERVATION_HEAD_SKEW_S
        ):
            raise HTTPException(status_code=403, detail="head_from_the_future")
        # Heads: last_number may repeat (a restart rewrites the head), never go back. Pages are
        # closed in order: first_number may repeat (a lost signature), never go back.
        reservation = _reserve_or_http(
            journal,
            operation_id=request.operation_id,
            kind="rl-observation-sign",
            payload_digest=request.operation_id,
            cursor_name=f"rl_observation_{request.kind}",
            cursor_value=request.number,
            cursor_strict=False,
        )
        if reservation.cached_response is not None:
            cached = dict(reservation.cached_response)
            cached["cached"] = True
            return RlObservationSignResponse.model_validate(cached)
        try:
            signature = await asyncio.to_thread(
                backend.sign_rl_observation, document_signing_payload(request.document)
            )
            response = RlObservationSignResponse(
                operation_id=request.operation_id,
                signer_hotkey=backend.hotkey_address,
                signature_hex=signature.hex(),
            )
            journal.complete(request.operation_id, response.model_dump())
            logger.info(
                "rl observation %s signed operation=%s run=%s number=%d",
                request.kind,
                request.operation_id[:12],
                request.run,
                request.number,
            )
            return response
        except Exception as exc:
            journal.fail_definite(request.operation_id, type(exc).__name__)
            logger.exception(
                "rl observation signing failed operation=%s", request.operation_id[:12]
            )
            raise HTTPException(
                status_code=503, detail="rl_observation_signing_failed"
            ) from exc

    @app.post("/v1/weights/set")
    async def set_weights(request: SetWeightsRequest) -> SetWeightsResponse:
        enforce_common(request.netuid)
        reservation = _reserve_or_http(
            journal,
            operation_id=request.operation_id,
            kind="set-weights",
            payload_digest=request.operation_id,
            cursor_name="weight_epoch",
            cursor_value=request.epoch_id,
        )
        if reservation.cached_response is not None:
            cached = dict(reservation.cached_response)
            cached["cached"] = True
            return SetWeightsResponse.model_validate(cached)
        try:
            async with chain_lock:
                result = await backend.set_weights(
                    netuid=request.netuid,
                    uids=request.uids,
                    weights=request.weights,
                )
            response = SetWeightsResponse(
                operation_id=request.operation_id,
                signer_hotkey=backend.hotkey_address,
                accepted=result.accepted,
                message=result.message,
            )
            journal.complete(request.operation_id, response.model_dump())
            logger.info(
                "weights attempted operation=%s epoch=%d uids=%d accepted=%s message=%s",
                request.operation_id[:12],
                request.epoch_id,
                len(request.uids),
                result.accepted,
                result.message,
            )
            return response
        except Exception as exc:
            # A timeout may happen after chain acceptance. Never replay this epoch.
            journal.mark_uncertain(request.operation_id, type(exc).__name__)
            logger.exception(
                "weight outcome uncertain operation=%s", request.operation_id[:12]
            )
            raise HTTPException(
                status_code=503, detail="weight_outcome_uncertain"
            ) from exc

    @app.post("/v1/axon/serve")
    async def serve_axon(request: ServeAxonRequest) -> ServeAxonResponse:
        enforce_common(request.netuid)
        if policy.axon_ip is None or policy.axon_port is None:
            raise HTTPException(status_code=403, detail="axon_operation_disabled")
        if request.ip != policy.axon_ip or request.port != policy.axon_port:
            raise HTTPException(status_code=403, detail="axon_endpoint_denied")
        reservation = _reserve_or_http(
            journal,
            operation_id=request.operation_id,
            kind="serve-axon",
            payload_digest=request.operation_id,
        )
        if reservation.cached_response is not None:
            cached = dict(reservation.cached_response)
            cached["cached"] = True
            return ServeAxonResponse.model_validate(cached)
        try:
            async with chain_lock:
                result = await backend.serve_axon(
                    netuid=request.netuid,
                    ip=request.ip,
                    port=request.port,
                )
            response = ServeAxonResponse(
                operation_id=request.operation_id,
                signer_hotkey=backend.hotkey_address,
                accepted=result.accepted,
                message=result.message,
            )
            journal.complete(request.operation_id, response.model_dump())
            logger.info(
                "axon attempted operation=%s endpoint=%s:%d accepted=%s",
                request.operation_id[:12],
                request.ip,
                request.port,
                result.accepted,
            )
            return response
        except Exception as exc:
            journal.mark_uncertain(request.operation_id, type(exc).__name__)
            logger.exception(
                "axon outcome uncertain operation=%s", request.operation_id[:12]
            )
            raise HTTPException(
                status_code=503, detail="axon_outcome_uncertain"
            ) from exc

    return app
