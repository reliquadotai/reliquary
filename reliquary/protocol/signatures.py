"""Cryptographic signature functions for GRAIL protocol."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bittensor as bt
else:
    try:
        import bittensor as bt
    except ImportError:
        bt = None  # type: ignore

from reliquary.protocol.tokens import hash_tokens
from reliquary.constants import GRAIL_EPISODE_PROOF_VERSION, GRAIL_PROOF_VERSION

logger = logging.getLogger(__name__)

COMMIT_DOMAIN = b"grail-commit-v1"
EPISODE_COMMIT_DOMAIN = b"grail-commit-v8-episode"
PUBLIC_GROUP_COMMIT_DOMAIN = b"public-group-commit/v1"
PUBLIC_GROUP_ENVELOPE_DOMAIN = b"public-group-envelope/v1"
SERVICE_COMMIT_DOMAIN = b"service-group-commit/v1"
SERVICE_ENVELOPE_DOMAIN = b"service-envelope/v1"
# A public-pool service rollout that carries a signed episode binds the episode too.
SERVICE_EPISODE_COMMIT_DOMAIN = b"service-episode-commit/v1"

# Domain separation tag for the per-request envelope signature. Distinct
# from ``COMMIT_DOMAIN`` so a per-rollout commit signature can never be
# replayed as an envelope signature (or vice versa). Bumping the v1 suffix
# is reserved for breaking changes to the envelope field set; rollout
# clients are expected to construct the envelope with the same byte layout
# the validator expects.
ENVELOPE_DOMAIN = b"reliquary-envelope-v1"
ENVELOPE_DOMAIN_V3 = b"reliquary-envelope-v3"
PRECOMMIT_DOMAIN = b"reliquary-upload-precommit-v2"
PRECOMMIT_DOMAIN_V3 = b"reliquary-upload-precommit-v3"


def hash_commitments(commitments: list[dict]) -> bytes:
    """Return SHA-256 over a canonical JSON encoding of proof commitments."""
    try:
        payload = json.dumps(commitments, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).digest()
    except Exception as e:
        logger.warning("Failed to hash commitments: %s", e)
        return hashlib.sha256(b"").digest()


def build_commit_binding(
    tokens: list[int],
    randomness_hex: str,
    model_name: str,
    layer_index: int,
    commitments: list[dict],
) -> bytes:
    """Build domain-separated commit binding to be signed.

    Format: SHA256(COMMIT_DOMAIN || len(x)||x for each x in
    [tokens_hash, rand_bytes, model_name_bytes, layer_index_be, commitments_hash]).
    """

    def _len_bytes(b: bytes) -> bytes:
        return len(b).to_bytes(4, "big")

    rand_clean = randomness_hex.strip().replace("0x", "").replace("0X", "")
    if len(rand_clean) % 2 != 0:
        rand_clean = "0" + rand_clean
    rand_bytes = bytes.fromhex(rand_clean)

    tokens_h = hash_tokens(tokens)
    commitments_h = hash_commitments(commitments)
    model_b = (model_name or "").encode("utf-8")
    layer_b = int(layer_index).to_bytes(4, "big", signed=True)

    h = hashlib.sha256()
    h.update(COMMIT_DOMAIN)
    for part in (tokens_h, rand_bytes, model_b, layer_b, commitments_h):
        h.update(_len_bytes(part))
        h.update(part)
    return h.digest()


def sign_commit_binding(
    tokens: list[int],
    randomness_hex: str,
    model_name: str,
    layer_index: int,
    commitments: list[dict],
    wallet: bt.Wallet,  # type: ignore[misc]
) -> bytes:
    """Sign the commit-binding message with wallet hotkey."""
    if bt is None:
        raise ImportError("bittensor is required for sign_commit_binding")

    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")

    msg = build_commit_binding(tokens, randomness_hex, model_name, layer_index, commitments)
    return wallet.hotkey.sign(msg)  # type: ignore[union-attr]


def build_public_group_commit_binding(
    tokens: list[int], randomness_hex: str, model_name: str, layer_index: int,
    commitments: list[dict], seed_pool: dict,
) -> bytes:
    from reliquary.protocol.release_contract import canonical_json_bytes
    from reliquary.protocol.seed_pool import parse_rollout_binding

    parse_rollout_binding(seed_pool)
    base = build_commit_binding(tokens, randomness_hex, model_name, layer_index, commitments)
    h = hashlib.sha256(PUBLIC_GROUP_COMMIT_DOMAIN)
    for part in (base, canonical_json_bytes(seed_pool)):
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.digest()


def sign_public_group_commit_binding(
    tokens: list[int], randomness_hex: str, model_name: str, layer_index: int,
    commitments: list[dict], seed_pool: dict, wallet,
) -> bytes:
    if bt is None:
        raise ImportError("bittensor is required for commit signing")
    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")
    return wallet.hotkey.sign(build_public_group_commit_binding(
        tokens, randomness_hex, model_name, layer_index, commitments, seed_pool,
    ))


def build_service_commit_binding(
    tokens: list[int], randomness_hex: str, model_name: str, layer_index: int,
    commitments: list[dict], service_binding: dict, seed_pool: dict | None = None,
) -> bytes:
    from reliquary.protocol.release_contract import canonical_json_bytes
    from reliquary.protocol.service_submission import parse_service_rollout_binding

    _, original_index = parse_service_rollout_binding(service_binding)
    base = build_commit_binding(tokens, randomness_hex, model_name, layer_index, commitments)
    parts = (base, canonical_json_bytes(service_binding))
    domain = SERVICE_COMMIT_DOMAIN
    if seed_pool is not None:
        from reliquary.protocol.seed_pool import parse_rollout_binding
        if parse_rollout_binding(seed_pool).rollout_index != original_index:
            raise ValueError("service and pool rollout indices differ")
        domain = PUBLIC_GROUP_COMMIT_DOMAIN
        parts = (*parts, canonical_json_bytes(seed_pool))
    h = hashlib.sha256(domain)
    for part in parts:
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.digest()


def sign_service_commit_binding(
    tokens: list[int], randomness_hex: str, model_name: str, layer_index: int,
    commitments: list[dict], service_binding: dict, wallet,
    seed_pool: dict | None = None,
) -> bytes:
    if bt is None:
        raise ImportError("bittensor is required for commit signing")
    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")
    return wallet.hotkey.sign(build_service_commit_binding(
        tokens, randomness_hex, model_name, layer_index, commitments,
        service_binding, seed_pool,
    ))


def build_service_episode_commit_binding(
    tokens: list[int], randomness_hex: str, model_name: str, layer_index: int,
    commitments: list[dict], service_binding: dict, seed_pool: dict, episode: dict,
) -> bytes:
    """The service commit binding of a public-pool rollout plus its signed episode (every
    field in canonical JSON and the digest of its transcript), under its own domain."""
    from reliquary.protocol.service_episode import episode_commit_material

    if seed_pool is None:
        raise ValueError("a signed episode is a rollout of a public seed pool")
    base = build_service_commit_binding(tokens, randomness_hex, model_name, layer_index, commitments,
                                        service_binding, seed_pool)
    h = hashlib.sha256(SERVICE_EPISODE_COMMIT_DOMAIN)
    for part in (base, episode_commit_material(episode)):
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.digest()


def sign_service_episode_commit_binding(
    tokens: list[int], randomness_hex: str, model_name: str, layer_index: int,
    commitments: list[dict], service_binding: dict, seed_pool: dict, episode: dict, wallet,
) -> bytes:
    if bt is None:
        raise ImportError("bittensor is required for commit signing")
    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")
    return wallet.hotkey.sign(build_service_episode_commit_binding(
        tokens, randomness_hex, model_name, layer_index, commitments, service_binding, seed_pool, episode,
    ))


def build_episode_commit_binding(
    tokens: list[int],
    randomness_hex: str,
    model_name: str,
    layer_index: int,
    commitments: list[dict],
    episode: dict,
) -> bytes:
    """Bind the v7 proof material and the complete Episode v1 trace metadata."""

    base = build_commit_binding(
        tokens,
        randomness_hex,
        model_name,
        layer_index,
        commitments,
    )
    episode_bytes = json.dumps(
        episode,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    h = hashlib.sha256()
    h.update(EPISODE_COMMIT_DOMAIN)
    for part in (base, episode_bytes):
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.digest()


def sign_episode_commit_binding(
    tokens: list[int],
    randomness_hex: str,
    model_name: str,
    layer_index: int,
    commitments: list[dict],
    episode: dict,
    wallet: bt.Wallet,  # type: ignore[misc]
) -> bytes:
    if bt is None:
        raise ImportError("bittensor is required for sign_episode_commit_binding")
    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")
    return wallet.hotkey.sign(  # type: ignore[union-attr]
        build_episode_commit_binding(
            tokens,
            randomness_hex,
            model_name,
            layer_index,
            commitments,
            episode,
        )
    )


def verify_commit_signature(commit: dict, wallet_address: str) -> bool:
    """Verify commit signature binding tokens, randomness, model, layer, and proofs."""
    if bt is None:
        raise ImportError("bittensor is required for verify_commit_signature")

    try:
        sig = bytes.fromhex(commit["signature"])
        proof_version = commit.get("proof_version")

        from reliquary.protocol.seed_pool import PROOF_VERSION
        from reliquary.protocol.service_submission import PROOF_VERSION as SERVICE_PROOF_VERSION
        if proof_version not in (
            GRAIL_PROOF_VERSION,
            GRAIL_EPISODE_PROOF_VERSION,
            PROOF_VERSION,
            SERVICE_PROOF_VERSION,
        ):
            logger.debug("Invalid proof version: %s", proof_version)
            return False

        tokens = commit["tokens"]
        commitments = commit["commitments"]
        beacon = commit.get("beacon", {})
        randomness = beacon["randomness"]
        model_info = commit.get("model", {})
        model_name = model_info.get("name", "")
        layer_index = int(model_info.get("layer_index"))

        metadata = commit.get("rollout") or {}
        if proof_version == PROOF_VERSION:
            episode = metadata.get("episode")
            if episode is not None:
                from reliquary.protocol.submission import is_signed_episode

                if (not is_signed_episode(metadata)
                        or metadata.get("service_binding") is None or metadata.get("seed_pool") is None):
                    return False
                msg = build_service_episode_commit_binding(
                    tokens, randomness, model_name, layer_index, commitments,
                    metadata["service_binding"], metadata["seed_pool"], episode,
                )
            elif metadata.get("service_binding") is not None:
                if metadata.get("seed_pool") is None:
                    return False
                msg = build_service_commit_binding(
                    tokens, randomness, model_name, layer_index, commitments,
                    metadata["service_binding"], metadata["seed_pool"],
                )
            else:
                msg = build_public_group_commit_binding(
                    tokens, randomness, model_name, layer_index, commitments,
                    metadata.get("seed_pool"),
                )
        elif proof_version == SERVICE_PROOF_VERSION:
            if metadata.get("episode") is not None or metadata.get("seed_pool") is not None:
                return False
            msg = build_service_commit_binding(
                tokens, randomness, model_name, layer_index, commitments,
                metadata.get("service_binding"),
            )
        elif metadata.get("seed_pool") is not None or metadata.get("service_binding") is not None:
            return False
        elif proof_version == GRAIL_EPISODE_PROOF_VERSION:
            episode = (commit.get("rollout") or {}).get("episode")
            if not isinstance(episode, dict):
                logger.debug("Episode v8 commit missing episode metadata")
                return False
            from reliquary.protocol.submission import is_signed_episode

            if is_signed_episode(commit.get("rollout")):
                return False   # a signed episode is only ever a public-pool service rollout
            msg = build_episode_commit_binding(
                tokens,
                randomness,
                model_name,
                layer_index,
                commitments,
                episode,
            )
        else:
            msg = build_commit_binding(
                tokens,
                randomness,
                model_name,
                layer_index,
                commitments,
            )

        keypair = bt.Keypair(ss58_address=wallet_address)
        return keypair.verify(data=msg, signature=sig)  # type: ignore[union-attr,return-value]
    except Exception as e:
        logger.debug("Signature verification failed: %s", e)
        return False


def build_envelope_binding(
    *,
    miner_hotkey: str,
    window_start: int,
    prompt_idx: int,
    merkle_root: str,
    checkpoint_hash: str,
    drand_round: int,
    randomness: str,
    nonce: str,
    protocol_version: int = 0,
    generation_profile_id: str = "",
    pool_selection: dict | None = None,
    service_binding: dict | None = None,
) -> bytes:
    """Build the canonical message bytes signed by the miner over the
    ``BatchSubmissionRequest`` envelope.

    Domain-separated under ``ENVELOPE_DOMAIN``. Every field that the
    validator routes on must be bound here so the signature attests to
    the COMPLETE intent of the submission:

      * ``miner_hotkey``  — who claims to be sending (the verified signer
        must equal this exact ss58)
      * ``window_start``  — the batcher window the submission targets,
        bounding the signature's validity to one window
      * ``prompt_idx``    — which env prompt this batch is for
      * ``merkle_root``   — the per-batch GRAIL merkle root
      * ``checkpoint_hash`` — the model revision the miner ran
      * ``drand_round``   — the drand quicknet round the miner attached
      * ``randomness``    — the validator-published window randomness the
        miner's GRAIL sketches are derived against (binds the signature
        to a specific validator's window so it can't be replayed cross-
        chain or against a forked validator)
      * ``nonce``         — caller-chosen freshness token; the validator
        does not (currently) dedupe on it but it prevents an attacker
        from precomputing a signature without knowing the miner's
        intended payload

    Layout: ``SHA256(ENVELOPE_DOMAIN || len(x)||x for each x in
    [hotkey_bytes, window_be, prompt_be, merkle_bytes, ckpt_bytes,
     round_be, rand_bytes, nonce_bytes])``.

    Same length-prefix-then-bytes pattern as ``build_commit_binding`` so
    field boundaries are unambiguous and no extension attack is possible.
    """

    def _len_bytes(b: bytes) -> bytes:
        return len(b).to_bytes(4, "big")

    hotkey_b = miner_hotkey.encode("utf-8")
    # Use 8-byte big-endian for the integer fields — comfortable headroom
    # over any expected window/prompt/round magnitude.
    window_b = int(window_start).to_bytes(8, "big", signed=False)
    prompt_b = int(prompt_idx).to_bytes(8, "big", signed=False)
    round_b = int(drand_round).to_bytes(8, "big", signed=False)

    # Hex-string fields: accept with or without ``0x`` prefix. Empty
    # string is permitted for ``checkpoint_hash`` (bootstrap sentinel)
    # and ``randomness`` (pre-OPEN windows in tests).
    def _hex_bytes(s: str) -> bytes:
        clean = (s or "").strip().replace("0x", "").replace("0X", "")
        if len(clean) % 2 != 0:
            clean = "0" + clean
        if not clean:
            return b""
        return bytes.fromhex(clean)

    merkle_b = _hex_bytes(merkle_root)
    ckpt_b = (checkpoint_hash or "").encode("utf-8")  # opaque string, not always hex
    rand_b = _hex_bytes(randomness)
    nonce_b = (nonce or "").encode("utf-8")

    profile_b = generation_profile_id.encode("utf-8")
    protocol_b = int(protocol_version).to_bytes(8, "big", signed=False)
    parts = (
        hotkey_b,
        window_b,
        prompt_b,
        merkle_b,
        ckpt_b,
        round_b,
        rand_b,
        nonce_b,
    )
    h = hashlib.sha256()
    if service_binding is not None:
        from reliquary.protocol.release_contract import canonical_json_bytes
        from reliquary.protocol.service_submission import ServiceBinding
        binding = ServiceBinding.from_dict(service_binding)
        selection_bytes = b""
        if pool_selection is not None:
            from reliquary.protocol.seed_pool import PoolSelection
            selection_bytes = canonical_json_bytes(PoolSelection.from_dict(pool_selection).to_dict())
        h.update(SERVICE_ENVELOPE_DOMAIN)
        parts = (*parts, protocol_b, profile_b, canonical_json_bytes(binding.to_dict()), selection_bytes)
    elif pool_selection is not None:
        from reliquary.protocol.release_contract import canonical_json_bytes
        from reliquary.protocol.seed_pool import PoolSelection
        selection = PoolSelection.from_dict(pool_selection)
        h.update(PUBLIC_GROUP_ENVELOPE_DOMAIN)
        parts = (*parts, protocol_b, profile_b, canonical_json_bytes(selection.to_dict()))
    elif profile_b:
        h.update(ENVELOPE_DOMAIN_V3)
        parts = (*parts, protocol_b, profile_b)
    else:
        # Exact legacy binding: existing v2 signatures remain valid.
        h.update(ENVELOPE_DOMAIN)
    for part in parts:
        h.update(_len_bytes(part))
        h.update(part)
    return h.digest()


def sign_envelope(
    *,
    wallet,
    miner_hotkey: str,
    window_start: int,
    prompt_idx: int,
    merkle_root: str,
    checkpoint_hash: str,
    drand_round: int,
    randomness: str,
    nonce: str,
    protocol_version: int = 0,
    generation_profile_id: str = "",
    pool_selection: dict | None = None,
    service_binding: dict | None = None,
) -> bytes:
    """Sign the canonical envelope binding with the miner's hotkey keypair.

    Caller is expected to set ``miner_hotkey`` to ``wallet.hotkey.ss58_address``;
    the binding intentionally includes the hotkey so a stolen signature
    can't be reattributed to a different signer.
    """
    if bt is None:
        raise ImportError("bittensor is required for sign_envelope")
    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")

    msg = build_envelope_binding(
        miner_hotkey=miner_hotkey,
        window_start=window_start,
        prompt_idx=prompt_idx,
        merkle_root=merkle_root,
        checkpoint_hash=checkpoint_hash,
        drand_round=drand_round,
        randomness=randomness,
        nonce=nonce,
        protocol_version=protocol_version,
        generation_profile_id=generation_profile_id,
        pool_selection=pool_selection,
        service_binding=service_binding,
    )
    return wallet.hotkey.sign(msg)  # type: ignore[union-attr]


def verify_envelope_signature(
    *,
    miner_hotkey: str,
    window_start: int,
    prompt_idx: int,
    merkle_root: str,
    checkpoint_hash: str,
    drand_round: int,
    randomness: str,
    nonce: str,
    envelope_signature: str,
    protocol_version: int = 0,
    generation_profile_id: str = "",
    pool_selection: dict | None = None,
    service_binding: dict | None = None,
) -> bool:
    """Verify ``envelope_signature`` is a valid sr25519 sig of the canonical
    binding under the ``miner_hotkey`` public key.

    Returns ``False`` on any failure (bad hex, key parse error, sig
    mismatch, missing bittensor). Callers wrap this in a fast-reject
    that records ``BAD_ENVELOPE_SIGNATURE`` and never touches the
    per-hotkey rate-limit counter — the whole point of the binding.
    """
    if bt is None:
        # In test/CI envs without bittensor we cannot verify. Fail-closed.
        logger.debug("verify_envelope_signature: bittensor unavailable")
        return False
    if not envelope_signature:
        return False
    try:
        sig_bytes = bytes.fromhex(envelope_signature)
    except ValueError:
        logger.debug("verify_envelope_signature: signature not valid hex")
        return False
    try:
        msg = build_envelope_binding(
            miner_hotkey=miner_hotkey,
            window_start=window_start,
            prompt_idx=prompt_idx,
            merkle_root=merkle_root,
            checkpoint_hash=checkpoint_hash,
            drand_round=drand_round,
            randomness=randomness,
            nonce=nonce,
            protocol_version=protocol_version,
            generation_profile_id=generation_profile_id,
            pool_selection=pool_selection,
            service_binding=service_binding,
        )
        keypair = bt.Keypair(ss58_address=miner_hotkey)  # type: ignore[union-attr]
        return bool(keypair.verify(data=msg, signature=sig_bytes))
    except Exception as e:
        logger.debug("envelope signature verify failed: %s", e)
        return False


def build_precommit_binding(
    *,
    miner_hotkey: str,
    window_start: int,
    prompt_idx: int,
    merkle_root: str,
    checkpoint_hash: str,
    environment: str,
    payload_bytes: int,
    payload_sha256: str,
    drand_round: int,
    randomness: str,
    protocol_version: int,
    nonce: str,
    generation_profile_id: str = "",
) -> bytes:
    """Build the domain-separated upload-precommit message.

    This repeats the envelope's routing identity and additionally binds the
    environment, exact serialized byte count and digest, and protocol version.
    The validator can therefore reserve a short reveal grace without trusting
    an unsigned header or any miner-controlled arrival timestamp, and the miner
    cannot replace a committed body with a same-sized reveal.
    """

    def _lp(value: bytes) -> bytes:
        return len(value).to_bytes(4, "big") + value

    def _hex_bytes(value: str) -> bytes:
        clean = (value or "").strip().replace("0x", "").replace("0X", "")
        if len(clean) % 2:
            clean = "0" + clean
        return bytes.fromhex(clean) if clean else b""

    fields = (
        miner_hotkey.encode("utf-8"),
        int(window_start).to_bytes(8, "big", signed=False),
        int(prompt_idx).to_bytes(8, "big", signed=False),
        _hex_bytes(merkle_root),
        (checkpoint_hash or "").encode("utf-8"),
        environment.encode("utf-8"),
        int(payload_bytes).to_bytes(8, "big", signed=False),
        _hex_bytes(payload_sha256),
        int(drand_round).to_bytes(8, "big", signed=False),
        _hex_bytes(randomness),
        int(protocol_version).to_bytes(8, "big", signed=False),
        nonce.encode("utf-8"),
    )
    h = hashlib.sha256()
    if generation_profile_id:
        h.update(PRECOMMIT_DOMAIN_V3)
        fields = (*fields, generation_profile_id.encode("utf-8"))
    else:
        # Exact legacy binding: existing v2 precommit signatures remain valid.
        h.update(PRECOMMIT_DOMAIN)
    for field in fields:
        h.update(_lp(field))
    return h.digest()


def sign_precommit(*, wallet, **binding_fields) -> bytes:
    """Sign a canonical upload precommit with the miner hotkey."""
    if bt is None:
        raise ImportError("bittensor is required for sign_precommit")
    if not hasattr(wallet, "hotkey") or not hasattr(wallet.hotkey, "sign"):
        raise TypeError("Wallet must provide hotkey.sign()")
    return wallet.hotkey.sign(build_precommit_binding(**binding_fields))


def verify_precommit_signature(
    *, precommit_signature: str, **binding_fields
) -> bool:
    """Verify a signed upload precommit, failing closed on malformed input."""
    if bt is None or not precommit_signature:
        return False
    try:
        signature = bytes.fromhex(precommit_signature)
        message = build_precommit_binding(**binding_fields)
        keypair = bt.Keypair(  # type: ignore[union-attr]
            ss58_address=binding_fields["miner_hotkey"]
        )
        return bool(keypair.verify(data=message, signature=signature))
    except Exception as exc:
        logger.debug("precommit signature verify failed: %s", exc)
        return False


CORPUS_DOMAIN = b"reliquary/corpus-submission/v1"
# A trajectory is signed under its own domain, so its binding can never be
# replayed as a single-turn submission's (or the other way round).
CORPUS_TRAJECTORY_DOMAIN = b"reliquary/corpus-trajectory/v1"
# A trajectory that carries a sandbox transcript: its own domain, plus the transcript's
# digest as one more part. A trajectory without one binds exactly as before.
CORPUS_SIGNED_TRAJECTORY_DOMAIN = b"reliquary/corpus-trajectory-signed/v1"


def transcript_digest(transcript) -> bytes:
    return hashlib.sha256(json.dumps(transcript, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).digest()


def _trajectory_parts(trajectory) -> list[bytes]:
    """sha256 of the tokens, of the span list, of each span's proofs, of the
    final diff, and the stop label (spec §6)."""
    tokens = b"".join(int(t).to_bytes(4, "big", signed=False) for t in trajectory["tokens"])
    spans = b"".join(int(turn["start"]).to_bytes(8, "big", signed=False)
                     + int(turn["end"]).to_bytes(8, "big", signed=False)
                     for turn in trajectory["turns"])
    parts = [hashlib.sha256(tokens).digest(), hashlib.sha256(spans).digest()]
    for turn in trajectory["turns"]:
        proofs = b"".join(len(p.encode("ascii")).to_bytes(4, "big") + p.encode("ascii")
                          for p in turn.get("proofs") or [])
        parts.append(hashlib.sha256(proofs).digest())
    parts.append(hashlib.sha256(str(trajectory["final_diff"]).encode("utf-8")).digest())
    parts.append(str(trajectory["stop"]).encode("utf-8"))
    return parts


def _corpus_fields(request) -> dict:
    return request.model_dump() if hasattr(request, "model_dump") else dict(request)


def build_corpus_binding(request) -> bytes:
    """Digest of every field a corpus submission is admitted and paid on.

    The same length-prefixed layout as the envelope binding. Completions are
    bound in order, each as the digests of its tokens, text and proofs, so the
    binding stays small however long the completions are.
    """
    body = _corpus_fields(request)

    def _len_bytes(b: bytes) -> bytes:
        return len(b).to_bytes(4, "big")

    def _sha(b: bytes) -> bytes:
        return hashlib.sha256(b).digest()

    parts = [
        str(body["job_id"]).encode("utf-8"),
        str(body["miner_hotkey"]).encode("utf-8"),
        int(body["cursor"]).to_bytes(8, "big", signed=False),
        int(body["prompt_index"]).to_bytes(8, "big", signed=False),
        str(body["checkpoint_sha256"]).encode("utf-8"),
        _sha(str(body["rendered_prompt"]).encode("utf-8")),
    ]
    trajectory = body.get("trajectory")
    if trajectory is not None:
        transcript = trajectory.get("transcript")
        domain = CORPUS_TRAJECTORY_DOMAIN if transcript is None else CORPUS_SIGNED_TRAJECTORY_DOMAIN
        parts += _trajectory_parts(trajectory)
        if transcript is not None:
            parts.append(transcript_digest(transcript))
    else:
        domain = CORPUS_DOMAIN
        for completion in body["completions"]:
            tokens = b"".join(int(t).to_bytes(4, "big", signed=False) for t in completion["tokens"])
            proofs = b"".join(
                _len_bytes(p.encode("ascii")) + p.encode("ascii")
                for p in completion.get("proofs") or []
            )
            parts += [_sha(tokens), _sha(str(completion["text"]).encode("utf-8")), _sha(proofs)]
    h = hashlib.sha256()
    h.update(domain)
    for part in parts:
        h.update(_len_bytes(part))
        h.update(part)
    return h.digest()


def corpus_submission_id(request) -> str:
    """The submission's storage key: its signed binding, so a resend is the same object."""
    return build_corpus_binding(request).hex()


def sign_corpus_submission(wallet, request) -> str:
    if bt is None:
        raise ImportError("bittensor is required for sign_corpus_submission")
    return wallet.hotkey.sign(build_corpus_binding(request)).hex()  # type: ignore[union-attr]


def verify_corpus_signature(request) -> bool:
    """False on any failure; fail-closed without bittensor, like the envelope."""
    if bt is None:
        logger.debug("verify_corpus_signature: bittensor unavailable")
        return False
    body = _corpus_fields(request)
    try:
        sig_bytes = bytes.fromhex(str(body.get("signature") or ""))
    except ValueError:
        return False
    if not sig_bytes:
        return False
    try:
        keypair = bt.Keypair(ss58_address=str(body["miner_hotkey"]))  # type: ignore[union-attr]
        return bool(keypair.verify(data=build_corpus_binding(request), signature=sig_bytes))
    except Exception as e:
        logger.debug("corpus signature verify failed: %s", e)
        return False


# Its own domain, so a skip signature never verifies as a submission's (or the
# other way round) even over the same job, hotkey, cursor and index.
CORPUS_SKIP_DOMAIN = b"reliquary/corpus-skip/v2"


def build_corpus_skip_binding(request) -> bytes:
    """Digest of a skip: the job, the hotkey, and the walk steps it gives up."""
    body = _corpus_fields(request)
    parts = [
        str(body["job_id"]).encode("utf-8"),
        str(body["miner_hotkey"]).encode("utf-8"),
        int(body["cursor"]).to_bytes(8, "big", signed=False),
        int(body["prompt_index"]).to_bytes(8, "big", signed=False),
        int(body["to_cursor"]).to_bytes(8, "big", signed=False),
    ]
    h = hashlib.sha256()
    h.update(CORPUS_SKIP_DOMAIN)
    for part in parts:
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.digest()


def sign_corpus_skip(wallet, request) -> str:
    if bt is None:
        raise ImportError("bittensor is required for sign_corpus_skip")
    return wallet.hotkey.sign(build_corpus_skip_binding(request)).hex()  # type: ignore[union-attr]


def verify_corpus_skip_signature(request) -> bool:
    """False on any failure; fail-closed without bittensor, like a submission."""
    if bt is None:
        logger.debug("verify_corpus_skip_signature: bittensor unavailable")
        return False
    body = _corpus_fields(request)
    try:
        sig_bytes = bytes.fromhex(str(body.get("signature") or ""))
    except ValueError:
        return False
    if not sig_bytes:
        return False
    try:
        keypair = bt.Keypair(ss58_address=str(body["miner_hotkey"]))  # type: ignore[union-attr]
        return bool(keypair.verify(data=build_corpus_skip_binding(request), signature=sig_bytes))
    except Exception as e:
        logger.debug("corpus skip signature verify failed: %s", e)
        return False


# A draw job's light leases (``corpus.draw_leases``), each under its own domain.
CORPUS_LEASE_DOMAIN = b"reliquary/corpus-lease/v1"
CORPUS_LEASE_RELEASE_DOMAIN = b"reliquary/corpus-lease-release/v1"
# A job priced by auction (``corpus.token_auction``): a hotkey's ask, signed and single-use like a lease request.
CORPUS_ASK_DOMAIN = b"reliquary/corpus-ask/v1"
# An offer with its capacity, and a lease request for several slots: the new field is bound under a new domain.
CORPUS_ASK_CAPACITY_DOMAIN = b"reliquary/corpus-ask/v2"
CORPUS_LEASE_COUNT_DOMAIN = b"reliquary/corpus-lease/v2"
# An offer that takes its next leases in its submissions' answers (``swap``).
CORPUS_ASK_SWAP_DOMAIN = b"reliquary/corpus-ask/v3"
# A lease request or an offer naming the dtype its miner computes in: every field of the older domains, the dtype
# last. Absent, the request binds as it always did.
CORPUS_LEASE_DTYPE_DOMAIN = b"reliquary/corpus-lease/v3"
CORPUS_ASK_DTYPE_DOMAIN = b"reliquary/corpus-ask/v4"

# A job priced by contract (``corpus.order_contracts``): a standing offer per market, and an exit from a contract.
CORPUS_STANDING_ASK_DOMAIN = b"reliquary/corpus-standing-ask/v1"
CONTRACT_EXIT_DOMAIN = b"reliquary/contract-exit/v1"


def build_corpus_standing_ask_binding(request) -> bytes:
    body = _corpus_fields(request)
    return _bound(CORPUS_STANDING_ASK_DOMAIN, [
        str(body["market"]).encode(), str(body["miner_hotkey"]).encode(),
        int(body["issued_at"]).to_bytes(8, "big", signed=False), str(body["nonce"]).encode(),
        int(body["micro_alpha_per_mtoken"]).to_bytes(8, "big", signed=False),
        int(body["capacity"]).to_bytes(8, "big", signed=False)])


def build_contract_exit_binding(request) -> bytes:
    body = _corpus_fields(request)
    return _bound(CONTRACT_EXIT_DOMAIN, [
        str(body["job_id"]).encode(), str(body["miner_hotkey"]).encode(),
        int(body["issued_at"]).to_bytes(8, "big", signed=False), str(body["nonce"]).encode()])


def build_corpus_lease_binding(request) -> bytes:
    """A lease request's, a release's, an ask's (``CorpusAskRequest``), a standing offer's or an exit's binding,
    each under its own domain. An exit has a lease request's fields: it is told apart by its type."""
    from reliquary.protocol.corpus_submission import CorpusExitRequest

    if isinstance(request, CorpusExitRequest):
        return build_contract_exit_binding(request)
    body = _corpus_fields(request)
    if "market" in body:
        return build_corpus_standing_ask_binding(request)
    dtype = body.get("dtype")
    if "micro_alpha_per_mtoken" in body:
        parts = [str(body["job_id"]).encode(), str(body["miner_hotkey"]).encode(),
                 int(body["issued_at"]).to_bytes(8, "big", signed=False), str(body["nonce"]).encode(),
                 int(body["micro_alpha_per_mtoken"]).to_bytes(8, "big", signed=False)]
        if dtype is not None:
            # Capacity 0 = absent (a capacity is at least 1), then swap, then the dtype.
            return _bound(CORPUS_ASK_DTYPE_DOMAIN, [
                *parts, int(body.get("capacity") or 0).to_bytes(8, "big", signed=False),
                b"\x01" if body.get("swap") else b"\x00", str(dtype).encode()])
        if body.get("swap"):
            return _bound(CORPUS_ASK_SWAP_DOMAIN, [*parts, int(body.get("capacity") or 1).to_bytes(8, "big",
                                                                                               signed=False)])
        if body.get("capacity") is None:
            return _bound(CORPUS_ASK_DOMAIN, parts)
        return _bound(CORPUS_ASK_CAPACITY_DOMAIN, [*parts, int(body["capacity"]).to_bytes(8, "big", signed=False)])
    if "lease_id" in body:
        return _bound(CORPUS_LEASE_RELEASE_DOMAIN, [str(body["job_id"]).encode(), str(body["miner_hotkey"]).encode(),
                                                   str(body["lease_id"]).encode()])
    parts = [str(body["job_id"]).encode(), str(body["miner_hotkey"]).encode(),
             int(body["issued_at"]).to_bytes(8, "big", signed=False), str(body["nonce"]).encode()]
    if dtype is not None:
        # Count 0 = absent (a count is at least 1), then the dtype.
        return _bound(CORPUS_LEASE_DTYPE_DOMAIN, [
            *parts, int(body.get("count") or 0).to_bytes(8, "big", signed=False), str(dtype).encode()])
    if body.get("count") is None:
        return _bound(CORPUS_LEASE_DOMAIN, parts)
    return _bound(CORPUS_LEASE_COUNT_DOMAIN, [*parts, int(body["count"]).to_bytes(8, "big", signed=False)])


def sign_corpus_lease(wallet, request) -> str:
    """A lease request's or a release's signature (``CorpusLeaseRequest`` / ``CorpusLeaseReleaseRequest``)."""
    if bt is None:
        raise ImportError("bittensor is required for sign_corpus_lease")
    return wallet.hotkey.sign(build_corpus_lease_binding(request)).hex()  # type: ignore[union-attr]


def verify_corpus_lease_signature(request) -> bool:
    """False on any failure; fail-closed without bittensor, like a submission."""
    if bt is None:
        return False
    body = _corpus_fields(request)
    try:
        sig_bytes = bytes.fromhex(str(body.get("signature") or ""))
        if not sig_bytes:
            return False
        keypair = bt.Keypair(ss58_address=str(body["miner_hotkey"]))  # type: ignore[union-attr]
        return bool(keypair.verify(data=build_corpus_lease_binding(request), signature=sig_bytes))
    except Exception as e:
        logger.debug("corpus lease signature verify failed: %s", e)
        return False


# Sandbox session requests (plan 3), each under its own domain: an open never verifies
# as a close, a submission or a skip.
SANDBOX_OPEN_DOMAIN = b"reliquary/sandbox-session-open/v1"
SANDBOX_CLOSE_DOMAIN = b"reliquary/sandbox-session-close/v1"


def _bound(domain: bytes, parts: list[bytes]) -> bytes:
    h = hashlib.sha256()
    h.update(domain)
    for part in parts:
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.digest()


def _engagement_bytes(engagement) -> bytes:
    present = {key: value for key, value in dict(engagement).items() if value is not None}
    return json.dumps(present, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _audience(validator_hotkey: str, path: str) -> list[bytes]:
    """The request's audience: the validator's hotkey (ss58) and the HTTP path it is
    posted to, so a signed request never verifies at another validator or route."""
    return [str(validator_hotkey).encode("utf-8"), str(path).encode("utf-8")]


def build_sandbox_open_binding(request, *, validator_hotkey: str, path: str) -> bytes:
    body = _corpus_fields(request)
    return _bound(SANDBOX_OPEN_DOMAIN, [
        str(body["miner_hotkey"]).encode("utf-8"), str(body["request_id"]).encode("utf-8"),
        int(body["at"]).to_bytes(8, "big", signed=False),
        hashlib.sha256(_engagement_bytes(body["engagement"])).digest(),
        *_audience(validator_hotkey, path)])


def build_sandbox_close_binding(request, *, validator_hotkey: str, path: str) -> bytes:
    body = _corpus_fields(request)
    transcript = body.get("transcript")
    return _bound(SANDBOX_CLOSE_DOMAIN, [
        str(body["miner_hotkey"]).encode("utf-8"), str(body["request_id"]).encode("utf-8"),
        int(body["at"]).to_bytes(8, "big", signed=False), str(body["session_id"]).encode("utf-8"),
        str(body["reason"]).encode("utf-8"),
        b"" if transcript is None else transcript_digest(transcript),
        *_audience(validator_hotkey, path)])


def hotkey_signature_bytes(signature_hex: str) -> bytes | None:
    """The signature bytes ``verify_hotkey_signature`` verifies for this text (it accepts upper case, surrounding
    blanks and ``0x``), or None when it is not hex: one signature, however spelt, has one value (a replay guard keys
    on it)."""
    try:
        signature = bytes.fromhex((signature_hex or "").strip().replace("0x", "").replace("0X", ""))
    except ValueError:
        return None
    return signature or None


def verify_hotkey_signature(hotkey: str, binding: bytes, signature_hex: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    if bt is None:
        return False
    signature = hotkey_signature_bytes(signature_hex)
    if signature is None:
        return False
    try:
        keypair = bt.Keypair(ss58_address=hotkey)  # type: ignore[union-attr]
        return bool(keypair.verify(data=binding, signature=signature))
    except Exception as e:
        logger.debug("hotkey signature verify failed: %s", type(e).__name__)
        return False


def verify_sandbox_open_signature(request, *, validator_hotkey: str, path: str) -> bool:
    body = _corpus_fields(request)
    binding = build_sandbox_open_binding(request, validator_hotkey=validator_hotkey, path=path)
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding,
                                   str(body.get("signature") or ""))


def verify_sandbox_close_signature(request, *, validator_hotkey: str, path: str) -> bool:
    body = _corpus_fields(request)
    binding = build_sandbox_close_binding(request, validator_hotkey=validator_hotkey, path=path)
    return verify_hotkey_signature(str(body["miner_hotkey"]), binding,
                                   str(body.get("signature") or ""))


# An episode precommit, signed by the miner for one validator and route (same audience rule
# as the sandbox session requests). The precommit is re-parsed strictly and bound in its canonical
# form, so it has exactly one signed encoding.
EPISODE_PRECOMMIT_DOMAIN = b"reliquary/episode-precommit/v1"


def build_episode_precommit_binding(precommit, *, at: int, validator_hotkey: str, path: str) -> bytes:
    """``precommit``: an ``EpisodePrecommit`` or its ``to_dict()``; EpisodeWireError if malformed."""
    from reliquary.protocol.release_contract import canonical_json_bytes
    from reliquary.protocol.service_episode import EpisodePrecommit

    if not isinstance(precommit, EpisodePrecommit):
        precommit = EpisodePrecommit.from_dict(precommit)
    if type(at) is not int:
        raise TypeError("at: integer seconds required")
    return _bound(EPISODE_PRECOMMIT_DOMAIN, [
        canonical_json_bytes(precommit.to_dict()), at.to_bytes(8, "big", signed=False),
        *_audience(validator_hotkey, path)])


def verify_episode_precommit_signature(hotkey: str, precommit, *, at: int, signature: str,
                                       validator_hotkey: str, path: str) -> bool:
    """False on any failure (malformed precommit, or one naming another hotkey, included);
    fail-closed without bittensor."""
    from reliquary.protocol.service_episode import EpisodePrecommit

    try:
        parsed = precommit if isinstance(precommit, EpisodePrecommit) else EpisodePrecommit.from_dict(precommit)
        if parsed.hotkey != hotkey:
            return False
        binding = build_episode_precommit_binding(parsed, at=at, validator_hotkey=validator_hotkey,
                                                  path=path)
    except (TypeError, ValueError, OverflowError, KeyError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# A miner's request for its own RL session allocation, signed for one validator and route: only the hotkey's
# owner learns its standing.
RL_ALLOCATION_DOMAIN = b"reliquary/rl-allocation/v1"


def build_rl_allocation_binding(*, hotkey: str, at: int, validator_hotkey: str, path: str) -> bytes:
    if type(at) is not int or at < 0:
        raise TypeError("at: non-negative integer seconds required")
    return _bound(RL_ALLOCATION_DOMAIN, [str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False),
                                         *_audience(validator_hotkey, path)])


def verify_rl_allocation_signature(hotkey: str, *, at: int, signature: str, validator_hotkey: str,
                                   path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_allocation_binding(hotkey=hotkey, at=at, validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# A miner's RL lease request (rl-async-design.md §4.2), signed for one validator and route. The prompt list is
# bound in its order as 8-byte integers, so the signed request names exactly the prompts it asks for.
RL_LEASE_DOMAIN = b"reliquary/rl-lease/v1"


def build_rl_lease_binding(*, hotkey: str, at: int, environment: str, checkpoint: int, prompt_ids,
                           validator_hotkey: str, path: str) -> bytes:
    if type(at) is not int or at < 0:
        raise TypeError("at: non-negative integer seconds required")
    if type(checkpoint) is not int or checkpoint < 0:
        raise TypeError("checkpoint: non-negative integer required")
    ids = list(prompt_ids)
    if any(type(p) is not int or p < 0 for p in ids):
        raise TypeError("prompt ids: non-negative integers required")
    prompts = hashlib.sha256(b"".join(p.to_bytes(8, "big", signed=False) for p in ids)).digest()
    return _bound(RL_LEASE_DOMAIN, [
        str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False), str(environment).encode("utf-8"),
        checkpoint.to_bytes(8, "big", signed=False), len(ids).to_bytes(4, "big"), prompts,
        *_audience(validator_hotkey, path)])


def verify_rl_lease_signature(hotkey: str, *, at: int, environment: str, checkpoint: int, prompt_ids,
                              signature: str, validator_hotkey: str, path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_lease_binding(hotkey=hotkey, at=at, environment=environment, checkpoint=checkpoint,
                                         prompt_ids=prompt_ids, validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# A miner's read of its own open RL leases (``GET /rl/lease/mine``, to recover them after losing its journal): only
# the hotkey can list them (they carry nonces), signed for one validator and route.
RL_LEASE_MINE_DOMAIN = b"reliquary/rl-lease-mine/v1"


def build_rl_lease_mine_binding(*, hotkey: str, at: int, validator_hotkey: str, path: str) -> bytes:
    if type(at) is not int or at < 0:
        raise TypeError("at: non-negative integer seconds required")
    return _bound(RL_LEASE_MINE_DOMAIN, [str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False),
                                         *_audience(validator_hotkey, path)])


def verify_rl_lease_mine_signature(hotkey: str, *, at: int, signature: str, validator_hotkey: str,
                                   path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_lease_mine_binding(hotkey=hotkey, at=at, validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# A miner giving up one of its open RL leases (``POST /rl/lease/forfeit``): charged as its expiry, the quota slot
# freed now instead of at the lease's end. Signed for one validator and route.
RL_LEASE_FORFEIT_DOMAIN = b"reliquary/rl-lease-forfeit/v1"


def build_rl_lease_forfeit_binding(*, hotkey: str, at: int, lease_id: str, validator_hotkey: str,
                                   path: str) -> bytes:
    if type(at) is not int or at < 0:
        raise TypeError("at: non-negative integer seconds required")
    return _bound(RL_LEASE_FORFEIT_DOMAIN, [str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False),
                                            str(lease_id).encode("utf-8"), *_audience(validator_hotkey, path)])


def verify_rl_lease_forfeit_signature(hotkey: str, *, at: int, lease_id: str, signature: str,
                                      validator_hotkey: str, path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_lease_forfeit_binding(hotkey=hotkey, at=at, lease_id=lease_id,
                                                 validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# A hotkey's offer on one env of an RL task priced by auction (``rl_auction``): its price per million matched
# tokens and the groups it can hold at once, signed for one validator and route, single-use.
RL_ASK_DOMAIN = b"reliquary/rl-ask/v1"


def build_rl_ask_binding(*, hotkey: str, at: int, environment: str, micro_alpha_per_mtoken: int, capacity: int,
                         validator_hotkey: str, path: str) -> bytes:
    for name, value in (("at", at), ("micro_alpha_per_mtoken", micro_alpha_per_mtoken), ("capacity", capacity)):
        if type(value) is not int or value < 0:
            raise TypeError(f"{name}: non-negative integer required")
    return _bound(RL_ASK_DOMAIN, [str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False),
                                  str(environment).encode("utf-8"),
                                  micro_alpha_per_mtoken.to_bytes(8, "big", signed=False),
                                  capacity.to_bytes(4, "big", signed=False), *_audience(validator_hotkey, path)])


def verify_rl_ask_signature(hotkey: str, *, at: int, environment: str, micro_alpha_per_mtoken: int, capacity: int,
                            signature: str, validator_hotkey: str, path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_ask_binding(hotkey=hotkey, at=at, environment=environment,
                                       micro_alpha_per_mtoken=micro_alpha_per_mtoken, capacity=capacity,
                                       validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# An RL task priced by contract (``corpus.order_contracts``): a hotkey's standing offer on an env's market
# (``rl|<env>``, capacity 0 withdraws it), and its exit from its contract on an env. Signed for one validator and
# route, single-use; the exit shares the orders' exit domain, its fields (and route) are RL's.
RL_STANDING_ASK_DOMAIN = b"reliquary/rl-standing-ask/v1"


def build_rl_standing_ask_binding(*, hotkey: str, at: int, environment: str, micro_alpha_per_mtoken: int,
                                  capacity: int, validator_hotkey: str, path: str) -> bytes:
    for name, value in (("at", at), ("micro_alpha_per_mtoken", micro_alpha_per_mtoken), ("capacity", capacity)):
        if type(value) is not int or value < 0:
            raise TypeError(f"{name}: non-negative integer required")
    return _bound(RL_STANDING_ASK_DOMAIN, [str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False),
                                           str(environment).encode("utf-8"),
                                           micro_alpha_per_mtoken.to_bytes(8, "big", signed=False),
                                           capacity.to_bytes(4, "big", signed=False),
                                           *_audience(validator_hotkey, path)])


def verify_rl_standing_ask_signature(hotkey: str, *, at: int, environment: str, micro_alpha_per_mtoken: int,
                                     capacity: int, signature: str, validator_hotkey: str, path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_standing_ask_binding(hotkey=hotkey, at=at, environment=environment,
                                                micro_alpha_per_mtoken=micro_alpha_per_mtoken, capacity=capacity,
                                                validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


def build_rl_exit_binding(*, hotkey: str, at: int, environment: str, validator_hotkey: str, path: str) -> bytes:
    if type(at) is not int or at < 0:
        raise TypeError("at: non-negative integer seconds required")
    return _bound(CONTRACT_EXIT_DOMAIN, [b"rl", str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False),
                                         str(environment).encode("utf-8"), *_audience(validator_hotkey, path)])


def verify_rl_exit_signature(hotkey: str, *, at: int, environment: str, signature: str, validator_hotkey: str,
                             path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_exit_binding(hotkey=hotkey, at=at, environment=environment,
                                        validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)


# A miner's async RL submission (rl-async-design.md §4.4), signed for one validator and route: the lease it ends
# and the digest of its rollouts (``protocol.rl_submit.rollouts_digest``).
RL_SUBMIT_DOMAIN = b"reliquary/rl-submit/v1"


def build_rl_submit_binding(*, hotkey: str, at: int, lease_id: str, rollouts_digest: bytes,
                            validator_hotkey: str, path: str) -> bytes:
    if type(at) is not int or at < 0:
        raise TypeError("at: non-negative integer seconds required")
    if not isinstance(rollouts_digest, (bytes, bytearray)) or len(rollouts_digest) != 32:
        raise TypeError("rollouts digest: 32 bytes required")
    return _bound(RL_SUBMIT_DOMAIN, [
        str(hotkey).encode("utf-8"), at.to_bytes(8, "big", signed=False), str(lease_id).encode("utf-8"),
        bytes(rollouts_digest), *_audience(validator_hotkey, path)])


def verify_rl_submit_signature(hotkey: str, *, at: int, lease_id: str, rollouts_digest: bytes, signature: str,
                               validator_hotkey: str, path: str) -> bool:
    """False on any failure; fail-closed without bittensor."""
    try:
        binding = build_rl_submit_binding(hotkey=hotkey, at=at, lease_id=lease_id, rollouts_digest=rollouts_digest,
                                          validator_hotkey=validator_hotkey, path=path)
    except (TypeError, ValueError, OverflowError):
        return False
    return verify_hotkey_signature(hotkey, binding, signature)
