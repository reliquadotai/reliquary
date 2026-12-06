"""A payer whose key lives in the signing service, not in a wallet on this machine.

``RemotePayerSigner`` is ``ProxySigner`` without a private key. It composes every call
itself, as a wallet would, and asks the service (``reliquary.signer.payout_sign``) for the
signature of the same batch: the service composes it again from the transfers and signs its
own bytes, never the client's. The signer then rebuilds the extrinsic from its own call and
that signature, and refuses it unless its hash is the one the service signed: what is sent is
what both composed.

The service signs announced batches only: ``Proxy.announce``, ``Proxy.proxy_announced`` and
``Proxy.remove_announcement``. A payer without a delay cannot use it.
"""

from __future__ import annotations

from collections.abc import Sequence

from reliquary.ledger.payout import PayoutError, SignedBatch, Transfer
from reliquary.ledger.payout_chain import ProxySigner, _hex


class _PublicWallet:
    """The payer's address, for the calls and the fee queries: nothing here can sign."""

    def __init__(self, keypair) -> None:
        self.coldkeypub = keypair

    @property
    def coldkey(self):
        raise PayoutError("the payer's key is in the signing service: nothing is signed on this machine")


class RemotePayerSigner(ProxySigner):
    def __init__(self, subtensor, client, *, payer: str, netuid: int, collector_coldkey: str,
                 collector_hotkey: str) -> None:
        import bittensor as bt

        super().__init__(subtensor, _PublicWallet(bt.Keypair(ss58_address=payer)), netuid=netuid,
                         collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey)
        self.client = client
        # The transfers of each batch whose call this pass composed, by the call's hash: an
        # announcement is asked for by hash, and the service needs the transfers to compose it.
        self._batches: dict[str, list[Transfer]] = {}
        # What the pass calls each batch it is about to announce, and its plan: (batch id, plan digest).
        self._labels: dict[str, tuple[str, str]] = {}

    def label_batch(self, call_hash: str, *, batch_id: str, plan_digest: str) -> None:
        """The pass names the batch it is about to announce: the service keeps both names beside
        the announcement, so that its journal and the payer's can be read together."""
        self._labels[str(call_hash).lower()] = (str(batch_id), str(plan_digest))

    async def burn_room(self) -> int | None:
        """What the service's ceilings leave for one more announcement, as its status says (the least of
        what its day, its open ceiling and its ceiling per batch have left, at the head its last request
        read): a burn transfer is planned within it. None when the service has read no head since it
        started: its ceilings still refuse an announcement past them."""
        room = (await self.client.status(1)).get("room")
        if room is None:
            return None
        left = room.get("left_rao") if isinstance(room, dict) else None
        if isinstance(left, bool) or not isinstance(left, int) or left < 0:
            raise PayoutError(f"the signing service gave {room!r} as its room, not a whole number of rao left")
        return left

    async def inner_call(self, transfers: Sequence[Transfer]) -> tuple[str, str]:
        call, call_hash = await super().inner_call(transfers)
        self._batches[str(call_hash).lower()] = list(transfers)
        return call, call_hash

    async def sign(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                   era_period: int) -> SignedBatch:
        raise PayoutError("the signing service signs announced batches only: this payer pays through a proxy "
                          "with a delay (--payer-delay)")

    async def _remote(self, action: str, call, *, call_hash: str, transfers: Sequence[Transfer], nonce: int,
                      era_block: int, era_period: int, batch_id: str | None = None,
                      plan_digest: str | None = None) -> SignedBatch:
        from reliquary.signer.payout_client import PayoutSignerRefused

        try:
            answer = await self.client.sign(
                netuid=self.netuid, action=action, call_hash=str(call_hash).lower(),
                transfers=[(t.coldkey, int(t.amount_rao)) for t in transfers], nonce=int(nonce),
                era_block=int(era_block), era_period=int(era_period), batch_id=batch_id,
                plan_digest=plan_digest)
        except PayoutSignerRefused as exc:
            raise PayoutError(f"the signing service refused to {action} this batch: {exc.reason} "
                              f"(HTTP {exc.status}). Nothing was signed") from exc
        extrinsic = await self.subtensor.substrate.create_signed_extrinsic(
            call=call, keypair=self.wallet.coldkeypub, era={"period": int(era_period), "current": int(era_block)},
            nonce=int(nonce), signature=bytes.fromhex(answer.signature_hex))
        rebuilt = _hex(extrinsic.extrinsic_hash)
        if rebuilt != answer.extrinsic_hash:
            raise PayoutError(f"the extrinsic rebuilt from the service's signature is {rebuilt}, the service "
                              f"signed {answer.extrinsic_hash}: the two composed different bytes. Nothing is sent")
        return SignedBatch(extrinsic_hash=rebuilt, nonce=int(nonce), era_block=int(era_block),
                           era_period=int(era_period), payload=extrinsic, on_chain=bool(answer.announced))

    async def sign_announcement(self, call_hash: str, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        transfers = self._batches.get(str(call_hash).lower())
        label = self._labels.get(str(call_hash).lower())
        if transfers is None or label is None:
            raise PayoutError(f"no batch of this pass has the call hash {call_hash}: nothing is announced")
        # Composed ahead by a pass (``prepare_announcement``): the request then leaves at once.
        call = await self._announce(call_hash)
        return await self._remote("announce", call, call_hash=call_hash, transfers=transfers, nonce=nonce,
                                  era_block=era_block, era_period=era_period, batch_id=label[0],
                                  plan_digest=label[1])

    async def sign_announced(self, transfers: Sequence[Transfer], *, nonce: int, era_block: int,
                             era_period: int) -> SignedBatch:
        _, call_hash = await self.inner_call(transfers)
        return await self._remote("execute", await self._announced(transfers), call_hash=call_hash,
                                  transfers=transfers, nonce=nonce, era_block=era_block, era_period=era_period)

    async def sign_withdrawal(self, call_hash: str, *, nonce: int, era_block: int, era_period: int) -> SignedBatch:
        call = await self.subtensor.compose_call("Proxy", "remove_announcement",
                                                 {"real": self.coldkey, "call_hash": call_hash})
        return await self._remote("withdraw", call, call_hash=call_hash, transfers=(), nonce=nonce,
                                  era_block=era_block, era_period=era_period)


__all__ = ["RemotePayerSigner"]
