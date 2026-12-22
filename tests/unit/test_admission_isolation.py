import multiprocessing
import sys
from types import SimpleNamespace

import bittensor as bt

from reliquary.validator.admission import AdmissionContext, _guard_bittensor_queue_listener_eof_in_child


_TEST_KEYPAIR = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())


def test_admission_child_queue_listener_treats_eof_as_stop(monkeypatch):
    class _Listener:
        def dequeue(self, _block):
            raise EOFError

    listener = _Listener()
    fake_bt = SimpleNamespace(
        logging=SimpleNamespace(_listener=listener)
    )
    monkeypatch.setitem(sys.modules, "bittensor", fake_bt)
    monkeypatch.setattr(
        multiprocessing, "parent_process", lambda: object()
    )

    assert _guard_bittensor_queue_listener_eof_in_child() is True
    assert listener.dequeue(True) is None
    assert listener._reliquary_eof_guarded is True


def _context() -> AdmissionContext:
    return AdmissionContext(
        randomness="cd" * 16,
        environment="openmathinstruct",
        vocab_size=4,
        max_sequence_length=4096,
        eos_token_ids=(),
        canonical_force_ids=(),
        think_close_ids=(),
        bootstrap=False,
        enforce_envelope_signature=False,
        enforce_legacy_merkle=False,
    )
