"""Tests for the BATCH_FILLED early-cutoff at HTTP + worker layers.

Once a batcher has sealed (B_BATCH distinct non-cooldown valid submissions
accepted), ``select_batch`` will pick those by ``arrived_at``. Further
submissions land strictly later in arrival order and therefore cannot
displace any of the already-selected entries.

Pre-fix, those late arrivals went through the full pipeline:
  * HTTP /submit queued them
  * Submit worker ran ~5–25 s of GRAIL forward pass per item
  * Result added to ``self._valid`` but never made it into the final batch

In production this caused the queue to grow into the TRAINING phase,
inflated the OPEN→TRAIN transition by 5–15 minutes on busy windows, and
burned ~30× the necessary GPU cycles when spammer hotkeys were active.

Post-fix:
  * HTTP /submit returns ``BATCH_FILLED`` the instant the batcher seals
  * The submit worker drops queue items it picks up after the seal,
    also as ``BATCH_FILLED``
  * Both paths invoke the existing late-drop callback so operators can
    measure the savings in R2 archives
"""

import threading


from reliquary.constants import B_BATCH
from reliquary.protocol.submission import RejectReason


# ---- batcher-level is_sealed() ------------------------------------------


# ---- HTTP /submit early-cutoff ------------------------------------------


def _submission(hotkey: str = "hkX", window_start: int = 500) -> dict:
    """Minimal JSON payload accepted by FastAPI; matches test_late_drop_server."""
    commit = {
        "tokens": list(range(36)),
        "commitments": [{"sketch": 0} for _ in range(36)],
        "proof_version": "v7",
        "model": {"name": "test", "layer_index": 6},
        "signature": "ab" * 32,
        "beacon": {"randomness": "cd" * 16},
        "rollout": {
            "prompt_length": 4, "completion_length": 32,
            "success": True, "total_reward": 1.0, "advantage": 0.0,
            "token_logprobs": [0.0] * 36,
        },
    }
    return {
        "miner_hotkey": hotkey,
        "prompt_idx": 42,
        "window_start": window_start,
        "merkle_root": "00" * 32,
        "rollouts": [{"tokens": list(range(36)), "reward": 1.0, "commit": commit, "env_name": "openmathinstruct"}] * 8,
        "checkpoint_hash": "sha256:test",
        "protocol_version": 2,
    }


# ---- Worker pre-GRAIL drain ---------------------------------------------


# ---- RejectReason enum --------------------------------------------------


def test_batch_filled_reject_reason_exists():
    assert RejectReason.BATCH_FILLED.value == "batch_filled"


# ---- the reason survives the async worker path ---------------------------
