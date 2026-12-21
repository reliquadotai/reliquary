"""A corpus miner: walk the job's prompts in this hotkey's order, generate with
the job's sampling, prove every completion from its own decode activations,
sign, submit.

The loop is written against three small seams (generator, client, signer) so
it is tested without a GPU; ``VllmGenerator`` is the real generator. A
``CorpusClient`` may raise ``CorpusTransientFailure`` (502/503/504, a
timeout, a transport error) -- the signed body is idempotent, so the loop
retries the identical submission rather than paying for a fresh generation --
or ``CorpusPermanentFailure`` (any other HTTP error, or a body this client
cannot make sense of); a run of ``max_consecutive_failures`` of the latter
raises ``CorpusMinerHalted`` rather than spinning forever on a route that
will never answer.
"""

from __future__ import annotations

import logging


logger = logging.getLogger(__name__)

# Reasons after which the cursor on the validator is the truth, not ours.
_RESYNC = frozenset({"prompt_full", "bad_cursor", "prompt_mismatch"})
# Refusals no retry can change: generating on would only burn the card.
# ``dtype_mismatch``: this build computes in another dtype than the job's (an older miner on a float16 order).
_HALT = frozenset({"hotkey_not_registered", "miner_banned", "dtype_mismatch"})
# Skip refusals that only say the read was stale: read `next` again.
_SKIP_REREAD = frozenset({"bad_cursor", "prompt_not_full"})
# How many stale skips in a row before generating anyway; submit then settles it.
_MAX_STALE_SKIPS = 3

# Backoff delays for a retried request, in seconds; the last value repeats.
# Bounded so a long outage does not turn into an ever-growing sleep.
_TRANSIENT_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)

# How many consecutive permanent failures (or reason-less answers) the loop
# tolerates on one call before giving up on it entirely.
_MAX_CONSECUTIVE_FAILURES = 5

# Statuses that say "not now" rather than "never": ledger contention or a store
# outage (503), and a proxy in front of the validator timing out or losing it
# (502/504). A short outage must not count toward the permanent-failure halt.
TRANSIENT_STATUSES = frozenset({502, 503, 504})
# How long the read of a job's open prompts may take.
OPEN_READ_TIMEOUT_SECONDS = 15.0


_SECRET_KEYS = frozenset({"token", "transcript", "signature", "episode_key"})
MAX_LOGGED_DETAIL_CHARS = 500


# A job priced by contract (``corpus.order_contracts``): the standing offer is posted at start and this often; a
# hotkey holding no contract there looks again after NOT_CONTRACTED_WAIT_SECONDS; a stale offer (409) waits a second.
STANDING_REPOST_SECONDS = 600.0
NOT_CONTRACTED_WAIT_SECONDS = 60.0
STALE_ASK_WAIT_SECONDS = 1.0
CONTRACT_WINDOW_PHASES = ("bidding", "topup")
# The shortest and longest waits for a window to close.
WINDOW_WAIT_MIN_SECONDS, WINDOW_WAIT_MAX_SECONDS = 1.0, 600.0


# A base job's lease refusal (``corpus.base_order``): a contract still needs this coldkey's GPUs.
CONTRACTED_ELSEWHERE = "contracted_elsewhere"
# A base job that leases nothing more (its prompts exhausted, or retired).
BASE_ENDED = "ended"
# An ask refusal on a job priced by contract that is no error: no window open, or a contract already held.
CONTRACT_ASK_QUIET = frozenset({"window_closed", "contracted"})


# A lease refusal after which the miner picks slots from the open map as before (an older validator's answer).
_LEASE_FALLBACK = frozenset({"signature_unverifiable", "not_a_draw_job", "job_not_served",
                             # This host's clock or key does not suit the validator: slots from the map as before.
                             "stale_request", "bad_signature"})
# Every slot leased or pending its audit: ask again after this many seconds.
LEASE_WAIT_SECONDS = 30.0


# Room for the rendered prompt beside the job's completion budget.
PROMPT_ALLOWANCE_TOKENS = 8192
# A step runs n sequences; vLLM's default 1,024 overruns a hybrid model's Mamba cache.
MAX_NUM_SEQS = 256
