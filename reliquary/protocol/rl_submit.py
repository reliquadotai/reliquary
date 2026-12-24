"""Wire format of an async RL submission (rl-async-design.md §4.4; implementation map §3).

A group is the lease's ``GROUP_ROLLOUTS`` rollouts, every index present, each carrying only its completion token
ids (the validator renders the prompt itself) as ``base64(zlib(uint32 little-endian))``, plus the BFT force span
(completion-relative) where the environment forces one. No rewards, logprobs or proofs: the validator grades and
verifies on its own. ``rollouts_digest`` (over the rollouts exactly as sent) is what the miner signs
(``signatures.build_rl_submit_binding``), so the validator checks the signature before it inflates anything.

Episodes (multi-turn, signed sandboxes; design §4.10). A rollout of an episode env also carries ``episode``:
``{"spans": [[start, end], ...], "stop": str, "transcript": {...}}``. ``tokens`` is then everything after the
validator's prompt render (model turns, tool observations and renderer markup), ``spans`` the model turns
(completion-relative, ordered, non-overlapping), ``stop`` the stop the harness admits (``episode_commit``) and
``transcript`` the gateway-signed session transcript whose token names the engagement
``rl-lease:{lease_id}:{index}``. The digest binds the episode by ``episode_digest``; a single-turn rollout's
digest is unchanged.

Body size (``/rl/submit``). A single-turn group's body is at most ``MAX_SUBMIT_BODY_BYTES`` (8 MiB). An episode
group carries 16 signed transcripts (each up to the gateway's ``MAX_TRANSCRIPT_BYTES``): its body may reach
``MAX_EPISODE_SUBMIT_BODY_BYTES`` (64 MiB) once inflated, on a validator serving episode envs. The miner sends an
episode group gzipped (``Content-Encoding: gzip``, ``gzip_body``; transcripts are JSON and compress well); the
validator inflates it within the cap (``inflate_body``: no decompression bomb). The signature is over the
rollouts, never over the encoding.

Every submission names its hotkey in the ``HOTKEY_HEADER`` header (the body's ``miner_hotkey``): the validator
checks its registration before it reads or inflates the body, and refuses a body whose hotkey differs.
"""
from __future__ import annotations


GROUP_ROLLOUTS = 16          # design §4.4: 16 draws per lease, all submitted (the new run's profile)
MAX_SUBMIT_BODY_BYTES = 8 * 1024 * 1024
MAX_EPISODE_SUBMIT_BODY_BYTES = 64 * 1024 * 1024
GZIP = "gzip"
HOTKEY_HEADER = "X-Reliquary-Hotkey"
_TOKEN_BYTES = 4
_DIGEST_DOMAIN = b"reliquary/rl-submit-rollouts/v1"
_EPISODE_DOMAIN = b"reliquary/rl-submit-episode/v1"
EPISODE_KEYS = frozenset({"spans", "stop", "transcript"})


def episode_spans(episode, completion_length: int) -> tuple[tuple[int, int], ...]:
    """The model spans of an episode as sent, read strictly (ValueError otherwise): ``episode`` has exactly
    ``EPISODE_KEYS``, a string stop, a mapping transcript and integer pairs, ordered, non-overlapping, non-empty,
    inside the completion, the first starting at 0 (the first model turn follows the prompt) and the last ending
    at its end (an episode ends on a model turn)."""
    if not isinstance(episode, dict) or set(episode) != EPISODE_KEYS:
        raise ValueError(f"an episode is exactly {sorted(EPISODE_KEYS)}")
    if not isinstance(episode["stop"], str) or not isinstance(episode["transcript"], dict):
        raise ValueError("episode: a string stop and a transcript object")
    raw = episode["spans"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("episode: at least one model span")
    spans, previous = [], 0
    for pair in raw:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(type(v) is int for v in pair)
                or pair[0] < previous or pair[1] <= pair[0] or pair[1] > completion_length):
            raise ValueError("episode spans: ordered, non-overlapping integer pairs inside the completion")
        spans.append((pair[0], pair[1]))
        previous = pair[1]
    if spans[0][0] != 0 or spans[-1][1] != completion_length:
        raise ValueError("episode spans: the completion starts and ends on a model turn")
    return tuple(spans)


__all__ = ["EPISODE_KEYS", "GROUP_ROLLOUTS", "GZIP", "HOTKEY_HEADER", "MAX_EPISODE_SUBMIT_BODY_BYTES",
    "MAX_SUBMIT_BODY_BYTES", "episode_spans"]
