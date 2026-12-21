"""Tripwires on every entry point of the next-RL-run service stack (phase 1) and of signed episodes.

A legacy RL task and a corpus job must never reach them; a single-turn v2 order never reaches the signed-episode ones. ``rl_service_tripwires`` is autouse where it is
imported: it replaces each entry point by a wrapper that RAISES and RECORDS the call, and fails the test
afterwards if anything was recorded (a caller that swallows the exception does not hide it).

Used two ways: ``from tests.unit.rl_tripwires import rl_service_tripwires`` in a test module (armed for that
module only), and ``pytest -p tests.unit.rl_tripwires <legacy test file>`` (``test_next_rl_run_inertness``
reruns the legacy and corpus suites that way). ``tests.unit.episode_tripwires`` arms the signed-episode entry points
only (``EPISODE_ARMED`` and ``EPISODE_CONDITIONAL``), for the single-turn v2 suites that legitimately run the phase 1
stack (``test_episode_inertness``).
"""
from __future__ import annotations

import contextlib
import importlib


# label -> (owner, attr, original attribute) of the armed entry points, filled by the fixture.
_ORIGINALS: dict[str, tuple] = {}


@contextlib.contextmanager
def real_entry(module_name: str, dotted: str):
    """Run a block with ONE armed entry point restored (a test that legitimately declares a service task needs
    its contract parsed). Everything else stays armed."""
    owner, attr, original = _ORIGINALS[f"{module_name}.{dotted}"]
    armed = owner.__dict__[attr]
    setattr(owner, attr, original)
    try:
        yield
    finally:
        setattr(owner, attr, armed)

# (module, qualified attribute). ``validate_submission_policy`` is deliberately NOT here: the legacy admission
# path calls it with no policy and it must return None (checked by ``_policy_must_stay_none`` below).

# Signed episodes in the v2 path: never reached by a legacy task, a single-turn order or a corpus job.


def _kw(args, kwargs, name, position):
    return kwargs[name] if name in kwargs else (args[position] if len(args) > position else None)


# Signed-episode entry points a legacy task, a single-turn order or a corpus job DOES call, where the new code returns
# at once: wrapped, run for real, and recorded only when ``predicate(args, kwargs, result)`` says the episode
# branch was taken. Both the defining module and the name a caller imported are wrapped.

# Entry points a legacy boot / window DOES call, returning at once when there is no runtime: they are wrapped,
# not blocked, and recorded only when called on an instance that has a service runtime.


# Modules of the optional sandbox extras. Without them installed, an entry point under them
# cannot be imported at all, so a legacy path reaching it would fail on its own: its
# tripwire is not armed (the CPU suite runs without the extras).
_OPTIONAL_EXTRA_PACKAGES = ("reliquary_sandbox", "reliquary_sandbox_service",
                            "reliquary_sandbox_verifiers", "verifiers")


def _resolve(module_name: str, dotted: str):
    owner = importlib.import_module(module_name)
    *path, attr = dotted.split(".")
    for name in path:
        owner = getattr(owner, name)
    return owner, attr
