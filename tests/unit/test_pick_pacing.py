"""Picks are WINDOW events, paced by the trainer's own consumption.

Amendment v6.1 points 2 and 3, rulings R34/R35/R36. Task 11 built the
mechanism (``GrpoWindowBatcher.pick_training_batch``); nothing called it.
This is the caller: on the service's existing 0.5 s poll cadence, one
pick EVENT fires when every environment can seat a full ``B_BATCH`` and
the pacing gate for that pick is open --

  * picks 1..depth  -> ``FILL_CLOSED_FIRST_PICK_SECONDS`` after the
    window opened (nothing has been emitted yet, so there is no cursor
    to wait on);
  * pick k > depth  -> the trainer's cursor has reached THIS window's
    batch ``k - depth - 1``, i.e. the trainer has actually consumed the
    batch ``depth`` picks back and still holds ``depth - 1`` in hand.

No constant encodes the trainer's step time (R31): the cadence is
measured off the cursor, so it survives any model/hardware change on the
train worker unchanged.

After a v6 window closes, the next one does not open until the trainer has
consumed its complete journal range. A later amendment publishes at every
nonempty fill-window boundary, so work-bearing windows additionally wait for
the exact covering successor checkpoint; tombstone-only windows do not.
"""
import asyncio



MATH = "openmathinstruct"
CODE = "opencodeinstruct"
WINDOW = 500


# ------------------------------------------------------------------ #
# constants                                                          #
# ------------------------------------------------------------------ #

def test_the_pacing_constants_have_the_amendments_defaults():
    """First pick waits 30 s; only one unconsumed batch may lead."""
    from reliquary.constants import (
        FILL_CLOSED_FIRST_PICK_SECONDS,
        FILL_CLOSED_PICK_PIPELINE_DEPTH,
    )
    assert FILL_CLOSED_FIRST_PICK_SECONDS == 30.0
    assert FILL_CLOSED_PICK_PIPELINE_DEPTH == 1


# ------------------------------------------------------------------ #
# harness                                                            #
# ------------------------------------------------------------------ #

class _Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


# ------------------------------------------------------------------ #
# A. the pick event loop                                             #
# ------------------------------------------------------------------ #




# ------------------------------------------------------------------ #
# B. rotation waits on CONSUMPTION (R39)                              #
# ------------------------------------------------------------------ #

def _run(coro):
    return asyncio.run(coro)
