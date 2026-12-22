"""Durable local queue feeding the R2 ``reliquary/training/`` prefix."""




def test_fill_closed_emissions_per_window_derives_from_publish_interval():
    """16 for the same reason FILL_CLOSED_TARGET_GROUPS_PER_ENV is 256:
    one B_BATCH-per-environment emission per optimizer step, and the
    target is CHECKPOINT_PUBLISH_INTERVAL_WINDOWS steps worth of groups."""
    from reliquary.constants import (
        CHECKPOINT_PUBLISH_INTERVAL_WINDOWS,
        FILL_CLOSED_EMISSIONS_PER_WINDOW,
    )

    assert (
        FILL_CLOSED_EMISSIONS_PER_WINDOW == CHECKPOINT_PUBLISH_INTERVAL_WINDOWS
    )


# ---------------- v6.1: trainer-paced picks step cursor ----------------


# ---------------- R38/R40: fetch_step_cursor (remote read) ------------
# R40 #1: fetch_step_cursor is fire-and-collect -- a call NEVER blocks on
# network I/O. It returns the last COMPLETED value immediately and, when
# that value is stale (>= the TTL) and no fetch is already in flight,
# kicks a background thread to refresh it. Tests that need to observe a
# freshly-fetched value join the kicked thread
# (``q._step_cursor_fetch_thread``) before reading the cache again.


# ---------------- R40 #4: drain skips an unchanged cursor upload -------
