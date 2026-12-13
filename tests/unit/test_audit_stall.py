from reliquary.validator.audit_stall import AUDIT_STALL_SECONDS, AuditStallWatch


def test_pending_audits_with_no_new_verdict_stall():
    w = AuditStallWatch()
    assert not w.stalled("j", pending=5, audited=10, now=0.0)
    assert not w.stalled("j", pending=5, audited=10, now=AUDIT_STALL_SECONDS - 1)
    assert w.stalled("j", pending=5, audited=10, now=AUDIT_STALL_SECONDS)


def test_a_new_verdict_restarts_the_clock():
    w = AuditStallWatch()
    w.stalled("j", pending=5, audited=10, now=0.0)
    assert not w.stalled("j", pending=7, audited=11, now=AUDIT_STALL_SECONDS)
    assert not w.stalled("j", pending=7, audited=11, now=AUDIT_STALL_SECONDS + 10)
    assert w.stalled("j", pending=7, audited=11, now=2 * AUDIT_STALL_SECONDS)


def test_nothing_pending_is_never_stalled():
    w = AuditStallWatch()
    w.stalled("j", pending=5, audited=10, now=0.0)
    assert not w.stalled("j", pending=0, audited=10, now=AUDIT_STALL_SECONDS)
    assert not w.stalled("j", pending=3, audited=10, now=AUDIT_STALL_SECONDS + 1)


def test_a_stale_judge_stalls_and_recovers():
    w = AuditStallWatch()
    assert not w.stalled("j", pending=None, audited=None, now=0.0)
    assert w.stalled("j", pending=None, audited=None, now=AUDIT_STALL_SECONDS)
    assert not w.stalled("j", pending=4, audited=12, now=AUDIT_STALL_SECONDS + 1)


def test_jobs_no_longer_served_are_forgotten():
    w = AuditStallWatch()
    w.stalled("old", pending=5, audited=1, now=0.0)
    w.keep(["new"])
    assert not w.stalled("old", pending=5, audited=1, now=AUDIT_STALL_SECONDS)


def test_a_child_loop_that_keeps_failing_exits():
    from reliquary.validator.corpus_split import _loop_error_guard

    class Loop:
        def default_exception_handler(self, context):
            pass

    exits, t = [], [0.0]
    handler = _loop_error_guard(Loop(), limit=3, window=60.0, exit_=exits.append, clock=lambda: t[0])
    for _ in range(2):
        handler(Loop(), {"message": "Exception in callback None()"})
    assert exits == []
    t[0] = 61.0                                      # the first two fall out of the window
    handler(Loop(), {"message": "x"})
    handler(Loop(), {"message": "x"})
    assert exits == []
    handler(Loop(), {"message": "x"})
    assert exits == [3]
