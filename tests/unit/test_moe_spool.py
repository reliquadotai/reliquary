from reliquary.moe.spool import RoutingSpool


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_put_and_get_round_trip(tmp_path):
    spool = RoutingSpool(tmp_path, max_bytes=1000, now=Clock())
    spool.put("job/a", 0, b"\x01\x02")
    spool.put("job/a", 1, b"\x03")
    assert spool.get("job/a", 0) == b"\x01\x02" and spool.get("job/a", 1) == b"\x03"
    assert spool.get("job/a", 2) is None and spool.get("other", 0) is None


def test_the_spool_evicts_the_oldest_past_its_size(tmp_path):
    clock = Clock()
    spool = RoutingSpool(tmp_path, max_bytes=1 << 20, now=clock)
    spool.put("j", 0, bytes(4))
    (file,) = tmp_path.iterdir()
    spool.max_bytes = 2 * file.stat().st_size + 1          # room for two entries of this size
    for i in range(1, 3):
        clock.t += 1
        spool.put("j", i, bytes(4))
    assert spool.get("j", 0) is None, "three entries do not fit: the oldest goes"
    assert spool.get("j", 1) == bytes(4) and spool.get("j", 2) == bytes(4)
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= spool.max_bytes


def test_the_spool_drops_after_its_ttl(tmp_path):
    clock = Clock()
    spool = RoutingSpool(tmp_path, max_bytes=1000, now=clock)
    assert spool.ttl_s == 3600
    spool.put("j", 0, b"x")
    clock.t += 3599
    assert spool.get("j", 0) == b"x"
    clock.t += 2
    assert spool.get("j", 0) is None
    spool.prune()
    assert not list(tmp_path.iterdir())


def test_a_restarted_spool_finds_its_files(tmp_path):
    clock = Clock()
    RoutingSpool(tmp_path, max_bytes=1000, now=clock).put("j", 3, b"abc")
    assert RoutingSpool(tmp_path, max_bytes=1000, now=clock).get("j", 3) == b"abc"


def test_the_spool_ttl_covers_the_market_commitment_and_its_reveal():
    from reliquary.models.registry import family_by_id
    from reliquary.moe.spool import spool_ttl_s

    audit = family_by_id("qwen4-35b-a3b").moe_audit
    assert spool_ttl_s(audit) == audit.commitment_ttl_s + audit.reveal_deadline_s == 15000


def test_entries_are_compressed_on_disk(tmp_path):
    canonical = bytes(range(8)) * 4000           # sorted experts repeat row after row
    spool = RoutingSpool(tmp_path, max_bytes=1 << 20, now=Clock())
    spool.put("j", 0, canonical)
    assert spool.get("j", 0) == canonical
    (file,) = tmp_path.iterdir()
    assert file.stat().st_size < len(canonical) // 4
    assert RoutingSpool(tmp_path, max_bytes=1 << 20, now=Clock()).get("j", 0) == canonical


def test_evicting_an_unexpired_entry_is_logged(tmp_path, caplog):
    import logging
    import os

    clock = Clock()
    spool = RoutingSpool(tmp_path, max_bytes=1 << 20, now=clock)
    spool.put("job/a", 0, os.urandom(600))
    clock.t += 1
    spool.put("job/a", 1, os.urandom(600))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="reliquary.moe.spool"):
        RoutingSpool(tmp_path, max_bytes=800, now=clock)             # restarted with a smaller budget
    assert [r.getMessage() for r in caplog.records if "job/a" in r.getMessage()] == [
        "routing spool full: job/a/0 evicted before its ttl"]
    caplog.clear()
    spool = RoutingSpool(tmp_path / "other", max_bytes=1 << 20, now=clock)
    spool.put("job/b", 0, b"x")
    clock.t += spool.ttl_s + 10
    with caplog.at_level(logging.WARNING, logger="reliquary.moe.spool"):
        spool.prune()
    assert spool.get("job/b", 0) is None and not caplog.records, "an expired entry goes silently"
