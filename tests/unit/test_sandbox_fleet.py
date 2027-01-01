"""Which machines may get sessions: fresh signed heartbeats, the directory's address,
images, env package, tools, caps and free slots; stale machines are drained."""

import asyncio
import json

import pytest

pytest.importorskip("reliquary_sandbox.attest")

from reliquary.sandbox import fleet as fleet_module  # noqa: E402
from reliquary.sandbox.fleet import Fleet, Placement  # noqa: E402
from tests.unit.sandbox_fixtures import (  # noqa: E402
    ADDRESS, BUDGETS, ENV, ENV_PACKAGE, IMAGE, MACHINE, NOW, capacity_report, machine_document,
    signer,
)

PICK = dict(image=IMAGE, env=ENV, env_package=ENV_PACKAGE, budgets=BUDGETS, validity_s=4500)


class Clock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


def make(tmp_path, documents=None, reports=None, **kw):
    machine = signer(tmp_path, "m", "k1")
    documents = documents if documents is not None else [machine_document(machine)]
    served = {} if reports is None else reports
    clock = kw.pop("clock", Clock())

    async def read_documents():
        return documents

    async def fetch(address):
        return served.get(address)

    fleet = Fleet(read_documents=read_documents, fetch_report=fetch, clock=clock, **kw)
    asyncio.run(fleet.refresh_directory())
    return fleet, machine, served, clock


def test_a_fresh_signed_heartbeat_makes_a_machine_eligible(tmp_path):
    fleet, machine, served, clock = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) == Placement(MACHINE, ADDRESS)


@pytest.mark.parametrize("scope,additional,expected", [
    (None, None, ("m-a", "m-b")), ({"m-b"}, None, ("m-b",)),
    (set(), None, ()), ({"unknown"}, None, ()), ({"m-b", "unknown"}, None, ()),
    (None, {"m-b"}, ("m-b",)), ({"m-a", "m-b"}, {"m-b"}, ("m-b",)),
    ({"m-a"}, {"m-b"}, ()), ({"m-b"}, set(), ()),
    ({"m-b"}, {"m-b", "unknown"}, ()), ({"m-b", "unknown"}, {"m-b"}, ()),
])
def test_machine_scope_limits_polling_heartbeat_writes_and_all_admission_capacity(tmp_path, scope, additional, expected):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1"),
                 machine_document(two, machine_id="m-b", address="http://b:1")]
    reports = {"http://a:1": capacity_report(one, at=NOW, machine_id="m-a", address="http://a:1"),
               "http://b:1": capacity_report(two, at=NOW, machine_id="m-b", address="http://b:1")}
    fetched, recorded, drained = [], [], []

    async def read():
        return documents

    async def fetch(address):
        fetched.append(address)
        return reports[address]

    async def record(machine_id, **kwargs):
        recorded.append(machine_id)

    fleet = Fleet(read_documents=read, fetch_report=fetch, record_heartbeat=record,
                  on_drained=drained.append, clock=Clock(), machine_ids=scope,
                  additional_machine_scope=additional)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fetched == [f"http://{m[-1]}:1" for m in expected]
    assert recorded == list(expected) and drained == []
    assert fleet.servable_machines(now=NOW, **PICK) == expected
    assert fleet.servable_machines(now=NOW, include_unknown=True, **PICK) == expected
    assert fleet.serving(ENV, ENV_PACKAGE) == list(expected)
    assert fleet.session_room() == (4 * len(expected), 4 * len(expected))
    assert fleet.slots_serving({(ENV, ENV_PACKAGE)}) == 4 * len(expected)
    assert fleet.sessions_hostable(("m-a", "m-b"), None) == 4 * len(expected)
    assert fleet.images_served(ENV, ENV_PACKAGE) == (frozenset({IMAGE}) if expected else frozenset())
    assert fleet.capacity_by_env().get(ENV, {}).get("slots", 0) == 4 * len(expected)
    assert fleet.nearest(now=NOW, **PICK) == (expected[0] if expected else None)
    assert fleet.pick(now=NOW, **PICK) == (Placement(expected[0], f"http://{expected[0][-1]}:1")
                                          if expected else None)
    assert fleet.could_place(now=NOW, **PICK) is (True if expected else None)
    assert fleet.directory_if_ready().public_key("m-a", "ka", NOW) is not None
    if "m-a" not in expected:
        assert not fleet.accept_report("m-a", reports["http://a:1"], NOW)
        assert fleet.session_share("m-a", None) is None


def test_unknown_scope_after_refresh_closes_cached_capacity_without_voiding_old_sessions(tmp_path):
    fleet, machine, served, _ = make(tmp_path, machine_ids={MACHINE})
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is not None
    drained = []
    fleet.on_drained = drained.append
    documents = []

    async def read():
        return documents

    fleet._read_documents = read
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is None
    assert fleet.session_room() == (0, 0)
    assert fleet.sessions_hostable([MACHINE], None) == 0
    assert fleet.reported_load([MACHINE]) == 0 and fleet.load_share([MACHINE]) == 0.0
    assert fleet.reported_packages(ENV) == []
    assert not fleet.view_complete(ENV, ENV_PACKAGE)
    assert drained == []
    documents.append(machine_document(machine))
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is not None


def test_missing_additional_scope_id_outside_intersection_closes_cached_capacity(tmp_path):
    fleet, machine, served, _ = make(tmp_path, machine_ids={MACHINE},
                                   additional_machine_scope={MACHINE, "m-b"})
    other = machine_document(signer(tmp_path, "b", "kb"), machine_id="m-b", address="http://b:1")
    documents = asyncio.run(fleet._read_documents())
    documents.append(other)
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is not None
    documents.remove(other)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is None and fleet.session_room() == (0, 0)
    assert fleet.directory_if_ready().public_key(MACHINE, machine.key_id, NOW) is not None
    documents.append(other)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is not None


@pytest.mark.parametrize("scope", ["m-b", b"m-b", {"../m-b"}])
def test_additional_machine_scope_rejects_invalid_collections_and_names(tmp_path, scope):
    with pytest.raises(ValueError):
        make(tmp_path, additional_machine_scope=scope)


def test_existing_session_on_excluded_machine_can_close_with_its_signed_receipt(tmp_path):
    from tests.unit.test_sandbox_sessions import build, close, final_of, open_

    existing = build(tmp_path)
    grant = open_(existing)
    signed = final_of(existing, grant, "graded")

    async def read():
        return [machine_document(existing.machine)]

    async def forbidden_fetch(address):
        pytest.fail("an excluded machine must not be contacted")

    fleet = Fleet(read_documents=read, fetch_report=forbidden_fetch, clock=existing.clock, machine_ids=set())
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    existing.issuer._fleet = fleet
    assert close(existing, grant, signed)["state"] == "closed_graded"
    assert fleet.pick(now=NOW, **PICK) is None


def test_heartbeat_valid_always_gets_now_and_a_max_age(tmp_path, monkeypatch):
    seen = []
    real = fleet_module.heartbeat_valid

    def spy(report, directory, **kwargs):
        seen.append(kwargs)
        return real(report, directory, **kwargs)

    monkeypatch.setattr(fleet_module, "heartbeat_valid", spy)
    fleet, machine, served, _ = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    assert seen == [{"now": NOW, "max_age_s": fleet_module.HEARTBEAT_MAX_AGE_S}]


@pytest.mark.parametrize("change", [
    dict(address="http://10.9.9.9:8080"),          # a report naming another address
    dict(machine_id="machine-2"),
    dict(at=NOW - 31),                             # stale
    dict(at=NOW + 31),                             # from the future
])
def test_a_report_the_validator_cannot_trust_is_refused(tmp_path, change):
    fleet, machine, served, _ = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, **{"at": NOW, **change})
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is None


def test_a_report_signed_by_another_key_is_refused(tmp_path):
    fleet, _, served, _ = make(tmp_path)
    served[ADDRESS] = capacity_report(signer(tmp_path, "x", "k1"), at=NOW)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is None


@pytest.mark.parametrize("report,pick", [
    (dict(images=("other@sha256:" + "b" * 64,)), {}),
    (dict(env_packages={ENV: "reliquary-swe==9"}), {}),
    (dict(tools_version="reliquary-tools/2"), {}),
    (dict(free=0), {}),
    ({}, dict(budgets={**BUDGETS, "max_calls": 600})),
    ({}, dict(validity_s=8 * 86400)),
])
def test_a_machine_that_cannot_serve_the_session_is_skipped(tmp_path, report, pick):
    fleet, machine, served, _ = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW, **report)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **{**PICK, **pick}) is None


FUNCTIONS_V = "reliquary-tools/3"


@pytest.mark.parametrize("versions,placed", [
    (None, False), ((), False), (("reliquary-tools/1",), False), ("reliquary-tools/3", False),
    (("reliquary-tools/1", FUNCTIONS_V), True),
])
def test_a_functions_session_goes_only_to_a_machine_advertising_tools_3(tmp_path, versions, placed):
    fleet, machine, served, _ = make(tmp_path)
    report = capacity_report(machine, at=NOW)
    if versions is not None:
        report = capacity_report(machine, at=NOW, tools_versions=versions)
    served[ADDRESS] = report
    asyncio.run(fleet.poll_once())
    kw = dict(now=NOW, tools_version=FUNCTIONS_V, **PICK)
    assert (fleet.pick(**kw) is not None) is placed
    assert fleet.could_place(**kw) is placed
    assert (fleet.nearest(**kw) is not None) is placed
    assert bool(fleet.servable_machines(**kw)) is placed
    assert bool(fleet.servable(**kw)) is placed
    assert bool(fleet.serving(ENV, ENV_PACKAGE, now=NOW, tools_version=FUNCTIONS_V)) is placed
    # A legacy session (no claim) is placed as before, whatever the list says.
    assert fleet.pick(now=NOW, **PICK) is not None
    assert fleet.pick(now=NOW, tools_version=None, **PICK) is not None


def test_issued_tokens_count_against_free_slots_until_a_newer_report(tmp_path):
    fleet, machine, served, clock = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW, free=1)
    asyncio.run(fleet.poll_once())
    fleet.note_issued(MACHINE, NOW)
    assert fleet.pick(now=NOW, **PICK) is None
    clock.now = NOW + 5
    served[ADDRESS] = capacity_report(machine, at=NOW + 5, free=1)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW + 5, **PICK) is not None


def test_the_least_loaded_machine_is_picked(tmp_path):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1"),
                 machine_document(two, machine_id="m-b", address="http://b:1")]
    fleet, _, served, _ = make(tmp_path, documents=documents)
    served["http://a:1"] = capacity_report(one, at=NOW, machine_id="m-a", address="http://a:1", free=1)
    served["http://b:1"] = capacity_report(two, at=NOW, machine_id="m-b", address="http://b:1", free=3)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) == Placement("m-b", "http://b:1")


def test_draining_and_revoked_machines_get_no_session(tmp_path):
    for status in ("draining", "revoked"):
        machine = signer(tmp_path, status, "k1")
        fleet, _, served, _ = make(tmp_path, documents=[machine_document(machine, status=status)])
        served[ADDRESS] = capacity_report(machine, at=NOW)
        asyncio.run(fleet.poll_once())
        assert fleet.pick(now=NOW, **PICK) is None


def test_a_silent_machine_is_drained_once_and_comes_back(tmp_path):
    # Another machine keeps answering: a lone silent machine is not our egress.
    drained = []
    fleet, beat, clock = _pair_beating(tmp_path, on_drained=drained.append)
    beat("a", "b", at=NOW)
    asyncio.run(fleet.poll_once())
    clock.now = NOW + 61
    beat("a", at=NOW + 61)
    asyncio.run(fleet.poll_once())
    asyncio.run(fleet.poll_once())
    assert drained == ["m-b"] and "m-b" in fleet.drained
    beat("a", "b", at=NOW + 61)
    asyncio.run(fleet.poll_once())
    assert "m-b" not in fleet.drained


def test_heartbeat_summaries_are_written_at_most_once_a_minute(tmp_path):
    written = []

    async def record(machine_id, *, at, summary):
        written.append((machine_id, at))

    fleet, machine, served, clock = make(tmp_path, record_heartbeat=record)
    for step in range(0, 70, 5):
        clock.now = NOW + step
        served[ADDRESS] = capacity_report(machine, at=NOW + step)
        asyncio.run(fleet.poll_once())
    assert [at for _, at in written] == [NOW, NOW + 60]


# --- invariants added on top of the brief (controller adjustments, review focus) ---


def test_capacity_is_fetched_only_at_the_directory_address(tmp_path):
    asked = []
    machine = signer(tmp_path, "m", "k1")

    async def read_documents():
        return [machine_document(machine)]

    async def fetch(address):
        asked.append(address)
        return capacity_report(machine, at=NOW, address="http://evil:1")

    fleet = Fleet(read_documents=read_documents, fetch_report=fetch, clock=Clock())
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert asked == [ADDRESS]
    assert fleet.pick(now=NOW, **PICK) is None


def test_a_machine_that_says_why_it_takes_no_session_is_logged_once(tmp_path, caplog):
    caplog.set_level("WARNING", logger=fleet_module.logger.name)
    fleet, machine, served, clock = make(tmp_path)
    for why in (None, "provider_no_credit", "provider_no_credit", None):
        clock.now += 30
        extra = {"capacity": 0, "free": 0, "unavailable": why} if why else {}
        served[ADDRESS] = capacity_report(machine, at=clock.now, **extra)
        asyncio.run(fleet.poll_once())
        assert (fleet.pick(now=clock.now, **PICK) is None) == bool(why)
    said = [r.getMessage() for r in caplog.records if "session" in r.getMessage()]
    assert said == [f"ALERT sandbox machine {MACHINE} takes no session: provider_no_credit",
                    f"sandbox machine {MACHINE} takes sessions again"]


def test_a_trailing_slash_on_the_report_address_is_the_same_address(tmp_path):
    fleet, machine, served, _ = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW, address=ADDRESS + "/")
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) == Placement(MACHINE, ADDRESS)


@pytest.mark.parametrize("cap", [8 * 1024**2 + 1, 0])
def test_a_machine_whose_transcript_cap_is_refused_is_never_placed(tmp_path, cap):
    fleet, machine, served, _ = make(tmp_path)
    caps = capacity_report(machine, at=NOW)["document"]["caps"]
    served[ADDRESS] = capacity_report(machine, at=NOW, caps={**caps, "max_transcript_bytes": cap})
    assert fleet.accept_report(MACHINE, served[ADDRESS], NOW) is False
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is None


def test_a_slow_machine_does_not_stall_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(fleet_module, "FETCH_TIMEOUT_S", 0.2)
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1"),
                 machine_document(two, machine_id="m-b", address="http://b:1")]
    reports = {"http://b:1": capacity_report(two, at=NOW, machine_id="m-b", address="http://b:1")}

    async def read_documents():
        return documents

    async def fetch(address):
        if address == "http://a:1":
            await asyncio.sleep(3600)      # hangs forever
        return reports[address]

    async def scenario():
        fleet = Fleet(read_documents=read_documents, fetch_report=fetch, clock=Clock())
        await fleet.refresh_directory()
        loop = asyncio.get_running_loop()
        started = loop.time()
        await fleet.poll_once()
        return fleet, loop.time() - started

    async def bounded():
        return await asyncio.wait_for(scenario(), timeout=5.0)   # a regression fails, never hangs

    fleet, elapsed = asyncio.run(bounded())
    assert elapsed < 2.0
    assert fleet.pick(now=NOW, **PICK) == Placement("m-b", "http://b:1")


def test_a_fetch_that_raises_is_only_that_machines_loss(tmp_path):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1"),
                 machine_document(two, machine_id="m-b", address="http://b:1")]
    fleet, _, served, _ = make(tmp_path, documents=documents)
    served["http://b:1"] = capacity_report(two, at=NOW, machine_id="m-b", address="http://b:1")

    async def fetch(address):
        if address == "http://a:1":
            raise RuntimeError("boom")
        return served[address]

    fleet._fetch = fetch
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) == Placement("m-b", "http://b:1")


def _mock_transport(handler):
    import httpx

    return httpx.MockTransport(handler)


def _streamed(body: bytes):
    """A response body that arrives as a stream, as from a real socket."""
    async def chunks():
        for start in range(0, len(body), 65536):
            yield body[start:start + 65536]
    return chunks()


def test_http_fetch_report_reads_the_capacity_path(tmp_path):
    import httpx

    machine = signer(tmp_path, "m", "k1")
    report = capacity_report(machine, at=NOW)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, content=_streamed(json.dumps(report).encode()))

    got = asyncio.run(fleet_module.http_fetch_report(ADDRESS, transport=_mock_transport(handler)))
    assert got == report and seen == [ADDRESS + "/capacity"]


def test_a_gateway_listing_thousands_of_images_is_heard_and_gets_sessions(tmp_path):
    """An environment that builds one image a task makes the list long: 8,000 images are over 1 MiB of report."""
    import httpx

    fleet, machine, _, _ = make(tmp_path)
    images = [f"registry.example/harbor/some-environment-of-four-thousand-tasks/env-{i:016x}@sha256:{i:064x}"
              for i in range(8_000)]
    body = json.dumps(capacity_report(machine, at=NOW, images=images)).encode()
    assert len(body) > 1024 * 1024

    async def fetch(address):
        return await fleet_module.http_fetch_report(address, transport=_mock_transport(
            lambda request: httpx.Response(200, content=_streamed(body))))

    fleet._fetch = fetch
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **{**PICK, "image": images[-1]}) == Placement(MACHINE, ADDRESS)


def test_http_fetch_report_caps_the_body_it_reads(caplog):
    import httpx

    produced = []

    async def endless():
        # Effectively endless, but bounded so a regression fails instead of exhausting RAM.
        for _ in range(4 * fleet_module.MAX_REPORT_BYTES // 65536):
            produced.append(1)
            yield b"[" * 65536

    def handler(request):
        return httpx.Response(200, content=endless())

    got = asyncio.run(fleet_module.http_fetch_report(ADDRESS, transport=_mock_transport(handler)))
    assert got is None
    assert len(produced) * 65536 <= fleet_module.MAX_REPORT_BYTES + 2 * 65536
    assert [r.getMessage() for r in caplog.records if "capacity report" in r.getMessage()] == [
        f"the capacity report of {ADDRESS} is larger than {fleet_module.MAX_REPORT_BYTES} bytes; refused"]


def test_http_fetch_report_refuses_an_announced_oversized_body(caplog):
    import httpx

    def handler(request):
        return httpx.Response(200, headers={"content-length": str(fleet_module.MAX_REPORT_BYTES + 1)},
                              content=_streamed(b"{}"))

    assert asyncio.run(fleet_module.http_fetch_report(
        ADDRESS, transport=_mock_transport(handler))) is None
    assert f"the capacity report of {ADDRESS} is larger than" in caplog.text


@pytest.mark.parametrize("response", [
    dict(status_code=500, body=b"{}"),
    dict(status_code=302, headers={"location": "http://evil:1/capacity"}, body=b""),
    dict(status_code=200, body=b"not json"),
    dict(status_code=200, body=b"[" * 100_000),     # nesting deeper than json can parse
    dict(status_code=200, headers={"content-encoding": "gzip"}, body=b"{}"),
])
def test_http_fetch_report_returns_none_for_an_unusable_answer(response):
    import httpx

    seen = []

    def handler(request):
        seen.append(str(request.url))
        body = response.get("body")
        return httpx.Response(response["status_code"], headers=response.get("headers"),
                              content=_streamed(body))

    assert asyncio.run(fleet_module.http_fetch_report(
        ADDRESS, transport=_mock_transport(handler))) is None
    assert seen == [ADDRESS + "/capacity"]                 # no redirect followed


# --- the directory snapshot: bounded refresh, bounded age, fail closed ---


class Documents:
    """An R2 directory read that can change or fail between refreshes."""

    def __init__(self, documents):
        self.documents = documents
        self.failing = False
        self.reads = 0

    async def __call__(self):
        self.reads += 1
        if self.failing:
            raise OSError("r2 unreachable")
        return self.documents


def fleet_over(tmp_path, **kw):
    machine = signer(tmp_path, "m", "k1")
    documents = Documents([machine_document(machine)])
    served = {}
    clock = Clock()

    async def fetch(address):
        return served.get(address)

    fleet = Fleet(read_documents=documents, fetch_report=fetch, clock=clock, **kw)
    return fleet, machine, documents, served, clock


def test_the_directory_is_rebuilt_on_its_period_so_an_ended_key_stops_counting(tmp_path):
    fleet, machine, documents, served, clock = fleet_over(tmp_path, directory_refresh_s=30)
    asyncio.run(fleet.step())
    assert documents.reads == 1
    assert fleet.directory().public_key(MACHINE, "k1", NOW) is not None
    # the operator backdates the key's end (compromise)
    documents.documents = [machine_document(machine, valid_until=NOW - 100)]
    clock.now = NOW + 29
    asyncio.run(fleet.step())
    assert documents.reads == 1                                  # not due yet
    assert fleet.directory().public_key(MACHINE, "k1", NOW) is not None
    clock.now = NOW + 30
    asyncio.run(fleet.step())
    assert documents.reads == 2
    assert fleet.directory().public_key(MACHINE, "k1", NOW) is None
    served[ADDRESS] = capacity_report(machine, at=NOW + 30)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW + 30, **PICK) is None


def test_a_never_read_directory_fails_closed(tmp_path):
    fleet, machine, _, served, _ = fleet_over(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    assert not fleet.directory_ready()
    assert fleet.directory().entries() == ()
    assert fleet.pick(now=NOW, **PICK) is None


def test_a_directory_older_than_its_max_age_fails_closed_and_alerts(tmp_path, caplog):
    fleet, machine, documents, served, clock = fleet_over(
        tmp_path, directory_refresh_s=30, directory_max_age_s=120)
    asyncio.run(fleet.step())
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, **PICK) is not None
    documents.failing = True
    for step in range(5, 125, 5):
        clock.now = NOW + step
        served[ADDRESS] = capacity_report(machine, at=NOW + step)
        asyncio.run(fleet.step())
    assert fleet.directory_ready()                               # age 120: still inside
    assert fleet.pick(now=NOW + 120, **PICK) is not None
    clock.now = NOW + 121
    served[ADDRESS] = capacity_report(machine, at=NOW + 121)
    with caplog.at_level("ERROR", logger="reliquary.sandbox.fleet"):
        asyncio.run(fleet.step())
    assert not fleet.directory_ready()
    assert fleet.directory_age() == 121
    # no key, so neither a heartbeat nor a transcript verifies against it
    assert fleet.directory().public_key(MACHINE, "k1", NOW) is None
    assert fleet.accept_report(MACHINE, served[ADDRESS], NOW + 121) is False
    assert fleet.pick(now=NOW + 121, **PICK) is None
    assert any("directory" in r.getMessage() and "stale" in r.getMessage()
               for r in caplog.records if r.levelname == "ERROR")
    # R2 is back: the next step refreshes and the machine is placed again, not drained
    documents.failing = False
    clock.now = NOW + 200
    served[ADDRESS] = capacity_report(machine, at=NOW + 200)
    asyncio.run(fleet.step())             # due after backoff: polls (still stale), then reads
    asyncio.run(fleet.poll_once())        # the next tick's poll
    assert fleet.directory_ready() and MACHINE not in fleet.drained
    assert fleet.pick(now=NOW + 200, **PICK) == Placement(MACHINE, ADDRESS)


def test_a_stale_directory_drains_no_machine(tmp_path):
    drained = []
    fleet, machine, documents, served, clock = fleet_over(tmp_path, on_drained=drained.append)
    # A second machine answers once R2 is back: a lone silent machine is not our egress.
    companion = signer(tmp_path, "c", "kc")
    documents.documents = documents.documents + [
        machine_document(companion, machine_id="m-c", address="http://c:1")]
    asyncio.run(fleet.step())
    documents.failing = True
    for step in range(5, 400, 5):
        clock.now = NOW + step
        # heartbeats while the snapshot is usable, then silence once it is stale
        if step <= 120:
            served[ADDRESS] = capacity_report(machine, at=NOW + step)
            served["http://c:1"] = capacity_report(companion, at=NOW + step, machine_id="m-c",
                                                   address="http://c:1")
        else:
            served.pop(ADDRESS, None)
            served.pop("http://c:1", None)
        asyncio.run(fleet.step())
    assert not fleet.directory_ready()
    assert drained == [] and fleet.drained == set()
    # R2 back: silence is counted from the recovery, not from the last heartbeat
    documents.failing = False
    clock.now = NOW + 400
    asyncio.run(fleet.refresh_directory())   # the recovery read (backoff timing aside)
    served["http://c:1"] = capacity_report(companion, at=NOW + 400, machine_id="m-c",
                                           address="http://c:1")
    asyncio.run(fleet.poll_once())
    assert drained == []
    clock.now = NOW + 461
    served["http://c:1"] = capacity_report(companion, at=NOW + 461, machine_id="m-c",
                                           address="http://c:1")
    asyncio.run(fleet.step())
    assert drained == [MACHINE]


def test_failed_reads_are_logged_and_the_last_snapshot_kept_inside_its_age(tmp_path, caplog):
    fleet, machine, documents, served, clock = fleet_over(tmp_path)
    asyncio.run(fleet.step())
    documents.failing = True
    clock.now = NOW + 30
    with caplog.at_level("ERROR", logger="reliquary.sandbox.fleet"):
        asyncio.run(fleet.step())
    assert fleet.directory().entry(MACHINE) is not None
    assert any(r.levelname == "ERROR" for r in caplog.records)


@pytest.mark.parametrize("kw", [
    dict(directory_refresh_s=0),
    dict(directory_refresh_s=60, directory_max_age_s=60),
    dict(directory_max_age_s=-1),
])
def test_directory_settings_must_leave_room_for_a_refresh(tmp_path, kw):
    with pytest.raises(ValueError):
        fleet_over(tmp_path, **kw)


def test_directory_settings_default_to_30_and_120():
    assert fleet_module.DIRECTORY_REFRESH_SECONDS == 30.0
    assert fleet_module.DIRECTORY_MAX_AGE_SECONDS == 120.0


def test_run_stops_on_its_event(tmp_path, monkeypatch):
    monkeypatch.setattr(fleet_module, "POLL_SECONDS", 0.01)
    fleet, machine, documents, served, clock = fleet_over(tmp_path)

    async def scenario():
        stop = asyncio.Event()
        task = asyncio.create_task(fleet.run(stop))
        await asyncio.sleep(0.05)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(scenario())
    assert documents.reads >= 1 and fleet.directory_ready()


# --- fix round 1: bounded, non-blocking, backed-off directory reads; drain baseline ---


def test_a_hanging_directory_read_times_out(tmp_path):
    fleet, machine, documents, served, clock = fleet_over(tmp_path, directory_read_timeout_s=0.1)

    async def hang():
        await asyncio.sleep(3600)

    fleet._read_documents = hang

    async def scenario():
        with pytest.raises(TimeoutError):
            await fleet.refresh_directory()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))
    assert fleet.directory_read_timeout_s == 0.1


def test_the_read_timeout_defaults_to_15_and_must_be_positive(tmp_path):
    assert fleet_module.DIRECTORY_READ_TIMEOUT_SECONDS == 15.0
    with pytest.raises(ValueError):
        fleet_over(tmp_path, directory_read_timeout_s=0)


def test_a_hanging_read_does_not_stop_polls_or_drain_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(fleet_module, "POLL_SECONDS", 0.01)
    drained = []
    fleet, machine, documents, served, clock = fleet_over(
        tmp_path, on_drained=drained.append, directory_refresh_s=1,
        directory_read_timeout_s=3600)
    fetches = []
    real_read = documents.__call__

    async def read():
        if documents.reads >= 1:          # the first read works, every later one hangs
            documents.reads += 1
            await asyncio.sleep(3600)
        return await real_read()

    # A second machine answers: a lone silent machine is not our egress.
    companion = signer(tmp_path, "c", "kc")
    documents.documents = documents.documents + [
        machine_document(companion, machine_id="m-c", address="http://c:1")]

    async def fetch(address):             # the machine is silent; each poll is 10 s of clock
        fetches.append(address)
        if address == "http://c:1":
            return capacity_report(companion, at=clock.now, machine_id="m-c",
                                   address="http://c:1")
        clock.now += 10
        return None

    fleet._read_documents, fleet._fetch = read, fetch

    async def scenario():
        stop = asyncio.Event()
        fleet.on_drained = lambda machine_id: (drained.append(machine_id), stop.set())
        await fleet.run(stop)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))
    assert drained == [MACHINE]
    assert documents.reads >= 2           # a read was hanging while the polls went on
    assert len(fetches) >= 6


def test_failed_refreshes_back_off_exponentially_up_to_30_s(tmp_path, caplog):
    fleet, machine, documents, served, clock = fleet_over(
        tmp_path, directory_refresh_s=30, directory_max_age_s=1000)
    asyncio.run(fleet.step())
    assert documents.reads == 1
    documents.failing = True
    attempts = []
    with caplog.at_level("ERROR", logger="reliquary.sandbox.fleet"):
        for second in range(1, 200):
            clock.now = NOW + second
            before = documents.reads
            asyncio.run(fleet.step())
            if documents.reads > before:
                attempts.append(second)
    assert attempts == [30, 35, 45, 65, 95, 125, 155, 185]
    failures = [r for r in caplog.records
                if r.levelname == "ERROR" and "read failed" in r.getMessage()]
    assert len(failures) == len(attempts)              # one line per backoff step
    # a success resets the backoff: the next read is a full period later
    documents.failing = False
    clock.now = NOW + 215
    asyncio.run(fleet.step())
    assert documents.reads == len(attempts) + 2
    clock.now = NOW + 244
    asyncio.run(fleet.step())
    assert documents.reads == len(attempts) + 2
    clock.now = NOW + 245
    asyncio.run(fleet.step())
    assert documents.reads == len(attempts) + 3
    # and the backoff starts over at 5 s after a success
    documents.failing = True
    retried = []
    for second in range(246, 300):
        clock.now = NOW + second
        before = documents.reads
        asyncio.run(fleet.step())
        if documents.reads > before:
            retried.append(second)
    assert retried == [275, 280, 290]


def test_silence_counts_from_when_a_machine_entered_the_directory(tmp_path):
    drained = []
    fleet, machine, documents, served, clock = fleet_over(tmp_path, on_drained=drained.append)
    newcomer = signer(tmp_path, "n", "kn")
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.step())
    asyncio.run(fleet.poll_once())
    clock.now = NOW + 100
    documents.documents = [machine_document(machine),
                           machine_document(newcomer, machine_id="m-new", address="http://n:1")]
    served[ADDRESS] = capacity_report(machine, at=NOW + 100)
    asyncio.run(fleet.refresh_directory())
    clock.now = NOW + 130
    served[ADDRESS] = capacity_report(machine, at=NOW + 130)
    asyncio.run(fleet.poll_once())
    assert drained == []                                  # 30 s in the directory, not 130
    clock.now = NOW + 161
    served[ADDRESS] = capacity_report(machine, at=NOW + 161)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert drained == ["m-new"]


def test_no_alert_before_the_first_read_has_finished(tmp_path, caplog):
    fleet, machine, documents, served, clock = fleet_over(tmp_path)
    with caplog.at_level("INFO", logger="reliquary.sandbox.fleet"):
        assert fleet.pick(now=NOW, **PICK) is None
        assert fleet.directory().entries() == ()
        asyncio.run(fleet.poll_once())
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("not loaded yet" in r.getMessage() for r in caplog.records
               if r.levelname == "INFO")
    caplog.clear()
    documents.failing = True
    with caplog.at_level("ERROR", logger="reliquary.sandbox.fleet"):
        asyncio.run(fleet.step())
        fleet.directory()
    assert any("ALERT" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")


def test_http_fetch_report_ignores_proxy_environment(monkeypatch):
    import httpx

    made = []
    real = httpx.AsyncClient

    def client(*args, **kwargs):
        made.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    transport = _mock_transport(lambda request: httpx.Response(500, content=_streamed(b"")))
    asyncio.run(fleet_module.http_fetch_report(ADDRESS, transport=transport))
    assert made and made[0].get("trust_env") is False


def _two_machines(tmp_path, a, b):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    # listed b first: the order of the documents must not matter
    documents = [machine_document(two, machine_id="m-b", address="http://b:1", capacity=b[1]),
                 machine_document(one, machine_id="m-a", address="http://a:1", capacity=a[1])]
    fleet, _, served, _ = make(tmp_path, documents=documents)
    served["http://a:1"] = capacity_report(one, at=NOW, machine_id="m-a", address="http://a:1",
                                           free=a[0], capacity=a[1])
    served["http://b:1"] = capacity_report(two, at=NOW, machine_id="m-b", address="http://b:1",
                                           free=b[0], capacity=b[1])
    asyncio.run(fleet.poll_once())
    return fleet


@pytest.mark.parametrize("a,b,winner", [
    ((2, 4), (2, 4), "m-a"),          # same free fraction: the smaller machine id
    ((1, 2), (2, 4), "m-a"),          # same fraction, different sizes: still the smaller id
    ((2, 2), (3, 4), "m-a"),          # the free FRACTION decides, not the free count
    ((1, 4), (2, 4), "m-b"),
])
def test_the_tie_break_order_is_pinned(tmp_path, a, b, winner):
    fleet = _two_machines(tmp_path, a, b)
    assert fleet.pick(now=NOW, **PICK).machine_id == winner


def test_one_call_answers_the_snapshot_only_while_it_is_fresh(tmp_path):
    """The intake's readiness check and its verify read one snapshot (no TOCTOU)."""
    fleet, machine, documents, served, clock = fleet_over(
        tmp_path, directory_refresh_s=30, directory_max_age_s=120)
    assert fleet.directory_if_ready(NOW) is None                 # never read
    asyncio.run(fleet.step())
    snapshot = fleet.directory_if_ready(NOW)
    assert snapshot is not None and snapshot.public_key(MACHINE, "k1", NOW) is not None
    documents.failing = True
    assert fleet.directory_if_ready(NOW + 120) is snapshot
    assert fleet.directory_if_ready(NOW + 121) is None


# --- final review I3 (b): our own egress down is not every machine down; M3 ---


def _pair_beating(tmp_path, **kw):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1"),
                 machine_document(two, machine_id="m-b", address="http://b:1")]
    fleet, _, served, clock = make(tmp_path, documents=documents, **kw)

    def beat(*which, at):
        served.clear()
        for name, key in (("a", one), ("b", two)):
            if name in which:
                served[f"http://{name}:1"] = capacity_report(
                    key, at=at, machine_id=f"m-{name}", address=f"http://{name}:1")

    return fleet, beat, clock


def test_when_every_machine_goes_silent_at_once_none_is_drained(tmp_path, caplog):
    caplog.set_level("ERROR", logger=fleet_module.logger.name)
    fleet_module.logger.setLevel("DEBUG")
    drained = []
    fleet, beat, clock = _pair_beating(tmp_path, on_drained=drained.append)
    beat("a", "b", at=NOW)
    asyncio.run(fleet.poll_once())
    beat(at=NOW)                                 # our egress is down: nobody answers
    for step in (61, 90, 110):
        clock.now = NOW + step
        asyncio.run(fleet.poll_once())
    assert drained == [] and fleet.drained == set()
    assert caplog.text.count("ALERT") == 1 and "egress" in caplog.text
    # Egress back, one machine answers: silence counts from the recovery.
    clock.now = NOW + 115
    asyncio.run(fleet.refresh_directory())
    beat("a", at=NOW + 115)
    asyncio.run(fleet.poll_once())
    assert drained == []
    clock.now = NOW + 170
    beat("a", at=NOW + 170)
    asyncio.run(fleet.poll_once())
    assert drained == []                     # 55 s since the recovery, not 170
    clock.now = NOW + 176
    beat("a", at=NOW + 176)
    asyncio.run(fleet.poll_once())
    assert drained == ["m-b"]


def test_one_silent_machine_among_answering_ones_is_drained(tmp_path):
    drained = []
    fleet, beat, clock = _pair_beating(tmp_path, on_drained=drained.append)
    beat("a", "b", at=NOW)
    asyncio.run(fleet.poll_once())
    clock.now = NOW + 61
    beat("a", at=NOW + 61)
    asyncio.run(fleet.poll_once())
    assert drained == ["m-b"]


def test_a_hanging_heartbeat_summary_write_does_not_stall_the_poll(tmp_path, monkeypatch, caplog):
    import time

    monkeypatch.setattr(fleet_module, "HEARTBEAT_RECORD_TIMEOUT_S", 0.2)
    caplog.set_level("WARNING", logger=fleet_module.logger.name)
    fleet_module.logger.setLevel("DEBUG")

    async def record(machine_id, *, at, summary):
        await asyncio.sleep(3600)

    fleet, machine, served, clock = make(tmp_path, record_heartbeat=record)
    served[ADDRESS] = capacity_report(machine, at=NOW)
    started = time.monotonic()
    asyncio.run(fleet.poll_once())
    assert time.monotonic() - started < 2
    assert fleet.pick(now=NOW, **PICK) is not None
    assert "not written" in caplog.text


def test_the_heartbeat_summary_write_is_bounded_by_default():
    assert fleet_module.HEARTBEAT_RECORD_TIMEOUT_S == 5.0


def test_a_machine_serving_the_env_with_other_options_gets_no_session(tmp_path, caplog):
    """The gateway is the authority on the env's options: a machine is placed only when
    its report publishes the digest of the options the validator resolved the task with."""
    expected, other = "1" * 64, "2" * 64
    fleet, machine, served, _ = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW, env_options_sha256={ENV: expected})
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW, env_options_sha256=expected, **PICK) == Placement(MACHINE, ADDRESS)
    assert fleet.pick(now=NOW, **PICK) == Placement(MACHINE, ADDRESS)     # no digest: no check
    caplog.set_level("ERROR", logger=fleet_module.logger.name)
    for published in ({ENV: other}, {"other-env": expected}, None):
        caplog.clear()
        served[ADDRESS] = capacity_report(machine, at=NOW, env_options_sha256=published)
        asyncio.run(fleet.poll_once())
        assert fleet.pick(now=NOW, env_options_sha256=expected, **PICK) is None
        assert fleet.pick(now=NOW, env_options_sha256=expected, **PICK) is None
        errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
        if published is None:          # the same refusal as {"other-env": ...}: logged already
            assert errors == []
            continue
        assert len(errors) == 1, errors                                      # once, not per pick
        assert MACHINE in errors[0] and expected in errors[0]
        assert (other in errors[0]) if published == {ENV: other} else \
            ("publishes no options digest" in errors[0])


@pytest.mark.parametrize("ids,prefixes,expected", [
    (None, ["m-gw-x"], ("m-gw-x1",)), ({"m-a"}, ["m-gw-x"], ("m-a", "m-gw-x1")),
    ({"m-a"}, None, ("m-a",)), (None, ["m-none"], ()),
])
def test_a_prefix_scope_takes_machines_registered_after_start(tmp_path, ids, prefixes, expected):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "g", "kg")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1")]
    reports = {"http://a:1": capacity_report(one, at=NOW, machine_id="m-a", address="http://a:1"),
               "http://g:1": capacity_report(two, at=NOW, machine_id="m-gw-x1", address="http://g:1")}

    async def read():
        return documents

    async def fetch(address):
        return reports[address]

    fleet = Fleet(read_documents=read, fetch_report=fetch, clock=Clock(), machine_ids=ids,
                  machine_prefixes=prefixes)
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.servable_machines(now=NOW, **PICK) == tuple(m for m in expected if m == "m-a")
    # A rented gateway joins the directory: the next read puts it in scope, no restart.
    documents.append(machine_document(two, machine_id="m-gw-x1", address="http://g:1"))
    asyncio.run(fleet.refresh_directory())
    asyncio.run(fleet.poll_once())
    assert fleet.servable_machines(now=NOW, **PICK) == expected


def test_a_prefix_must_be_long_enough(tmp_path):
    async def read():
        return []

    with pytest.raises(ValueError):
        Fleet(read_documents=read, machine_prefixes=["m-gw"])
    with pytest.raises(ValueError):
        Fleet(read_documents=read, machine_prefixes="m-gw-xx")


def test_a_gateway_serves_an_env_only_at_its_package_options_and_images(tmp_path):
    fleet, machine, served, clock = make(tmp_path)
    digest = {ENV: "d" * 64}
    assert fleet.slots_serving_env(ENV, ENV_PACKAGE, env_options_sha256="d" * 64, now=NOW) == 0  # no report yet
    served[ADDRESS] = capacity_report(machine, at=NOW, env_options_sha256=digest, capacity=4, free=0)
    asyncio.run(fleet.poll_once())
    assert fleet.slots_serving_env(ENV, ENV_PACKAGE, env_options_sha256="d" * 64, now=NOW) == 4
    assert fleet.slots_serving_env(ENV, ENV_PACKAGE, now=NOW) == 4
    assert fleet.slots_serving_env(ENV, ENV_PACKAGE, env_options_sha256="e" * 64, now=NOW) == 0
    assert fleet.slots_serving_env(ENV, "reliquary-swe==0.0.9", now=NOW) == 0
    # A machine whose image lock says none of the env's images is present serves nothing of it.
    served[ADDRESS] = capacity_report(machine, at=NOW + 1, env_options_sha256=digest,
                                      env_image_locks={ENV: {"sha256": "f" * 64, "images": 3, "present": 0}})
    clock.now = NOW + 1
    asyncio.run(fleet.poll_once())
    assert fleet.slots_serving_env(ENV, ENV_PACKAGE, now=NOW + 1) == 0
    # Stale: no gateway.
    assert fleet.slots_serving_env(ENV, ENV_PACKAGE, now=NOW + 10_000) == 0


def test_an_image_still_pulling_is_later_never_final(tmp_path):
    """A gateway serving while it pulls (progressive readiness) lists `images_pending`: an image
    there cannot be placed now, but the RL open queue must not refuse it for good."""
    other = "registry.example/other@sha256:" + "2" * 64
    fleet, machine, served, clock = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    assert fleet.could_place(now=NOW, **{**PICK, "image": other}) is False
    served[ADDRESS] = capacity_report(machine, at=NOW + 1, images_pending=(other,))
    clock.now = NOW + 1
    asyncio.run(fleet.poll_once())
    assert fleet.pick(now=NOW + 1, **{**PICK, "image": other}) is None
    assert fleet.could_place(now=NOW + 1, **{**PICK, "image": other}) is None
    assert fleet.could_place(now=NOW + 1, **PICK) is True
    served[ADDRESS] = capacity_report(machine, at=NOW + 2, images_pending=(other,),
                                      env_packages={ENV: "other==9"})
    clock.now = NOW + 2
    asyncio.run(fleet.poll_once())
    assert fleet.could_place(now=NOW + 2, **{**PICK, "image": other}) is False   # env not served
