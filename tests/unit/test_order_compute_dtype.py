"""An order's compute dtype (``JobSpec.dtype``): bfloat16 unless the manifest says float16. Miners generate in it,
the audit scores in it, and a bid or lease in another dtype is refused uncharged."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.corpus.job import (
    DEFAULT_DTYPE,
    DTYPES,
    JobError,
    job_dtype,
    parse_job,
)
from reliquary.protocol.release_contract import canonical_sha256
from tests.unit.test_corpus_job import _raw


def _draw_raw(**overrides):
    raw = _raw(prompt_order="free", seed=7, sampling={**_raw()["sampling"], "draw": "gumbel_max"})
    raw.update(overrides)
    return raw


def test_a_job_without_dtype_is_bfloat16_and_hashes_as_before():
    raw = _draw_raw()
    job = parse_job(raw)
    assert DEFAULT_DTYPE == "bfloat16" and job.dtype == "bfloat16"
    assert "dtype" not in job.to_contract()
    assert canonical_sha256(job.to_contract()) == canonical_sha256(parse_job(raw).to_contract())
    # A free-sampling job too.
    assert parse_job(_raw()).dtype == "bfloat16" and "dtype" not in parse_job(_raw()).to_contract()


def test_a_float16_job_round_trips_through_its_manifest():
    job = parse_job(_draw_raw(dtype="float16"))
    assert job.dtype == "float16"
    contract = job.to_contract()
    assert contract["dtype"] == "float16"
    again = parse_job(contract)
    assert again == job and again.to_contract() == contract
    assert canonical_sha256(contract) != canonical_sha256(parse_job(_draw_raw()).to_contract())


def test_an_explicit_bfloat16_is_the_default_and_written_as_none():
    job = parse_job(_draw_raw(dtype="bfloat16"))
    assert job.dtype == "bfloat16" and "dtype" not in job.to_contract()


@pytest.mark.parametrize("value", ["float32", "fp16", "bf16", "", None, 16, True])
def test_an_unknown_dtype_is_refused(value):
    with pytest.raises(JobError, match="dtype"):
        parse_job(_draw_raw(dtype=value))


def test_float16_is_for_forced_draw_jobs_only():
    # A proof's thresholds are bf16's: a free-sampling (toploc) job stays bfloat16.
    with pytest.raises(JobError, match="forced draw"):
        parse_job(_raw(dtype="float16"))
    assert parse_job(_raw(dtype="bfloat16")).dtype == "bfloat16"


def test_job_dtype_reads_any_job_shape():
    from types import SimpleNamespace

    assert set(DTYPES) == {"bfloat16", "float16"}
    assert job_dtype(SimpleNamespace()) == "bfloat16"
    assert job_dtype(SimpleNamespace(dtype=None)) == "bfloat16"
    assert job_dtype(parse_job(_draw_raw(dtype="float16"))) == "float16"
    assert job_dtype(None) == "bfloat16"


def test_the_job_store_keeps_the_dtype(tmp_path):
    from reliquary.infrastructure.corpus_job_store import _encode

    job = parse_job(_draw_raw(dtype="float16"))
    import json

    assert json.loads(_encode(job.to_contract()))["dtype"] == "float16"


def test_build_job_manifest_writes_dtype_only_when_float16(monkeypatch):
    from reliquary.cli.main import build_job_manifest
    from reliquary.validator import corpus_service

    monkeypatch.setattr(corpus_service, "prompt_job_for_spec", lambda *a, **k: None)
    common = dict(job_id="math-v1", checkpoint_repo="ReliquaryForge/Reliquary-4B", checkpoint_revision="abc123",
                  checkpoint_sha256="a" * 64, prompt_source="openmathinstruct", prompt_count=10,
                  renderer_id="reliquary/render/v5", eos_token_id=151645, slots_per_prompt=1,
                  temperature=1.0, top_p=1.0, top_k=0, min_new_tokens=2, max_new_tokens=64, n=1,
                  grader_id=None, threshold=None, prompt_order="free", deadline_round=None, seed=3,
                  draw="gumbel_max")
    plain = build_job_manifest(**common)
    assert "dtype" not in plain
    assert "dtype" not in build_job_manifest(**common, dtype="bfloat16")
    half = build_job_manifest(**common, dtype="float16")
    assert half["dtype"] == "float16" and parse_job(half).dtype == "float16"


# -- the admin stamps new orders ------------------------------------------------------------------------------

from tests.unit.test_admin_eval_jobs import admin  # noqa: E402,F401
from tests.unit.test_jobs_cli import registry  # noqa: E402,F401
from tests.unit.test_order_pinned import _on_upload, _served, pins  # noqa: E402,F401


def test_the_order_default_dtype_is_bfloat16_until_ops_flips_it():
    from reliquary.admin.service import ORDER_DEFAULT_DTYPE_ENV, default_order_dtype

    assert default_order_dtype({}) == "bfloat16"
    assert default_order_dtype({ORDER_DEFAULT_DTYPE_ENV: ""}) == "bfloat16"
    assert default_order_dtype({ORDER_DEFAULT_DTYPE_ENV: "float16"}) == "float16"
    with pytest.raises(ValueError, match=ORDER_DEFAULT_DTYPE_ENV):
        default_order_dtype({ORDER_DEFAULT_DTYPE_ENV: "fp16"})


def test_a_new_order_keeps_bfloat16_by_default(admin, pins):  # noqa: F811
    assert admin("POST", "/admin/v1/jobs", _on_upload(admin)).status_code == 201
    job, declared = _served("order-gen-p1")
    assert job.dtype == "bfloat16" and "dtype" not in job.to_contract() and "dtype" not in declared


def test_the_admin_default_stamps_a_new_order(admin, pins, monkeypatch):  # noqa: F811
    from reliquary.validator.eval_control import qualification_refusal

    monkeypatch.setenv("RELIQUARY_ORDER_DEFAULT_DTYPE", "float16")
    assert admin("POST", "/admin/v1/jobs", _on_upload(admin)).status_code == 201
    job, declared = _served("order-gen-p1")
    assert job.dtype == "float16" and declared["dtype"] == "float16"
    entry = admin.registry["entries"]["order-gen-p1"]
    assert qualification_refusal(entry, job, declared, None) is None
    # The order control refuses a manifest whose dtype is not its record's.
    from dataclasses import replace

    assert "dtype" in qualification_refusal(entry, replace(job, dtype="bfloat16"), declared, None)


def test_an_explicit_dtype_wins_over_the_default(admin, pins, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RELIQUARY_ORDER_DEFAULT_DTYPE", "float16")
    assert admin("POST", "/admin/v1/jobs", _on_upload(admin, dtype="bfloat16")).status_code == 201
    job, declared = _served("order-gen-p1")
    assert job.dtype == "bfloat16" and "dtype" not in declared
    monkeypatch.delenv("RELIQUARY_ORDER_DEFAULT_DTYPE")
    created = admin("POST", "/admin/v1/jobs", _on_upload(admin, "eval", dtype="float16"))
    assert created.status_code == 201, created.text
    assert _served("order-eval-p1")[0].dtype == "float16"


def test_a_replay_across_the_cutover_keeps_its_first_dtype(admin, pins, monkeypatch):  # noqa: F811
    body = _on_upload(admin)
    assert admin("POST", "/admin/v1/jobs", body).status_code == 201
    monkeypatch.setenv("RELIQUARY_ORDER_DEFAULT_DTYPE", "float16")
    again = admin("POST", "/admin/v1/jobs", body)
    assert again.status_code == 200, again.text
    assert _served("order-gen-p1")[0].dtype == "bfloat16"


def test_float16_on_an_order_without_a_draw_is_refused(admin, pins):  # noqa: F811
    body = {**_on_upload(admin, dtype="float16"), "draw": None}
    refused = admin("POST", "/admin/v1/jobs", body)
    assert refused.status_code == 422 and "dtype" in refused.text


# -- bids and leases carry the miner's dtype ------------------------------------------------------------------

import secrets  # noqa: E402
import time  # noqa: E402

from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: E402,F401  (fixtures)


def test_the_dtype_is_signed_under_a_new_domain_and_an_older_body_verifies_as_before():
    from reliquary.protocol.signatures import build_corpus_lease_binding

    lease = {"job_id": "j", "miner_hotkey": "h", "issued_at": 1, "nonce": "ab" * 16}
    ask = {**lease, "micro_alpha_per_mtoken": 5}
    for body in (lease, {**lease, "count": 3}, ask, {**ask, "capacity": 4}, {**ask, "capacity": 4, "swap": True}):
        plain = build_corpus_lease_binding(body)
        # Absent (an older miner, or a bfloat16 job's new miner): the binding it always had.
        assert build_corpus_lease_binding({**body, "dtype": None}) == plain
        half = build_corpus_lease_binding({**body, "dtype": "float16"})
        assert half != plain
        assert half != build_corpus_lease_binding({**body, "dtype": "bfloat16"})
    # Every other field stays bound beside it.
    assert (build_corpus_lease_binding({**ask, "capacity": 4, "dtype": "float16"})
            != build_corpus_lease_binding({**ask, "capacity": 5, "dtype": "float16"}))
    assert (build_corpus_lease_binding({**ask, "swap": True, "dtype": "float16"})
            != build_corpus_lease_binding({**ask, "dtype": "float16"}))
    assert (build_corpus_lease_binding({**lease, "count": 2, "dtype": "float16"})
            != build_corpus_lease_binding({**lease, "dtype": "float16"}))


def test_a_signed_float16_lease_verifies_and_a_rewritten_dtype_does_not():
    bt = pytest.importorskip("bittensor")
    from reliquary.protocol.corpus_submission import CorpusLeaseRequest
    from reliquary.protocol.signatures import build_corpus_lease_binding, verify_corpus_lease_signature

    keypair = bt.Keypair.create_from_uri("//Alice")
    body = {"job_id": "j", "miner_hotkey": keypair.ss58_address, "issued_at": int(time.time()),
            "nonce": "cd" * 16, "dtype": "float16"}
    body["signature"] = keypair.sign(build_corpus_lease_binding(body)).hex()
    assert verify_corpus_lease_signature(CorpusLeaseRequest(**body))
    assert not verify_corpus_lease_signature(CorpusLeaseRequest(**{**body, "dtype": "bfloat16"}))
    assert not verify_corpus_lease_signature(CorpusLeaseRequest(**{k: v for k, v in body.items() if k != "dtype"}))


def _draw_manifest(dtype=None, prompts=2, slots=1):
    from tests.unit.test_corpus_service import _manifest

    raw = {**_manifest(), "prompt_count": prompts, "slots_per_prompt": slots, "seed": 5,
           "sampling": {**_manifest()["sampling"], "draw": "gumbel_max"}}
    if dtype is not None:
        raw["dtype"] = dtype
    return raw


def _routes(fake_r2, *, dtype=None, auction=None, records=None):  # noqa: F811
    """The jobs router over one draw job, as the order control mounts it."""
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.validator.corpus_service import CorpusJobRoutes, build_corpus_jobs_router, build_corpus_router
    from tests.unit.test_corpus_service import (
        _CountingStore, _Environment, _Renderer, _SeededJob, _Tokenizer,
    )

    raw = _draw_manifest(dtype)
    asyncio.run(job_store.write_job(raw, None, **fake_r2))
    seeded = _SeededJob(_CountingStore(fake_r2), _Renderer(), _Environment(), raw)
    router = build_corpus_router(
        job_id="swe-v1", store=seeded.store, tokenizer=_Tokenizer(), renderer=seeded.renderer,
        verify_signature=lambda request: True, verify_lease_signature=lambda request: request.signature != "bad",
        prompt_job_for=seeded.prompt_job_for, records=records, durable_records=False, auction=auction)
    routes = CorpusJobRoutes()
    routes.add("swe-v1", router, spec=parse_job(raw))
    app = FastAPI()
    app.include_router(build_corpus_jobs_router(routes, legacy=True))
    return TestClient(app), routes


def _signed(dtype=None, **body):
    body = {**body, "issued_at": int(time.time()), "nonce": secrets.token_hex(16), "signature": "ok"}
    if dtype is not None:
        body["dtype"] = dtype
    return body


def _lease_as(client, hotkey, dtype=None):
    return client.post("/corpus/jobs/swe-v1/lease", json=_signed(dtype, job_id="swe-v1", miner_hotkey=hotkey)).json()


def _ask_as(client, hotkey, alpha, dtype=None, capacity=4):
    return client.post("/corpus/jobs/swe-v1/ask", json=_signed(
        dtype, job_id="swe-v1", miner_hotkey=hotkey, micro_alpha_per_mtoken=int(alpha * 1e6),
        capacity=capacity)).json()


def test_the_job_route_and_the_order_list_publish_the_dtype(fake_r2):  # noqa: F811
    client, _ = _routes(fake_r2, dtype="float16")
    assert client.get("/corpus/jobs/swe-v1/job").json()["dtype"] == "float16"
    listed = client.get("/corpus/jobs").json()["orders"]
    assert [o.get("dtype") for o in listed] == ["float16"]


def test_a_bfloat16_job_lists_its_dtype_and_its_manifest_is_unchanged(fake_r2):  # noqa: F811
    client, _ = _routes(fake_r2)
    assert "dtype" not in client.get("/corpus/jobs/swe-v1/job").json()
    assert [o.get("dtype") for o in client.get("/corpus/jobs").json()["orders"]] == ["bfloat16"]


@pytest.mark.parametrize("dtype", [None, "bfloat16"])
def test_a_lease_not_in_float16_is_refused_on_a_float16_job(fake_r2, dtype):  # noqa: F811
    client, routes = _routes(fake_r2, dtype="float16")
    refused = _lease_as(client, "5Old", dtype)
    assert (refused["leased"], refused["reason"]) == (False, "dtype_mismatch")
    assert refused["detail"] == {"job_dtype": "float16", "dtype": "bfloat16"}
    # Nothing held, nothing charged: the slot leases to a float16 miner at once.
    leases = routes.routers["swe-v1"].draw_leases
    assert all(not book.held_by("5Old") for book in leases.values())
    granted = _lease_as(client, "5New", "float16")
    assert granted["leased"] is True, granted


@pytest.mark.parametrize("dtype", [None, "bfloat16"])
def test_a_bfloat16_job_leases_as_before(fake_r2, dtype):  # noqa: F811
    client, _ = _routes(fake_r2)
    assert _lease_as(client, "5A", dtype)["leased"] is True
    refused = _lease_as(client, "5B", "float16")
    assert (refused["leased"], refused["reason"]) == (False, "dtype_mismatch")


def _contract_routes(fake_r2, dtype):  # noqa: F811
    from reliquary.corpus.miner_standing import Standing
    from reliquary.corpus.order_contracts import OrderContracts
    from reliquary.corpus.token_auction import AuctionParams, market_key
    from tests.unit.contract_helpers import Clock, FakeDemand
    from tests.unit.test_order_contracts_routes import EMISSION, _Records

    clock = Clock(time.time())
    contracts = OrderContracts(AuctionParams(ceiling=0.5 / 1e6 / EMISSION, miner_alpha_per_period=EMISSION),
                               kind="order", job_id="swe-v1", market=market_key(parse_job(_draw_manifest(dtype))),
                               demand=FakeDemand(4), standing=Standing(None, clock=clock), clock=clock,
                               mean_tokens=100)
    client, routes = _routes(fake_r2, dtype=dtype, auction=contracts, records=_Records())
    return client, contracts, clock


def test_an_old_miner_is_never_contracted_on_a_float16_order_nor_charged(fake_r2):  # noqa: F811
    client, contracts, clock = _contract_routes(fake_r2, "float16")
    refused = _ask_as(client, "5Old", 0.1)
    assert (refused["accepted"], refused["reason"]) == (False, "dtype_mismatch")
    assert _ask_as(client, "5New", 0.3, "float16")["accepted"] is True
    clock.now += 121                       # the window closes
    assert _lease_as(client, "5New", "float16")["leased"] is True
    old = _lease_as(client, "5Old")
    assert old["reason"] == "dtype_mismatch"
    assert contracts.view("5Old").get("contract") is None
    assert contracts.view("5New")["contract"] is not None
    # No contract, so no lapse, no no-show and no debt can ever be charged to it.
    assert all(c.hotkey != "5Old" for c in contracts._contracts)
    assert all(getattr(claim, "hotkey", None) != "5Old" for claim in contracts._claims)


def test_a_bfloat16_order_contracts_an_old_miner_as_before(fake_r2):  # noqa: F811
    client, contracts, clock = _contract_routes(fake_r2, None)
    assert _ask_as(client, "5Old", 0.1)["accepted"] is True
    clock.now += 121
    assert _lease_as(client, "5Old")["leased"] is True
    assert contracts.view("5Old")["contract"] is not None


def test_a_float16_order_has_its_own_market():
    from reliquary.corpus.token_auction import market_key

    old = market_key(parse_job(_draw_manifest()))
    assert old == "org/Frozen|turn"
    # An old miner's standing offer on the bfloat16 market never counts in a float16 order's window.
    assert market_key(parse_job(_draw_manifest("float16"))) == "org/Frozen|turn|float16"


def test_a_standing_offer_on_the_bfloat16_market_is_not_one_on_the_float16_order(fake_r2):  # noqa: F811
    client, _, _ = _contract_routes(fake_r2, "float16")
    old = client.post("/corpus/asks", json=_signed(
        miner_hotkey="5Old", market="org/Frozen|turn", micro_alpha_per_mtoken=100000, capacity=4))
    assert old.status_code == 404
    new = client.post("/corpus/asks", json=_signed(
        miner_hotkey="5New", market="org/Frozen|turn|float16", micro_alpha_per_mtoken=100000, capacity=4))
    assert new.status_code == 200 and new.json()["accepted"] is True


# -- miners compute in the job's dtype ------------------------------------------------------------------------


def test_a_miners_bid_and_lease_name_a_float16_jobs_dtype_and_nothing_on_bfloat16():
    from reliquary.miner.corpus_miner import ask_body, lease_body

    sign = lambda body: "sig-" + str(body.get("dtype"))  # noqa: E731
    assert "dtype" not in lease_body("j", "h", sign) and "dtype" not in lease_body("j", "h", sign, "bfloat16")
    assert "dtype" not in ask_body("j", "h", 0.1, sign, 2, dtype="bfloat16")
    half = lease_body("j", "h", sign, "float16")
    assert half["dtype"] == "float16" and half["signature"] == "sig-float16"       # signed with it
    assert ask_body("j", "h", 0.1, sign, 2, swap=True, dtype="float16")["dtype"] == "float16"


class _HalfGen:
    """A draw generator whose engine computes in ``dtype``."""

    def __init__(self, dtype):
        from tests.unit.test_draw_leases import _Gen

        self._gen, self.dtype = _Gen(), dtype

    def generate_drawn(self, prompt_ids, draws):
        return self._gen.generate_drawn(prompt_ids, draws)


def _mine_draw(job, client, generator, **kw):
    from reliquary.miner.corpus_miner import mine_steps
    from tests.unit.test_draw_leases import _Tok

    return mine_steps(job=job, hotkey="5A", client=client, generator=generator, tokenizer=_Tok(),
                      render=lambda i: f"prompt {i}", sign=lambda body: "sig", sleep=lambda s: None,
                      sign_lease=lambda body: "lsig", **kw)


def test_a_draw_miner_leases_in_its_engines_dtype_and_halts_on_a_refusal():
    from reliquary.miner.corpus_miner import CorpusMinerHalted
    from tests.unit.test_draw_leases import _LeasingClient
    from tests.unit.test_eval_draw import _job

    job = _job(dtype="float16")
    client = _LeasingClient([])
    _mine_draw(job, client, _HalfGen("float16"))
    assert client.lease_bodies[0]["dtype"] == "float16"
    refused = _LeasingClient([{"leased": False, "reason": "dtype_mismatch",
                               "detail": {"job_dtype": "float16", "dtype": "bfloat16"}}])
    with pytest.raises(CorpusMinerHalted, match="dtype_mismatch"):
        _mine_draw(job, refused, _HalfGen("float16"))


@pytest.mark.parametrize("engine,job_dtype_", [("bfloat16", "float16"), ("float16", "bfloat16"), (None, "float16")])
def test_a_miner_never_bids_on_or_leases_a_job_in_another_dtype_than_its_engine(engine, job_dtype_, monkeypatch):
    from reliquary.miner import corpus_miner
    from reliquary.miner.corpus_miner import CorpusMinerHalted
    from tests.unit.test_draw_leases import _Gen, _LeasingClient
    from tests.unit.test_eval_draw import _job

    job = _job(**({"dtype": job_dtype_} if job_dtype_ != "bfloat16" else {}))
    client = _LeasingClient([])
    client.asks = []
    client.ask = lambda body: client.asks.append(body) or {"accepted": True, "reason": "accepted"}
    # A generator that names no dtype is a bfloat16 engine (every one before the field).
    generator = _Gen() if engine is None else _HalfGen(engine)
    logged = []
    monkeypatch.setattr(corpus_miner, "logger", SimpleNamespace(error=lambda fmt, *a: logged.append(fmt % a)))
    with pytest.raises(CorpusMinerHalted, match="restart"):
        _mine_draw(job, client, generator, ask_alpha_per_mtoken=0.1)
    assert client.lease_bodies == [] and client.asks == [] and client.submitted == []
    assert any("restart" in line for line in logged)


def test_the_engine_dtype_refusal_names_both_dtypes():
    from reliquary.miner.corpus_miner import engine_dtype_refusal
    from tests.unit.test_eval_draw import _job

    assert engine_dtype_refusal(_job(dtype="float16"), "float16") is None
    assert engine_dtype_refusal(_job(), "bfloat16") is None
    refusal = engine_dtype_refusal(_job(dtype="float16"), "bfloat16")
    assert "float16" in refusal and "bfloat16" in refusal and "restart" in refusal


def test_the_agentic_miner_refuses_a_core_in_another_dtype(monkeypatch):
    import asyncio

    from reliquary.miner import agentic_miner, corpus_generate_server, suite_episode

    monkeypatch.setattr(corpus_generate_server, "VllmTurnCore",
                        lambda checkpoint_dir, **kw: SimpleNamespace(dtype="bfloat16"))
    monkeypatch.setattr(suite_episode, "suite_stop_ids", lambda encode: [2])
    monkeypatch.setattr(agentic_miner, "has_draw", lambda job: True)
    started = []
    monkeypatch.setattr(corpus_generate_server, "GenerateEngine", lambda core, **kw: started.append(core))
    job = SimpleNamespace(dtype="float16", sampling=SimpleNamespace(), episode=SimpleNamespace(
        max_total_tokens=64, max_tokens_per_turn=8))
    with pytest.raises(agentic_miner.CorpusMinerHalted, match="restart"):
        asyncio.run(agentic_miner.run_suite_miner(job=job, checkpoint_dir="ckpt", proof=None,
                                                  tokenizer=SimpleNamespace(), identities=[], client=None))
    assert started == []


def test_the_contract_bids_of_a_float16_job_stand_on_its_own_market():
    from reliquary.miner.corpus_miner import ContractBids
    from tests.unit.test_eval_draw import _job

    bids = ContractBids(client=object(), job=_job(dtype="float16"), hotkey="h", alpha_per_mtoken=None,
                        capacity=None, sign_lease=None, post_bid=lambda: None, sleep=lambda s: None)
    assert bids.market.endswith("|float16")


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_the_corpus_vllm_generator_builds_its_engine_in_the_jobs_dtype(monkeypatch, dtype):
    from types import SimpleNamespace

    from reliquary.miner.corpus_miner import VllmGenerator
    from tests.unit.test_corpus_miner import _install_fake_vllm

    _install_fake_vllm(monkeypatch)
    sampling = SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0, min_new_tokens=2, max_new_tokens=64)
    generator = VllmGenerator("/fake/checkpoint", sampling, SimpleNamespace(chunk_tokens=32, topk=8), 7,
                              dtype=dtype)
    assert generator._llm.kwargs["dtype"] == dtype
    assert VllmGenerator("/fake/checkpoint", sampling, SimpleNamespace(chunk_tokens=32, topk=8),
                         7)._llm.kwargs["dtype"] == "bfloat16"


def test_the_agentic_turn_core_builds_its_engine_in_the_jobs_dtype(monkeypatch):
    from types import SimpleNamespace

    from reliquary.miner.corpus_generate_server import VllmTurnCore
    from tests.unit.test_forced_draw import _FakeLLM, _core

    _core(True, monkeypatch)
    assert _FakeLLM.kwargs["dtype"] == "bfloat16"
    core = VllmTurnCore("ckpt", sampling=SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0),
                        proof=None, stop_token_ids=[2], max_total_tokens=64, forced=True, lm_head_fp32=True,
                        dtype="float16")
    assert _FakeLLM.kwargs["dtype"] == "float16" and core.dtype == "float16"
    # The fp32 head is kept as it was.
    assert _FakeLLM.kwargs["hf_overrides"] == {"head_dtype": "float32"}


def test_the_suite_miner_builds_its_core_in_the_jobs_dtype(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from reliquary.miner import agentic_miner, corpus_generate_server, suite_episode

    built = {}

    class _Stop(Exception):
        pass

    def core(checkpoint_dir, **kwargs):
        built.update(kwargs)
        raise _Stop

    monkeypatch.setattr(corpus_generate_server, "VllmTurnCore", core)
    monkeypatch.setattr(suite_episode, "suite_stop_ids", lambda encode: [2])
    monkeypatch.setattr(agentic_miner, "has_draw", lambda job: True)
    job = SimpleNamespace(dtype="float16", sampling=SimpleNamespace(), episode=SimpleNamespace(
        max_total_tokens=64, max_tokens_per_turn=8))
    with pytest.raises(_Stop):
        asyncio.run(agentic_miner.run_suite_miner(job=job, checkpoint_dir="ckpt", proof=None,
                                                  tokenizer=SimpleNamespace(), identities=[], client=None))
    assert built["dtype"] == "float16" and built["forced"] is True and built["lm_head_fp32"] is True


class _RolloutLLM:
    built: list = []

    def __init__(self, **kwargs):
        type(self).built.append(kwargs)


def _rollout_generator(monkeypatch, **kw):
    import sys
    from types import ModuleType

    from reliquary.miner import vllm_generation

    vllm = ModuleType("vllm")
    vllm.LLM = _RolloutLLM
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(vllm_generation, "require_runner_forced_draw", lambda: None)
    import reliquary.miner.engine_reaper as reaper

    monkeypatch.setattr(reaper, "child_pids", lambda: [])
    monkeypatch.setattr(reaper, "reap_engine_children_on_exit", lambda before: None)
    _RolloutLLM.built = []
    return vllm_generation.VLLMRolloutGenerator("/m", lm_head_fp32=True, **kw)


def test_a_rollout_generator_keeps_one_dtype_for_its_life(monkeypatch):
    # An in-process vLLM engine is never freed (H100, 2026-12-12: the next one refused to start): another dtype
    # is another process, never a reload.
    generator = _rollout_generator(monkeypatch)
    assert not hasattr(generator, "ensure_dtype")
    import inspect

    assert "dtype" not in inspect.signature(generator.reload).parameters
    generator.reload("/m2")
    assert [b["dtype"] for b in _RolloutLLM.built] == ["bfloat16", "bfloat16"]
    assert _RolloutLLM.built[-1]["hf_overrides"] == {"head_dtype": "float32"}


def test_a_rollout_generator_starts_in_the_dtype_it_is_given(monkeypatch):
    _rollout_generator(monkeypatch, dtype="float16")
    assert _RolloutLLM.built[-1]["dtype"] == "float16"


# -- the audit's fp32 head treats fp16 as bf16 ----------------------------------------------------------------


def test_fp16_operands_take_the_bf16_tf32_path():
    from types import SimpleNamespace

    import torch

    from reliquary.validator import verifier

    def fake(dtype, cuda=True):
        return SimpleNamespace(is_cuda=cuda, dtype=dtype)

    for half in (torch.bfloat16, torch.float16):
        assert verifier._tf32_exact_cuda(fake(half), fake(half)) is True
        assert verifier._tf32_exact_cuda(fake(half, cuda=False), fake(half)) is False
    assert verifier._tf32_exact_cuda(fake(torch.float16), fake(torch.bfloat16)) is False
    assert verifier._tf32_exact_cuda(fake(torch.float32), fake(torch.float32)) is False


def test_the_fp32_head_weight_of_an_fp16_cuda_weight_is_cached_like_bf16(monkeypatch):
    import torch

    from reliquary.validator import verifier

    class _Weight:
        is_cuda = True

        def __init__(self, dtype):
            self.dtype = dtype

        def detach(self):
            return self

        def float(self):
            return ("fp32", self.dtype)

    monkeypatch.setattr(verifier, "_mm_has_out_dtype", lambda: False)
    assert verifier.fp32_head_weight(_Weight(torch.float16)) == ("fp32", torch.float16)
    assert verifier.fp32_head_weight(_Weight(torch.bfloat16)) == ("fp32", torch.bfloat16)
    assert verifier.fp32_head_weight(_Weight(torch.float32)) is None


def test_fp16_rows_give_the_plain_fp32_product():
    import torch

    from reliquary.validator import verifier

    gen = torch.Generator().manual_seed(11)
    weight = torch.randn(64, 32, generator=gen).to(torch.float16)
    rows = torch.randn(5, 32, generator=gen).to(torch.float16)
    before = torch.backends.cuda.matmul.allow_tf32
    got = verifier.fp32_head_matmul(rows, weight)
    assert got.dtype == torch.float32
    assert torch.equal(got, rows.float() @ weight.float().T)
    assert torch.equal(verifier.fp32_head_matmul(rows, weight, weight_fp32=weight.float()), got)
    assert torch.backends.cuda.matmul.allow_tf32 is before


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA only")
def test_fp16_on_cuda_is_the_fp32_product_within_summation_order():
    import torch

    from reliquary.validator import verifier

    gen = torch.Generator(device="cuda").manual_seed(7)
    weight = torch.randn(4096, 1024, generator=gen, device="cuda").to(torch.float16)
    rows = torch.randn(64, 1024, generator=gen, device="cuda").to(torch.float16)
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        exact = rows.double() @ weight.double().T
        got = verifier.fp32_head_matmul(rows, weight)
        cached = verifier.fp32_head_weight(weight)
        if cached is not None:
            assert torch.equal(verifier.fp32_head_matmul(rows, weight, weight_fp32=cached), got)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    assert got.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32 is False
    assert (got.double() - exact).abs().max().item() < 1e-3


# -- the audit scores each job in its dtype -------------------------------------------------------------------


def test_a_lease_names_a_float16_dtype_and_a_bfloat16_lease_is_unchanged():
    from reliquary.validator.corpus_audit_protocol import AuditLease, ClaimRequest
    from reliquary.validator.eval_control import _lease_body
    from tests.unit.test_eval_control import ITEMS, MODEL_A
    from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS as PROOF

    plain = _lease_body("reliquary.corpus-audit/v1", MODEL_A, PROOF, "a" * 32, 1e12, ITEMS)
    assert "dtype" not in plain and AuditLease.model_validate(plain).dtype is None
    half = _lease_body("reliquary.corpus-audit/v1", MODEL_A, PROOF, "a" * 32, 1e12, ITEMS, "float16")
    assert AuditLease.model_validate(half).dtype == "float16"
    with pytest.raises(ValueError):
        AuditLease.model_validate({**plain, "dtype": "float32"})
    claim = {"executor_id": "e", "model_id": "m", "model_revision": "r"}
    assert ClaimRequest.model_validate(claim).dtypes is None
    assert ClaimRequest.model_validate({**claim, "dtypes": ["float16"]}).dtypes == ["float16"]


def test_a_float16_batch_goes_only_to_an_executor_holding_float16():
    import asyncio

    from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS as PROOF
    from tests.unit.test_eval_control import ITEMS, MODEL_A, _executor, _Harness, _honest

    async def go():
        h = _Harness(scorers=1)
        dispatcher = h.dispatcher
        half = asyncio.ensure_future(dispatcher.view(*MODEL_A, PROOF, "o-half", dtype="float16").score(ITEMS))
        await asyncio.sleep(0)
        assert dispatcher.dtype_demand(MODEL_A) == {"float16": 1}
        # An older executor (no dtypes: bfloat16) never gets it, nor one holding bfloat16 alone.
        assert dispatcher.claim(_executor("old")) is None
        assert dispatcher.claim(_executor("old"), dtypes=["bfloat16"]) is None
        lease = dispatcher.claim(_executor("new"), dtypes=["bfloat16", "float16"])
        assert lease is not None and lease["dtype"] == "float16"
        assert dispatcher.dtype_demand(MODEL_A) == {"float16": 0}
        await dispatcher.result("new", lease["lease_id"], _honest())
        assert (await half)[0][2] == ("new",)
        # A bfloat16 job's batch goes to the older executor as before, its lease without a dtype.
        plain = asyncio.ensure_future(dispatcher.view(*MODEL_A, PROOF, "o-plain").score(ITEMS))
        await asyncio.sleep(0)
        assert dispatcher.claim(_executor("half-only"), dtypes=["float16"]) is None
        lease = dispatcher.claim(_executor("old"))
        assert lease is not None and "dtype" not in lease
        await dispatcher.result("old", lease["lease_id"], _honest())
        await plain
        assert dispatcher.dtype_demand(MODEL_A) == {"float16": 0, "bfloat16": 0}
        status = dispatcher.status()["models"][f"{MODEL_A[0]}@{MODEL_A[1]}"]
        assert set(status["dtypes"]) >= {"bfloat16"}
        dispatcher.forget_job("o-half")
        assert dispatcher.dtype_demand(MODEL_A) == {"bfloat16": 0}
    asyncio.run(go())


def test_the_heartbeat_answer_tells_an_executor_its_models_dtypes():
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS as PROOF
    from reliquary.validator.eval_control import build_eval_executor_router
    from tests.unit.test_eval_control import ITEMS, MODEL_A, _executor, _Harness

    h = _Harness(scorers=1)
    document = _executor("e")
    directory = type("D", (), {"authenticate": lambda self, token, eid=None: (document, None)})()
    app = FastAPI()
    app.include_router(build_eval_executor_router(dispatcher=h.dispatcher, directory=directory))
    client = TestClient(app)

    h.dispatcher.note_dtype(MODEL_A, "o-plain", "bfloat16")
    h.dispatcher.note_dtype(MODEL_A, "o-half", "float16")
    answer = client.post("/corpus/internal/eval-audit/heartbeat", json={"executor_id": "e"},
                         headers={"Authorization": "Bearer t"}).json()
    assert answer["dtypes"] == {"bfloat16": 0, "float16": 0}
    claimed = client.post("/corpus/internal/eval-audit/claim", json={
        "executor_id": "e", "model_id": MODEL_A[0], "model_revision": MODEL_A[1], "dtypes": ["float16"]},
        headers={"Authorization": "Bearer t"})
    assert claimed.status_code == 204
    assert h.dispatcher._dtypes["e"] == ("float16",)


def test_the_corpus_control_leases_its_dtype_only_to_executors_holding_it():
    import asyncio

    from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS as PROOF
    from reliquary.validator.corpus_audit_remote import RemoteAuditDispatcher

    async def go():
        directory = SimpleNamespace(model_id="m", model_revision="r", is_authorized=lambda e: True,
                                    executor_ids=lambda: ["old", "new"], revoke_locally=lambda e: None)

        async def local(items):
            return [("ok", ())] * len(items)

        dispatcher = RemoteAuditDispatcher(directory=directory, proof=PROOF, local_scores=local,
                                           dtype="float16")
        scoring = asyncio.ensure_future(dispatcher.score(
            [{"tokens": [1, 2, 3], "prompt_len": 1, "proofs": ["p"]}]))
        await asyncio.sleep(0)
        assert dispatcher.claim("old") is None
        assert dispatcher.connected_for("reliquary.corpus-audit/v1") is False
        lease = dispatcher.claim("new", ("reliquary.corpus-audit/v1",), ["float16"])
        assert lease is not None and lease["dtype"] == "float16"
        assert dispatcher.dtype_demand() == {"float16": 0}
        scoring.cancel()
        plain = RemoteAuditDispatcher(directory=directory, proof=PROOF, local_scores=local)
        asyncio.ensure_future(plain.score([{"tokens": [1, 2, 3], "prompt_len": 1, "proofs": ["p"]}]))
        await asyncio.sleep(0)
        lease = plain.claim("old")
        assert lease is not None and "dtype" not in lease
    asyncio.run(go())


def test_one_corpus_control_serves_its_jobs_in_one_dtype():
    from reliquary.validator.corpus_validator import multi_job_refusal

    a, b = parse_job(_draw_raw(job_id="a-1")), parse_job(_draw_raw(job_id="b-1", dtype="float16"))
    entries = [SimpleNamespace(task_id="ta"), SimpleNamespace(task_id="tb")]
    refusal = multi_job_refusal(list(zip(entries, [a, b])), proof_of=lambda e: None)
    assert "dtype" in refusal
    assert multi_job_refusal(list(zip(entries, [a, parse_job(_draw_raw(job_id="c-1"))])),
                             proof_of=lambda e: None) is None


def test_the_corpus_gpu_and_the_executor_load_the_model_in_the_dtype_asked(monkeypatch):
    import sys
    from types import ModuleType

    import torch

    from reliquary.shared import modeling
    from reliquary.validator import corpus_audit_executor as ex
    from reliquary.validator import corpus_gpu

    loaded = []

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def load(directory, torch_dtype, **kw):
        loaded.append(torch_dtype)
        return _Model()

    monkeypatch.setattr(modeling, "load_text_only_model", load)
    corpus_gpu._load_model("/d")
    corpus_gpu._load_model("/d", "float16")
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *a, **k: "/d"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(ex, "pin_kernel_configs", lambda: True)
    ex.load_public_model("m", "r")
    ex.load_public_model("m", "r", "float16")
    assert loaded == [torch.bfloat16, torch.float16, torch.bfloat16, torch.float16]


GB = 10**9


class _ExecHttp:
    """A control that answers heartbeats with its dtype demand and records claims."""

    def __init__(self, demand=None):
        self.demand, self.claims = demand, []

    async def post(self, path, json=None, **kw):
        if path.endswith("/claim"):
            self.claims.append(json)
            return SimpleNamespace(status_code=204, raise_for_status=lambda: None, json=lambda: {})
        answer = {"model_id": "m", "model_revision": "r",
                  **({"dtypes": self.demand} if self.demand is not None else {})}
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: answer)


def _dual_executor(http, *, free, now=None):
    from reliquary.validator import corpus_audit_executor as ex

    loads = []

    def load(model_id, revision, dtype="bfloat16"):
        loads.append(dtype)
        return f"model-{dtype}"

    clock = (lambda: now[0]) if now is not None else None
    executor = ex.AuditExecutor(http=http, executor_id="pod-1", token="x", model_id="m", model_revision="r",
                                load_model=load, free_bytes=lambda: free[0], model_bytes=lambda m: 20 * GB,
                                batch_tokens=65536, heartbeat_seconds=1e9,
                                **({"clock": clock} if clock else {}))
    executor._calibrate = lambda dtype: {"bfloat16": 1000.0, "float16": 990.0}[dtype]
    return executor, loads


def test_an_executor_with_room_holds_both_dtypes_and_claims_them():
    import asyncio

    http = _ExecHttp({"bfloat16": 0})
    executor, loads = _dual_executor(http, free=[60 * GB])
    asyncio.run(executor.start())
    assert loads == ["bfloat16"] and "loaded_dtypes" not in executor.heartbeat_detail()
    asyncio.run(executor.step())
    assert "dtypes" not in http.claims[-1]                   # bfloat16 alone: claimed as before
    http.demand = {"bfloat16": 0, "float16": 2}
    asyncio.run(executor.heartbeat())
    asyncio.run(executor.step())
    assert loads == ["bfloat16", "float16"]
    assert http.claims[-1]["dtypes"] == ["bfloat16", "float16"]
    detail = executor.heartbeat_detail()
    assert detail["loaded_dtypes"] == "bfloat16,float16"
    assert detail["capacity_tokens_per_second"] == 1000
    assert detail["capacity_tokens_per_second_float16"] == 990
    assert detail["capacity_tokens_per_second_bfloat16"] == 1000


def test_an_executor_without_room_swaps_once_its_dtype_is_drained():
    import asyncio

    http = _ExecHttp({"bfloat16": 3, "float16": 2})
    now = [0.0]
    executor, loads = _dual_executor(http, free=[30 * GB], now=now)
    asyncio.run(executor.start())
    assert loads == ["bfloat16"]
    asyncio.run(executor.step())
    assert loads == ["bfloat16"]                              # bfloat16 work waits: kept
    http.demand = {"bfloat16": 0, "float16": 2}
    asyncio.run(executor.heartbeat())
    asyncio.run(executor.step())
    assert loads == ["bfloat16", "float16"] and list(executor._models) == ["float16"]
    assert http.claims[-1]["dtypes"] == ["float16"]
    # Back to bfloat16 only after SWAP_MIN_SECONDS while float16 work still waits.
    http.demand = {"bfloat16": 1, "float16": 5}
    asyncio.run(executor.heartbeat())
    asyncio.run(executor.step())
    assert list(executor._models) == ["float16"]
    from reliquary.validator.corpus_audit_executor import SWAP_MIN_SECONDS

    now[0] += SWAP_MIN_SECONDS + 1
    asyncio.run(executor.step())
    assert list(executor._models) == ["bfloat16"] and "dtypes" not in http.claims[-1]


def test_an_executor_on_a_float16_only_model_loads_float16_first():
    import asyncio

    executor, loads = _dual_executor(_ExecHttp({"float16": 0}), free=[30 * GB])
    asyncio.run(executor.start())
    assert loads == ["float16"]


def test_an_older_control_without_dtypes_keeps_the_executor_in_bfloat16():
    import asyncio

    http = _ExecHttp(None)
    executor, loads = _dual_executor(http, free=[60 * GB])
    asyncio.run(executor.start())
    asyncio.run(executor.step())
    assert loads == ["bfloat16"] and "dtypes" not in http.claims[-1]


def test_an_executor_scores_a_lease_with_the_weights_of_its_dtype(monkeypatch):
    from reliquary.validator import corpus_audit
    from reliquary.validator.corpus_audit_protocol import AuditLease

    executor, _ = _dual_executor(_ExecHttp(), free=[60 * GB])
    executor._models = {"bfloat16": "model-bfloat16", "float16": "model-float16"}
    used = []

    def score(model, rows, **kw):
        used.append(model)
        return [("ok", ())] * len(rows), 0.0, 0.0

    monkeypatch.setattr(corpus_audit, "score_sequences", score)
    base = {"lease_id": "a" * 32, "model_id": "m", "model_revision": "r", "chunk_tokens": 32, "topk": 8,
            "expires_at": 1e12, "items": [{"tokens": [1, 2, 3], "prompt_len": 1, "proofs": ["p"]}]}
    executor._score(AuditLease.model_validate(base))
    executor._score(AuditLease.model_validate({**base, "dtype": "float16"}))
    assert used == ["model-bfloat16", "model-float16"]
    # A lease in a dtype it does not hold is never scored in another: an error, the batch goes back.
    executor._models = {"bfloat16": "model-bfloat16"}
    (error,) = executor._score(AuditLease.model_validate({**base, "dtype": "float16"}))
    assert error["status"] == "error" and "float16" in error["detail"] and len(used) == 2


def test_a_hot_job_in_another_dtype_is_refused_by_the_corpus_control():
    from reliquary.validator.corpus_hot_jobs import REFUSED, hot_job_refusal

    job = parse_job(_draw_raw(dtype="float16"))
    entry = SimpleNamespace(job_id="math-v1", task_id="math-v1", contract={}, params={})
    profile = SimpleNamespace(model_id="m", model_revision="r", proofs=())
    refusal = hot_job_refusal(entry, job, process_profile=profile, process_contract={}, fingerprint="f",
                              profile_of=lambda e: profile)
    assert refusal is not None and refusal[0] == REFUSED and "float16" in refusal[1]


def test_the_order_judge_scores_a_float16_order_in_float16():
    import asyncio

    seen = {}

    class Dispatcher:
        async def score(self, model, proof, items, job_id, judge, batches=None, **kw):
            seen.update(kw)
            return [("ok", ())] * len(items)

    from reliquary.validator import order_judge

    server = object.__new__(order_judge.DispatchServer)
    server._dispatcher = Dispatcher()
    job = parse_job(_draw_raw(dtype="float16"))
    server._wiring = lambda job_id: SimpleNamespace(job=job, proof=None)

    class Connection:
        async def send(self, frame):
            seen["sent"] = True

    asyncio.run(server._score(Connection(), 1, "math-v1", [{"tokens": [1, 2], "prompt_len": 1}]))
    assert seen["dtype"] == "float16" and seen["sent"]


# -- an executor counts the allocator's cache as free room --------------------------------------------------


def _allocator(monkeypatch, *, free, reserved, allocated):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(free), int(80 * GB)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: int(reserved))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: int(allocated))


def test_free_cuda_bytes_counts_reserved_but_unallocated_memory_as_free(monkeypatch):
    from reliquary.validator import corpus_audit_executor as ex

    # Measured on an H100 after the 9B's bf16 load and calibration: 53.2 GB free, ~13 GB cached by the allocator.
    _allocator(monkeypatch, free=53.2 * GB, reserved=32 * GB, allocated=19 * GB)
    assert ex._free_cuda_bytes() == int(53.2 * GB) + 13 * GB


@pytest.mark.parametrize("weights,room", [(19 * GB, True), (55.6 * GB, False)])
def test_a_9b_gets_its_second_copy_on_an_h100_and_a_27b_does_not(monkeypatch, weights, room):
    import asyncio

    from reliquary.validator import corpus_audit_executor as ex

    if weights > 40 * GB:
        # The 27B: 55.6 GB of weights, ~20 GB free beside them, ~3 GB cached.
        _allocator(monkeypatch, free=20 * GB, reserved=58.6 * GB, allocated=55.6 * GB)
    else:
        _allocator(monkeypatch, free=53.2 * GB, reserved=32 * GB, allocated=19 * GB)
    http = _ExecHttp({"bfloat16": 0, "float16": 1})
    loads = []
    executor = ex.AuditExecutor(http=http, executor_id="pod-1", token="x", model_id="m", model_revision="r",
                                load_model=lambda m, r, d="bfloat16": loads.append(d) or f"model-{d}",
                                model_bytes=lambda m: int(weights), batch_tokens=65536, heartbeat_seconds=1e9)
    executor._models = {"bfloat16": "model-bfloat16"}
    executor._loaded_at = executor._clock()          # just loaded: not overdue for a swap
    executor._demand = {"bfloat16": 3, "float16": 1}
    executor._calibrate = lambda dtype: 1.0
    assert executor._room_for_another() is room
    asyncio.run(executor._balance_dtypes())
    # With room both are held; without, bfloat16 work still waits, so it is kept.
    assert sorted(executor._models) == (["bfloat16", "float16"] if room else ["bfloat16"])
