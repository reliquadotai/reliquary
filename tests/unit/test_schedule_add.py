"""Schedule requests that add an env to a running run: the request, its activation checks, the runtime's view."""
import hashlib
import json


from reliquary.protocol.service_schedule import initial_schedule, next_schedule
from reliquary.services.settlement import settle_window, validate_service_archive_v2
from tests.unit.episode_v2_fixtures import ADDED, ADDED_IDENTITY, ADDED_PACKAGE, EPISODE, added_block, episode_contract  # noqa: E402
from tests.unit.service_v2_fixtures import MATH

# A conformance gate report of exactly the added env (the format of the sandbox's conformance --report).
ATTESTATION = json.dumps({"gate": True, "passed": True, "problems": [], "fake": False, "sample_size": 32,
                          "env_package": ADDED_IDENTITY, "entry": f"verifiers:{ADDED_PACKAGE}", "split": "tmax",
                          "options": added_block()["catalogue"]["options"],
                          "image_lock_sha256": added_block()["catalogue"]["image_lock_sha256"]},
                         sort_keys=True).encode()
SHARES = {MATH: 4000, EPISODE: 3000, ADDED: 3000}


def block():
    return added_block(catalogue={"conformance_sha256": hashlib.sha256(ATTESTATION).hexdigest()})


def reader(name):
    assert name == "conformance.json"
    return ATTESTATION, json.loads(ATTESTATION)


def accept(name, added, attestation):
    return None


# ---------------------------------------------------------------- the activation answer's two kinds


# ---------------------------------------------------------------- the runtime


def test_an_archive_with_an_added_env_validates_from_its_schedule_alone():
    contract = episode_contract()
    schedule = next_schedule(contract, initial_schedule(contract), add={ADDED: block()},
                             active=[MATH, EPISODE, ADDED], shares=SHARES)
    picks, slots = 2, 4
    envelope = {"order_sha256": contract.sha256, "schedule": schedule.to_dict(), "schedule_sha256": schedule.sha256,
                "pools": {MATH: 0.4, EPISODE: 0.3, ADDED: 0.3}, "picks_target": picks, "batch_slots": slots,
                "checkpoint": {"checkpoint_n": 1, "repo": "models/test", "revision": "d" * 40, "sha256": "b" * 64}}
    archive = {"window_start": 3, "window_status": "complete", "rewards_by_hotkey": {},
               "batch": [{"hotkey": "5Hot", "env_name": ADDED, "prompt_idx": 0}]}
    record = settle_window(archive=archive, envelope=envelope, contract=contract, exploration={}, aborted=False)
    validate_service_archive_v2(record, contract, cap=1.0, picks_target=picks, batch_slots=slots)


# ---------------------------------------------------------------- an activation that cannot be settled yet


def recorded(rt, request_id):
    return rt.db.execute("SELECT status FROM service_schedule_requests WHERE request_id=?",
                         (request_id,)).fetchone()


# ---------------------------------------------------------------- fix round


SECOND = "tmax_v3"
