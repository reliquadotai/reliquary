"""The validator adds an env to the running run: built in the background when the request is first seen, checked
in full and staged at the window boundary, served from the next window, rebuilt at boot. One added env, broken,
refused or slow, never stops a window from opening nor the validator from booting."""
import errno
import hashlib
import json
import os
import threading
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.validator.catalogue_activation import ADDED_PACKAGES_FILE, transient_error  # noqa: E402
from tests.unit.episode_v2_fixtures import ADDED, ADDED_PACKAGE, EPISODE, added_block
from tests.unit.service_v2_fixtures import MATH  # noqa: E402
from tests.unit.test_catalogue_activation import IMAGE_A, IMAGE_B, Source, attestation  # noqa: E402

BLOCK = added_block()
SHARES = {MATH: 4000, EPISODE: 3000, ADDED: 3000}
METHODS = ("_added_digest", "_added_policy", "_catalogue_check", "_prestage_requested_envs", "_active_bridged_sources",
           "_stage_added_envs", "_install_env", "_uninstall_env", "_install_added_envs", "_commit_staged_envs",
           "_all_env_mix", "_activation_validity_s", "_request_settled", "_added_spec_problem", "_added_env_problem",
           "_prebuilt_for", "_build_failure", "_start_build", "_build_job", "_join_builds", "_added_unavailable",
           "_added_served", "_added_failed_attempt", "_added_now", "_supersede_pending_request", "_retry_added_builds", "_evict_unwanted_builds", "_deactivate_added_envs",
           "_replan_without", "_service_installed_version", "_service_environment_problem",
           "_service_activation_version", "_require_service_environments", "_open_service_window")
WAIT = 10.0


def built(config=None, **source):
    from reliquary.environment.signed_episode import SignedEpisodeEnvironment

    return SignedEpisodeEnvironment(ADDED, Source(**source))


def counting(builds, **source):
    def build(config):
        builds.append(threading.current_thread().name)
        return built(**source)
    return build


def allow(folder):
    (folder / ADDED_PACKAGES_FILE).write_text(ADDED_PACKAGE + "\n")
    os.chmod(folder / ADDED_PACKAGES_FILE, 0o600)


def serving_fleet(*, complete=True, serving=("m",)):
    return SimpleNamespace(serving=lambda *a, **k: list(serving), reported_packages=lambda e: [],
                           view_complete=lambda *a, **k: complete,
                           images_served=lambda *a, **k: frozenset({IMAGE_A, IMAGE_B}))


# ---------------------------------------------------------------- the activation check


# ---------------------------------------------------------------- the boundary never builds

def gated(builds, release):
    def build(config):
        builds.append(threading.current_thread().name)
        assert release.wait(WAIT)
        return built()
    return build


# ---------------------------------------------------------------- refusals and waits


class HttpError(OSError):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = SimpleNamespace(status_code=status)


def named(name, base=Exception):
    return type(name, (base,), {})


TRANSIENT = [TimeoutError("read timed out"), ConnectionError("reset"), ConnectionResetError("peer"),
             OSError(errno.EIO, "I/O"), OSError(errno.EMFILE, "files"), OSError(errno.EAGAIN, "again"),
             HttpError(503), HttpError(429), named("ClientPayloadError", named("ClientError"))("payload"),
             named("ServerDisconnectedError", named("ClientError"))("gone"),
             named("LocalEntryNotFoundError", FileNotFoundError)("offline"),
             RuntimeError("wrapped")]
TRANSIENT[-1].__cause__ = TimeoutError("inner")
PERMANENT = [FileNotFoundError("missing"), PermissionError("denied"), HttpError(404), HttpError(401), HttpError(403),
             named("RepositoryNotFoundError", OSError)("no repo"), named("GatedRepoError", OSError)("gated"),
             named("DatasetNotFoundError", FileNotFoundError)("no dataset"), ValueError("bad split"),
             OSError("no errno"), KeyError("column"), FileNotFoundError("missing after a retry")]
PERMANENT[-1].__context__ = TimeoutError("the first attempt timed out")      # the last error decides


@pytest.mark.parametrize("error", TRANSIENT, ids=lambda e: type(e).__name__)
def test_transient_errors_wait(error):
    assert transient_error(error) is True


@pytest.mark.parametrize("error", PERMANENT, ids=lambda e: type(e).__name__)
def test_permanent_errors_are_verdicts(error):
    assert transient_error(error) is False


# ---------------------------------------------------------------- commit: never raised for, an active one switched off


def refusing(name, env, policy):
    raise ValueError("episode env name 'x' names two envs")


# ---------------------------------------------------------------- boot


# ---------------------------------------------------------------- through the runtime (the boundary's path)

ATTESTATION = json.dumps(attestation(), sort_keys=True).encode()
ATTESTED = added_block(catalogue={"conformance_sha256": hashlib.sha256(ATTESTATION).hexdigest()})


def boundary(me, rt, window, **kwargs):
    """``_service_window_plan``'s schedule part, as the validator runs it."""
    schedule = rt.apply_pending_schedule_request(me._service_schedule_store, window=window,
                                                 installed_version=me._service_activation_version,
                                                 catalogue_check=me._catalogue_check, **kwargs)
    schedule = me._stage_added_envs(schedule, window=window)
    if ADDED in schedule.active_environments():          # R7 as ``_require_service_environments`` runs it
        assert me._service_environment_problem(ADDED) is None
    return schedule


# ---------------------------------------------------------------- window open: only its envs count


# ---------------------------------------------------------------- the validator's own boundary


# ---------------------------------------------------------------- a restart after an add (cooldown snapshots)


# ---------------------------------------------------------------- pinned on the source
