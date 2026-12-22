"""v6 coexists: it is selectable, and it leaves v4/v5 untouched."""
import os
import subprocess
import sys

from reliquary.protocol.profiles import resolve_protocol_profile


def test_v6_is_selectable_and_carries_the_v5_generation_contract():
    v5 = resolve_protocol_profile("qwen3-4b-base-dapo-reasoning-v5")
    v6 = resolve_protocol_profile("qwen3-4b-base-dapo-fill-closed-v6")

    assert v6.protocol_version == 6
    # v6 changes the WINDOW, not what a miner generates. Everything a miner
    # samples from must be byte-identical or the change is not what it claims.
    assert v6.sampling == v5.sampling
    assert v6.model_id == v5.model_id
    assert v6.model_revision == v5.model_revision
    assert {name: env.max_new_tokens for name, env in v6.environments.items()} == \
           {name: env.max_new_tokens for name, env in v5.environments.items()}


def test_v6_has_no_throughput_tiebreak():
    """There is no ranking in v6, so there is nothing to break ties in."""
    v6 = resolve_protocol_profile("qwen3-4b-base-dapo-fill-closed-v6")
    assert v6.throughput_tiebreak is None


def test_the_capability_cannot_be_armed_under_a_non_v6_profile():
    """The target derives from B_BATCH and the publish interval, both of which
    are profile-dependent. Arming this under v4 would size a v6 window from
    another protocol's batch shape."""
    # A fresh interpreter per case, not importlib.reload: ACTIVE_PROTOCOL_PROFILE
    # is resolved once at import of reliquary.protocol.profiles, and
    # reliquary.constants binds PROTOCOL_VERSION from it at its own import —
    # both need to observe the env var from process start, which is exactly
    # what test_profile_atomically_drives_runtime_constants (above, in
    # test_protocol_profiles.py) already does for this reason.
    script = (
        "from reliquary import constants as c; "
        "print(c.FILL_CLOSED_ENABLED)"
    )
    base_env = {
        k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")
    }
    base_env["RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED"] = "1"

    # Armed under v4: an incoherent request must refuse to boot rather than
    # silently ignore the flag and run a different market.
    v4_env = dict(base_env, RELIQUARY_PROTOCOL_PROFILE="qwen3-4b-base-dapo-v4")
    v4_result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=v4_env,
    )
    assert v4_result.returncode != 0
    assert "requires the exact" in v4_result.stderr

    # Armed under v6: the same env var now takes effect.
    v6_env = dict(
        base_env,
        RELIQUARY_PROTOCOL_PROFILE="qwen3-4b-base-dapo-fill-closed-v6",
    )
    v6_result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=v6_env,
    )
    assert v6_result.stdout.strip() == "True"


def _constants_under(**env_overrides):
    """Import ``reliquary.constants`` in a fresh interpreter under a v6
    profile plus ``env_overrides``. Returns the CompletedProcess."""
    base_env = {
        k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")
    }
    base_env["RELIQUARY_PROTOCOL_PROFILE"] = "qwen3-4b-base-dapo-fill-closed-v6"
    base_env["RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED"] = "1"
    base_env.update(env_overrides)
    return subprocess.run(
        [
            sys.executable, "-c",
            "from reliquary import constants as c; "
            "print(c.FILL_CLOSED_TARGET_GROUPS_PER_ENV, "
            "c.FILL_CLOSED_EMISSIONS_PER_WINDOW, c.B_BATCH)",
        ],
        capture_output=True, text=True, env=base_env,
    )


def _v6_script(source: str, **env_overrides):
    """Run a service-level assertion with the real v6 constants loaded."""
    base_env = {
        k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")
    }
    base_env.update({
        "RELIQUARY_PROTOCOL_PROFILE": "qwen3-4b-base-dapo-fill-closed-v6",
        "RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED": "1",
    })
    base_env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env=base_env,
    )


def test_the_default_target_sits_exactly_on_the_emission_ceiling():
    """The target is what one window's key range can actually hold: every
    emission is one B_BATCH-per-environment batch, and a window owns
    FILL_CLOSED_EMISSIONS_PER_WINDOW keys."""
    result = _constants_under()

    assert result.returncode == 0, result.stderr
    target, emissions, b_batch = (int(x) for x in result.stdout.split())
    assert target == emissions * b_batch


def test_fill_closed_refuses_the_legacy_admission_bypass():
    result = _constants_under(RELIQUARY_DIFFICULTY_AUCTION_ENFORCE="0")

    assert result.returncode != 0
    assert "v6 fill-closed requires" in result.stderr


def test_a_target_past_the_emission_ceiling_refuses_to_import():
    """I2: the target is env-overridable, the emission count is a literal.
    Raising the target alone lets a window fill past its own key range --
    ``encoded_window_journal_key`` then raises ValueError from
    ``FillClosedBatchAssembler`` on a PROOF thread, which faults the whole
    proof plane. Fail at import, where an operator can read the message."""
    result = _constants_under(
        RELIQUARY_FILL_CLOSED_TARGET_GROUPS_PER_ENV="100000",
    )

    assert result.returncode != 0
    assert "picks per window * B_BATCH" in result.stderr
    assert "journal" in result.stderr


def test_a_target_below_the_pick_horizon_also_refuses_to_import():
    result = _constants_under(
        RELIQUARY_FILL_CLOSED_TARGET_GROUPS_PER_ENV="16",
    )

    assert result.returncode != 0
    assert "must equal picks per window * B_BATCH" in result.stderr
    assert "journal range" in result.stderr


def test_fill_closed_runtime_bounds_are_coherent_and_finite():
    result = _v6_script(
        "from reliquary import constants as c; "
        "assert c.FILL_CLOSED_EMISSIONS_PER_WINDOW == 16; "
        "assert c.FILL_CLOSED_TARGET_GROUPS_PER_ENV == 16 * c.B_BATCH; "
        "assert c.FILL_CLOSED_ADMISSION_BUDGET_PER_ENV >= "
        "c.FILL_CLOSED_TARGET_GROUPS_PER_ENV; "
        "assert c.FILL_CLOSED_GRADING_START_BUDGET_PER_ENV >= "
        "c.FILL_CLOSED_ADMISSION_BUDGET_PER_ENV; "
        "assert c.FILL_CLOSED_PRECOMMIT_SECONDS > 100; "
        "assert c.FILL_CLOSED_PRECOMMIT_SECONDS + "
        "c.SUBMISSION_UPLOAD_GRACE_SECONDS <= c.FILL_CLOSED_MAX_SECONDS"
    )

    assert result.returncode == 0, result.stderr


def test_fill_closed_refuses_incoherent_operator_bounds():
    too_small = _v6_script(
        "from reliquary import constants",
        RELIQUARY_FILL_CLOSED_ADMISSION_BUDGET_PER_ENV="255",
    )
    # Derived, not a literal: the whole fill schedule hangs off
    # FILL_CLOSED_MAX_SECONDS, so a hard-coded "too late" stops being too late
    # the moment that is rescaled — which is how this test last broke.
    from reliquary.constants import FILL_CLOSED_PROOF_DISPATCH_SECONDS

    too_late = _v6_script(
        "from reliquary import constants",
        RELIQUARY_FILL_CLOSED_PRECOMMIT_SECONDS=str(
            int(FILL_CLOSED_PROOF_DISPATCH_SECONDS)
        ),
    )

    assert too_small.returncode != 0
    assert "ADMISSION_BUDGET_PER_ENV" in too_small.stderr
    assert too_late.returncode != 0
    assert "leave SUBMISSION_UPLOAD_GRACE_SECONDS" in too_late.stderr


def test_strict_fill_closed_deadline_must_fit_the_service_timeout():
    # Strict service leaves proofs unbounded, so the coherence check asks for
    # `deadline * 2 < WINDOW_TIMEOUT_SECONDS`. Half the wall is the first value
    # that must not fit, whatever the wall currently is.
    from reliquary.constants import WINDOW_TIMEOUT_SECONDS

    result = _constants_under(
        RELIQUARY_FILL_CLOSED_MAX_SECONDS=str(WINDOW_TIMEOUT_SECONDS // 2),
    )

    assert result.returncode != 0
    assert "fill proof deadline must finish before" in result.stderr






def test_fill_profile_refuses_to_run_as_an_ordinary_auction():
    result = _constants_under(
        RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED="0",
    )

    assert result.returncode != 0
    assert "requires its explicit" in result.stderr


def test_submission_quota_covers_fill_window_without_changing_legacy():
    source = "from reliquary import constants as c; print(c.MAX_SUBMISSIONS_PER_HOTKEY_PER_WINDOW, c.MAX_EXPENSIVE_PROOF_FAILURES_PER_HOTKEY_PER_WINDOW)"
    for profile, enabled, quota in [("qwen3-4b-base-dapo-fill-closed-v6", "1", 512), ("qwen3-4b-base-dapo-reasoning-v5", "0", 32)]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")}
        env.update(RELIQUARY_PROTOCOL_PROFILE=profile, RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED=enabled)
        result = subprocess.run([sys.executable, "-c", source], env=env, check=True, capture_output=True, text=True)
        assert result.stdout.strip() == f"{quota} 2"


_TEUTONIC = "teutonic-9b-reliquary-suite-v9-dev1"


def _teutonic_constants(fill_closed: bool):
    base_env = {
        k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")
    }
    base_env["RELIQUARY_PROTOCOL_PROFILE"] = _TEUTONIC
    base_env["RELIQUARY_EXPERIMENTAL_FILL_CLOSED_ENABLED"] = "1" if fill_closed else "0"
    return subprocess.run(
        [
            sys.executable, "-c",
            "from reliquary import constants as c; "
            "print(c.FILL_CLOSED_ENABLED, c.FILL_CLOSED_TARGET_GROUPS_PER_ENV, "
            "sorted(set(t for _, t in c.ENVIRONMENT_MIX)), len(c.ENVIRONMENT_MIX))",
        ],
        capture_output=True, text=True, env=base_env,
    )


def test_the_teutonic_suite_can_run_fill_closed_with_a_uniform_pick():
    """The next run's service path needs fill-closed on the 9B suite. A pick
    takes B_BATCH groups from every environment, which the active-window
    record and its recovery enforce, so the profile's smaller per-environment
    targets (sized for the timed window) must not reach that path."""
    result = _teutonic_constants(fill_closed=True)
    assert result.returncode == 0, result.stderr
    enabled, target, targets, count = result.stdout.split()
    profile = resolve_protocol_profile(_TEUTONIC)
    assert enabled == "True"
    assert int(target) == 16 * 16
    assert targets == "[16]"
    assert int(count) == len(profile.environments)


def test_the_teutonic_suite_still_runs_timed_windows_without_the_flag():
    """It also carries the corpus tasks, which never arm fill-closed."""
    result = _teutonic_constants(fill_closed=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[0] == "False"
    assert "[4, 8, 16]" in result.stdout
