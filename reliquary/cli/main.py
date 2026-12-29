"""Reliquary CLI — mine and validate commands."""

import asyncio
import json
import logging
import os
import resource
import subprocess
import sys
import time as _time
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import typer

from reliquary.constants import DEFAULT_BASE_MODEL, DEFAULT_ENVIRONMENTS, DEFAULT_HF_REPO_ID, VALIDATOR_HTTP_PORT
from reliquary.ledger.cli import ledger_app
from reliquary.validator.errors import FatalProofPlaneError

_DEFAULT_ENVS = DEFAULT_ENVIRONMENTS

app = typer.Typer(name="reliquary", help="Reliquary — Verifiable Inference Subnet")
# The payout ledger (read-only): `reliquary ledger report`.
app.add_typer(ledger_app)

logger = logging.getLogger(__name__)

_grader_proc: "subprocess.Popen | None" = None


# Startup registry read: how hard we try before refusing to boot. 3 sleeps of
# 2/4/8s bound the delay at 14s -- far below the time the model load below
# takes anyway, and far above an R2 503 that clears on its own.
REGISTRY_READ_ATTEMPTS = 4
REGISTRY_READ_BACKOFF_SECONDS = 2.0



def _registry_price_params() -> dict:
    """The price parameters a registry entry declares: the production values,
    minus the image-versioned rise fields. The loader never reads those (they
    are not in PRICE_PARAM_FIELDS), and writing them would change the bytes of
    every new declaration for nothing."""
    from dataclasses import asdict

    from reliquary.validator.emission_price import PRODUCTION_PRICE_PARAMS

    params = asdict(PRODUCTION_PRICE_PARAMS)
    for field in ("rise", "rise_wait_fraction"):
        params.pop(field, None)
    return params

def build_task_entry(*, task_id, profile_id, cap, overrides, env_split=None, verification=None, episode_envs=()):
    """One registry entry: shipped controller defaults, then explicit overrides. ``episode_envs``: names of an async
    task's signed-episode envs (``--rl-episode-envs``), which the split may name besides the profile's."""
    from dataclasses import asdict

    from reliquary.environment.abi import canonical_sha256
    from reliquary.protocol.profiles import resolve_protocol_profile
    from reliquary.shared.task_id import normalise_task_id
    from reliquary.shared.task_registry import (
        KNOWN_VERIFICATION,
        MECHANISM_RL_DISCOVERED_PRICE,
        TaskEntry,
    )
    from reliquary.validator.emission_price import PRODUCTION_PRICE_PARAMS

    # The entry's id IS the registry key. Normalise it here, at the one place
    # an operator's typing becomes an entry, so a stray space can never key a
    # task under something `resolve_task_config` will not find; a value that
    # is not a usable id at all still raises.
    task_id = normalise_task_id(task_id)
    profile = resolve_protocol_profile(profile_id)
    if env_split is not None:
        # Fail fast here; `resolve_task_config` is the runtime authority.
        declared = set(profile.environments)
        named = set(env_split) - set(episode_envs)
        unknown = named - declared
        if unknown:
            raise ValueError(
                f"env_split names {sorted(unknown)}, which profile "
                f"{profile.profile_id!r} does not declare; it has "
                f"{sorted(declared)}"
            )
        # A partial split is refused at WRITE time too, not only on read: the
        # registry is shared, so an entry that omits an environment exits
        # every validator on the task with code 4 at its next restart.
        uncovered = declared - named
        if uncovered:
            raise ValueError(
                f"task {task_id!r} declares env_split but it does not cover "
                f"{sorted(uncovered)}, which profile {profile.profile_id!r} "
                f"also declares; env_split must name every profile environment"
            )
    if verification is not None and verification not in KNOWN_VERIFICATION:
        raise ValueError(
            f"--verification must be one of {', '.join(sorted(KNOWN_VERIFICATION))}, "
            f"got {verification!r}; omit it to let each validator derive it from its card"
        )
    params = _registry_price_params()
    params.update(overrides)
    params["cap"] = float(cap)
    return TaskEntry(
        task_id=task_id,
        profile_id=profile.profile_id,
        profile_sha256=canonical_sha256(profile.to_generation_contract()),
        mechanism=MECHANISM_RL_DISCOVERED_PRICE,
        params=params,
        status="active",
        retired_at=None,
        env_split=env_split,
        verification=verification,
    )


def build_contract_task_entry(
    *,
    task_id,
    from_profile=None,
    model_id,
    model_revision,
    model_architecture,
    environments,
    cap,
    overrides,
    verification=None,
    base=None,
):
    """One registry entry that CARRIES its contract, seeded from a template.

    The template is ``base`` (a profile, e.g. a composed one) or ``from_profile``
    (a compiled profile id resolved here); exactly one is given.

    The template is a starting point, never the authority: the entry's contract
    is what the fleet will run, and its digest is computed from that contract.

    ``verification`` stays OUTSIDE the contract, beside it on the entry: it says
    how validators check the work, not what the work is, so it must not change
    the contract's digest. A task generating on a large mixture-of-experts model
    is the case that needs it.
    """
    from dataclasses import asdict

    from reliquary.environment.abi import canonical_sha256
    from reliquary.protocol.profiles import resolve_protocol_profile
    from reliquary.shared.task_id import normalise_task_id
    from reliquary.shared.task_registry import (
        MECHANISM_RL_DISCOVERED_PRICE,
        TaskEntry,
    )
    from reliquary.validator.emission_price import PRODUCTION_PRICE_PARAMS

    task_id = normalise_task_id(task_id)
    if (base is None) == (from_profile is None):
        raise ValueError("a contract is seeded from exactly one of base or from_profile")
    if base is None:
        base = resolve_protocol_profile(from_profile)
    from_profile = base.profile_id
    contract = dict(base.to_generation_contract())

    # The task id IS the contract's profile id: two tasks seeded from one
    # template must stay distinguishable to the checks that compare them.
    contract["profile_id"] = task_id
    contract["model_id"] = model_id
    contract["model_revision"] = model_revision
    # Knowing an arbitrary HF repo's architecture means fetching its config,
    # which this builder cannot do and stay pure (no network, no filesystem).
    # The operator states it; whether THIS image can run it is checked at
    # startup in `resolve_task_config`, against the image's own capability
    # list, not duplicated here where it could drift out of sync.
    contract["model_architecture"] = model_architecture

    if environments is not None:
        if not environments:
            raise ValueError(
                "--envs must name at least one environment, or be omitted "
                "to keep the template's full set"
            )
        declared = contract["environments"]
        unknown = sorted(set(environments) - set(declared))
        if unknown:
            raise ValueError(
                f"template {from_profile!r} does not declare {unknown}; "
                f"it has {sorted(declared)}"
            )
        contract["environments"] = {
            name: declared[name] for name in sorted(environments)
        }

    params = _registry_price_params()
    params.update(overrides)
    params["cap"] = float(cap)
    return TaskEntry(
        task_id=task_id,
        profile_id=task_id,
        profile_sha256=canonical_sha256(contract),
        mechanism=MECHANISM_RL_DISCOVERED_PRICE,
        params=params,
        status="active",
        retired_at=None,
        env_split=None,
        contract=contract,
        verification=verification,
    )


def build_corpus_task_entry(
    *,
    task_id,
    job_id,
    from_profile=None,
    model_id,
    model_revision,
    model_architecture,
    prompt_source,
    cap,
    overrides,
    verification=None,
    min_incentive_share=0.0,
    audit_params: Mapping | None = None,
    base=None,
    toploc_thresholds: Mapping | None = None,
):
    """One registry entry for a corpus generation job.

    The contract is built exactly as an RL task's is, narrowed to the single
    environment the job draws its prompts from, so a validator that boots this
    task installs precisely what the job reads. ``job_id`` stays OUTSIDE the
    contract, beside it on the entry: the contract says how generation happens
    and is compared against what the binary derives at startup, while the job
    says which work to do.
    """
    from dataclasses import replace

    from reliquary.environment.abi import canonical_sha256
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION

    # A corpus task's price IS its cap, so accepting a floor and then
    # overwriting it would be the silent drop this CLI refuses elsewhere.
    if "floor" in overrides and float(overrides["floor"]) != float(cap):
        raise ValueError(
            f"a corpus task pins its price at its cap, so floor "
            f"{overrides['floor']} cannot be declared against cap {cap}"
        )
    entry = build_contract_task_entry(
        task_id=task_id,
        from_profile=from_profile,
        base=base,
        model_id=model_id,
        model_revision=model_revision,
        model_architecture=model_architecture,
        environments=[prompt_source],
        cap=cap,
        overrides=overrides,
        verification=verification,
    )
    # V0 has no price discovery: floor == cap is what keeps `advance()` still.
    params = {**entry.params, "floor": entry.params["cap"]}
    # Every verified token is paid: a floor cut here would drop small miners'
    # work, so a corpus task starts with none unless the operator names one.
    params["min_incentive_share"] = float(min_incentive_share)
    params["min_incentive_ramp_start"] = min(
        float(params.get("min_incentive_ramp_start", 0.0)), float(min_incentive_share)
    )
    # Absent keys mean V0 (full audit); the caller (`jobs create`) is the one
    # that writes q/probation/hold defaults, so this builder itself declares
    # none unless told to.
    if audit_params:
        params.update(audit_params)
    # Outside the contract: how the task is paid, not how it generates. Every
    # corpus task is paid by its own drand periods (design 2026-10-03); the
    # window settlement is gone for corpus work.
    from reliquary.shared.task_registry import SETTLEMENT_PERIOD_EMA

    params["settlement"] = SETTLEMENT_PERIOD_EMA
    contract = _with_enforced_toploc(entry.contract, toploc_thresholds)
    return replace(
        entry,
        mechanism=MECHANISM_CORPUS_GENERATION,
        params=params,
        job_id=job_id,
        contract=contract,
        profile_sha256=canonical_sha256(contract),
    )


def _read_episode_envs(path):
    if path is None:
        return None
    from reliquary.shared.strict_json import strict_json_loads

    if path.stat().st_size > 256 * 1024:
        raise ValueError("--rl-episode-envs exceeds 256 KiB")
    value = strict_json_loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("--rl-episode-envs must hold a JSON object {env: block}")
    return value


def _parse_lease_expiry(value):
    if not value:
        return None
    out = {}
    for item in value.split(","):
        name, sep, seconds = item.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"--lease-expiry: env=seconds expected, got {item!r}")
        out[name.strip()] = float(seconds)
    return out


def with_episode_harnesses(episode_envs, value):
    """``--harness env=id@version,...``: each named episode env's block pins that reliquary-harness spec at the
    digest this install serves (refused when it does not serve it). ``env=a@1:2+b@1:1`` is a weighted mix,
    drawn per lease (weights are integers, 1 by default): the env's block names the list."""
    import copy

    from reliquary.protocol.service_contract import parse_harness_value

    if not value:
        return episode_envs
    envs = copy.deepcopy(dict(episode_envs or {}))
    named = set()
    for item in value.split(","):
        name, sep, keys = item.strip().partition("=")
        if not sep or not name or not keys:
            raise ValueError(f"--harness: env=id@version expected, got {item!r}")
        if name in named:
            raise ValueError(f"--harness names {name} twice: one harness, or one mix, per env")
        if name not in envs:
            raise ValueError(f"--harness names {name}, which is not an --rl-episode-envs env")
        named.add(name)
        entries = []
        for key in keys.split("+"):
            key, colon, weight = key.strip().partition(":")
            harness_id, at, version = key.partition("@")
            if not at or not harness_id or not version or (colon and not weight.isdigit()):
                raise ValueError(f"--harness {name}: id@version[:weight] expected, got {key!r}")
            pin = _harness_pin(harness_id, version, f"--harness {name}", variants=True)
            entries.append({**pin, "weight": int(weight)} if colon else pin)
        if len(entries) == 1:
            if "weight" in entries[0]:
                raise ValueError(f"--harness {name}: a weight needs a mix of at least two harnesses")
            harness = entries[0]
        else:
            harness = [entry if "weight" in entry else {**entry, "weight": 1} for entry in entries]
            parse_harness_value(harness, f"--harness {name}")
        envs[name]["episode"] = {**envs[name]["episode"], "harness": harness}
    return envs


def _harness_pin(harness_id: str, version: str, where: str, *, variants: bool) -> dict:
    """``{id, version, digest}`` of a reliquary-harness spec at the digest this install serves (refused when
    it does not serve it, or, without ``variants``, when the spec draws surface variants)."""
    from reliquary.environment.agentic_swe import harness_of, harness_pin_refusal

    pin = {"id": harness_id, "version": version, "digest": ""}
    try:
        pin["digest"] = harness_of(pin).digest
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    refusal = harness_pin_refusal(pin, variants=variants)
    if refusal:
        raise ValueError(f"{where}: {refusal}")
    return pin


def with_job_harness(episode, value):
    """``jobs create --harness id@version``: the signed episode a corpus or eval job plays pins that
    reliquary-harness spec (``episode.harness_spec``). None: the episode as given."""
    if not value:
        return episode
    harness_id, at, version = value.strip().partition("@")
    if not at or not harness_id or not version:
        raise ValueError(f"--harness: id@version expected, got {value!r}")
    if not isinstance(episode, dict) or episode.get("sandbox") is None:
        raise ValueError("--harness needs a signed_sandbox --episode-file (a replay job plays "
                         "the compatibility harness only)")
    return {**episode, "harness_spec": _harness_pin(harness_id, version, "--harness", variants=False)}


def with_rl_async_params(entry, *, planned_tokens_per_period, start_pool=None, lease_tokens_per_s=None,
                         episode_envs=None, lease_expiry_s=None):
    """An RL entry declared for the async protocol: paid by period (``settlement = period-ema-v1``, the weight
    setter's period EMA), its ``env_split`` as the trainer's target mix, the ``rl_*`` params of
    ``rl_async_service.rl_async_params``."""
    from dataclasses import replace

    from reliquary.shared.task_registry import MECHANISM_RL_DISCOVERED_PRICE
    from reliquary.validator.rl_async_service import rl_async_params

    if entry.mechanism != MECHANISM_RL_DISCOVERED_PRICE:
        raise ValueError(f"--rl-async declares an RL task, not {entry.mechanism!r}")
    if not entry.env_split:
        raise ValueError("--rl-async needs --env-split: the async trainer's target mix")
    if planned_tokens_per_period is None:
        raise ValueError("--rl-async needs --planned-tokens-per-period")
    extra = {} if lease_tokens_per_s is None else {"lease_tokens_per_s": lease_tokens_per_s}
    cap = float(entry.params.get("cap", 0.0))
    if start_pool is not None and not 0 < start_pool <= cap:
        raise ValueError(f"--start-pool must be positive and at most --cap ({cap}), got {start_pool}")
    params = rl_async_params(planned_tokens_per_period=planned_tokens_per_period, start_pool=start_pool,
                             episode_envs=episode_envs, lease_expiry_s=lease_expiry_s, **extra)
    for label, names in (("--rl-episode-envs", params.get("rl_episode_envs") or {}),
                         ("--lease-expiry", params.get("rl_lease_expiry_s") or {})):
        missing = sorted(set(names) - set(entry.env_split))
        if missing:
            raise ValueError(f"{label} names envs outside --env-split: {missing}")
    return replace(entry, params={**entry.params, **params})


def _with_enforced_toploc(contract, thresholds=None):
    """A corpus task is paid only on audited work, and the corpus validator
    refuses a contract without an enforced toploc proof. No compiled template
    carries one, so the template's own toploc entry is enforced if it has one,
    and Prime Intellect's deployed defaults are added otherwise. ``thresholds``
    (a qualification's, never under the floors) replace the proof's own."""
    from reliquary.protocol.profiles import PROOF_SCHEME_TOPLOC, TOPLOC_DEPLOYED_DEFAULTS

    proofs = [dict(p) for p in contract.get("proofs") or ()]
    toploc = [p for p in proofs if p.get("scheme") == PROOF_SCHEME_TOPLOC]
    if not toploc:
        proofs.append(TOPLOC_DEPLOYED_DEFAULTS.to_contract())
        toploc = [proofs[-1]]
    for proof in toploc:
        proof["mode"] = "enforce"
        if thresholds:
            from reliquary.eval.qualification import check_thresholds

            proof.update(check_thresholds(dict(thresholds)))
    return {**contract, "proofs": proofs}


tasks_app = typer.Typer(name="tasks", help="Declare and retire subnet tasks")
app.add_typer(tasks_app)


def _parse_env_split_option(value: str | None) -> dict[str, float] | None:
    """``"math=0.6,code=0.4"`` -> ``{"math": 0.6, "code": 0.4}``, or None."""
    if value is None:
        return None
    shares: dict[str, float] = {}
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(
                f"--env-split entries must be name=share, got {chunk!r}"
            )
        name, _, raw_share = chunk.partition("=")
        name = name.strip()
        try:
            shares[name] = float(raw_share.strip())
        except ValueError as exc:
            raise ValueError(
                f"--env-split share for {name!r} is not a number: {raw_share!r}"
            ) from exc
    if not shares:
        raise ValueError("--env-split must name at least one environment")
    return shares


def _parse_set_options(values) -> dict[str, dict[str, object]]:
    """``["code.max_new_tokens=16384"]`` -> ``{"code": {"max_new_tokens": 16384}}``.

    Values are typed here because the contract is: ``thinking`` is a JSON
    boolean and every other tunable field a whole number. Which fields are
    tunable at all is ``compose_profile``'s refusal, not this parser's.
    """
    from reliquary.protocol.environment_catalog import TUNABLE_FIELDS

    overrides: dict[str, dict[str, object]] = {}
    for raw in values or ():
        target, sep, value = raw.partition("=")
        name, dot, field = target.strip().partition(".")
        if not sep or not dot or not name or not field:
            raise ValueError(f"--set takes ENV.FIELD=VALUE, got {raw!r}")
        value = value.strip()
        if field not in TUNABLE_FIELDS:
            parsed: object = value  # left for compose_profile to refuse by name
        elif field == "thinking":
            if value not in ("true", "false"):
                raise ValueError(f"--set {target}: thinking is true or false, got {value!r}")
            parsed = value == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                raise ValueError(
                    f"--set {target}: expected a whole number, got {value!r}"
                ) from None
        overrides.setdefault(name, {})[field] = parsed
    return overrides


def _run_policy_named(name, *, rollouts=None, temperature=None, top_p=None, top_k=None):
    """A named run policy, with any sampling flag the operator gave applied."""
    from dataclasses import replace

    from reliquary.protocol.composition import RUN_POLICIES

    if name not in RUN_POLICIES:
        raise ValueError(
            f"unknown run policy {name!r}; expected one of {', '.join(sorted(RUN_POLICIES))}"
        )
    run = RUN_POLICIES[name]
    sampling = {
        k: v for k, v in (
            ("rollouts", rollouts), ("temperature", temperature),
            ("top_p", top_p), ("top_k", top_k),
        ) if v is not None
    }
    if sampling:
        run = replace(run, sampling=replace(run.sampling, **sampling))
    return run


def _proofs_named(proof, proof_mode):
    """``--proof toploc --proof-mode M``: the deployed defaults in mode M."""
    from dataclasses import replace

    from reliquary.protocol.profiles import TOPLOC_DEPLOYED_DEFAULTS

    if proof is None and proof_mode is None:
        return ()
    if proof != "toploc":
        raise ValueError(f"--proof takes 'toploc', got {proof!r}")
    # Named, never defaulted: on an RL task enforce moves the decision off GRAIL.
    if proof_mode not in ("shadow", "enforce"):
        raise ValueError("--proof toploc needs --proof-mode shadow or enforce")
    return (replace(TOPLOC_DEPLOYED_DEFAULTS, mode=proof_mode),)


def _composed_task_entry(
    *, task_id, model, model_revision, model_architecture, prompt_encoding, envs,
    run_policy, set_values, rollouts, temperature, top_p, top_k, proof, proof_mode,
    env_split, cap, overrides, verification,
):
    """``tasks create --model`` without a template: model + run policy + catalog."""
    from reliquary.protocol.composition import ModelSpec, compose_profile
    from reliquary.shared.task_id import normalise_task_id

    if env_split is not None:
        raise ValueError(
            "--env-split has no effect with --model; a carried contract declares "
            "its own environment set, selected with --envs"
        )
    missing = [
        flag for flag, value in (
            ("--model-revision", model_revision),
            ("--model-architecture", model_architecture),
            ("--prompt-encoding", prompt_encoding),
            ("--envs", envs),
            ("--run-policy", run_policy),
        ) if value is None
    ]
    if missing:
        raise ValueError(
            f"composing a contract from --model requires {', '.join(missing)} "
            "(or seed it from a template with --from-profile)"
        )
    task_id = normalise_task_id(task_id)
    profile = compose_profile(
        profile_id=task_id,
        model=ModelSpec(
            model_id=model, model_revision=model_revision,
            model_architecture=model_architecture, prompt_encoding=prompt_encoding,
            proofs=_proofs_named(proof, proof_mode),
        ),
        run=_run_policy_named(
            run_policy, rollouts=rollouts, temperature=temperature, top_p=top_p, top_k=top_k,
        ),
        environments=[e.strip() for e in envs.split(",") if e.strip()],
        overrides=_parse_set_options(set_values),
    )
    return build_contract_task_entry(
        task_id=task_id, base=profile, model_id=model, model_revision=model_revision,
        model_architecture=model_architecture, environments=None, cap=cap,
        overrides=overrides, verification=verification,
    )


@tasks_app.command("create")
def tasks_create(
    task_id: str = typer.Option(..., "--task-id"),
    service_contract_file: Path = typer.Option(None, "--service-contract", exists=True, dir_okay=False, readable=True),
    ack_service_fleet: bool = typer.Option(False, "--ack-service-fleet"),
    profile_id: str = typer.Option(
        None, "--profile-id", help="Compiled profile to pin; refused with --model"
    ),
    cap: float = typer.Option(..., "--cap", help="Most of the pool this task may pay"),
    start: float = typer.Option(None, "--start"),
    decay: float = typer.Option(None, "--decay"),
    env_split: str = typer.Option(
        None,
        "--env-split",
        help="How the cap divides between environments, e.g. math=0.6,code=0.4",
    ),
    model: str = typer.Option(
        None, "--model", help="Model id; implies a carried contract"
    ),
    model_revision: str = typer.Option(None, "--model-revision"),
    model_architecture: str = typer.Option(
        None,
        "--model-architecture",
        help="Architecture class the model config declares, e.g. Qwen3ForCausalLM",
    ),
    from_profile: str = typer.Option(
        None, "--from-profile", help="Template to seed the contract from"
    ),
    envs: str = typer.Option(
        None,
        "--envs",
        help="Comma-separated environments: a subset of the template's, or the catalog's when composing",
    ),
    prompt_encoding: str = typer.Option(
        None, "--prompt-encoding", help="Composing: raw (base model) or chat_template"
    ),
    run_policy: str = typer.Option(
        None, "--run-policy", help="Composing: named run policy, e.g. dapo-v6 or suite-v9"
    ),
    set_values: list[str] = typer.Option(
        None, "--set", help="Composing: ENV.FIELD=VALUE override of a tunable field; repeatable"
    ),
    rollouts: int = typer.Option(None, "--rollouts", help="Composing: overrides the run policy"),
    temperature: float = typer.Option(None, "--temperature", help="Composing: overrides the run policy"),
    top_p: float = typer.Option(None, "--top-p", help="Composing: overrides the run policy"),
    top_k: int = typer.Option(None, "--top-k", help="Composing: overrides the run policy"),
    proof: str = typer.Option(None, "--proof", help="Composing: 'toploc' adds the deployed TOPLOC defaults"),
    proof_mode: str = typer.Option(None, "--proof-mode", help="With --proof: shadow or enforce"),
    verification: str = typer.Option(
        None,
        "--verification",
        help=(
            "Pin how rollouts are verified: 'resident' holds the model on the card, "
            "'streamed' walks it one layer at a time. Omit to let each validator derive "
            "it from its own card."
        ),
    ),
    rl_async: bool = typer.Option(
        False, "--rl-async",
        help="An async RL task (RELIQUARY_RL_MODE=async validators): paid by period (period-ema-v1); "
        "--env-split is the trainer's target mix; needs --planned-tokens-per-period",
    ),
    planned_tokens_per_period: float = typer.Option(
        None, "--planned-tokens-per-period",
        help="With --rl-async: matched tokens the trainer consumes per 72-minute period at the target mix "
        "(at price 1 they pay exactly --start-pool)",
    ),
    start_pool: float = typer.Option(
        None, "--start-pool",
        help="With --rl-async: the budget the starting prices pay a period at the target mix (default: --cap); "
        "--cap is the most a period ever pays, scarcity raises prices towards it",
    ),
    lease_tokens_per_s: float = typer.Option(
        None, "--lease-tokens-per-s",
        help="With --rl-async: the slow reference decode speed lease expiries are cut against",
    ),
    rl_episode_envs: Path = typer.Option(
        None, "--rl-episode-envs",
        help="With --rl-async: JSON file {env: {episode, catalogue?, version?}}: the signed-episode envs of the "
        "env split (the order's episode block and public catalogue; rl_async_episodes)",
    ),
    lease_expiry: str = typer.Option(
        None, "--lease-expiry",
        help="With --rl-async: env=seconds,... lease lifetimes overriding the computed ones",
    ),
    harness: str = typer.Option(
        None, "--harness",
        help="With --rl-async: env=id@version,... the reliquary-harness spec each --rl-episode-envs env plays "
        "(e.g. swe_v1=mini-swe@2, tmax_v1=bash-surface@1), or a weighted mix drawn per lease "
        "(swe_v1=mini-swe@2:1+bash-surface@1:1); unnamed envs play bash-vf-b2e4e81@1",
    ),
) -> None:
    from reliquary.infrastructure.task_registry_store import create_task
    from reliquary.shared.task_registry import RegistryError

    overrides = {k: v for k, v in (("start", start), ("decay", decay)) if v is not None}
    # Flags that only mean something when the contract is composed.
    compose_flags = [
        flag for flag, value in (
            ("--prompt-encoding", prompt_encoding), ("--run-policy", run_policy),
            ("--set", set_values or None), ("--rollouts", rollouts),
            ("--temperature", temperature), ("--top-p", top_p), ("--top-k", top_k),
            ("--proof", proof), ("--proof-mode", proof_mode),
        ) if value is not None
    ]
    try:
        if compose_flags and (model is None or from_profile is not None):
            # The template (or compiled profile) would silently win over them.
            typer.echo(
                f"error: {', '.join(compose_flags)} only apply when composing a "
                "contract: give --model without --from-profile",
                err=True,
            )
            raise typer.Exit(code=1)
        if model is not None and from_profile is None and profile_id is None:
            entry = _composed_task_entry(
                task_id=task_id, model=model, model_revision=model_revision,
                model_architecture=model_architecture, prompt_encoding=prompt_encoding,
                envs=envs, run_policy=run_policy, set_values=set_values,
                rollouts=rollouts, temperature=temperature, top_p=top_p, top_k=top_k,
                proof=proof, proof_mode=proof_mode, env_split=env_split, cap=cap,
                overrides=overrides, verification=verification,
            )
        elif model is not None:
            if profile_id is not None:
                # An operator who passes an option believes it does
                # something; silently dropping --profile-id here would be
                # the same trap this branch keeps finding elsewhere. This
                # path is new, so nothing can already depend on the
                # permissive behaviour.
                typer.echo(
                    "error: --profile-id has no effect with --model; use "
                    "--from-profile to select the template",
                    err=True,
                )
                raise typer.Exit(code=1)
            if env_split is not None:
                # Same trap as --profile-id: the contract path builds
                # env_split=None, so the shares an operator typed would be
                # dropped without a word.
                typer.echo(
                    "error: --env-split has no effect with --model; a carried "
                    "contract declares its own environment set, selected with "
                    "--envs",
                    err=True,
                )
                raise typer.Exit(code=1)
            # The builder cannot infer any of these (a template is not a
            # network call, and architecture needs one) -- so all three are
            # required together, and each missing one is named, not guessed.
            missing = [
                flag
                for flag, value in (
                    ("--model-revision", model_revision),
                    ("--from-profile", from_profile),
                    ("--model-architecture", model_architecture),
                )
                if value is None
            ]
            if missing:
                typer.echo(
                    f"error: --model requires {', '.join(missing)}", err=True,
                )
                raise typer.Exit(code=1)
            entry = build_contract_task_entry(
                task_id=task_id,
                from_profile=from_profile,
                model_id=model,
                model_revision=model_revision,
                model_architecture=model_architecture,
                environments=(
                    None
                    if envs is None
                    else [e.strip() for e in envs.split(",") if e.strip()]
                ),
                cap=cap,
                overrides=overrides,
                verification=verification,
            )
        else:
            if profile_id is None:
                typer.echo(
                    "error: --profile-id is required unless --model is given",
                    err=True,
                )
                raise typer.Exit(code=1)
            entry = build_task_entry(
                task_id=task_id,
                profile_id=profile_id,
                cap=cap,
                overrides=overrides,
                env_split=_parse_env_split_option(env_split),
                verification=verification,
                episode_envs=tuple(_read_episode_envs(rl_episode_envs) or ()) if rl_async else (),
            )
        if service_contract_file is not None:
            from dataclasses import replace
            from reliquary.protocol.service_contract import ServiceContract
            from reliquary.shared.strict_json import strict_json_loads
            from reliquary.shared.task_registry import MECHANISM_SERVICE_RL
            if not ack_service_fleet:
                raise ValueError("service declaration requires --ack-service-fleet for upgraded registry readers")
            if service_contract_file.stat().st_size > 65536:
                raise ValueError("service contract exceeds 64 KiB")
            contract = ServiceContract.from_dict(strict_json_loads(service_contract_file.read_bytes()))
            entry = replace(entry, mechanism=MECHANISM_SERVICE_RL, service_contract=contract.to_dict(),
                            params={**entry.params, "min_incentive_share": 0.0, "min_incentive_ramp_start": 0.0})
        elif ack_service_fleet:
            raise ValueError("--ack-service-fleet requires --service-contract")
        if rl_async:
            entry = with_rl_async_params(entry, planned_tokens_per_period=planned_tokens_per_period,
                                         start_pool=start_pool,
                                         lease_tokens_per_s=lease_tokens_per_s,
                                         episode_envs=with_episode_harnesses(_read_episode_envs(rl_episode_envs),
                                                                             harness),
                                         lease_expiry_s=_parse_lease_expiry(lease_expiry))
        elif (planned_tokens_per_period is not None or start_pool is not None or lease_tokens_per_s is not None
              or rl_episode_envs is not None or lease_expiry is not None or harness is not None):
            raise ValueError("--planned-tokens-per-period, --start-pool, --lease-tokens-per-s, --rl-episode-envs, "
                             "--lease-expiry and --harness need --rl-async")
        asyncio.run(create_task(entry))
    except (RegistryError, ValueError) as exc:
        # Declaring the first task is the one CLI command that can stop the
        # whole fleet: both legacy fallbacks are armed by an EMPTY registry,
        # so a first entry that is not `default` un-arms them for a task
        # nobody declared. Refuse here rather than weaken the fallbacks.
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"declared task {entry.task_id} on {entry.profile_id} with cap {cap}"
        + (f", verified {entry.verification}" if entry.verification else "")
    )


@tasks_app.command("list")
def tasks_list() -> None:
    from reliquary.infrastructure.task_registry_store import read_registry
    from reliquary.shared.task_registry import total_cap

    entries, _ = asyncio.run(read_registry(strict=False))
    for task_id, entry in sorted(entries.items()):
        typer.echo(
            f"{task_id:24s} {entry.status:8s} admission={entry.admission} cap={entry.params['cap']:.3f} "
            f"{entry.profile_id}"
        )
    typer.echo(f"total declared cap: {total_cap(entries):.4f} / 1.0")


@tasks_app.command("set-cap")
def tasks_set_cap(
    task_id: str = typer.Option(..., "--task-id"),
    cap: float = typer.Option(
        None, "--cap", help="The task's new share of the pool; omitted, the cap is kept",
    ),
    floor: float = typer.Option(
        None, "--floor",
        help="New price floor; omitted, an RL task keeps its floor and a corpus task's follows the cap",
    ),
    max_price_alpha_per_mtoken: float = typer.Option(
        None, "--max-price-alpha-per-mtoken",
        help="Period corpus task: the most a period pays per million verified tokens, in "
             "alpha; a period pays min(cap, price x tokens), the rest burns",
    ),
    max_price_input_alpha_per_mtoken: float = typer.Option(
        None, "--max-price-input-alpha-per-mtoken",
        help="With --max-price-alpha-per-mtoken (then the output price): the most a period "
             "pays per million prompt tokens, in alpha; a period pays min(cap, output tokens "
             "x price + prompt tokens x this)",
    ),
    miner_emission_alpha_per_day: float = typer.Option(
        None, "--miner-emission-alpha-per-day",
        help="Miner alpha emitted per day, to convert the price to a pool share; "
             "omitted, use the subnet's finalized miner emission per block",
    ),
    clear_max_price: bool = typer.Option(
        False, "--clear-max-price", help="Remove the task's price ceiling: the cap alone",
    ),
    pricing: str = typer.Option(
        None, "--pricing",
        help="'auction': price the draw job by its miners' asks under the ceiling (corpus.token_auction); "
             "'contract': price it by fixed-term contracts under the ceiling; "
             "'base': the permanent base order at no price (cap 0, no ceiling); "
             "'none': remove the pricing. A serving validator applies it when it wires the job",
    ),
    contract_window_seconds: int = typer.Option(
        None, "--contract-window-seconds",
        help="With --pricing contract: the length of a contract window (default 120, within 30-3600)",
    ),
    auction_initial_leases: int = typer.Option(
        None, "--auction-initial-leases",
        help="With --pricing auction: the leases out at once before the audit queue steers them (default 64)",
    ),
    auction_backlog_low: int = typer.Option(
        None, "--auction-backlog-low",
        help="With --pricing auction: under this many records waiting for the audit, more leases go out (default 8)",
    ),
    auction_backlog_high: int = typer.Option(
        None, "--auction-backlog-high",
        help="With --pricing auction: over this many records waiting for the audit, fewer leases go out "
             "(default 32)",
    ),
    min_incentive_share: float = typer.Option(
        None, "--min-incentive-share",
        help="Minimum share of THIS task a hotkey needs to be paid; 0 pays everyone",
    ),
    audit_q: float = typer.Option(
        None, "--audit-q",
        help="Sampled fraction of audits once a hotkey is out of probation; 1.0 audits everything",
    ),
    audit_probation_submissions: int = typer.Option(
        None, "--audit-probation-submissions",
        help="Audited passes a new hotkey needs, with no confirmed failure, before sampling starts",
    ),
    audit_hold_seconds: float = typer.Option(
        None, "--audit-hold-seconds",
        help="Hold before an unaudited (sampled and not drawn) submission is payable",
    ),
    audit_suspect_seconds: float = typer.Option(
        None, "--audit-suspect-seconds",
        help="How long a hotkey with one confirmed failure is audited at 100%",
    ),
    audit_ban_after_failures: int = typer.Option(
        None, "--audit-ban-after-failures",
        help="Confirmed failures inside the ban window that ban the hotkey",
    ),
    audit_ban_window_seconds: float = typer.Option(
        None, "--audit-ban-window-seconds",
        help="The window confirmed failures are counted in for a ban",
    ),
    audit_ban_seconds: float = typer.Option(
        None, "--audit-ban-seconds",
        help="How long a ban lasts",
    ),
) -> None:
    """Change a live task's cap or price ceiling; its contract and digest are untouched.

    An order paid by the collector keeps the price ceiling, the pricing and the conversion rate it was
    declared with: only its cap changes here."""
    from reliquary.infrastructure import task_registry_store as store
    from reliquary.shared.task_registry import RegistryError

    priced = {}
    if clear_max_price and max_price_alpha_per_mtoken is not None:
        typer.echo("error: --clear-max-price and --max-price-alpha-per-mtoken conflict", err=True)
        raise typer.Exit(code=1)
    if pricing == "base":
        # A base order is paid only through the fixed share: cap 0, no price of its own.
        if (cap not in (None, 0.0) or floor not in (None, 0.0) or max_price_alpha_per_mtoken is not None
                or contract_window_seconds is not None):
            typer.echo("error: --pricing base takes no cap, floor, price or contract window", err=True)
            raise typer.Exit(code=1)
        cap = 0.0
    if max_price_input_alpha_per_mtoken is not None and max_price_alpha_per_mtoken is None:
        typer.echo("error: --max-price-input-alpha-per-mtoken needs --max-price-alpha-per-mtoken",
                   err=True)
        raise typer.Exit(code=1)
    if miner_emission_alpha_per_day is not None and max_price_alpha_per_mtoken is None:
        typer.echo("error: --miner-emission-alpha-per-day converts --max-price-alpha-per-mtoken",
                   err=True)
        raise typer.Exit(code=1)
    if clear_max_price:
        priced = {"token_price": None}
    elif max_price_alpha_per_mtoken is not None:
        try:
            token_price, source = _token_price(max_price_alpha_per_mtoken,
                                               miner_emission_alpha_per_day,
                                               input_alpha_per_mtoken=max_price_input_alpha_per_mtoken)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        priced = {"token_price": token_price}
    auction = {}
    if pricing is not None:
        from reliquary.corpus.token_auction import (
            BACKLOG_HIGH_PARAM, BACKLOG_LOW_PARAM, CONTRACT_WINDOW_PARAM, INITIAL_LEASES_PARAM, PRICING_AUCTION,
            PRICING_BASE, PRICING_CONTRACT, PRICING_PARAM,
        )

        if pricing not in (PRICING_AUCTION, PRICING_CONTRACT, PRICING_BASE, "none"):
            typer.echo("error: --pricing is 'auction', 'contract', 'base' or 'none'", err=True)
            raise typer.Exit(code=1)
        if contract_window_seconds is not None and pricing != PRICING_CONTRACT:
            typer.echo("error: --contract-window-seconds needs --pricing contract", err=True)
            raise typer.Exit(code=1)
        declared = {PRICING_PARAM: pricing}
        if contract_window_seconds is not None:
            declared[CONTRACT_WINDOW_PARAM] = int(contract_window_seconds)
        for name, value in ((INITIAL_LEASES_PARAM, auction_initial_leases), (BACKLOG_LOW_PARAM, auction_backlog_low),
                            (BACKLOG_HIGH_PARAM, auction_backlog_high)):
            if value is not None:
                declared[name] = int(value)
        auction = {"pricing": declared if pricing != "none" else None}
    elif contract_window_seconds is not None:
        typer.echo("error: --contract-window-seconds needs --pricing contract", err=True)
        raise typer.Exit(code=1)
    elif any(v is not None for v in (auction_initial_leases, auction_backlog_low, auction_backlog_high)):
        typer.echo("error: the --auction-* options need --pricing auction", err=True)
        raise typer.Exit(code=1)
    if cap is None and not priced and not auction and all(v is None for v in (
            floor, min_incentive_share, audit_q, audit_probation_submissions,
            audit_hold_seconds, audit_suspect_seconds, audit_ban_after_failures,
            audit_ban_window_seconds, audit_ban_seconds)):
        typer.echo("error: nothing to change: give --cap or a price option", err=True)
        raise typer.Exit(code=1)
    base_guard = {}
    if pricing == "base":
        from reliquary.validator.corpus_autoclose import one_base_guard

        base_guard = {"guard": one_base_guard(task_id)}      # one live base order at a time
    elif pricing == "contract":
        from reliquary.shared.task_registry import require_contract_order_on_collector_rail

        def contract_guard(before, updated=None) -> None:
            if task_id in before:
                require_contract_order_on_collector_rail(before[task_id])

        base_guard = {"guard": contract_guard}
    try:
        asyncio.run(store.set_task_cap(
            task_id, cap, floor=floor, min_incentive_share=min_incentive_share, audit_q=audit_q,
            audit_probation_submissions=audit_probation_submissions,
            audit_hold_seconds=audit_hold_seconds,
            audit_suspect_seconds=audit_suspect_seconds,
            audit_ban_after_failures=audit_ban_after_failures,
            audit_ban_window_seconds=audit_ban_window_seconds,
            audit_ban_seconds=audit_ban_seconds,
            **priced, **auction, **base_guard,
        ))
    except (RegistryError, store.RegistryConflict) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if cap is not None:
        typer.echo(f"task {task_id} now has cap {cap}"
                   + (f" and floor {floor}" if floor is not None else ""))
    if clear_max_price:
        typer.echo(f"task {task_id} has no price ceiling: each period pays its cap")
    elif priced:
        typer.echo(_describe_token_price(task_id, priced["token_price"], source))
    if auction:
        mode = (auction["pricing"] or {}).get("pricing")
        typer.echo(f"task {task_id} is " + ("the base order, at no price" if mode == "base"
                                             else f"priced by {mode} under its ceiling" if mode
                                             else "no longer priced by auction or contract")
                   + "; serving validators apply it when they wire the job")


def _token_price(alpha_per_mtoken: float, miner_alpha_per_day: float | None, *,
                 input_alpha_per_mtoken: float | None = None):
    """The registry params of a price ceiling, and where the miner emission
    that converts it came from (the flag, or the chain now)."""
    import time

    from reliquary.validator import corpus_periods as cp

    blocks = cp.PERIOD_SECONDS / 12.0
    if miner_alpha_per_day is not None:
        emission = float(miner_alpha_per_day) * cp.PERIOD_SECONDS / 86400.0
        source = f"{miner_alpha_per_day} miner alpha per day (given)"
    else:
        read = asyncio.run(_read_miner_emission())
        emission = read["miner_alpha_per_block"] * blocks
        source = (f"on-chain netuid {read['netuid']}: alpha out {read['alpha_out_per_block']:.6f}"
                  f"/block, miner alpha {read['miner_alpha_per_block']:.6f}/block")
    return cp.price_params(alpha_per_mtoken, emission, time.time(),
                           input_alpha_per_mtoken=input_alpha_per_mtoken), source


async def _read_miner_emission() -> dict:
    from reliquary.infrastructure.chain import close_subtensor, get_subtensor, miner_alpha_per_block

    subtensor = await get_subtensor()
    try:
        return await miner_alpha_per_block(subtensor)
    finally:
        await close_subtensor(subtensor)


def _describe_token_price(task_id: str, params, source: str) -> str:
    from reliquary.validator import corpus_periods as cp

    price = params[cp.MAX_PRICE_PARAM]
    emission = params[cp.MAX_PRICE_EMISSION_PARAM]
    inputs = (f" and {params[cp.MAX_PRICE_INPUT_ALPHA_PARAM]} alpha per million prompt tokens"
              if cp.MAX_PRICE_INPUT_ALPHA_PARAM in params else "")
    return (f"task {task_id} max price {params[cp.MAX_PRICE_ALPHA_PARAM]} alpha per million "
            f"verified tokens{inputs} = {price:.6g} pool share per token "
            f"({emission:.4f} miner alpha per {cp.PERIOD_SECONDS} s period; {source}); "
            f"a period pays its whole cap from {0.01 / price / 1e6:.4g} M verified "
            f"tokens per 0.01 of cap")


def _task_admission(task_id: str, admission: str) -> None:
    from reliquary.infrastructure.task_registry_store import RegistryConflict, set_task_admission
    from reliquary.shared.task_registry import RegistryError

    try:
        asyncio.run(set_task_admission(task_id, admission))
    except (RegistryError, RegistryConflict) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"task {task_id} admission {admission}; active state and cap unchanged")


@tasks_app.command("pause")
def tasks_pause(task_id: str = typer.Option(..., "--task-id")) -> None:
    """Stop new corpus admissions on the control's next registry refresh; drain existing work."""
    _task_admission(task_id, "paused")


@tasks_app.command("resume")
def tasks_resume(task_id: str = typer.Option(..., "--task-id")) -> None:
    """Reopen a paused active corpus task; terminal retirement cannot resume."""
    _task_admission(task_id, "open")


@tasks_app.command("retire")
def tasks_retire(
    task_id: str = typer.Option(..., "--task-id"),
    retired_at: int = typer.Option(..., "--retired-at", help="drand round"),
) -> None:
    from reliquary.infrastructure.task_registry_store import retire_task_entry

    asyncio.run(retire_task_entry(task_id, retired_at))
    typer.echo(
        f"retired {task_id}; its cap stays reserved until its EMA tail decays"
    )


@tasks_app.command("close")
def tasks_close(
    task_id: str = typer.Option(..., "--task-id"),
    cut_tail: bool = typer.Option(
        False, "--cut-tail", hidden=True,
        help="Accepted and ignored: a window-settled corpus task is no longer paid",
    ),
) -> None:
    """Close a finished corpus task: cap 0 and retired, so it is paid nothing
    new and its share of the pool is free; what it already earned keeps being
    paid until its tail runs out. Refused while its job is not drained."""
    from reliquary.validator.corpus_close import TaskNotClosable, close_task

    del cut_tail  # corpus window archives are no longer paid: no tail to cut
    try:
        message = asyncio.run(close_task(task_id))
    except TaskNotClosable as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(message)


@tasks_app.command("contract")
def tasks_contract(
    task_ids: list[str] = typer.Option(
        ..., "--task-id",
        help="Repeat for corpus tasks one validator serves together: prints their merged contract",
    ),
) -> None:
    """Print a task's carried contract, for a deployment to mount."""
    import json

    from reliquary.infrastructure.task_registry_store import read_registry
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION
    from reliquary.validator.task_config import merge_corpus_contracts

    entries, _ = asyncio.run(read_registry(strict=False))
    contracts = {}
    for task_id in task_ids:
        entry = entries.get(task_id)
        if entry is None:
            typer.echo(f"error: no task {task_id!r} in the registry", err=True)
            raise typer.Exit(code=1)
        if entry.contract is None:
            typer.echo(
                f"error: task {task_id!r} is a legacy entry and carries no contract",
                err=True,
            )
            raise typer.Exit(code=1)
        if len(task_ids) > 1 and entry.mechanism != MECHANISM_CORPUS_GENERATION:
            typer.echo(
                f"error: task {task_id!r} is {entry.mechanism!r}; only corpus tasks "
                "share one validator's contract",
                err=True,
            )
            raise typer.Exit(code=1)
        contracts[task_id] = entry.contract
    if len(contracts) == 1:
        contract = next(iter(contracts.values()))
    else:
        try:
            contract = merge_corpus_contracts(contracts)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(contract, sort_keys=True, separators=(",", ":")))


envs_app = typer.Typer(
    name="envs", help="The environment catalog composed contracts are built from"
)
app.add_typer(envs_app)


@envs_app.command("list")
def envs_list() -> None:
    """Every catalogued environment, its default budget, source profile and digest."""
    from reliquary.protocol.environment_catalog import (
        CATALOG_PROVENANCE,
        ENVIRONMENT_CATALOG,
        environment_body_contract,
    )
    from reliquary.protocol.release_contract import canonical_sha256

    typer.echo(f"{'environment':<38} {'max_new_tokens':>14}  {'sha256':<12}  provenance")
    for name in sorted(ENVIRONMENT_CATALOG):
        digest = canonical_sha256(environment_body_contract(name))
        typer.echo(
            f"{name:<38} {ENVIRONMENT_CATALOG[name].max_new_tokens:>14}  "
            f"{digest[:12]}  {CATALOG_PROVENANCE[name]}"
        )


@envs_app.command("uses")
def envs_uses(
    as_json: bool = typer.Option(False, "--json", help="The document the platform reads"),
) -> None:
    """What each environment serves (RL, eval, batch), split by split (reliquary.env_catalog)."""
    from reliquary.env_catalog import CATALOG, catalog_document

    if as_json:
        typer.echo(json.dumps(catalog_document(), indent=1, sort_keys=True))
        return
    for name in sorted(CATALOG):
        env = CATALOG[name]
        typer.echo(f"{name:<38} {env.kind:<12} {','.join(sorted(env.uses)):<16} {env.description}")
        for rows in env.rows:
            end = "end" if rows.end is None else rows.end
            live = "" if rows.live else "  (not served yet)"
            typer.echo(f"    {rows.use:<6} {rows.split:<10} [{rows.start}, {end}){live}  {rows.what[:70]}")


@envs_app.command("show")
def envs_show(name: str = typer.Argument(...)) -> None:
    """One catalog body as JSON, with its digest, provenance and tunable fields."""
    import json

    from reliquary.environment.registry import ENVIRONMENT_SPECS
    from reliquary.protocol.environment_catalog import (
        CATALOG_PROVENANCE,
        ENVIRONMENT_CATALOG,
        TUNABLE_FIELDS,
        environment_body_contract,
    )
    from reliquary.protocol.release_contract import canonical_sha256

    if name not in ENVIRONMENT_CATALOG:
        reason = (
            "is installed but has no catalog entry; add and review one first"
            if name in ENVIRONMENT_SPECS else "is not an environment"
        )
        typer.echo(
            f"error: {name!r} {reason}; catalogued: {', '.join(sorted(ENVIRONMENT_CATALOG))}",
            err=True,
        )
        raise typer.Exit(code=1)
    body = environment_body_contract(name)
    typer.echo(json.dumps({
        "name": name,
        "body": body,
        "canonical_sha256": canonical_sha256(body),
        "provenance": CATALOG_PROVENANCE[name],
        "tunable_fields": sorted(TUNABLE_FIELDS),
    }, indent=2, sort_keys=True))


jobs_app = typer.Typer(
    name="jobs", help="Declare and cancel corpus generation jobs"
)
app.add_typer(jobs_app)


def build_job_manifest(
    *,
    job_id,
    checkpoint_repo,
    checkpoint_revision,
    checkpoint_sha256,
    prompt_source,
    prompt_count,
    renderer_id,
    eos_token_id,
    slots_per_prompt,
    temperature,
    top_p,
    top_k,
    min_new_tokens,
    max_new_tokens,
    n,
    grader_id,
    threshold,
    prompt_order,
    deadline_round,
    from_profile=None,
    profile=None,
    prompt_start=0,
    seed=None,
    submit=None,
    episode=None,
    draw=None,
    min_p=0.0,
    max_prompt_tokens=None,
    judge=None,
    dtype=None,
):
    """The manifest as the job store will hold it, refused unless every
    submission it will ever be paid for could be admitted.

    Field-level refusals live in `parse_job`, which this runs itself rather
    than leaving to the store: the rule below needs a parsed job, and a
    manifest that only fails at the store is one the source check never saw.
    The filter pairing is the one rule `parse_job` cannot see, because by then
    the filter is either built or absent.
    """
    from reliquary.corpus.job import JOB_SCHEMA, parse_job
    from reliquary.validator.corpus_service import prompt_job_for_spec

    # Neither means the active profile; both would leave one silently unused.
    if profile is not None and from_profile is not None:
        raise ValueError("pass the job's profile or its template id, not both")
    if (grader_id is None) != (threshold is None):
        raise ValueError(
            "--grader-id and --threshold go together: a filter needs both, and "
            "a job that keeps every completion declares neither"
        )
    from reliquary.eval.sets import refuse_held_out_overlap

    # Eval sets hold some rows out; a job may never sell them.
    refuse_held_out_overlap(prompt_source, prompt_start, prompt_count)
    manifest = {
        "schema": JOB_SCHEMA,
        "job_id": job_id,
        "checkpoint_repo": checkpoint_repo,
        "checkpoint_revision": checkpoint_revision,
        "checkpoint_sha256": checkpoint_sha256,
        "prompt_source": prompt_source,
        "prompt_count": prompt_count,
        "renderer_id": renderer_id,
        "eos_token_id": eos_token_id,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_new_tokens": min_new_tokens,
            "max_new_tokens": max_new_tokens,
            "n": n,
            # An eval job's forced draw (``corpus.eval_draw``); absent, free sampling.
            **({"draw": draw} if draw is not None else {}),
            # A draw job's min-p; absent (0), every manifest without it hashes as before.
            **({"min_p": min_p} if min_p else {}),
        },
        "slots_per_prompt": slots_per_prompt,
        # A long-context job's longest prompt; absent, the miners' default allowance.
        **({"max_prompt_tokens": max_prompt_tokens} if max_prompt_tokens is not None else {}),
        "filter": (
            None
            if grader_id is None
            else {"grader_id": grader_id, "threshold": threshold}
        ),
        "prompt_order": prompt_order,
        "deadline_round": deadline_round,
    }
    if prompt_start != 0:
        # Written only when set, so a job declared without it stores the bytes
        # it always did; a negative start is left for `parse_job` to name.
        manifest["prompt_start"] = prompt_start
    if seed is not None:
        manifest["seed"] = seed
    if submit is not None:
        manifest["submit"] = submit
    if episode is not None:
        manifest["episode"] = episode
    if dtype is not None and dtype != "bfloat16":
        # The compute dtype; bfloat16 (the default) is never written, so the manifest hashes as before.
        manifest["dtype"] = dtype
    if judge is not None:
        from reliquary.corpus.job import judge_field

        # Some of a forced draw's judge thresholds, the others at their defaults; none written when all are.
        field = judge_field(judge)
        if field is not None:
            manifest["judge"] = field
    # Resolving RENDERS the source's rule and BUILDING it counts its rows, and
    # both are refusals the operator would otherwise meet one submission at a
    # time: an unrenderable source fails fidelity forever, and a range
    # [prompt_start, prompt_start + prompt_count) running past the source's
    # length is a 500 on the first submission and every one
    # after it. The profile checked against is the template the TASK is seeded
    # from, not whichever one this CLI process happens to run: it is the one
    # the fleet will render these prompts with.
    prompt_job_for_spec(
        parse_job(manifest), profile=from_profile if profile is None else profile
    )
    return manifest


def _corpus_base_profile(
    *, task_id, from_profile, model, model_revision, model_architecture,
    prompt_encoding, renderer_id, prompt_source, external_eval=False,
    agentic=False, suite_episode=None,
):
    """The profile a corpus job's contract is built from: the named template, or
    one composed from the model, the ``corpus-v1`` run policy and the catalog."""
    from reliquary.protocol.composition import RUN_POLICIES, ModelSpec, compose_profile
    from reliquary.protocol.profiles import resolve_protocol_profile
    from reliquary.shared.task_id import normalise_task_id
    from reliquary.validator.corpus_service import CHAT_TEMPLATE_RENDERERS

    if from_profile is not None:
        if prompt_encoding is not None:
            raise ValueError(
                "--prompt-encoding has no effect with --from-profile: the template's "
                "encoding is kept; omit --from-profile to compose the contract"
            )
        return resolve_protocol_profile(from_profile)
    if prompt_encoding is None:
        prompt_encoding = (
            "chat_template" if renderer_id in CHAT_TEMPLATE_RENDERERS else "raw"
        )
    from reliquary.protocol.environment_catalog import ENVIRONMENT_CATALOG

    catalog = ENVIRONMENT_CATALOG
    if suite_episode is not None and prompt_source not in catalog:
        # A suite environment no RL profile declares yet (so no catalog
        # entry): its body is stated from the registry spec and the job's own
        # episode bounds, and checked against the spec like any catalog body.
        from reliquary.protocol.agentic_source import suite_episode_body

        catalog = {**catalog,
                   prompt_source: suite_episode_body(prompt_source, suite_episode, external_eval)}
    # No environment overrides: two jobs on one source must carry one body to merge.
    return compose_profile(
        profile_id=normalise_task_id(task_id),
        model=ModelSpec(model, model_revision, model_architecture, prompt_encoding),
        run=RUN_POLICIES["corpus-v1"],
        environments=[prompt_source],
        external_eval=external_eval,
        agentic=agentic,
        catalog=catalog,
    )


def prepare_corpus_job(
    *, job_id, task_id, model, model_revision, model_architecture, checkpoint_sha256,
    from_profile, prompt_encoding, prompt_source, prompt_count, prompt_start, renderer_id,
    eos_token_id, slots_per_prompt, max_new_tokens, cap, min_incentive_share, audit_params,
    min_new_tokens=2, temperature=1.0, top_p=1.0, top_k=0, n=1, grader_id=None,
    threshold=None, prompt_order="free", deadline_round=None, overrides=None,
    verification=None, seed=None, contract_environment=None, toploc_thresholds=None,
    submit=None, episode=None, draw=None, judge=None, min_p=0.0, max_prompt_tokens=None, dtype=None,
):
    """The manifest and the registry entry `jobs create` writes, built and
    checked without writing either (the admin service declares jobs with it).

    ``contract_environment`` is the catalog environment the contract declares
    when the prompt source is not one (an eval set: its own environment);
    ``toploc_thresholds`` replaces the proof's thresholds (from qualification)."""
    from reliquary.eval.prompt_source import is_eval_source

    environment = contract_environment or prompt_source
    base = _corpus_base_profile(
        task_id=task_id or job_id, from_profile=from_profile, model=model,
        model_revision=model_revision, model_architecture=model_architecture,
        prompt_encoding=prompt_encoding, renderer_id=renderer_id,
        prompt_source=environment, external_eval=is_eval_source(prompt_source),
        agentic=episode is not None,
        suite_episode=(episode if isinstance(episode, dict) and episode.get("harness") == "suite"
                       else None),
    )
    if max_new_tokens is None:
        # The template or catalog budgets each environment; the length stays
        # a manifest field, so the contract body is not overridden.
        environments = base.environments
        if environment not in environments:
            raise ValueError(
                f"template {from_profile!r} does not declare {environment!r}; "
                "pass --max-new-tokens"
            )
        max_new_tokens = environments[environment].max_new_tokens
    manifest = build_job_manifest(
        job_id=job_id,
        # The contract's model IS the job's frozen checkpoint. Taking both
        # from one flag is what makes them unable to disagree: a validator
        # verifying one model while admitting against another job would
        # pay for work nobody can reproduce.
        checkpoint_repo=model,
        checkpoint_revision=model_revision,
        checkpoint_sha256=checkpoint_sha256,
        prompt_source=prompt_source,
        prompt_count=prompt_count,
        prompt_start=prompt_start,
        renderer_id=renderer_id,
        # The profile the entry's contract is built from, so the manifest is
        # checked against the contract this command declares.
        profile=base,
        eos_token_id=eos_token_id,
        slots_per_prompt=slots_per_prompt,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        max_prompt_tokens=max_prompt_tokens,
        min_new_tokens=min_new_tokens,
        max_new_tokens=max_new_tokens,
        n=n,
        grader_id=grader_id,
        threshold=threshold,
        prompt_order=prompt_order,
        deadline_round=deadline_round,
        seed=seed,
        submit=submit,
        episode=episode,
        draw=draw,
        judge=judge,
        dtype=dtype,
    )
    entry = build_corpus_task_entry(
        task_id=task_id or job_id,
        job_id=job_id,
        base=base,
        model_id=model,
        model_revision=model_revision,
        model_architecture=model_architecture,
        prompt_source=environment,
        cap=cap,
        overrides=dict(overrides or {}),
        verification=verification,
        min_incentive_share=min_incentive_share,
        audit_params=dict(audit_params),
        toploc_thresholds=toploc_thresholds,
    )
    return manifest, entry


@jobs_app.command("create")
def jobs_create(
    job_id: str = typer.Option(..., "--job-id", help="Name of the corpus job"),
    task_id: str = typer.Option(
        None, "--task-id", help="Registry key; defaults to the job id"
    ),
    model: str = typer.Option(
        ..., "--model", help="Frozen checkpoint repo; also the job's checkpoint"
    ),
    model_revision: str = typer.Option(..., "--model-revision"),
    model_architecture: str = typer.Option(
        ...,
        "--model-architecture",
        help="Architecture class the model config declares, e.g. Qwen3ForCausalLM",
    ),
    checkpoint_sha256: str = typer.Option(
        ..., "--checkpoint-sha256", help="64 lowercase hex characters"
    ),
    from_profile: str = typer.Option(
        None,
        "--from-profile",
        help="Legacy: seed the contract from a compiled template. Omit to compose "
        "it from the model flags, the corpus-v1 run policy and the catalog",
    ),
    prompt_encoding: str = typer.Option(
        None,
        "--prompt-encoding",
        help="Composing: raw or chat_template; defaults to chat_template for a "
        "chat-template renderer, raw otherwise",
    ),
    prompt_source: str = typer.Option(
        None,
        "--prompt-source",
        "--env",
        help="The installed environment the job draws prompts from; it becomes "
        "the contract's single environment",
    ),
    eval_set: str = typer.Option(
        None,
        "--eval-set",
        help="An evaluation: a published eval set (reliquary eval build-set / "
        "publish-set) instead of --prompt-source. Every submission is audited "
        "and graded later with `reliquary eval grade`",
    ),
    prompt_count: int = typer.Option(
        None,
        "--prompt-count",
        help="Rows of the source this job owns; checked against the source's "
        "own length, which BUILDS it -- a dataset-backed source must be "
        "readable from here to declare a job over it. With --eval-set: the "
        "set's first N problems (default: all of them)",
    ),
    prompt_start: int = typer.Option(
        0,
        "--prompt-start",
        help="First source row this job owns; it serves rows [start, start + "
        "count). Written to the manifest only when positive. Miners and "
        "validators of a job with a start need a build that knows the field",
    ),
    renderer_id: str = typer.Option(..., "--renderer-id"),
    eos_token_id: int = typer.Option(..., "--eos-token-id"),
    slots_per_prompt: int = typer.Option(..., "--slots-per-prompt"),
    max_new_tokens: int = typer.Option(
        None,
        "--max-new-tokens",
        help="Omit to take the budget the template (or the catalog) gives this prompt source",
    ),
    cap: float = typer.Option(
        ..., "--cap", help="The task's share of the pool; also its pinned price"
    ),
    min_incentive_share: float = typer.Option(
        0.0,
        "--min-incentive-share",
        help="Minimum share of this task a hotkey needs to be paid; 0 pays every verified token",
    ),
    audit_q: float = typer.Option(
        1.0,
        "--audit-q",
        help="Sampled fraction of audits once a hotkey is out of probation; 1.0 (default) audits everything",
    ),
    audit_probation_submissions: int = typer.Option(
        100,
        "--audit-probation-submissions",
        help="Audited passes a new hotkey needs, with no confirmed failure, before sampling starts",
    ),
    audit_hold_seconds: int = typer.Option(
        4320,
        "--audit-hold-seconds",
        help="Hold before an unaudited (sampled and not drawn) submission is payable",
    ),
    audit_suspect_seconds: int = typer.Option(
        86400,
        "--audit-suspect-seconds",
        help="How long a hotkey with one confirmed failure is audited at 100%",
    ),
    audit_ban_after_failures: int = typer.Option(
        3,
        "--audit-ban-after-failures",
        help="Confirmed failures inside the ban window that ban the hotkey",
    ),
    audit_ban_window_seconds: int = typer.Option(
        604800,
        "--audit-ban-window-seconds",
        help="The window confirmed failures are counted in for a ban",
    ),
    audit_ban_seconds: int = typer.Option(
        604800,
        "--audit-ban-seconds",
        help="How long a ban lasts",
    ),
    min_new_tokens: int = typer.Option(
        2,
        "--min-new-tokens",
        help="Tokens a completion must reach, terminator included; 2 is the "
        "lowest a job may declare, because 1 would pay for a completion whose "
        "only token is the terminator",
    ),
    temperature: float = typer.Option(1.0, "--temperature"),
    top_p: float = typer.Option(1.0, "--top-p"),
    top_k: int = typer.Option(0, "--top-k"),
    min_p: float = typer.Option(0.0, "--min-p", help="With --draw: cut tokens under min-p times the most likely"),
    max_prompt_tokens: int = typer.Option(
        None, "--max-prompt-tokens", help="Long context: the job's longest prompt in tokens (miners size their "
        "engine to it); default the miners' 8,192-token allowance"),
    draw: str = typer.Option(
        None, "--draw",
        help="Eval jobs: 'gumbel_max' forces every sample with the job's public draw at its --temperature, "
        "--top-k, --top-p and --min-p, checked by the audit; omit for free sampling",
    ),
    draw_judge: str = typer.Option(
        None, "--draw-judge",
        help="With --draw: the judge's thresholds as JSON, some of floor_rate, grace, gap_tolerance, terminal_gap, "
        "edge_margin (the others at their defaults), e.g. '{\"floor_rate\": 0.95}'",
    ),
    n: int = typer.Option(1, "--n", help="Completions per submitted slot"),
    grader_id: str = typer.Option(
        None, "--grader-id", help="Rejection sampling: what decides membership"
    ),
    threshold: float = typer.Option(None, "--threshold"),
    prompt_order: str = typer.Option("free", "--prompt-order"),
    deadline_round: int = typer.Option(None, "--deadline-round"),
    start: float = typer.Option(None, "--start"),
    decay: float = typer.Option(None, "--decay"),
    verification: str = typer.Option(
        None,
        "--verification",
        help=(
            "Pin how rollouts are verified: 'resident' holds the model on the "
            "card, 'streamed' walks it one layer at a time. Omit to let each "
            "validator derive it from its own card."
        ),
    ),
    episode_file: str = typer.Option(
        None,
        "--episode-file",
        help="An agentic job: a JSON file holding the manifest's `episode` object "
        "(spec section 6). Its prompt source is reliquary_agentic_swe_v1",
    ),
    harness: str = typer.Option(
        None,
        "--harness",
        help="The reliquary-harness spec the job's signed episodes play, as id@version (e.g. "
        "mini-swe@2), pinned at the digest this install serves. Omit for the compatibility "
        "harness bash-vf-b2e4e81@1. A harness with surface variants is an RL lease's only",
    ),
    settlement: str = typer.Option(
        "period-ema-v1",
        "--settlement",
        help="How the task is paid. Only period-ema-v1 (its own 72-minute drand "
        "periods, design 2026-10-03): the window settlement was removed for corpus tasks",
    ),
    fleet_knows_period_settlement: bool = typer.Option(
        False,
        "--fleet-knows-period-settlement",
        hidden=True,
        help="Accepted and ignored: every validator now settles period-ema-v1.",
    ),
    max_price_alpha_per_mtoken: float = typer.Option(
        None,
        "--max-price-alpha-per-mtoken",
        help="The order's price ceiling, named now: the most a period pays per million verified tokens, in "
        "alpha. Required with --payout-rail collector, where no later write changes it.",
    ),
    max_price_input_alpha_per_mtoken: float = typer.Option(
        None,
        "--max-price-input-alpha-per-mtoken",
        help="With --max-price-alpha-per-mtoken (then the output price): the most a period pays per million "
        "prompt tokens, in alpha.",
    ),
    miner_emission_alpha_per_day: float = typer.Option(
        None,
        "--miner-emission-alpha-per-day",
        help="With --max-price-alpha-per-mtoken: miner alpha emitted per day, to convert the price to a pool "
        "share; omitted, use the subnet's finalized miner emission per block.",
    ),
    payout_rail: str = typer.Option(
        "native",
        "--payout-rail",
        help="How the order's miners are paid, chosen now and never changed: 'native' (the weights) or "
        "'collector' (the payer pays its obligations at J+2 from the collector's stake; the weights give it "
        "none). Collector needs --fleet-skips-collector-rail and --max-price-alpha-per-mtoken: its price "
        "ceiling, its pricing and the rate they were converted at never change either.",
    ),
    fleet_skips_collector_rail: bool = typer.Option(
        False,
        "--fleet-skips-collector-rail",
        help="With --payout-rail collector: confirms every validator with a permit runs a weight setter that "
        "gives collector-rail tasks no weight; one that does not would pay the order a second time.",
    ),
    fleet_knows_corpus_generation: bool = typer.Option(
        False,
        "--fleet-knows-corpus-generation",
        help=(
            "Required. Confirms that every validator already runs a binary "
            "that knows the 'corpus-generation' mechanism; one corpus entry "
            "makes the whole registry unreadable to any that does not, and "
            "those validators refuse to start."
        ),
    ),
) -> None:
    """Write the job manifest and the registry entry that pays for it."""
    from reliquary.eval.prompt_source import is_order_job_id

    if is_order_job_id(job_id) or is_order_job_id(task_id):
        # An order job is served only from its qualification record.
        typer.echo(f"error: {task_id or job_id!r} is an order id: only the admin service "
                   "declares order jobs (POST /admin/v1/jobs)", err=True)
        raise typer.Exit(code=2)
    if settlement != "period-ema-v1":
        typer.echo(f"error: --settlement {settlement!r} was removed: a corpus task is paid "
                   "only by period-ema-v1 (its own drand periods); omit --settlement",
                   err=True)
        raise typer.Exit(code=1)
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.infrastructure.task_registry_store import (
        RegistryConflict,
        create_task,
    )
    from reliquary.shared.task_registry import (
        RegistryError,
        require_fleet_knows_corpus_generation,
    )

    overrides = {
        k: v for k, v in (("start", start), ("decay", decay)) if v is not None
    }
    contract_environment = seed = episode = None
    try:
        if (prompt_source is None) == (eval_set is None):
            raise ValueError("give exactly one of --prompt-source and --eval-set")
        if episode_file is not None:
            import json

            with open(episode_file, encoding="utf-8") as handle:
                episode = json.load(handle)
        if harness is not None:
            episode = with_job_harness(episode, harness)
        if eval_set is not None:
            from reliquary.eval.episode_jobs import eval_job_source

            prompt_source, prompt_count, contract_environment, seed = eval_job_source(
                job_id=job_id, eval_set=eval_set, prompt_count=prompt_count,
                prompt_start=prompt_start, renderer_id=renderer_id, audit_q=audit_q,
                grader_id=grader_id, threshold=threshold, from_profile=from_profile,
                episode=episode, model=model, revision=model_revision, max_prompt_tokens=max_prompt_tokens)
        elif prompt_count is None:
            raise ValueError("--prompt-count is required with --prompt-source")
    except (OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        manifest, entry = prepare_corpus_job(
            job_id=job_id, task_id=task_id, model=model, model_revision=model_revision,
            model_architecture=model_architecture, checkpoint_sha256=checkpoint_sha256,
            from_profile=from_profile, prompt_encoding=prompt_encoding,
            prompt_source=prompt_source, prompt_count=prompt_count, prompt_start=prompt_start,
            renderer_id=renderer_id, eos_token_id=eos_token_id,
            slots_per_prompt=slots_per_prompt, max_new_tokens=max_new_tokens, cap=cap,
            min_incentive_share=min_incentive_share,
            audit_params={
                "audit_q": audit_q,
                "audit_probation_submissions": audit_probation_submissions,
                "audit_hold_seconds": audit_hold_seconds,
                "audit_suspect_seconds": audit_suspect_seconds,
                "audit_ban_after_failures": audit_ban_after_failures,
                "audit_ban_window_seconds": audit_ban_window_seconds,
                "audit_ban_seconds": audit_ban_seconds,
            },
            min_new_tokens=min_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
            n=n, grader_id=grader_id, threshold=threshold, prompt_order=prompt_order,
            deadline_round=deadline_round, overrides=overrides, verification=verification,
            contract_environment=contract_environment, seed=seed, episode=episode, draw=draw,
            judge=json.loads(draw_judge) if draw_judge is not None else None, min_p=min_p,
            max_prompt_tokens=max_prompt_tokens,
        )
    except (RegistryError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    del fleet_knows_period_settlement  # every validator settles period-ema-v1 now
    if payout_rail not in ("native", "collector"):
        typer.echo(f"error: --payout-rail is 'native' or 'collector', got {payout_rail!r}", err=True)
        raise typer.Exit(code=2)
    if max_price_alpha_per_mtoken is not None:
        from dataclasses import replace as _priced

        try:
            token_price, _ = _token_price(max_price_alpha_per_mtoken, miner_emission_alpha_per_day,
                                          input_alpha_per_mtoken=max_price_input_alpha_per_mtoken)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        entry = _priced(entry, params={**entry.params, **token_price})
    elif max_price_input_alpha_per_mtoken is not None or miner_emission_alpha_per_day is not None:
        typer.echo("error: --max-price-input-alpha-per-mtoken and --miner-emission-alpha-per-day go with "
                   "--max-price-alpha-per-mtoken", err=True)
        raise typer.Exit(code=1)
    if payout_rail == "collector":
        from dataclasses import replace as _replace

        from reliquary.shared.task_registry import (
            PAYOUT_RAIL_COLLECTOR,
            PAYOUT_RAIL_FROM_PARAM,
            PAYOUT_RAIL_PARAM,
            require_collector_order_names_its_price,
            require_fleet_knows_payout_rail,
        )
        from reliquary.validator import corpus_periods as _cp

        # The rail starts with the task: every period it will ever work in is the collector's to pay.
        entry = _replace(entry, params={**entry.params, PAYOUT_RAIL_PARAM: PAYOUT_RAIL_COLLECTOR,
                                        PAYOUT_RAIL_FROM_PARAM: _cp.period_of(_time.time())})
        try:
            # What the order pays under is named now: no later write adds or changes it.
            require_collector_order_names_its_price(entry)
        except RegistryError as exc:
            typer.echo(f"error: {exc} Pass --max-price-alpha-per-mtoken.", err=True)
            raise typer.Exit(code=1) from exc
        try:
            require_fleet_knows_payout_rail(entry, acknowledged=fleet_skips_collector_rail)
        except RegistryError as exc:
            typer.echo(f"error: {exc} Pass --fleet-skips-collector-rail.", err=True)
            raise typer.Exit(code=1) from exc

    # Before either write, so a refusal leaves nothing behind. The guard is in
    # `task_registry` and does not know this CLI, so the flag is named here.
    try:
        require_fleet_knows_corpus_generation(
            entry, acknowledged=fleet_knows_corpus_generation
        )
    except RegistryError as exc:
        typer.echo(
            f"error: {exc} Pass --fleet-knows-corpus-generation.", err=True
        )
        raise typer.Exit(code=1) from exc

    try:
        asyncio.run(job_store.write_job(manifest, None))
    except job_store.CorpusStoreConflict as exc:
        # Replacing a live job's manifest would change the work under miners
        # already holding slots against it.
        typer.echo(
            f"error: job {job_id!r} already has a manifest; pick another job id",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # The registry write goes last because it is the one that can lose a race
    # or break the sum rule.
    try:
        asyncio.run(create_task(entry))
    except (RegistryError, RegistryConflict) as exc:
        # These two refuse INSTEAD of putting: a rule rejected the entry, or
        # every attempt lost its compare-and-swap. Nothing landed, so the
        # manifest is a job nobody pays for and is safe to take back.
        try:
            asyncio.run(job_store.delete_job(job_id))
        except Exception:
            typer.echo(
                f"error: the task was not declared AND its manifest could not "
                f"be removed; delete job {job_id!r} by hand before retrying",
                err=True,
            )
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        # Transport, timeout, anything else: the put MAY have landed. Deleting
        # the manifest now is the worst outcome available -- a declared task
        # holding a cap share and refusing every submission it is paid for --
        # so leave it and make the operator look.
        typer.echo(f"error: {exc}", err=True)
        typer.echo(
            f"error: the registry write for job {job_id!r} did not confirm, so "
            f"its manifest is LEFT IN PLACE. Run `reliquary jobs list` to see "
            f"whether the task landed before retrying.",
            err=True,
        )
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"declared job {job_id} as task {entry.task_id} on {prompt_source} "
        + (f"rows [{prompt_start}, {prompt_start + prompt_count}) " if prompt_start else "")
        + f"with cap {cap} pinned as its price"
        + (f", verified {entry.verification}" if entry.verification else "")
    )


@jobs_app.command("list")
def jobs_list() -> None:
    """Every job with a manifest, and the task that declares it, if any."""
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.infrastructure.task_registry_store import read_registry

    entries, _ = asyncio.run(read_registry(strict=False))
    declared = {
        entry.job_id: entry
        for _, entry in sorted(entries.items(), reverse=True)
        if entry.job_id
    }
    stored = asyncio.run(job_store.list_jobs())
    for job_id in stored:
        entry = declared.get(job_id)
        if entry is None:
            # An orphan is what a failed rollback leaves; it must be visible.
            typer.echo(f"{job_id:24s} no task entry")
        else:
            typer.echo(
                f"{job_id:24s} {entry.status:8s} task={entry.task_id} "
                f"cap={entry.params['cap']:.3f}"
            )
    from reliquary.eval.prompt_source import is_tinker_job_id

    for job_id, entry in sorted(declared.items()):
        if job_id not in stored and is_tinker_job_id(job_id):
            typer.echo(f"{job_id:24s} declared by {entry.task_id}, served by its Tinker market")
        elif job_id not in stored:
            # The mirror image: a task that would refuse its first submission.
            typer.echo(f"{job_id:24s} declared by {entry.task_id}, NO MANIFEST")


def _job_grader(job):
    """The grader `--apply-filter` scores every completion with (`job_grader`),
    refused as a bad parameter rather than graded wrongly."""
    from reliquary.corpus.export import job_grader

    try:
        return job_grader(job)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


# The tokenizer and chat template files of a checkpoint: what the turn
# renderer loads, never the weights.
_TOKENIZER_PATTERNS = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]


def _episode_tokenizer_dir(job) -> str:
    """The job's pinned checkpoint, tokenizer files only."""
    from huggingface_hub import snapshot_download

    return snapshot_download(job.checkpoint_repo, revision=job.checkpoint_revision,
                             allow_patterns=_TOKENIZER_PATTERNS)


async def _quarantined_grade_executors() -> list[str]:
    """The grade executors the registry says are quarantined: what one of them
    decided alone is held until a regrade replaces it."""
    from reliquary.infrastructure import corpus_executor_store as executor_store

    return sorted(str(d.get("executor_id")) for d in await executor_store.list_executors()
                  if executor_store.scope_of(d) == "grade" and d.get("status") == "quarantined")


@jobs_app.command("export")
def jobs_export(
    job_id: str = typer.Argument(...),
    out: str = typer.Option(..., "--out"),
    apply_filter: bool = typer.Option(False, "--apply-filter"),
    only_accepted: bool = typer.Option(False, "--only-accepted"),
    sft: bool = typer.Option(
        False, "--sft",
        help="An episode job: keep the certified successes (graded_success and "
             "replay_certified), the SFT set"),
    allow_incomplete: bool = typer.Option(
        False, "--allow-incomplete",
        help="An episode job: export before the job is drained (the counts file says so)"),
    dedupe: bool = typer.Option(
        False, "--dedupe",
        help="Write a completion once (same token ids), the first copy"),
    dedupe_against: list[str] = typer.Option(
        None, "--dedupe-against",
        help="Repeatable. Leave out a completion already in a passing submission of this "
             "job (a v1 on the same prompts); implies --dedupe"),
) -> None:
    """Write the verified completions of a job as JSON lines.

    An episode job writes one row per replay-certified trajectory (messages
    rebuilt from the proven tokens, tokens, assistant mask, grade); `--sft`
    keeps the successes. It refuses a job not yet drained unless
    `--allow-incomplete`, and always writes `{out}.counts.json`: drained, what
    was exported and what was left out (ungraded, held, voided, uncertified,
    unparseable...), when, and the quarantined executors it held.

    A single-turn job writes only finished completions (EOS last and, in a
    thinking render, one `</think>`); `--apply-filter` grades the answer after
    `</think>` and annotates every row, keeping the wrong ones unless
    `--only-accepted`. Its counts (left-out completions by reason) go to stderr
    and `{out}.counts.json` too.

    Written to a temporary file beside `--out` and swapped in with
    `os.replace` only once the export completes, so a mid-stream failure (the
    record store, the grader) never leaves a truncated, valid-looking dataset
    in its place -- and any pre-existing `--out` is untouched until then.
    """
    import json

    from reliquary.corpus.export import export_rows
    from reliquary.infrastructure import corpus_job_store as job_store
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore

    async def _run() -> int:
        job, _ = await job_store.read_job(job_id)
        if job is None:
            raise typer.BadParameter(f"no job {job_id!r}")
        episode = job.episode is not None
        if episode and (apply_filter or only_accepted):
            raise typer.BadParameter("an episode job is filtered by its grades: use --sft")
        if episode and (dedupe or dedupe_against):
            raise typer.BadParameter("an episode job is not deduplicated by completion")
        if job_id in (dedupe_against or ()):
            raise typer.BadParameter("a job cannot be deduplicated against itself")
        if sft and not episode:
            raise typer.BadParameter("--sft is for episode jobs; use --apply-filter")
        if episode:
            from reliquary.corpus.delivery import episode_rows
            from reliquary.environment import agentic_swe
            from reliquary.validator import corpus_job_status

            drained = bool((await corpus_job_status.stored_job_counts(
                BucketRecordStore(), job_id))["drained"])
            if not drained and not allow_incomplete:
                raise typer.BadParameter(
                    f"job {job_id!r} is not drained: grades, regrades and voids may still "
                    "change; pass --allow-incomplete to export what is final so far")
            quarantined = await _quarantined_grade_executors()

            codec = None
            if job.episode.is_suite:
                # Replayed here, with the job's checkpoint tokenizer and the
                # environment this host has installed (refused if not the pin).
                from reliquary.corpus.suite_episode import TokenizerCodec, job_suite_source
                from reliquary.shared.modeling import load_tokenizer

                renderer = None
                try:
                    # An eval job's rows through its set (read from the eval
                    # store), at the set's split.
                    source = await asyncio.to_thread(job_suite_source, job)
                except ValueError as exc:
                    raise typer.BadParameter(str(exc)) from exc
                codec = TokenizerCodec(await asyncio.to_thread(
                    load_tokenizer, await asyncio.to_thread(_episode_tokenizer_dir, job)))
            else:
                from reliquary.corpus.job import is_signed_sandbox

                signed_job = is_signed_sandbox(job)
                tokenizer_dir = await asyncio.to_thread(_episode_tokenizer_dir, job)
                # A replay job renders with the loader's default tools, as it always did; a signed
                # one with its tools, in its harness.
                renderer = await asyncio.to_thread(
                    *((agentic_swe.job_turn_renderer, job, tokenizer_dir) if signed_job
                      else (agentic_swe.load_turn_renderer, tokenizer_dir)))
                if signed_job:
                    try:
                        # A signed eval job's rows through its set, checked against
                        # the bridged env.
                        source = await asyncio.to_thread(agentic_swe.job_signed_source, job)
                    except ValueError as exc:
                        raise typer.BadParameter(str(exc)) from exc
                else:
                    source = await asyncio.to_thread(agentic_swe.load_swe_source,
                                                     job.episode.env.num_images)
            counts: dict = {}
            rows = episode_rows(job=job, records=BucketRecordStore(), renderer=renderer,
                                source=source, counts=counts, sft_only=sft,
                                quarantined=quarantined, codec=codec)
        else:
            from reliquary.corpus.delivery import SingleTurnExportRecords

            records = SingleTurnExportRecords(BucketRecordStore())
            grade = _job_grader(job) if apply_filter else None
            counts = {}
            seen = None
            if dedupe or dedupe_against:
                from reliquary.corpus.export import job_fingerprints

                for other in dedupe_against or ():
                    if (await job_store.read_job(other))[0] is None:
                        raise typer.BadParameter(f"no job {other!r} to dedupe against")
                seen = await job_fingerprints(records, list(dedupe_against or ()))
            rows = export_rows(job=job, records=records, grade=grade, counts=counts,
                               seen=seen)
        temporary = f"{out}.{os.getpid()}.tmp"
        written = 0
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                async for row in rows:
                    if episode:
                        row = {**row, "messages": json.loads(row["messages"]),
                               "turns": json.loads(row["turns"]),
                               **({"tools": json.loads(row["tools"])} if "tools" in row else {})}
                    elif only_accepted and not row.get("accepted", True):
                        continue
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
            os.replace(temporary, out)
            if episode:
                sidecar = {
                    "job_id": job_id, "drained": drained, "sft_only": sft,
                    "exported": counts.get("rows", 0),
                    **{k: counts.get(k, 0) for k in ("ungraded", "held", "voided",
                                                     "uncertified", "unparseable")},
                    "counts": counts, "exported_at": _time.time(),
                    "quarantined_executors": list(quarantined),
                }
                side_temporary = f"{out}.counts.json.{os.getpid()}.tmp"
                with open(side_temporary, "w", encoding="utf-8") as handle:
                    json.dump(sidecar, handle, sort_keys=True, indent=1)
                os.replace(side_temporary, f"{out}.counts.json")
                typer.echo(json.dumps(counts, sort_keys=True), err=True)
            else:
                sidecar = {"job_id": job_id, "filter_applied": apply_filter,
                           "only_accepted": only_accepted, "exported": written,
                           "dedupe_against": sorted(dedupe_against or ())
                           if (dedupe or dedupe_against) else None,
                           "counts": counts, "exported_at": _time.time()}
                side_temporary = f"{out}.counts.json.{os.getpid()}.tmp"
                with open(side_temporary, "w", encoding="utf-8") as handle:
                    json.dump(sidecar, handle, sort_keys=True, indent=1)
                os.replace(side_temporary, f"{out}.counts.json")
                typer.echo(json.dumps(counts, sort_keys=True), err=True)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return written

    typer.echo(f"{asyncio.run(_run())} rows written to {out}")


@jobs_app.command("status")
def jobs_status(job_id: str = typer.Argument(...)) -> None:
    """How far a job is from drained: accepted, audited and settled counts.

    Read-only. The stop procedure waits for `drained: yes` before
    `jobs cancel`: retiring the task is a boot gate, so anything not yet
    audited or settled when the corpus validator stops is never paid.
    """
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.validator.corpus_job_status import stored_job_counts

    counts = asyncio.run(stored_job_counts(BucketRecordStore(), job_id))
    pending_window, last_window = counts["pending_window"], counts["last_window"]
    typer.echo(
        f"{job_id}: submissions={counts['submissions']} verdicts={counts['verdicts']} "
        f"unaudited={counts['unaudited']} settled={counts['settled']} "
        f"unsettled={counts['unsettled']} "
        f"pending_records={counts['pending_records']} "
        f"pending={'none' if pending_window is None else pending_window} "
        f"last_window={'none' if last_window is None else last_window}"
    )
    drained = counts["drained"]
    typer.echo(f"drained: {'yes' if drained else 'no'}")


@jobs_app.command("miner-reset")
def jobs_miner_reset(
    job_id: str = typer.Option(..., "--job-id"),
    hotkeys: list[str] = typer.Option(None, "--hotkey", help="Repeatable"),
    all_hotkeys: bool = typer.Option(False, "--all", help="Every hotkey in the job's miners.json"),
) -> None:
    """Clear hotkeys' suspect, ban and confirmed failures in the job's miners.json.

    For a validator-side systematic failure (wrong card or kernel band, wrong
    checkpoint) that failed honest miners. Only the state is reset: verdicts
    are write-once, so records already failed or voided `banned` stay unpaid.
    """
    from dataclasses import replace

    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.validator.corpus_miner_states import MinerStates

    if bool(hotkeys) == all_hotkeys:
        typer.echo("error: name hotkeys with --hotkey, or pass --all (not both)", err=True)
        raise typer.Exit(code=1)
    states = MinerStates(BucketRecordStore(), job_id)

    def clear(m):
        return replace(m, suspect_until=None, banned_until=None, confirmed_failures=[])

    async def _run() -> list[str]:
        stored = await states.hotkeys()
        unknown = sorted(set(hotkeys or ()) - set(stored))
        if unknown:
            # A typo must not read as a reset of a hotkey that was never caught.
            raise typer.BadParameter(f"no miner state for {', '.join(unknown)} in job {job_id!r}")
        targets = stored if all_hotkeys else sorted(set(hotkeys))
        if targets:
            await states.update_many({hotkey: clear for hotkey in targets})
        return targets

    try:
        targets = asyncio.run(_run())
    except typer.BadParameter as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"reset {len(targets)} hotkey(s) in job {job_id}: {', '.join(targets) or '-'}")
    typer.echo(
        "suspect, ban and confirmed failures cleared; audited_passed is kept, so a "
        "hotkey a failure reset to 0 goes through probation again (audited in full, "
        "paid normally). Verdicts already written stay: records failed or voided "
        "'banned' stay unpaid."
    )


@jobs_app.command("fingerprint")
def jobs_fingerprint(
    checkpoint: str = typer.Argument(..., help="HF repo id or local directory"),
    revision: str = typer.Option("", "--revision", help="HF revision (repo ids only)"),
) -> None:
    """Print the value `jobs create --checkpoint-sha256` expects for a checkpoint."""
    from pathlib import Path

    from reliquary.corpus.encoding import checkpoint_fingerprint

    directory = Path(checkpoint)
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(checkpoint, revision=revision or None,
                                           allow_patterns=["*.safetensors"]))
    typer.echo(checkpoint_fingerprint(directory))


@jobs_app.command("cancel")
def jobs_cancel(
    job_id: str = typer.Option(..., "--job-id"),
    retired_at: int = typer.Option(..., "--retired-at", help="drand round"),
) -> None:
    """Retire the task entry. It is a BOOT gate, not a stop.

    `resolve_task_config` refuses a retired entry at startup and `admit()`
    never reads `status`, so a validator already serving this job keeps
    admitting submissions until it restarts. The manifest stays either way:
    settlement still reads it.
    """
    from reliquary.infrastructure.task_registry_store import (
        read_registry,
        retire_task_entry,
    )

    entries, _ = asyncio.run(read_registry(strict=False))
    named = [entry for entry in entries.values() if entry.job_id == job_id]
    if not named:
        typer.echo(
            f"error: no task in the registry names job {job_id!r}", err=True
        )
        raise typer.Exit(code=1)
    for entry in named:
        asyncio.run(retire_task_entry(entry.task_id, retired_at))
    typer.echo(
        f"retired "
        + ", ".join(sorted(entry.task_id for entry in named))
        + f" for job {job_id}. This stops validators that START from now on; "
        "one already running keeps admitting submissions until it restarts. "
        "The manifest stays for settlement."
    )


admin_app = typer.Typer(name="admin", help="The subnet admin service the platform calls")
app.add_typer(admin_app)


def build_admin_app_from_environment():
    """The admin app as `admin serve` runs it, configured from the environment.

    ``RELIQUARY_ADMIN_SECRET``, ``RELIQUARY_ADMIN_POOL_MAX`` and
    ``RELIQUARY_ADMIN_MODELS`` (a JSON file of qualified models) are required;
    ``RELIQUARY_ADMIN_TASK_PREFIX`` (default ``order-``) bounds the task and job
    ids the platform may touch; deliveries and evaluation grading need
    ``RELIQUARY_PLATFORM_BUCKET`` and its scoped ``RELIQUARY_PLATFORM_R2_*``
    credentials. Subnet-run deliveries may instead use the origin and secret in
    ``RELIQUARY_PLATFORM_DELIVERY_URL`` and ``RELIQUARY_PLATFORM_DELIVERY_SECRET``.
    Delivery is off without either sink. Eval sets' grading files are read
    from the subnet bucket (``R2_*``). ``RELIQUARY_ADMIN_SANDBOX_MACHINE_PREFIX`` lets the
    platform register, drain and read the sandbox machines named with it (its rented gateways).
    """
    import json

    from reliquary.admin.service import create_admin_app

    secret = os.getenv("RELIQUARY_ADMIN_SECRET", "")
    if len(secret) < 32:
        raise ValueError("RELIQUARY_ADMIN_SECRET must be set, at least 32 characters")
    pool = os.getenv("RELIQUARY_ADMIN_POOL_MAX", "").strip()
    if not pool:
        raise ValueError("RELIQUARY_ADMIN_POOL_MAX must be set: the corpus caps' total budget")
    models_path = os.getenv("RELIQUARY_ADMIN_MODELS", "").strip()
    if not models_path:
        raise ValueError("RELIQUARY_ADMIN_MODELS must name the qualified models JSON file")
    with open(models_path, encoding="utf-8") as handle:
        models = json.load(handle)
    deliveries = None
    if (os.getenv("RELIQUARY_PLATFORM_DELIVERY_URL", "").strip()
            or os.getenv("RELIQUARY_PLATFORM_DELIVERY_SECRET", "")):
        from reliquary.corpus.delivery import HTTPDeliverySink, R2DeliverySink, SplitDeliverySink

        deliveries = HTTPDeliverySink.from_environment()
        if os.getenv("RELIQUARY_PLATFORM_BUCKET", "").strip():
            # Evaluation files go to the platform bucket, the rest over HTTP.
            deliveries = SplitDeliverySink(http=deliveries, bucket=R2DeliverySink.from_environment())
    elif os.getenv("RELIQUARY_PLATFORM_BUCKET", "").strip():
        from reliquary.corpus.delivery import R2DeliverySink

        deliveries = R2DeliverySink.from_environment()
    prefix = os.getenv("RELIQUARY_ADMIN_TASK_PREFIX", "order-")
    return create_admin_app(secret=secret.encode(), pool_max=float(pool), models=models,
                            deliveries=deliveries, task_prefix=prefix,
                            work_dir=os.getenv("RELIQUARY_ADMIN_WORK_DIR") or None,
                            sandbox_machine_prefix=os.getenv(
                                "RELIQUARY_ADMIN_SANDBOX_MACHINE_PREFIX", "").strip() or None)


@admin_app.command("serve")
def admin_serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8790, "--port"),
    log_level: str = typer.Option("INFO", help="Log level"),
) -> None:
    """Serve the signed admin routes: jobs, caps, retirement, executors, deliveries."""
    import uvicorn

    setup_logging(log_level)
    try:
        admin = build_admin_app_from_environment()
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    uvicorn.run(admin, host=host, port=port, log_level=log_level.lower())


rl_app = typer.Typer(name="rl", help="The RL front and its tasks")
app.add_typer(rl_app)


@rl_app.command("supervise")
def rl_supervise(
    map_path: Path = typer.Option(..., "--map", help="The task map file the front reads (written atomically)"),
    ports: str = typer.Option("9100-9199", "--ports", help="Loopback ports for the controllers, LOW-HIGH"),
    state_dir: Path = typer.Option(..., "--state-dir", help="Each controller's log and state directory"),
    network: str = typer.Option("finney", help="Bittensor network"),
    netuid: int = typer.Option(81, help="Subnet UID"),
    wallet_name: str = typer.Option("default", help="Wallet name"),
    hotkey: str = typer.Option("default", help="Hotkey name"),
    wallet_path: str = typer.Option(os.getenv("BT_WALLET_PATH", ""), help="Optional wallet base path"),
    log_level: str = typer.Option("INFO", help="Log level"),
):
    """Run one async RL controller per training task of the registry and keep the front's map file current."""
    import time

    from reliquary.customer_env import registry_watch
    from reliquary.rl_orders.lora_delivery import entry_retired_time
    from reliquary.rl_orders.pod_delivery import PodDeliveries
    from reliquary.shared.log_levels import unmute_reliquary_loggers
    from reliquary.validator import rl_supervisor as sup

    setup_logging(log_level)
    import bittensor  # noqa: F401 - loaded now, not at the first tick: its import mutes our loggers

    unmute_reliquary_loggers()
    _raise_open_file_limit()            # the markets it starts inherit it
    low, _, high = ports.partition("-")
    try:
        port_range = range(int(low), int(high or low) + 1)
    except ValueError as exc:
        raise typer.BadParameter("--ports must be LOW-HIGH") from exc
    command = ["reliquary", "validate", "--network", network, "--netuid", str(netuid),
               "--wallet-name", wallet_name, "--hotkey", hotkey]
    if wallet_path:
        command += ["--wallet-path", wallet_path]
    try:
        lock = sup.lock_state_dir(state_dir)
    except sup.StateLocked as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    watch = registry_watch.from_environment(state_dir, network)
    child_env = {**os.environ, **(watch.child_env() if watch is not None else {})}
    supervisor = sup.Supervisor(
        sup.read_registry_entries, sup.subprocess_spawn(command, state_dir, child_env), ports=port_range,
        map_path=map_path, final_of=sup.admin_final, default_task=os.getenv(sup.DEFAULT_TASK_ENV),
        order_path=state_dir / "task-order.json", final_path=state_dir / "final-bills.json",
        retired_time=entry_retired_time, deliveries=PodDeliveries(), registry_watch=watch,
        base_market_of=sup.base_market_from_env(os.environ), standing_bases=sup.standing_bases_from_env(os.environ))
    try:
        while True:
            supervisor.tick()
            time.sleep(sup.TICK_S)
    finally:
        lock.close()


@rl_app.command("lora-loops")
def rl_lora_loops(
    state_dir: Path = typer.Option(Path("/var/lib/reliquary/lora-loops"), "--state-dir",
                                   help="Each managed loop's spec, cookbook log and output"),
    limit: int = typer.Option(4, "--limit", help="How many loops run at once"),
    log_level: str = typer.Option("INFO", help="Log level"),
):
    """Run one loop per managed LoRA RL order (``GET /admin/v1/training/lora``) and publish their status.

    Reads ``RELIQUARY_ADMIN_URL`` (default http://127.0.0.1:8790), ``RELIQUARY_ADMIN_SECRET`` and
    ``RELIQUARY_LORA_LOOP_KEY_SECRET`` (the markets' own; unset or short: no loop starts, managed orders are
    refused). See docs/runbooks/lora-loops.md."""
    import time

    from reliquary.constants import GRADER_SOCKET_PATH
    from reliquary.eval.operator import AdminClient
    from reliquary.lora_rl import keys
    from reliquary.lora_rl import supervisor as lsup
    from reliquary.lora_rl.status import public_bucket_io
    from reliquary.validator.rl_supervisor import StateLocked, lock_state_dir

    setup_logging(log_level)
    # bittensor's logging leaves basicConfig a no-op: the loops' own lines get their own handler (a loop's exits).
    loops_logger = logging.getLogger("reliquary.lora_rl")
    if not loops_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s",
                                               "%Y-%m-%d %H:%M:%S"))
        loops_logger.addHandler(handler)
        loops_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        loops_logger.propagate = False
    admin_url = os.getenv("RELIQUARY_ADMIN_URL", "http://127.0.0.1:8790")
    admin_secret = os.getenv("RELIQUARY_ADMIN_SECRET", "")
    if not admin_secret:
        typer.echo("error: RELIQUARY_ADMIN_SECRET must be set: the admin service's secret", err=True)
        raise typer.Exit(code=1)
    try:
        secret = keys.loop_secret(os.environ)
    except ValueError as exc:
        logging.getLogger(__name__).error("%s", exc)
        secret = os.environ[keys.SECRET_ENV].encode()       # too short: the supervisor reports it unavailable
    try:
        lock = lock_state_dir(state_dir)
    except StateLocked as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    put, get = public_bucket_io()
    sandbox_refusal = lsup.sandbox_refusal(os.environ)
    if sandbox_refusal is not None:
        logging.getLogger(__name__).warning("lora loops: no agentic episodes on this host (%s)", sandbox_refusal)
    supervisor = lsup.LoraLoopSupervisor(
        AdminClient(admin_url, admin_secret.encode()), lsup.subprocess_spawn(state_dir, os.environ),
        state_dir=state_dir, secret=secret, admin_url=admin_url, admin_secret=admin_secret, put=put, get=get,
        gateway_ok=lsup.http_gateway_ok, grader_socket=Path(GRADER_SOCKET_PATH), limit=limit,
        sandbox=sandbox_refusal is None, sandbox_reason=sandbox_refusal,
        sessions_max=int(os.environ.get(lsup.LOOP_SESSIONS_MAX_ENV) or lsup.LOOP_SESSIONS_MAX))
    try:
        while True:
            supervisor.tick()
            time.sleep(lsup.TICK_S)
    finally:
        lock.close()


@rl_app.command("front")
def rl_front(
    port: int = typer.Option(VALIDATOR_HTTP_PORT, "--port", help="Public port the front serves"),
    host: str = typer.Option("0.0.0.0", "--host"),
    map_path: Path = typer.Option(..., "--map", help="The supervisor's task map file (JSON)"),
    allow_plain_trainer: bool = typer.Option(
        False, "--allow-plain-trainer",
        help="Proxy trainer paths over plain HTTP. By default they cross only over HTTPS: the TLS terminator's "
             "X-Forwarded-Proto, believed only from --forwarded-allow-ips",
    ),
    forwarded_allow_ips: str = typer.Option(
        "127.0.0.1", "--forwarded-allow-ips",
        help="Comma-separated addresses of the TLS terminator whose X-Forwarded-* headers are believed"),
    external_ip: str = typer.Option("", "--external-ip", help="Public IP to publish on-chain (serve_axon); empty skips"),
    external_port: int = typer.Option(0, "--external-port", help="Public port to advertise; --port when 0"),
    network: str = typer.Option("finney", help="Bittensor network"),
    netuid: int = typer.Option(81, help="Subnet UID"),
    wallet_name: str = typer.Option("default", help="Wallet name"),
    hotkey: str = typer.Option("default", help="Hotkey name"),
    wallet_path: str = typer.Option(os.getenv("BT_WALLET_PATH", ""), help="Optional wallet base path"),
    log_level: str = typer.Option("INFO", help="Log level"),
):
    """Serve the public port: route /rl/<task>/... to each RL task's controller and list them at /rl/tasks."""
    import asyncio

    import uvicorn

    from reliquary.validator.rl_front import behind_terminator, build_front_app

    setup_logging(log_level)
    _raise_open_file_limit()            # two sockets per call in flight: the miner's and the market's
    if external_ip:
        import bittensor as bt

        from reliquary.infrastructure.chain import close_subtensor
        from reliquary.validator.axon import serve_axon_on_chain

        wallet_kwargs = {"name": wallet_name, "hotkey": hotkey}
        if wallet_path:
            wallet_kwargs["path"] = wallet_path

        async def announce() -> None:
            subtensor = bt.AsyncSubtensor(network=network)
            await asyncio.wait_for(subtensor.initialize(), timeout=120.0)
            try:
                await serve_axon_on_chain(subtensor, wallet=bt.Wallet(**wallet_kwargs), netuid=netuid,
                                          ip=external_ip, port=external_port or port)
            finally:
                await close_subtensor(subtensor)

        asyncio.run(announce())
    front = behind_terminator(build_front_app(map_path, allow_plain_trainer=allow_plain_trainer),
                              [ip.strip() for ip in forwarded_allow_ips.split(",") if ip.strip()])
    uvicorn.run(front, host=host, port=port, log_level=log_level.lower(), proxy_headers=False)


registry_app = typer.Typer(name="registry", help="The env registry's signed snapshots on this host")
app.add_typer(registry_app)


@registry_app.command("sync")
def registry_sync(
    state_dir: Path = typer.Option(..., "--state-dir", help="Where registry-shadow.json and env-catalog.json go"),
    network: str = typer.Option("finney", help="Bittensor network (the block a snapshot activates at)"),
    every: float = typer.Option(600.0, "--every", help="Seconds between checks"),
    on_change: str = typer.Option("", "--on-change", help="Shell command run when env-catalog.json is written"),
    once: bool = typer.Option(False, "--once", help="Check once; exit 1 in serve mode when no catalog is ready"),
    packages: Path | None = typer.Option(
        None, "--packages",
        help="Serve mode: install the grader packages the snapshot pins here (else RELIQUARY_REGISTRY_PACKAGES_DIR)"),
    log_level: str = typer.Option("INFO", help="Log level"),
):
    """Keep this host's catalog file current from the registry snapshot in force.

    RELIQUARY_REGISTRY_SIGNER (required) and RELIQUARY_REGISTRY_MODE (shadow or serve) as for `rl supervise`.
    Services on the host read the catalog with RELIQUARY_ENV_CATALOG_FILE=<state-dir>/env-catalog.json."""
    from reliquary.customer_env import registry_watch

    setup_logging(log_level)
    state_dir.mkdir(parents=True, exist_ok=True)
    try:
        watch = registry_watch.from_environment(state_dir, network, every_s=every, packages_dir=packages)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if watch is None:
        typer.echo(f"error: {registry_watch.SIGNER_ENV} is not set", err=True)
        raise typer.Exit(code=2)

    def restart() -> None:
        subprocess.run(on_change, shell=True, check=True)

    ready = registry_watch.sync(watch, on_change=restart if on_change else None, once=once,
                                poll_s=min(30.0, every))
    if once and not ready:
        typer.echo(f"error: no registry catalog is in force yet ({watch.catalog_path} not written)", err=True)
        raise typer.Exit(code=1)


eval_app = typer.Typer(name="eval", help="Evaluation orders: frozen sets and the pod runner")
app.add_typer(eval_app)


@eval_app.command("build-set")
def eval_build_set(
    out: str = typer.Option(..., "--out", help="An empty directory for the three files"),
    preset: str | None = typer.Option(
        None, "--preset", "--env",
        help="A held-out preset (math, code, logic, instruction_following): the platform's sets"),
    source: str | None = typer.Option(
        None, "--source",
        help="A catalog environment, or verifiers:<taskset-id> for an installed taskset"),
    split: str | None = typer.Option(None, "--split", help="Catalog only; default train"),
    start: int = typer.Option(0, "--start", min=0, help="First row of the range"),
    count: int | None = typer.Option(
        None, "--count", min=1,
        help="Rows in the range (default: to the end); with --preset, the problems drawn"),
    sample: int | None = typer.Option(None, "--sample", min=1,
                                      help="Draw this many rows from the range (needs --seed)"),
    seed: int | None = typer.Option(None, "--seed"),
    taskset_args: str | None = typer.Option(
        None, "--taskset-args",
        help="Verifiers only: the taskset config as JSON (or @file), frozen into the set"),
    set_id: str | None = typer.Option(None, "--set-id"),
    protocol: str | None = typer.Option(
        None, "--protocol", help="Reviewed JSON file with data/license digests and disjointness evidence"),
    interaction: str = typer.Option("single_turn", "--interaction",
        help="single_turn, episode (telecom benchmark), or signed_episode (reviewed sandbox source)"),
    episode_config: str | None = typer.Option(None, "--episode-config",
        help="Reviewed episode source configuration JSON file; no secret command arguments"),
    bridge_file: str | None = typer.Option(None, "--bridge-file",
        help="A bridged eval env's source (reliquary-terminal, reliquary-deepswe, "
             "reliquary-swebench-pro, reliquary-nl2repo, reliquary-terminal-bench): JSON {options, "
             "image_lock_sha256}, as its gateway serves it"),
    exclude_file: str | None = typer.Option(
        None, "--exclude-file",
        help="Episode and SWE sets: a JSON object {instance id: reason}; those rows leave "
        "the range before it is sampled, and the card lists them"),
    count_tokens: str | None = typer.Option(None, "--count-tokens",
        help="Verifiers only: a tokenizer (e.g. Qwen/Qwen3-8B); each problem's chat-templated "
             "prompt length goes on the card as prompt_tokens"),
) -> None:
    """Freeze problems into a set: prompts.jsonl, grading.jsonl, set.json.

    Either a held-out --preset (COUNT problems drawn with SEED), or any --source
    over [START, START+COUNT), whole or --sample'd. Overlap with training is
    written on the card, never refused."""
    import json
    from pathlib import Path

    from reliquary.eval import sets

    try:
        reviewed = json.loads(Path(protocol).read_text()) if protocol else None
        if reviewed is not None and not isinstance(reviewed, dict):
            raise ValueError("--protocol must hold a JSON object")
        if (preset is None) == (source is None):
            raise ValueError("give exactly one of --preset and --source")
        if count_tokens and (preset is not None or interaction != "single_turn"):
            raise ValueError("--count-tokens is for a single-turn --source")
        if interaction != "single_turn":
            if preset is not None or source is None or count is None or seed is None \
                    or sample is not None or start or split or taskset_args or exclude_file:
                raise ValueError("an episode takes --source, --count and --seed with reviewed source configuration")
            config = json.loads(Path(episode_config).read_text()) if episode_config else None
            if config is not None and not isinstance(config, dict):
                raise ValueError("--episode-config must hold a JSON object")
            card = sets.build_episode_set(source, out=out, interaction=interaction, count=count,
                seed=seed, episode_config=config, set_id=set_id, protocol=reviewed)
        elif episode_config is not None:
            raise ValueError("--episode-config requires an episode interaction")
        elif bridge_file is not None and preset is not None:
            raise ValueError("--bridge-file goes with --source")
        elif preset is not None:
            if count is None or seed is None or sample is not None or start or split \
                    or taskset_args or exclude_file:
                raise ValueError("a --preset takes --count and --seed only")
            card = sets.build_set(preset, count=count, seed=seed, out=out, set_id=set_id,
                                  open_environment=sets.open_source, protocol=reviewed)
        else:
            if taskset_args and taskset_args.startswith("@"):
                taskset_args = Path(taskset_args[1:]).read_text()
            args = json.loads(taskset_args) if taskset_args else None
            if args is not None and not isinstance(args, dict):
                raise ValueError("--taskset-args must be a JSON object")
            bridge = json.loads(Path(bridge_file).read_text()) if bridge_file else None
            if bridge is not None and not isinstance(bridge, dict):
                raise ValueError("--bridge-file must hold a JSON object")
            exclude = None
            if exclude_file:
                exclude = json.loads(Path(exclude_file).read_text(encoding="utf-8"))
                if not isinstance(exclude, dict):
                    raise ValueError("--exclude-file must hold a JSON object {instance id: reason}")
            card = sets.build_source_set(source, out=out, split=split, start=start,
                                         count=count, sample=sample, seed=seed,
                                         set_id=set_id, taskset_args=args, bridge=bridge,
                                         exclude=exclude,
                                         open_environment=sets.open_source, protocol=reviewed,
                                         count_tokens=count_tokens)
    except (ValueError, OSError, KeyError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    keys = ("set_id", "env", "source", "split", "count", "index_range", "prompts_sha256",
            "grading_sha256", "disjointness", "taskset", "needs_runtime", "protocol", "protocol_sha256",
            "license_note")
    public = {k: card[k] for k in keys if k in card}
    if "prompt_tokens" in card:
        public["prompt_tokens"] = {k: v for k, v in card["prompt_tokens"].items() if k != "per_problem"}
    if card.get("protocol") and card.get("taskset"):
        from reliquary.eval.protocol import public_taskset
        public["taskset"] = public_taskset(card["taskset"])
    typer.echo(json.dumps(public, indent=1))


def _admin_client(admin_url: str):
    from reliquary.eval.operator import AdminClient

    secret = os.getenv("RELIQUARY_ADMIN_SECRET", "")
    if len(secret) < 32:
        raise ValueError("RELIQUARY_ADMIN_SECRET must be set: the admin service's secret")
    return AdminClient(admin_url, secret.encode())


_ADMIN_URL = typer.Option("http://127.0.0.1:8790", "--admin-url",
                          help="The admin service (reliquary admin serve)")


@eval_app.command("create")
def eval_create(
    set_ids: list[str] = typer.Option(..., "--set", help="A published set; repeat for several"),
    model: str = typer.Option(..., "--model", help="repo@<40-hex commit>"),
    samples: int = typer.Option(..., "--samples", min=1, help="Completions per problem"),
    max_new_tokens: int = typer.Option(..., "--max-new-tokens", min=1),
    thinking: bool = typer.Option(False, "--thinking/--no-thinking"),
    temperature: float = typer.Option(..., "--temperature"),
    top_p: float = typer.Option(1.0, "--top-p"),
    top_k: int = typer.Option(0, "--top-k", min=0),
    count: int | None = typer.Option(None, "--count", min=1,
                                     help="The set's first N problems (default: all)"),
    cap: float | None = typer.Option(None, "--cap", help="The job's share (admin default 0.02)"),
    seed: int | None = typer.Option(None, "--seed"),
    job_id: str | None = typer.Option(None, "--job-id", help="With one --set only"),
    completions: int = typer.Option(32, "--qualify-completions", min=1, max=64),
    attempt: int = typer.Option(0, "--attempt", min=0,
                                help="Ask for a new qualification after a failed one"),
    poll_seconds: float = typer.Option(30.0, "--poll-seconds"),
    admin_url: str = _ADMIN_URL,
) -> None:
    """Qualify MODEL on each set, wait, then declare one eval job per set.

    Running it again finds the same qualification and the same job."""
    import json

    from reliquary.eval import operator
    from reliquary.eval.prompt_source import TASK_PREFIX_ENV, DEFAULT_TASK_PREFIX

    try:
        repo, revision = operator.split_model(model)
        client = _admin_client(admin_url)
        cards = [operator.read_set_card(set_id) for set_id in set_ids]
        prefix = os.environ.get(TASK_PREFIX_ENV, "").strip() or DEFAULT_TASK_PREFIX
        created = operator.create_evaluations(
            client, cards=cards, model=repo, revision=revision, samples=samples,
            max_new_tokens=max_new_tokens, thinking=thinking,
            sampling={"temperature": temperature, "top_p": top_p, "top_k": top_k},
            count=count, cap=cap, seed=seed, job_id=job_id, completions=completions,
            prefix=prefix, poll_seconds=poll_seconds, attempt=attempt,
            log=lambda line: typer.echo(line, err=True))
    except (ValueError, RuntimeError, TimeoutError, operator.AdminError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps([{k: c[k] for k in ("job_id", "set_id", "qualification_id")}
                           for c in created], indent=1))


@eval_app.command("status")
def eval_status(job_id: str = typer.Option(..., "--job"), admin_url: str = _ADMIN_URL) -> None:
    """An eval job's counts: submissions, verdicts, settled, drained."""
    import json

    from reliquary.eval import operator

    try:
        status = _admin_client(admin_url).json("GET", f"/admin/v1/jobs/{job_id}/status")
    except (ValueError, operator.AdminError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({k: v for k, v in status.items() if k != "manifest"}, indent=1))


@eval_app.command("grade")
def eval_grade(
    job_id: str = typer.Option(..., "--job"),
    out: str | None = typer.Option(None, "--out", help="Write report.json, manifest.json, "
                                                       "graded.parquet here"),
    eval_id: str | None = typer.Option(None, "--eval-id", help="Default: the job id"),
    allow_incomplete: bool = typer.Option(False, "--allow-incomplete",
                                          help="Grade a drained job missing samples"),
    poll_seconds: float = typer.Option(10.0, "--poll-seconds"),
    rl_run_id: str | None = typer.Option(None, "--rl-run-id",
                                         help="The RL trainer's wandb run id this checkpoint belongs to"),
    rl_step: int | None = typer.Option(None, "--rl-step", min=0,
                                       help="Its trainer step (default: from a '-step-<n>' backup repo)"),
    rl_checkpoint_version: int | None = typer.Option(None, "--rl-checkpoint-version", min=0,
                                                     help="Its published checkpoint (default: the step)"),
    upload: bool = typer.Option(False, "--upload", help="Also put the files under evaluations/<job>/ in the "
                                                        "subnet bucket (create-only), where eval feed reads them"),
    admin_url: str = _ADMIN_URL,
) -> None:
    """Grade a drained eval job and write its report, manifest and graded rows.

    A job our validator served (jobs create --eval-set) is graded here, on this
    host's CPU, from the subnet bucket (R2_*); an order job (order-eval-*) by
    the admin service, which then sends its files home."""
    import json

    from reliquary.eval import operator
    from reliquary.eval.job_grading import JobNotGradable, grade_served_job
    from reliquary.eval.prompt_source import is_order_job_id

    try:
        if not is_order_job_id(job_id):
            if out is None:
                raise ValueError("--out is required: the grading is written here")
            rl = {k: v for k, v in (("run_id", rl_run_id), ("step", rl_step),
                                    ("checkpoint_version", rl_checkpoint_version)) if v is not None}
            answer = asyncio.run(grade_served_job(job_id, out=out, allow_incomplete=allow_incomplete,
                                                  **({"rl": rl} if rl else {})))
            if upload:
                from reliquary.eval.job_grading import upload_grading

                answer = {**answer, "uploaded": asyncio.run(upload_grading(job_id, out))}
        else:
            if upload:
                raise ValueError("--upload applies to a job our validator served: the admin service "
                                 "stores an order's grading")
            if rl_run_id is not None or rl_step is not None or rl_checkpoint_version is not None:
                raise ValueError("--rl-* options apply to a job our validator served, not an order job")
            answer = operator.grade_job(_admin_client(admin_url), job_id, out=out,
                                        eval_id=eval_id, allow_incomplete=allow_incomplete,
                                        poll_seconds=poll_seconds)
    except (ValueError, TimeoutError, operator.AdminError, JobNotGradable) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(answer, indent=1))


@eval_app.command("feed")
def eval_feed(
    run_id: str = typer.Option(..., "--run-id", help="The trainer's wandb run id, as the platform's catalog has it"),
    jobs: str = typer.Option("", "--jobs", help="Comma-separated checkpoint eval jobs"),
    job_prefix: str = typer.Option("", "--job-prefix", help="And every graded job under this prefix"),
    baseline_jobs: str = typer.Option("", "--baseline-job",
                                      help="Comma-separated eval jobs of the start checkpoint (one per set)"),
    reports_dir: str | None = typer.Option(None, "--reports-dir",
                                           help="Read <dir>/<job>/report.json (default: the subnet bucket's "
                                                "evaluations/<job>/report.json)"),
    label: list[str] = typer.Option([], "--label", help="<set-id>=<label>, repeatable"),
    max_checkpoints: int = typer.Option(120, "--max-checkpoints", min=1, max=120,
                                        help="Newest points kept per set"),
    out: str | None = typer.Option(None, "--out", help="Write the feed here"),
    publish: bool = typer.Option(False, "--publish", help="Upload it to the public bucket (R2_PUBLIC_*) at "
                                                          "rl-runs/<run-id>/benchmarks.json"),
    wandb_run_id: str | None = typer.Option(None, "--wandb-run-id",
                                            help="Write it into this W&B evaluation run's summary "
                                                 "(reliquary_run_benchmarks), the platform's "
                                                 "WANDB_RL_BENCHMARK_RUN_ID; never the trainer's run (WANDB_API_KEY)"),
    wandb_project: str | None = typer.Option(None, "--wandb-project", help="Default: WANDB_PROJECT, then "
                                                                           "reliquary-validator (the trainer's)"),
    wandb_entity: str | None = typer.Option(None, "--wandb-entity", help="Default: WANDB_ENTITY"),
) -> None:
    """Build the run monitor's held-out benchmark feed (reliquary.run-benchmarks.v1) from graded reports."""
    import json
    import os
    import time

    from reliquary.eval import run_feed

    def names(text):
        return [n.strip() for n in text.split(",") if n.strip()]

    try:
        labels = {}
        for item in label:
            set_id, sep, text = item.partition("=")
            if not sep or not set_id or not text:
                raise ValueError(f"--label {item!r}: <set-id>=<label>")
            labels[set_id] = text
        if not (names(jobs) or job_prefix or names(baseline_jobs)):
            raise ValueError("name the jobs: --jobs, --job-prefix and/or --baseline-job")
        if wandb_run_id is not None:
            from reliquary.eval import wandb_feed

            wandb_feed.target(run_id, run_id=wandb_run_id)
        reports = (run_feed.LocalReports(reports_dir) if reports_dir is not None
                   else run_feed.BucketReports())
        checkpoints, baselines, missing = asyncio.run(run_feed.collect(
            reports, jobs=names(jobs), prefix=job_prefix or None, baseline_jobs=names(baseline_jobs)))
        feed = run_feed.build_feed(run_id, checkpoints, baselines, observed_at_ms=int(time.time() * 1000),
                                   labels=labels, max_checkpoints=max_checkpoints)
        body = run_feed.encode_feed(feed)
        if out is not None:
            Path(out).write_bytes(body)
        summary = {"run_id": run_id, "benchmarks": len(feed["benchmarks"]),
                   "points": sum(len(b["checkpoints"]) for b in feed["benchmarks"]),
                   "baselines": sum(b["baseline"] is not None for b in feed["benchmarks"]),
                   "not_graded": missing, "bytes": len(body)}
        if publish:
            summary["published"] = run_feed.publish_feed(
                feed, base_url=os.environ.get("RELIQUARY_RUN_BENCHMARKS_BASE_URL", "").strip() or None)
        if wandb_run_id is not None:
            summary["wandb"] = wandb_feed.publish_summary(feed, run_id=wandb_run_id, project=wandb_project,
                                                          entity=wandb_entity)
    except (ValueError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(summary, indent=1))


@eval_app.command("schedule")
def eval_schedule(
    run_id: str = typer.Option(..., "--run-id", help="The trainer's wandb run id (the feed's run_id)"),
    run_tag: str = typer.Option(..., "--run-tag", help="Short lowercase tag in the job ids: eval-<tag>-s<step>-.."),
    suite: str = typer.Option(..., "--suite", help="JSON list of {set_id, short, slots_per_prompt, cap, "
                                                   "max_new_tokens[, prompt_count]}; an agentic set adds "
                                                   "episode_file (relative to the suite), harness, renderer_id"),
    every: int | None = typer.Option(None, "--every", min=1, help="Follow the run: the newest checkpoint whose step "
                                     "is a multiple of this (a multiple of RELIQUARY_RL_HF_BACKUP_MILESTONE_EVERY)"),
    steps: list[int] = typer.Option([], "--step", min=1, help="Instead of --every: evaluate exactly this step "
                                    "(repeatable; still on HF: a milestone or one of the last backups)"),
    only: str = typer.Option("", "--only", help="Comma-separated suite shorts to run (default: the whole suite); "
                             "a checkpoint already evaluated runs only the sets it misses"),
    hf_prefix: str = typer.Option(..., "--hf-prefix", help="RELIQUARY_RL_HF_BACKUP_PREFIX of the trainer"),
    hf_namespace: str = typer.Option("ReliquaryForge", "--hf-namespace"),
    model_architecture: str = typer.Option(..., "--model-architecture"),
    eos_token_id: int = typer.Option(..., "--eos-token-id"),
    renderer_id: str = typer.Option("chat-template-thinking-v1", "--renderer-id"),
    temperature: float = typer.Option(1.0, "--temperature"),
    top_p: float = typer.Option(1.0, "--top-p"),
    top_k: int = typer.Option(0, "--top-k"),
    min_p: float = typer.Option(0.0, "--min-p", help="With the draw only"),
    draw: str = typer.Option("gumbel_max", "--draw", help="The jobs' forced draw, at the sampling above; 'none' "
                             "for free sampling at --temperature/--top-p/--top-k, unverified"),
    baseline_model: str | None = typer.Option(None, "--baseline-model", help="The run's start checkpoint repo"),
    baseline_revision: str | None = typer.Option(None, "--baseline-revision"),
    results_dir: str = typer.Option(..., "--results-dir", help="Gradings, logs and benchmarks.json go here"),
    state: str | None = typer.Option(None, "--state", help="Default: <results-dir>/schedule-state.json"),
    start_cmd: str | None = typer.Option(None, "--start-cmd", help="Shell template starting the validator "
                                         "({job} {jobs} {contract} {model} {revision} {wallet} {hotkey} {port})"),
    wallet: str = typer.Option("", "--wallet-name"),
    hotkey: str = typer.Option("", "--hotkey"),
    port: str = typer.Option("", "--http-port"),
    max_wait_hours: float = typer.Option(6.0, "--max-wait-hours", help="Then missing samples count as failures"),
    publish: bool = typer.Option(False, "--publish", help="Publish the feed after each graded checkpoint"),
    upload: bool = typer.Option(False, "--upload", help="Upload each grading to the subnet bucket"),
    wandb: bool = typer.Option(False, "--wandb", help="After each feed rebuild, write it into a W&B evaluation run "
                                                      "(summary reliquary_run_benchmarks + score history; "
                                                      "WANDB_API_KEY)"),
    wandb_run_id: str | None = typer.Option(None, "--wandb-run-id", help="That run (implies --wandb; default "
                                            "<trainer group>-evals): the platform's WANDB_RL_BENCHMARK_RUN_ID"),
    wandb_project: str | None = typer.Option(None, "--wandb-project", help="Default: WANDB_PROJECT, then "
                                                                           "reliquary-validator (the trainer's)"),
    wandb_entity: str | None = typer.Option(None, "--wandb-entity", help="Default: WANDB_ENTITY"),
    execute: bool = typer.Option(False, "--execute", help="Act (default: a dry run printing what it would do)"),
    loop_seconds: float = typer.Option(0.0, "--loop-seconds", help="Tick again every N seconds (0: once)"),
) -> None:
    """Evaluate an RL run's milestone checkpoints one at a time on this host's GPU and keep its feed current."""
    from reliquary.eval import rl_schedule

    try:
        if baseline_model and not baseline_revision:
            raise ValueError("--baseline-revision is required with --baseline-model")
        values = {"wallet": wallet, "hotkey": hotkey, "port": port}
        if start_cmd is None and execute and not all(values.values()):
            raise ValueError("the default validator command needs --wallet-name, --hotkey and --http-port")
        settings = rl_schedule.Settings(
            run_id=run_id, run_tag=run_tag, suite=rl_schedule.load_suite(suite), every=every,
            hf_namespace=hf_namespace, hf_prefix=hf_prefix, model_architecture=model_architecture,
            eos_token_id=eos_token_id, renderer_id=renderer_id, temperature=temperature, top_p=top_p,
            top_k=top_k, min_p=min_p,
            draw=None if draw == "none" else draw, baseline_model=baseline_model, baseline_revision=baseline_revision, results_dir=Path(results_dir),
            state_path=Path(state) if state else Path(results_dir) / "schedule-state.json",
            start_cmd=start_cmd or rl_schedule.DEFAULT_START, start_values=values,
            max_wait_s=max_wait_hours * 3600, publish=publish, upload=upload, wandb=wandb or bool(wandb_run_id),
            wandb_run_id=wandb_run_id, wandb_project=wandb_project, wandb_entity=wandb_entity,
            steps=tuple(steps), only=tuple(x.strip() for x in only.split(",") if x.strip()))
        if settings.wandb:
            from reliquary.eval.wandb_feed import target

            target(run_id, run_id=wandb_run_id)
        for entry in settings.suite:
            rl_schedule.job_id(run_tag, 99999, entry.short)
        if every is not None and steps:
            raise ValueError("--every follows the run, --step picks checkpoints: one or the other")
        scheduler = rl_schedule.Scheduler(settings, rl_schedule.live_ports(settings))
        while True:
            try:
                for line in scheduler.tick(execute=execute):
                    typer.echo(line if execute else f"[dry run] {line}")
            except Exception as exc:                      # noqa: BLE001 - a looping schedule retries next tick
                if not loop_seconds:
                    raise
                typer.echo(f"tick failed, retried in {loop_seconds:.0f}s: {exc!r}", err=True)
            if not loop_seconds:
                break
            _time.sleep(loop_seconds)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@eval_app.command("compare")
def eval_compare(
    a: str = typer.Argument(..., help="A graded directory (eval grade --out)"),
    b: str = typer.Argument(..., help="Another, on the same sets and conditions"),
    allow_ungraded: bool = typer.Option(False, "--allow-ungraded",
                                        help="Count ungraded rows as failures instead of refusing"),
) -> None:
    """pass@1 of two gradings and their difference, with a paired bootstrap interval."""
    import json

    from reliquary.eval.operator import compare_reports

    try:
        result = compare_reports(a, b, allow_ungraded=allow_ungraded)
    except (ValueError, OSError, KeyError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=1))


@eval_app.command("publish-set")
def eval_publish_set(
    directory: str = typer.Argument(..., help="A directory build-set wrote"),
    publish_reviewed: bool = typer.Option(False, "--publish-reviewed",
        help="Publish frozen public metadata and emit a withdrawn registration template"),
) -> None:
    """Upload a set: its three files to the subnet bucket (R2_*); a platform
    preset's prompts.jsonl and set.json to the platform bucket too
    (RELIQUARY_PLATFORM_*). Operator sets remain private by default.
    --publish-reviewed emits public metadata and a withdrawn registration
    template; it does not qualify or register the set."""
    import json
    from pathlib import Path

    from reliquary.eval.storage import (
        PlatformEvalStore, SetConflict, SubnetEvalStore, is_operator_set, publish_set,
    )

    try:
        card = json.loads((Path(directory) / "set.json").read_text())
        platform = (PlatformEvalStore.from_environment()
                    if publish_reviewed or not is_operator_set(card) else None)
        answer = asyncio.run(publish_set(directory, platform=platform,
                                         subnet=SubnetEvalStore(), publish_reviewed=publish_reviewed))
    except (ValueError, OSError, RuntimeError, SetConflict) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(answer, indent=1))


@eval_app.command("run")
def eval_run(
    platform: str = typer.Option(..., "--platform", help="The platform's base URL"),
    executor_id: str = typer.Option(..., "--executor-id"),
    work_dir: str = typer.Option("/opt/reliquary-eval", "--work-dir",
                                 help="Chunks and resume state; keep it across restarts"),
    chunk_problems: int = typer.Option(64, "--chunk-problems", min=1),
    log_level: str = typer.Option("INFO", help="Log level"),
) -> None:
    """Claim one evaluation task and generate it with vLLM (token in
    RELIQUARY_EXECUTOR_TOKEN)."""
    import json

    from reliquary.eval.platform_client import LeaseLost
    from reliquary.eval.runner import run_evaluation

    setup_logging(log_level)
    try:
        result = run_evaluation(platform=platform, executor_id=executor_id, work_dir=work_dir,
                                chunk_problems=chunk_problems)
    except (ValueError, LeaseLost) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result) if result is not None else "no evaluation task to claim")


base_stock_app = typer.Typer(name="base-stock", help="The base task's prompt stock")
app.add_typer(base_stock_app)


@base_stock_app.command("build")
def base_stock_build(
    out: str = typer.Option(..., "--out", help="An empty directory for the shards"),
    total: int = typer.Option(..., "--total", min=1, help="Prompts wanted (fewer if a domain runs short)"),
    seed: int = typer.Option(..., "--seed", min=0),
    eval_sets: str = typer.Option(..., "--eval-sets", help="A directory of eval sets to decontaminate against"),
    shard_size: int = typer.Option(200_000, "--shard-size", min=1, max=200_000),
) -> None:
    """Stream the source table, filter, dedup, sample to the weights and write the shards."""
    from reliquary.base_task.stock import build_stock

    try:
        cards = build_stock(Path(out), total=total, seed=seed, eval_sets=Path(eval_sets),
                            shard_size=shard_size)
    except (ValueError, FileExistsError, NotImplementedError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for card in cards:
        typer.echo(f"{card['prompt_source']}  n={card['n']}  count={card['count']}")


@base_stock_app.command("list")
def base_stock_list(out: str = typer.Argument(..., help="A built stock directory")) -> None:
    """Print the stock's manifest."""
    from reliquary.base_task.stock import read_manifest

    try:
        manifest = read_manifest(Path(out))
    except FileNotFoundError as exc:
        typer.echo(f"error: no manifest.json in {out}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(manifest, indent=1))


@base_stock_app.command("export")
def base_stock_export(
    job_ids: list[str] = typer.Argument(..., help="The base jobs to snapshot"),
    stock: str = typer.Option(..., "--stock", help="The stock directory holding the jobs' shards"),
    out: str = typer.Option(..., "--out", help="An empty directory for the snapshot"),
) -> None:
    """Grade every record of the jobs; write all.jsonl, filtered.jsonl, ungraded.jsonl and stats.json."""
    from reliquary.base_task.export import export_snapshot

    try:
        stats = asyncio.run(export_snapshot(job_ids, Path(out), stock=Path(stock)))
    except (ValueError, FileExistsError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({k: stats[k] for k in ("records", "truncated", "correct", "filtered",
                                                 "duplicates_dropped", "ungraded", "ungraded_kept")}))


sandbox_app = typer.Typer(help="Signed-episode sandboxes (reliquary-sandbox machines)")
sandbox_machines_app = typer.Typer(help="The machine directory in R2")
sandbox_app.add_typer(sandbox_machines_app, name="machines")
app.add_typer(sandbox_app, name="sandbox")


def _sandbox_store_call(coroutine):
    from reliquary.infrastructure.sandbox_store import MachineConflict

    from botocore.exceptions import BotoCoreError, ClientError

    try:
        return asyncio.run(coroutine)
    except (ValueError, MachineConflict) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ClientError as exc:
        # The error code only: a storage message may echo request details.
        code = exc.response.get("Error", {}).get("Code", "?")
        typer.echo(f"error: R2 refused the request ({code})", err=True)
        raise typer.Exit(code=1) from exc
    except BotoCoreError as exc:                # credentials, endpoint, connection
        typer.echo(f"error: R2 is unreachable ({type(exc).__name__})", err=True)
        raise typer.Exit(code=1) from exc


def _echo_machine(document) -> None:
    import json

    if document is None:
        typer.echo("error: no such machine", err=True)
        raise typer.Exit(code=2)
    typer.echo(json.dumps(document, sort_keys=True))


@sandbox_machines_app.command("register")
def sandbox_machine_register(
    machine_id: str = typer.Option(..., "--machine-id"),
    address: str = typer.Option(..., "--address", help="scheme://host[:port] miners reach"),
    provider: str = typer.Option(..., "--provider"),
    capacity: int = typer.Option(..., "--capacity", help="Concurrent episodes"),
    key_id: str = typer.Option(..., "--key-id"),
    public_key: str = typer.Option(..., "--public-key", help="base64 Ed25519 public key"),
    valid_from: int = typer.Option(..., "--valid-from", help="unix seconds"),
) -> None:
    """Register a machine with its first signing key (create-only)."""
    from reliquary.infrastructure import sandbox_store

    document, _ = _sandbox_store_call(sandbox_store.register_machine(
        machine_id=machine_id, address=address, provider=provider, capacity=capacity,
        key_id=key_id, public_key_b64=public_key, valid_from=valid_from, now=_time.time()))
    _echo_machine(document)


@sandbox_machines_app.command("add-key")
def sandbox_machine_add_key(machine_id: str = typer.Option(..., "--machine-id"),
                            key_id: str = typer.Option(..., "--key-id"),
                            public_key: str = typer.Option(..., "--public-key"),
                            valid_from: int = typer.Option(..., "--valid-from")) -> None:
    """Add a rotated key (switch the machine to it when it has no live episode)."""
    from reliquary.infrastructure import sandbox_store

    _echo_machine(_sandbox_store_call(sandbox_store.add_machine_key(
        machine_id, key_id=key_id, public_key_b64=public_key, valid_from=valid_from)))


@sandbox_machines_app.command("end-key")
def sandbox_machine_end_key(
    machine_id: str = typer.Option(..., "--machine-id"),
    key_id: str = typer.Option(..., "--key-id"),
    valid_until: int = typer.Option(..., "--valid-until", help=(
        "unix seconds. Rotation: when the new key starts. COMPROMISE: the earliest time "
        "the compromise is suspected, even in the past, with --compromise")),
    compromise: bool = typer.Option(False, "--compromise", help=(
        "The key is compromised: end it at --valid-until minus the verifier's clock skew "
        "(CLOCK_SKEW_S, 30 s), since an open may precede its token by that much")),
) -> None:
    """End a key's validity; an end only ever moves earlier. On compromise, pass the
    suspected compromise time with --compromise: the end becomes that time minus
    CLOCK_SKEW_S, so no forged open stamped up to the skew before it verifies."""
    from reliquary.infrastructure import sandbox_store

    if compromise:
        try:
            valid_until = sandbox_store.compromise_valid_until(valid_until)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    _echo_machine(_sandbox_store_call(sandbox_store.end_machine_key(
        machine_id, key_id=key_id, valid_until=valid_until)))


@sandbox_machines_app.command("status")
def sandbox_machine_status(machine_id: str = typer.Option(..., "--machine-id"),
                           status: str = typer.Option(..., "--status",
                                                      help="active, draining or revoked"),
                           reason: str = typer.Option(None, "--reason")) -> None:
    from reliquary.infrastructure import sandbox_store

    _echo_machine(_sandbox_store_call(sandbox_store.set_machine_status(machine_id, status, reason=reason)))


@sandbox_machines_app.command("list")
def sandbox_machine_list() -> None:
    from reliquary.infrastructure import sandbox_store

    for document in _sandbox_store_call(sandbox_store.list_machines()):
        _echo_machine(document)


corpus_app = typer.Typer(name="corpus", help="Mine a corpus generation task")
app.add_typer(corpus_app)


ledgers_app = typer.Typer(
    name="ledgers", help="Migrate, verify or downgrade a corpus job's ledgers"
)
corpus_app.add_typer(ledgers_app)


def _run_on_ledgers(job_id: str, action):
    """Run ``action(store, job)`` against the job's bucket, turning a missing
    job or a corrupt ledger into a named exit rather than a traceback."""
    from reliquary.infrastructure.corpus_job_store import BucketJobStore
    from reliquary.validator.corpus_service import LedgerSnapshotError

    async def _run():
        store = BucketJobStore()
        job, _ = await store.read_job(job_id)
        if job is None:
            raise typer.BadParameter(f"no job {job_id!r}")
        return await action(store, job)

    try:
        return asyncio.run(_run())
    except LedgerSnapshotError as exc:
        typer.echo(f"error: ledgers of {job_id!r} are corrupt: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@ledgers_app.command("migrate")
def ledgers_migrate(job_id: str = typer.Option(..., "--job")) -> None:
    """Rewrite a v1 ledger as v2 (backup first). Validators also do this at
    startup; running it by hand is for a rehearsal or a stopped fleet."""
    from reliquary.validator.corpus_service import ensure_ledgers_v2

    typer.echo(f"{job_id}: {_run_on_ledgers(job_id, ensure_ledgers_v2)}")


@ledgers_app.command("verify")
def ledgers_verify(job_id: str = typer.Option(..., "--job")) -> None:
    """Load every segment the ledger names, check them, and print sizes.
    Exits 1 on a missing, altered or overlapping segment, or a seen count the
    filled slots do not imply."""
    import json

    from reliquary.validator.corpus_service import verify_ledgers

    report = _run_on_ledgers(job_id, verify_ledgers)
    typer.echo(json.dumps(report, indent=2, sort_keys=True))
    if report["problems"]:
        raise typer.Exit(code=1)


@ledgers_app.command("downgrade")
def ledgers_downgrade(job_id: str = typer.Option(..., "--job")) -> None:
    """Rewrite a v2 ledger as v1 so a pre-v2 image can serve the job. Stop
    every validator serving the job first: one still running would migrate it
    straight back."""
    from reliquary.validator.corpus_service import downgrade_ledgers_v1

    typer.echo(f"{job_id}: {_run_on_ledgers(job_id, downgrade_ledgers_v1)}")


@corpus_app.command("audit-executor")
def corpus_audit_executor(
    control: str = typer.Option(None, "--control", help="The corpus control's HTTPS origin"),
    executor_id: str = typer.Option(..., "--executor-id"),
    model_id: str = typer.Option(
        None, "--model-id", help="Defaults to the model this executor is registered for"),
    model_revision: str = typer.Option(None, "--model-revision"),
    eval_control: bool = typer.Option(
        False, "--eval", help="Score for the eval control (its /corpus/internal/eval-audit routes)"),
    base_market_url: str = typer.Option(
        None, "--base-market-url", help="Score for a base market (its /rl/internal/audit routes) instead"),
    admin_url: str = typer.Option(
        None, "--admin-url", help="With --base-market-url: the admin origin that takes adapter load tests"),
    log_level: str = typer.Option("INFO", help="Log level"),
) -> None:
    """Score corpus audit leases on this GPU. The only secret is the executor
    token, in RELIQUARY_EXECUTOR_TOKEN; the model comes from the public HF repo."""
    from reliquary.validator.corpus_audit_executor import (
        BASE_MARKET_AUDIT_PREFIX, EVAL_AUDIT_PREFIX, TOKEN_ENV, run_audit_executor,
    )

    setup_logging(log_level)
    if base_market_url is not None and eval_control:
        typer.echo("error: --eval does not combine with --base-market-url", err=True)
        raise typer.Exit(code=1)
    if (control is None) == (base_market_url is None):
        typer.echo("error: give exactly one of --control and --base-market-url", err=True)
        raise typer.Exit(code=1)
    if not os.environ.get(TOKEN_ENV, "").strip():
        typer.echo(f"error: {TOKEN_ENV} is not set", err=True)
        raise typer.Exit(code=1)
    # The corpus control's call is left exactly as it was.
    route = {"prefix": EVAL_AUDIT_PREFIX} if eval_control else {}
    if base_market_url is not None:
        control, route = base_market_url, {"prefix": BASE_MARKET_AUDIT_PREFIX, "base_market": True,
                                           "admin_url": admin_url}
    run_audit_executor(control_url=control, executor_id=executor_id, model_id=model_id,
                       model_revision=model_revision, **route)


@corpus_app.command("register-grade-executor")
def corpus_register_grade_executor(
    executor_id: str = typer.Option(..., "--executor-id"),
    env_version: str = typer.Option(
        ..., "--env-version", help="reliquary-environments commit the job pins"),
    provider_id: str = typer.Option(
        ..., "--provider-id",
        help="Who runs the box (e.g. hetzner); agreement counts distinct providers only"),
    env_package: str = typer.Option("reliquary-swe", "--env-package"),
    days: float = typer.Option(30.0, "--days"),
) -> None:
    """Register a grade executor in the bucket and print its token once."""
    import hashlib
    import json
    import secrets
    import time

    from reliquary.infrastructure import corpus_executor_store

    token = secrets.token_urlsafe(32)
    now = time.time()
    document, created = asyncio.run(corpus_executor_store.register_executor(
        executor_id=executor_id, token_sha256=hashlib.sha256(token.encode()).hexdigest(),
        model_id=env_package, model_revision=env_version, expires_at=now + days * 86400.0,
        now=now, provider_id=provider_id, scope="grade"))
    typer.echo(json.dumps({"executor_id": document["executor_id"], "created": created,
                           "token": token if created else None}))


@corpus_app.command("grade-executor")
def corpus_grade_executor(
    control_url: str = typer.Option(..., "--control-url"),
    executor_id: str = typer.Option(..., "--executor-id"),
    concurrency: int = typer.Option(4, "--concurrency", help="Items graded or replayed at once"),
    cpus: float = typer.Option(2.0, "--cpus", help="CPUs per box"),
    memory_gb: float = typer.Option(
        6.0, "--memory-gb", help="Memory per box, no swap; concurrency x this must fit the host"),
    pids_limit: int = typer.Option(1024, "--pids-limit", help="Processes per box"),
    disk_gb: float = typer.Option(
        10.0, "--disk-gb",
        help="Writable layer per box: the Docker daemon's default overlay2.size (xfs, pquota), "
             "checked at start and in every box"),
    disk_probe_image: str = typer.Option(
        "alpine:3.22", "--disk-probe-image", help="Image of the start-up disk-limit probe box"),
    allow_non_xfs: bool = typer.Option(
        False, "--allow-non-xfs",
        help="TESTS ONLY: start although Docker's storage is not on xfs (replays then disagree "
             "with honest miners on directory order) and box disks are not bounded"),
    log_level: str = typer.Option("INFO", help="Log level"),
) -> None:
    """Grade and replay agentic trajectories for a corpus control. The only
    secret is the executor token, in RELIQUARY_EXECUTOR_TOKEN; boxes come from
    public images, each under --cpus/--memory-gb/--pids-limit. Run one executor
    per Docker host: it removes leftover boxes of its own at start."""
    from reliquary.validator import corpus_grade_executor as grade
    from reliquary.validator.agentic_replay import BoxLimits

    setup_logging(log_level)
    if not os.environ.get(grade.TOKEN_ENV, "").strip():
        typer.echo(f"error: {grade.TOKEN_ENV} is not set", err=True)
        raise typer.Exit(code=1)
    try:
        limits = BoxLimits(cpu=cpus, memory_gb=memory_gb, pids=pids_limit,
                           disk_gb=None if allow_non_xfs else disk_gb)
        BoxLimits(disk_gb=disk_gb)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    refusal = grade.docker_storage_refusal()
    if refusal and not allow_non_xfs:
        typer.echo(f"error: {refusal}. Put Docker's data root on xfs "
                   "(--allow-non-xfs is for tests only)", err=True)
        raise typer.Exit(code=1)
    if refusal:
        typer.echo(f"warning: --allow-non-xfs (tests only): {refusal}", err=True)
    if allow_non_xfs:
        typer.echo("warning: --allow-non-xfs (tests only): box disks are not checked", err=True)
    else:
        refusal = grade.docker_disk_refusal(disk_gb, image=disk_probe_image)
        if refusal:
            typer.echo(f"error: {refusal} (--allow-non-xfs is for tests only)", err=True)
            raise typer.Exit(code=1)
    grade.run_grade_executor(control_url=control_url, executor_id=executor_id,
                             concurrency=concurrency, limits=limits)


def _raise_open_file_limit() -> None:
    """Lift the soft RLIMIT_NOFILE to the hard cap; Docker's 1024 default
    starved the controller of sockets (EMFILE) on 2026-09-22."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = 1_048_576 if hard == resource.RLIM_INFINITY else hard
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            logger.info("Raised open file limit %d -> %d", soft, target)
    except (OSError, ValueError):
        logger.warning("Could not raise the open file limit", exc_info=True)


def _run_validator_event_loop(coroutine) -> None:
    """Run the validator and hard-exit after an unrecoverable proof fault.

    ``FatalProofPlaneError`` is raised only after ``ValidationService.run`` has
    executed its best-effort cleanup.  A faulted proof worker can still be
    blocked inside a synchronous CUDA call, though, so normal interpreter and
    extension teardown is not safe to rely on.  ``os._exit`` gives the shell
    supervisor an actual child exit and lets Docker apply its restart policy.
    """

    _raise_open_file_limit()
    try:
        asyncio.run(coroutine)
    except FatalProofPlaneError:
        logger.critical(
            "Fatal proof-plane cleanup completed; forcing process exit for "
            "supervisor restart",
            exc_info=True,
        )
        # Logging handlers flush each record, but flush the standard streams
        # explicitly because os._exit deliberately skips interpreter cleanup.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        os._exit(1)


def setup_logging(level: str = "INFO"):
    # ``%(threadName)s`` distinguishes the main asyncio loop from the
    # dedicated ``weight-setter`` thread (see ``validate`` below) when
    # tailing logs.
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(threadName)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # bittensor muted every Reliquary logger imported before it (ALERTs included).
    from reliquary.shared.log_levels import unmute_reliquary_loggers

    unmute_reliquary_loggers()


async def _discover_rl_validator() -> tuple[str, str | None]:
    """The first validator axon on the metagraph (``submitter.discover_validator``): (url, hotkey)."""
    from reliquary.infrastructure.chain import NETUID, close_subtensor, get_metagraph, get_subtensor
    from reliquary.miner.submitter import discover_validator

    subtensor = await get_subtensor()
    try:
        return discover_validator(await get_metagraph(subtensor, NETUID))
    finally:
        await close_subtensor(subtensor)


@app.command("mine-tinker")
def mine_tinker(
    validator_url: str = typer.Option(
        "", "--validator-url", help="The validator's RL front (default: the validator's axon on the metagraph)"),
    validator_hotkey: str = typer.Option(
        "", "--validator-hotkey", help="The validator's ss58 hotkey, leases and submissions are signed for it "
        "(default: the discovered validator's)"),
    wallet_name: str = typer.Option("default", help="Wallet name"),
    hotkey: str = typer.Option("default", help="Hotkey name"),
    wallet_path: str = typer.Option(os.getenv("BT_WALLET_PATH", ""), help="Optional wallet base path"),
    base_model: str = typer.Option("Qwen/Qwen4-35B-A3B", "--base-model",
                                   help="The base model this GPU serves: every open Tinker market of it"),
    weights: str = typer.Option("", "--weights", help="The weights this GPU loads for --base-model, REPO or "
                                "REPO@REVISION, e.g. Qwen/Qwen4-35B-A3B-FP8 (default: the base model's own). Your "
                                "samples are audited against the base model all the same"),
    rl_task: str = typer.Option("", "--rl-task", help="Mine only while this task is open: the market still gives "
                                "you its base's other orders, and the miner idles once this one ends"),
    work_dir: str = typer.Option("tinker-work", "--work-dir", help="Customers' adapters (an LRU cache), and the "
                                 "routings the audit asks for after a delivery: keep it across restarts"),
    max_adapters_on_disk: int = typer.Option(64, "--max-adapters-on-disk", min=1),
    routing_spool_gb: float = typer.Option(32.0, "--routing-spool-gb", min=0.1,
                                           help="Replay base: disk kept for routings until revealed or expired"),
    max_loras: int = typer.Option(8, "--max-loras", min=1, help="vLLM: adapters in one batch (8: Qwen4 rank 32 fits an H200)"),
    max_lora_rank: int = typer.Option(32, "--max-lora-rank", min=1, help="vLLM: the largest adapter rank served"),
    max_jobs: int = typer.Option(32, "--max-jobs", min=1, max=64,      # tinker_market.routes.MAX_JOBS_PER_LEASE
                                 help="Most jobs held at once (in the engine, ready, or waiting for their adapter): "
                                 "fewer than --max-adapters-on-disk"),
    gpu_memory_utilization: float = typer.Option(0.85, "--gpu-memory-utilization", help="vLLM's GPU share"),
    max_num_seqs: int = typer.Option(256, "--max-num-seqs", help="vLLM's concurrent sequences"),
    max_model_len: int = typer.Option(16384, "--max-model-len", min=1,
                                      help="vLLM's context length: you are given no longer job. 16384 leaves out the base "
                                           "task and agentic work, 65536 takes both"),
    ask_alpha_per_mtoken: float = typer.Option(
        0.0, "--ask-alpha-per-mtoken", min=0.0,
        help="The old auction's offer, in alpha: a per-base market refuses it, use --usd-per-munits (0: none)"),
    ask_capacity: int = typer.Option(16, "--ask-capacity", min=1, help="Jobs you hold at once under your offer"),
    usd_per_munits: float = typer.Option(
        0.0, "--usd-per-munits", min=0.0,
        help="Your offer: USD per million work units, at most the market's ceiling. From the cut-off date the "
             "cheapest get evaluation and batch questions first (0: none)"),
    max_context: int = typer.Option(0, "--max-context", min=0, help="Longest job context you take (0: max-model-len)"),
    max_images: int = typer.Option(0, "--max-images", min=0,
                                   help="Take jobs whose prompts hold up to this many images (image envs; 0: text "
                                        "jobs only). The engine then loads the checkpoint's processor."),
    log_level: str = typer.Option("INFO", help="Log level"),
) -> None:
    """Mine the Tinker markets: sample for customers' LoRA adapters on one base model, every open market of it in
    the same vLLM batches, under the forced draw of each job (paid at your offer once verified)."""
    import httpx

    from reliquary.tinker_market.follow import TinkerFollower, first_revision

    setup_logging(log_level)
    if validator_url and not validator_hotkey:
        typer.echo("error: --validator-url needs --validator-hotkey (or give neither: discovery)", err=True)
        raise typer.Exit(code=2)
    if max_adapters_on_disk <= max_jobs:             # TinkerMiner's own rule, before the model is downloaded
        typer.echo(f"error: --max-adapters-on-disk ({max_adapters_on_disk}) must be above --max-jobs ({max_jobs}): "
                   "an adapter a held job names stays on disk", err=True)
        raise typer.Exit(code=2)
    if not validator_url:
        try:
            validator_url, discovered = asyncio.run(_discover_rl_validator())
        except Exception as exc:
            typer.echo(f"error: no validator discovered on the metagraph ({exc}); pass --validator-url and "
                       "--validator-hotkey", err=True)
            raise typer.Exit(code=2) from exc
        validator_hotkey = validator_hotkey or discovered or ""
        if not validator_hotkey:
            typer.echo("error: the discovered validator has no hotkey; pass --validator-hotkey", err=True)
            raise typer.Exit(code=2)
    validator_url = validator_url.rstrip("/")

    def fetch() -> list:
        response = httpx.get(f"{validator_url}/rl/tasks", timeout=30)
        response.raise_for_status()
        return response.json()

    revision = None
    while revision is None:
        try:
            revision = first_revision(fetch(), model_id=base_model, pinned=rl_task or None)
        except httpx.HTTPError as exc:
            logging.warning("rl tasks not listed (%s)", exc)
        if revision is None:
            logging.info("no open Tinker market of %s yet; reading the list again in 60 s", base_model)
            _time.sleep(60)

    import bittensor as bt
    from huggingface_hub import snapshot_download

    from reliquary.miner.vllm_generation import VLLMRolloutGenerator
    from reliquary.shared.log_levels import unmute_reliquary_loggers
    from reliquary.tinker_market.miner import AdapterCache, TinkerMiner

    unmute_reliquary_loggers()
    wallet_kwargs = {"name": wallet_name, "hotkey": hotkey} | ({"path": wallet_path} if wallet_path else {})
    wallet = bt.Wallet(**wallet_kwargs)
    from reliquary.tinker_market.miner import vllm_max_lora_rank

    from reliquary.models.registry import family_for_repo
    from reliquary.moe.routing import routing_shape
    from reliquary.moe.spool import RoutingSpool, spool_ttl_s

    if weights:
        repo, _, pinned_weights = weights.partition("@")
        model_dir = snapshot_download(repo, revision=pinned_weights or None)
        # the stop ids are the base model's, whatever the weights' own files say
        base_dir = snapshot_download(base_model, revision=revision, ignore_patterns=["*.safetensors"])
    else:
        model_dir = base_dir = snapshot_download(base_model, revision=revision)
    family = family_for_repo(base_model)
    shape = routing_shape(family) if family is not None else None
    routing = shape is not None
    spool = RoutingSpool(Path(work_dir) / "routing", max_bytes=int(routing_spool_gb * 2**30),
                         ttl_s=spool_ttl_s(family.moe_audit)) if routing else None
    generator = VLLMRolloutGenerator(model_dir, max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                                     gpu_memory_utilization=gpu_memory_utilization, max_loras=max_loras,
                                     max_lora_rank=vllm_max_lora_rank(
                                         model_dir, max_lora_rank,
                                         published_vllm_form=bool(family and family.lora_published_vllm_form)),
                                     routing=routing, images=max_images)
    miner = TinkerMiner(hotkey=wallet.hotkey.ss58_address, sign=lambda binding: wallet.hotkey.sign(binding).hex(),
                        validator_hotkey=validator_hotkey, generator=generator,
                        cache=AdapterCache(Path(work_dir) / "adapters", max_adapters=max_adapters_on_disk,
                                           published_vllm_form=bool(family and family.lora_published_vllm_form)),
                        eos_ids=_model_eos_ids(base_dir), max_jobs=max_jobs,
                        ask_alpha_per_mtoken=ask_alpha_per_mtoken or None, ask_capacity=ask_capacity,
                        routing_shape=shape, spool=spool, ask_usd_per_munits=usd_per_munits or None,
                        max_context=max_context or max_model_len, max_images=max_images)
    follower = TinkerFollower(miner, validator_url=validator_url, fetch=fetch, model_id=base_model,
                              revision=revision, pinned=rl_task or None)
    logging.info("tinker miner %s on %s@%s (weights: %s) via %s", wallet.hotkey.ss58_address, base_model, revision,
                 weights or "its own", validator_url)
    import threading

    miner.run(threading.Event(), before_lease=follower.step)   # until killed: leasing, adapters, engine at once


def _model_eos_ids(model_dir) -> list[int]:
    """The stop ids of a job that names none: the model's generation config's eos ids, and its tokenizer's."""
    from transformers import AutoTokenizer, GenerationConfig

    ids: list[int] = []
    try:
        eos = GenerationConfig.from_pretrained(model_dir).eos_token_id
        ids += list(eos) if isinstance(eos, (list, tuple)) else [] if eos is None else [eos]
    except OSError:
        pass
    from reliquary.shared.modeling import remote_code_compat_dir

    eos = AutoTokenizer.from_pretrained(remote_code_compat_dir(model_dir) or model_dir).eos_token_id
    if eos is not None:
        ids.append(eos)
    return list(dict.fromkeys(int(i) for i in ids))


@app.command()
def validate(
    train: bool = typer.Option(
        True,
        "--train/--no-train",
        help=(
            "Run full trainer mode (default). "
            "Pass --no-train for weight-only mode: reads R2 archives, "
            "computes EMA, submits weights. No GPU, no HF, no HTTP server."
        ),
    ),
    use_drand: bool = typer.Option(True, help="Use drand for randomness"),
    network: str = typer.Option("finney", help="Bittensor network"),
    netuid: int = typer.Option(81, help="Subnet UID"),
    wallet_name: str = typer.Option("default", help="Wallet name"),
    hotkey: str = typer.Option("default", help="Hotkey name"),
    wallet_path: str = typer.Option(
        os.getenv("BT_WALLET_PATH", ""),
        help="Optional wallet base path",
    ),
    checkpoint: str = typer.Option(DEFAULT_BASE_MODEL, help="HF repo id or local path of the model to load (trainer mode only)"),
    environments: str = typer.Option(
        os.getenv("RELIQUARY_ENVIRONMENTS", _DEFAULT_ENVS),
        help="Comma-separated environment names (trainer mode only; env: RELIQUARY_ENVIRONMENTS)",
    ),
    http_host: str = typer.Option("0.0.0.0", help="HTTP bind address (trainer mode only)"),
    http_port: int = typer.Option(VALIDATOR_HTTP_PORT, help="HTTP listen port (trainer mode only)"),
    external_ip: str = typer.Option(
        "",
        help=(
            "Public IP this validator is reachable at. Published on-chain via "
            "serve_axon so miners can discover it through the metagraph. "
            "Leave empty to skip publishing (miners then need --validator-url). "
            "Trainer mode only."
        ),
    ),
    external_port: int = typer.Option(
        0,
        help="Public port to advertise on-chain; defaults to --http-port when 0. Trainer mode only.",
    ),
    hf_repo_id: str = typer.Option(
        os.getenv("RELIQUARY_HF_REPO_ID", DEFAULT_HF_REPO_ID),
        help=(
            "HuggingFace repo ID to publish checkpoints to (must be writable with HF_TOKEN), and the repo the "
            "remote signer's readiness must name. Env: RELIQUARY_HF_REPO_ID (an `rl supervise` controller "
            "inherits it)."
        ),
    ),
    resume_from: str = typer.Option(
        os.getenv("RELIQUARY_RESUME_FROM", ""),
        help=(
            "Resume trainer from a checkpoint instead of the base model. "
            "Accepts 'sha:<40-hex>' (HF commit on --hf-repo-id) or "
            "'path:<dir>' (local ckpt_<N> directory). Trainer mode only."
        ),
    ),
    log_level: str = typer.Option("INFO", help="Log level"),
    set_weights: Optional[bool] = typer.Option(
        None, "--set-weights/--no-set-weights",
        help="Submit weights from this process. Defaults to on for RL, off for corpus tasks; required in --no-train mode.",
    ),
):
    """Run Reliquary validator (trainer mode by default; --no-train for weight-only)."""
    if train:
        typer.echo("error: the trainer mode was removed; run the weight-only validator with --no-train", err=True)
        raise typer.Exit(code=2)
    if not train and set_weights is False:
        raise typer.BadParameter("--no-set-weights requires --train")
    setup_logging(log_level)
    logger = logging.getLogger("reliquary.cli")

    os.environ["BT_NETWORK"] = network
    os.environ["NETUID"] = str(netuid)

    # The RL environment mix (and the code grader) is resolved inside `_run`,
    # after the corpus branch: `--environments` defaults to an RL source a
    # corpus task's contract need not declare.
    if train:
        logger.info(
            "Starting Reliquary validator [trainer] (network=%s, netuid=%d, http=%s:%d)",
            network, netuid, http_host, http_port,
        )
    else:
        logger.info(
            "Starting Reliquary validator [weight-only] (network=%s, netuid=%d)",
            network, netuid,
        )

    async def _run():
        nonlocal resume_from
        from reliquary.infrastructure.chain import get_subtensor

        signer_client = None
        if os.environ.get("RELIQUARY_SIGNER_URL", "").strip():
            from reliquary.signer.client import RemoteSignerClient

            signer_client = RemoteSignerClient.from_environment(
                network=network,
                netuid=netuid,
                repo_id=hf_repo_id,
            )
            health = await asyncio.to_thread(signer_client.assert_ready)
            wallet = signer_client.public_wallet
            logger.info(
                "Remote signer ready (hotkey=%s protocol=%d)",
                health.signer_hotkey,
                health.protocol_version,
            )
        else:
            import bittensor as bt

            wallet_kwargs = {"name": wallet_name, "hotkey": hotkey}
            if wallet_path:
                wallet_kwargs["path"] = wallet_path
            wallet = bt.Wallet(**wallet_kwargs)
        subtensor = await get_subtensor()

        from reliquary.validator.weight_only import WeightOnlyValidator

        validator = WeightOnlyValidator(
            wallet=wallet,
            netuid=netuid,
            signer_client=signer_client,
        )
        await validator.run()

    _run_validator_event_loop(_run())


if __name__ == "__main__":
    app()
