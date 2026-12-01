"""The qualifier's episodes for an agentic version: a local gateway on the reward host (docs/design/2026-11-29-
agentic-customer-envs.md, "Qualification for an agentic version").

``LocalGatewayEpisodes.run(image, declared, script)`` serves the one task on reliquary-sandbox's own local gateway
(the real app, grader and signing; boxes on this host's Docker under runsc) as a gateway serves it in production,
the version's files written as a qualified version's would be, and plays the example as the agent: its ``script``
(one ``bash`` call, or one per command of a list), then finish. The score is the signed final record's reward. A run that ends ``aborted`` (or
any failure of ours) raises ``RewardInfrastructureError``: qualification retries it, never bills it.

The gateway entry reads its versions from ``RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR``, a process-wide setting: runs
are serialized. Never on a production gateway.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from reliquary.customer_env import parse_env_id
from reliquary.customer_env.episode_source import CUSTOMER_GATEWAY_ENV, GATEWAY_ENTRY
from reliquary.customer_env.runner import RewardInfrastructureError, ScoreResult

_RUN_LOCK = threading.Lock()
DIR_ENV = "RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR"


def write_version(root: Path, env_id: str, image: str | None, tasks: list[dict]) -> str:
    """The version's files as the gateway reads them (a qualified agentic record naming them; a Harbor version,
    ``image`` None, names one per task); its split."""
    env = parse_env_id(env_id)
    folder = root / env.account / env.name / env.sha256
    folder.mkdir(parents=True, exist_ok=True)
    body = b"".join(json.dumps(t, sort_keys=True, separators=(",", ":")).encode() + b"\n" for t in tasks)
    (folder / "tasks.jsonl").write_bytes(body)
    record = {"env_id": env_id, "account": env.account, "name": env.name, "sha256": env.sha256,
              "status": "qualified", "kind": "agentic", "image_digest": image,
              **({} if image else {"format": "harbor"}),
              "prompt_set": {"count": len(tasks), "sha256": hashlib.sha256(body).hexdigest()}}
    (folder / "record.json").write_text(json.dumps(record, sort_keys=True))
    return f"{env.account}/{env.name}@{env.sha256}"


EARNED = ("box_failed", "budget_exhausted", "expired")
"""Final statuses the example's own script caused: its box failed under it, or it ran past the session's
budgets or lifetime (a reference too long for the task's declared limits). A 0 it earned, not ours."""


def score_of(final: dict) -> ScoreResult:
    """The example's score from the signed final record: graded is its reward; an ``EARNED`` status is a 0 the
    example earned; anything else is ours."""
    status = final.get("status")
    if status == "graded" and isinstance(final.get("reward"), float):
        return ScoreResult(final["reward"])
    if status in EARNED:
        return ScoreResult(0.0, f"{status}: {final.get('reason') or ''}".rstrip(": ")[:200])
    raise RewardInfrastructureError(f"episode_{status}: {final.get('reason') or final.get('detail') or ''}"[:300])


def _docker_pull(image: str) -> None:
    """The gateway serves only images present here: pull the version's by digest (once; a no-op when present)."""
    import subprocess

    done = subprocess.run(["docker", "pull", "--quiet", image], capture_output=True, text=True, timeout=1800)
    if done.returncode != 0:
        raise RewardInfrastructureError(f"spawn_failed: pull failed: {done.stderr[-300:]}")


class LocalGatewayEpisodes:
    """``Qualifier.episodes`` over reliquary-sandbox's local gateway. ``gateway_options``: the local gateway's
    settings (``episode_helper_busybox``, ``episode_helper_busybox_sha256``, ``docker_host``, ...)."""

    def __init__(self, *, workdir: str | os.PathLike | None = None, run_episode=None, pull=None,
                 **gateway_options: Any) -> None:
        self._pull = pull or _docker_pull
        self._workdir = Path(workdir) if workdir is not None else None
        self._run_episode = run_episode or self._run_on_local_gateway
        self._options = gateway_options

    def run(self, image: str, declared: dict, script: str | list[str], *, env_id: str) -> ScoreResult:
        self._pull(image)
        if declared.get("verifier_image"):  # a Harbor task grading in an image of its own
            self._pull(declared["verifier_image"])
        with _RUN_LOCK, tempfile.TemporaryDirectory(prefix="customer-episode-", dir=self._workdir) as tmp:
            root = Path(tmp) / "versions"
            split = write_version(root, env_id, None if declared.get("format") == "harbor" else image,
                                  [declared])
            previous = os.environ.get(DIR_ENV)
            os.environ[DIR_ENV] = str(root)
            try:
                final = self._run_episode(Path(tmp) / "gateway", split=split, image=image, script=script,
                                          options=self._options)
            except RewardInfrastructureError:
                raise
            except Exception as exc:  # the local gateway, Docker, the image pull: ours
                raise RewardInfrastructureError(f"local_gateway: {type(exc).__name__}: {exc}"[:300]) from exc
            finally:
                if previous is None:
                    os.environ.pop(DIR_ENV, None)
                else:
                    os.environ[DIR_ENV] = previous
        return score_of(final)

    @staticmethod
    def _run_on_local_gateway(workdir: Path, *, split: str, image: str, script: str | list[str],
                              options: dict) -> dict:
        import asyncio

        from reliquary_sandbox_service.episodes.local_gateway import local_gateway, run_scripted_episode

        from reliquary_sandbox.episode_client import EpisodeClosed

        with local_gateway(workdir, envs={CUSTOMER_GATEWAY_ENV: GATEWAY_ENTRY}, images=[image],
                           **options) as gateway:
            try:
                episode = asyncio.run(run_scripted_episode(
                    gateway, env=CUSTOMER_GATEWAY_ENV, split=split, index=0,
                    calls=[("bash", {"command": c}) for c in ([script] if isinstance(script, str) else script)]))
            except EpisodeClosed as closed:  # ended before the script did: its signed final record says why
                if closed.final is None:
                    raise
                return dict(closed.final.get("body") or closed.final)
        return dict(episode.final)


__all__ = ["DIR_ENV", "LocalGatewayEpisodes", "score_of", "write_version"]
