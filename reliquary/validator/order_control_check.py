"""What the service image needs at run time, checked when it is built: ``python -m reliquary.validator.order_control_check``.

``docker/Dockerfile.order-control`` runs it after its installs. It needs no GPU and no network, prints a report and
exits 1 naming each piece that is missing or is not the one pinned."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable, Iterable

# What the services import beyond the base install: the drand draw of the partial audit, the model files and
# tokenizers read on CPU.
IMPORTS = ("bittensor_drand", "huggingface_hub", "transformers")


def _import(name: str) -> None:
    importlib.import_module(name)


def _verify_order_source(env: str) -> None:
    """A generation order's source: its package installed, its artifact verified, and its digest the catalog's
    (the one orders are qualified against)."""
    from reliquary.environment.agentic.external import verify_external_artifact
    from reliquary.environment.registry import ENVIRONMENT_SPECS
    from reliquary.protocol.environment_catalog import ENVIRONMENT_CATALOG

    spec = ENVIRONMENT_SPECS[env]
    verify_external_artifact(spec)
    pinned = getattr(ENVIRONMENT_CATALOG.get(env), "environment_manifest_sha256", None)
    if spec.environment_manifest_sha256 != pinned:
        raise ValueError(f"{env}: installed {spec.environment_manifest_sha256} is not the catalog's {pinned}")


def _verify_rl_environment(env: str) -> None:
    """An env a training order may name, loadable by its RL controller: an external one's package installed at the
    version and artifact the registry pins; a built-in one is checked against its manifest at import."""
    from reliquary.environment.agentic.external import verify_external_artifact
    from reliquary.environment.registry import ENVIRONMENT_SPECS

    spec = ENVIRONMENT_SPECS[env]
    if spec.external_distribution is not None:
        verify_external_artifact(spec)


def _results(names: Iterable[str], check: Callable[[str], None]) -> dict[str, str]:
    results = {}
    for name in names:
        try:
            check(name)
            results[name] = "ok"
        except Exception as exc:  # noqa: BLE001 - reported: one build names every missing piece
            results[name] = f"{type(exc).__name__}: {exc}"
    return results


def runtime_report() -> dict[str, dict[str, str]]:
    """``{"imports", "environments", "rl_environments"}``: each name with "ok" or why not. ``environments`` are the
    order sources (``eval.qualification.ORDER_ENVIRONMENTS``), ``rl_environments`` every env a training order may
    name (``admin.training.trainable_environments``)."""
    from reliquary.admin.training import trainable_environments
    from reliquary.eval.qualification import ORDER_ENVIRONMENTS

    return {"imports": _results(IMPORTS, _import),
            "environments": _results(sorted(ORDER_ENVIRONMENTS), _verify_order_source),
            "rl_environments": _results(trainable_environments(), _verify_rl_environment)}


def main() -> int:
    report = runtime_report()
    print(json.dumps(report, indent=2))
    failed = [f"{part}: {name}: {result}" for part, results in report.items()
              for name, result in results.items() if result != "ok"]
    for line in failed:
        print(f"MISSING {line}", file=sys.stderr)
    if failed:
        return 1
    print("ORDER_CONTROL_RUNTIME_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
