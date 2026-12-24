"""Reliquary environment module.

Provides the Environment protocol and a factory function to instantiate
concrete environments by name.
"""

from reliquary.environment.abi import (
    EnvironmentAdapter,
    EnvironmentManifest,
    EnvironmentRegistry,
    TaskEnvelope,
    TrajectoryEnvelope,
    TrajectoryEvent,
)
from reliquary.environment.base import Environment
from reliquary.environment.agentic.base import EpisodeEnvironment


def load_environment(name: str) -> Environment | EpisodeEnvironment:
    """Return a concrete Environment instance for the given *name*.

    Raises:
        ValueError: if *name* is not a recognised environment.
    """
    from reliquary.environment.registry import get_environment_spec

    return get_environment_spec(name).create()


__all__ = ["Environment", "EnvironmentAdapter", "EnvironmentManifest", "EnvironmentRegistry", "TaskEnvelope",
    "TrajectoryEnvelope", "TrajectoryEvent", "EpisodeEnvironment", "load_environment"]
