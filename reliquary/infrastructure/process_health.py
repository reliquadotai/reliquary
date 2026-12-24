"""Secret-free process lifecycle telemetry for long-lived validators.

The production trainer runs with ``cgroup: host`` so the unified cgroup path
must be resolved from ``/proc/self/cgroup`` instead of assuming
``/sys/fs/cgroup/pids.current`` exists at the mount root.  Collection is kept
off the request path by :class:`~reliquary.validator.server.ValidatorServer`.
"""

from __future__ import annotations


DEFAULT_GRADER_HEALTH_PATH = "/tmp/reliquary-grader-health.json"
PID_USAGE_WARNING_FRACTION = 0.40
PID_USAGE_RESTART_FRACTION = 0.50
ZOMBIE_WARNING_COUNT = 128
GRADER_HEALTH_STALE_SECONDS = 120.0

_GRADER_FIELDS = frozenset(
    {
        "server_pid",
        "started_at",
        "updated_at",
        "shutdown_complete",
        "pool_size",
        "workers_alive",
        "workers_idle",
        "workers_busy",
        "workers_spawned_total",
        "worker_restarts_total",
        "worker_recycles_total",
        "worker_terminations_total",
        "worker_reaped_total",
        "worker_reap_failures_total",
        "container_deletes_total",
        "container_delete_failures_total",
        "execution_backend",
        "runtime_id",
        "executor",
        "shadow",
        "retire_worker_after_batch",
    }
)
_KNOWN_INIT_NAMES = frozenset({"docker-init", "tini", "dumb-init"})
