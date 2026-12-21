"""The activation checks of an env added to a running run. Pure: the validator calls ``activation_problem`` in a
worker thread, first when it sees the request (it builds the env then, never at the window boundary) and again
at the boundary, and refuses the request with the first problem found.

Before anything of the package is imported (``before_import_problem``; the validator's prestage runs it too):

1. the package is on the owner's allowlist (``episode-packages.allow`` in the service folder: one
   ``name==version`` per line, or the full identity ``name==version+g<hash>.vfb<N>``, which then pins the code
   and not only the version), so a third-party env never runs in the validator process unreviewed;
2. its distribution name is plain (letters and digits joined by single ``-`` or ``_``, no ``.``), so its import
   module (the name with ``-`` -> ``_``, lowercased) is a plain identifier that pip's normalised name maps one to
   one, and that module is no standard-library module;
3. every per-env budget it declares is at most the order's: ``max_episode_tokens``, ``max_turns``,
   ``max_tokens_per_turn`` and each session budget (the values the trainer and the sandbox fleet were sized for);
4. the installed distributions (name, version, RECORD digest, read from their metadata only) are the ones this
   validator booted with plus, at most, the added distribution, whose only top-level name is its module, a name
   no other distribution claims: an install moved no dependency of an active env and shadows nothing.

Then:

5. the operator's attestation is a conformance GATE report of exactly this env (the format the sandbox's
   conformance ``--report`` writes): gate and passed true, no problem, real boxes, a full sample, the same env
   package identity, taskset entry, split and options, and the same image lock (``image_lock_sha256``: the
   lock's identity is not part of the package's code identity, so a gate run under another lock does not attest);
6. the env is installed on this validator: built through the bridge, its identity, image lock, manifest digest
   and row count are the entry's; its import module is exactly its distribution's and no active env's nor any
   order env's; and that module was not loaded earlier in this process at another identity (new files under a
   module already in memory need a validator restart);
7. installing it moved no active bridged env: each one's package on disk still has its pinned identity;
8. at least ``MIN_ACTIVATION_MACHINES`` fresh active machines could host its sessions (the open path's own
   filter, its image aside: identity, options, image lock, tools, caps against its budgets, token validity: the
   one the issuer gives the largest prepare timeout among a sample of the split's tasks), with
   at least ``min(images, ACTIVATION_MIN_IMAGES)`` locked images present, and at least
   ``min(rows, ACTIVATION_MIN_SERVABLE_TASKS)`` tasks of its RL split are servable (their image is held by such a
   machine under its lock). Each task's image is read once per manifest (``memo``, at most
   ``ACTIVATION_SCAN_MAX`` of them) and counted against the images served now.

A problem the validator cannot settle now is a ``NotYet`` (a ``str``): the request waits, it is not refused. That
is a shortfall in 8 on an incomplete or stale fleet view (``Fleet.view_complete``, the precommit route's rule),
and a transient error (``transient_error``: a timeout, a network error, an HTTP 429/5xx, an I/O errno) while
building the env or reading the installs or an active env's identity; any other failure is a verdict."""
from __future__ import annotations

import errno
import re

CONFORMANCE_GATE_SAMPLE = 32
MIN_ACTIVATION_MACHINES = 1
ACTIVATION_MIN_IMAGES = 32
ACTIVATION_MIN_SERVABLE_TASKS = 256
ACTIVATION_SCAN_MAX = 20_000
ACTIVATION_PREPARE_SAMPLE = 256             # tasks whose prepare timeout sizes the activation's token validity
ADDED_PACKAGES_FILE = "episode-packages.allow"
MAX_ALLOW_FILE_BYTES = 64 * 1024
EPISODE_LIMIT_FIELDS = ("max_episode_tokens", "max_turns", "max_tokens_per_turn")
_PLAIN_DISTRIBUTION = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\Z")
_VERIFIERS_TASKSETS = "verifiers.v1.tasksets."
_LISTED = 8                                 # differences named in one message
# What tells a failure that may pass by itself (it waits) from a verdict on the env (it is refused at once).
_PERMANENT_NAMES = frozenset({
    "FileNotFoundError", "PermissionError", "IsADirectoryError", "NotADirectoryError",
    "RepositoryNotFoundError", "GatedRepoError", "EntryNotFoundError", "RevisionNotFoundError",
    "DatasetNotFoundError", "ModuleNotFoundError", "ImportError",
})
_TRANSIENT_NAMES = frozenset({
    "TimeoutError", "ConnectionError", "LocalEntryNotFoundError",       # builtin, requests, the hub offline
    "Timeout", "ReadTimeout", "ConnectTimeout", "ChunkedEncodingError",  # requests
    "TimeoutException", "TransportError", "NetworkError", "RemoteProtocolError",   # httpx
    "ClientError", "ClientPayloadError", "ServerDisconnectedError",       # aiohttp (fsspec streaming)
})
_TRANSIENT_ERRNOS = frozenset(getattr(errno, name) for name in (
    "EIO", "EAGAIN", "EMFILE", "ENFILE", "EINTR", "ENOMEM", "EBUSY", "ETIMEDOUT", "ECONNRESET", "ECONNREFUSED",
    "ECONNABORTED", "ENETUNREACH", "ENETDOWN", "EHOSTUNREACH", "EPIPE") if hasattr(errno, name))


def _http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    for value in (getattr(response, "status_code", None), getattr(response, "status", None),
                  getattr(exc, "status", None), getattr(exc, "status_code", None)):
        if type(value) is int:
            return value
    return None


def _verdict(exc: BaseException) -> bool | None:
    """True: transient; False: permanent; None: this exception alone does not say."""
    names = {klass.__name__ for klass in type(exc).__mro__}
    if "LocalEntryNotFoundError" in names:       # a FileNotFoundError the hub raises when it cannot be reached
        return True
    status = _http_status(exc)
    if status is not None:
        return status == 429 or status >= 500
    if names & _PERMANENT_NAMES:
        return False
    if names & _TRANSIENT_NAMES:
        return True
    if isinstance(exc, OSError) and exc.errno in _TRANSIENT_ERRNOS:
        return True
    return None


def transient_error(exc: BaseException) -> bool:
    """Whether ``exc`` (a build, a download, a read) may pass by itself, so the add waits instead of being
    refused: a timeout, a connection or network error (builtin, requests, httpx, aiohttp), an HTTP 429 or 5xx, an
    I/O errno (EIO, EAGAIN, EMFILE...). A missing file or package, a permission, an HTTP 4xx (not found, gated,
    unauthorised) and anything else are verdicts. The cause chain is read when an exception alone does not say."""
    seen = 0
    current: BaseException | None = exc
    while current is not None and seen < 6:
        verdict = _verdict(current)
        if verdict is not None:
            return verdict
        current = current.__cause__ or current.__context__
        seen += 1
    return False


class NotYet(str):
    """A problem the validator cannot settle now (a stale or incomplete fleet view, an I/O error): the request
    waits and is checked again, it is never refused for it."""


__all__ = ["ACTIVATION_MIN_IMAGES", "ACTIVATION_MIN_SERVABLE_TASKS", "ACTIVATION_PREPARE_SAMPLE",
    "ACTIVATION_SCAN_MAX", "ADDED_PACKAGES_FILE", "CONFORMANCE_GATE_SAMPLE", "EPISODE_LIMIT_FIELDS",
    "MIN_ACTIVATION_MACHINES", "NotYet", "transient_error"]
