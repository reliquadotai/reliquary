"""Where the env hub plugs in: importing, qualifying and serving customer and catalog versions.

The hub (reliquary-envhub) is installed only on our own hosts: the admin host, and the hosts that serve episodes
of customer versions. It registers one object under the entry-point group ``reliquary.customer_envs``, named
``hub``, with:

* ``from_environment() -> envs | None``: the version index and qualifier this host is configured for;
* ``order_resolver(envs) -> resolve(env, account) | None``: a training order's check of its customer env;
* ``native_resolver(envs) -> name(env) | None`` (optional): a native version's catalog env name for a training
  order (None: not a native version; ValueError: it cannot train);
* ``add_routes(router, envs, *, deliveries, eval_store, load_tokenizer=None)``: the admin routes;
* ``open_source(env_id, *, env_package=None)``: an agentic version's episode task source;
* ``gateway_env_package() -> str``: the identity record 0 of a customer episode carries.

Without the hub, Catalyst still reads a version (ids, its record, its frozen rows; ``rl``, ``orders``,
``scoring``): miners and validators never need it. An admin host without it serves no customer env route, and
refuses orders on customer versions.
"""
from __future__ import annotations

import functools
import importlib.metadata
from typing import Any

GROUP = "reliquary.customer_envs"
NAME = "hub"


class HubMissing(ValueError):
    """This install has no env hub: customer versions are not imported, qualified or served here."""


@functools.cache
def hub() -> Any | None:
    """The installed hub, or None."""
    for entry in importlib.metadata.entry_points(group=GROUP):
        if entry.name == NAME:
            return entry.load()
    return None


def require() -> Any:
    found = hub()
    if found is None:
        raise HubMissing("customer versions need reliquary-envhub, which is not installed here")
    return found


__all__ = ["GROUP", "NAME", "HubMissing", "hub", "require"]
