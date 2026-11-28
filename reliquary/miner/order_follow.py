"""Mining orders one after another (`reliquary corpus mine` without ``--job-id``).

The validator lists every order it serves with its state (``/corpus/jobs``, ``orders``). This loop picks an
open order, mines it in its own process (`reliquary corpus mine --job-id`, so the GPU is freed between
orders), and when that ends picks the next. While no order is open it fetches the model of one that is
starting, so the miner is ready when its audit card is.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

# How long to wait between two reads of the order list while nothing is open, and after a child that ended
# at once (a refused or failed start), so a broken order is not restarted in a loop.
IDLE_SECONDS = 30.0
QUICK_EXIT_SECONDS = 60.0

# Orders priced by contract (both followers). A child holding no contract there outside a window exits
# UNCONTRACTED_EXIT_CODE (its order waits for a window, or UNCONTRACTED_RECHECK_SECONDS without this hotkey's own
# view); one leaving its contract exits EXITED_EXIT_CODE (never started again). A contract held and left without
# leases is charged as a disappearance: such an order is mined first.
UNCONTRACTED_EXIT_CODE = 75
EXITED_EXIT_CODE = 76
UNCONTRACTED_RECHECK_SECONDS = 600.0
CONTRACT_WINDOW_PHASES = ("bidding", "topup")
HELD, WINDOW, UNCONTRACTED, EXITING, UNKNOWN = "held", "window", "uncontracted", "exiting", "unknown"


def contract_standing(order: Mapping, own_view: Callable[[str], Mapping | None] | None) -> str | None:
    """None for an order not priced by contract; else this hotkey's standing there from its own view
    (``http_own_view``): ``HELD`` (a live contract), ``EXITING``, ``WINDOW`` (none, a window open: bid),
    ``UNCONTRACTED`` (none, no window), or ``UNKNOWN`` (no view)."""
    if (order.get("auction") or {}).get("pricing") != "contract":
        return None
    view = None
    if own_view is not None:
        try:
            view = own_view(str(order.get("job_id")))
        except Exception:  # noqa: BLE001 - unknown: as without the route
            logger.info("order %s: this hotkey's view is unreadable", order.get("job_id"), exc_info=True)
    if not isinstance(view, Mapping) or "contract" not in view:
        return UNKNOWN
    contract = view.get("contract")
    if isinstance(contract, Mapping):
        return EXITING if contract.get("state") == "exiting" else HELD
    return WINDOW if view.get("phase") in CONTRACT_WINDOW_PHASES else UNCONTRACTED


def http_own_view(validator_url: str, hotkey: str) -> Callable[[str], Mapping | None]:
    """``own_view`` over ``GET /corpus/jobs/<job_id>/auction?hotkey=``: None when the order has no such view."""
    import httpx

    http = httpx.Client(base_url=validator_url, timeout=30.0)

    def own_view(job_id: str) -> Mapping | None:
        response = http.get(f"/corpus/jobs/{job_id}/auction", params={"hotkey": hotkey})
        if response.status_code != 200:
            return None
        return response.json()

    return own_view


def model_of(order: Mapping) -> str | None:
    if not order.get("model") or not order.get("revision"):
        return None
    return f"{order['model']}@{order['revision']}"


def choose_order(orders: Sequence[Mapping], *, current: str | None = None,
                 skip: frozenset[str] = frozenset(),
                 held: frozenset[str] = frozenset()) -> tuple[str | None, str | None]:
    """The order to mine now, or None, and a model to fetch ahead (``repo@revision``), or None.

    Open orders first: one this hotkey holds a contract on (``held``), else one on the model already loaded, else
    the first listed. With none open, the first starting order's model is fetched ahead."""
    open_orders = [o for o in orders if o.get("state") == "open" and o.get("job_id") not in skip]
    for order in open_orders:
        if order.get("job_id") in held:
            return str(order["job_id"]), None
    for order in open_orders:
        if current is not None and model_of(order) == current:
            return str(order["job_id"]), None
    if open_orders:
        return str(open_orders[0]["job_id"]), None
    for order in orders:
        if order.get("state") == "starting" and model_of(order) is not None:
            return None, model_of(order)
    return None, None


def child_command(job_id: str, argv: Sequence[str]) -> list[str]:
    """This CLI, mining ``job_id`` with the options it was given."""
    return [sys.executable, "-m", "reliquary.cli.main", "corpus", "mine", *argv, "--leave-uncontracted",
            "--job-id", job_id]


def child_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The child takes its own job's contract: the parent's, if any, is dropped."""
    from reliquary.protocol.profiles import TASK_CONTRACT_ENV_VAR

    return {k: v for k, v in (os.environ if env is None else env).items() if k != TASK_CONTRACT_ENV_VAR}


def single_turn_filter(read_manifest: Callable[[str], Mapping]) -> Callable[[Mapping], bool]:
    """Whether a listed order is a single-turn one (`corpus mine`'s), read once from its manifest. An agentic
    (episode) order is `corpus mine-agentic`'s; an unreadable manifest is tried again next time."""
    kinds: dict[str, bool] = {}

    def takes(order: Mapping) -> bool:
        job_id = str(order.get("job_id") or "")
        if job_id not in kinds:
            try:
                kinds[job_id] = (read_manifest(job_id) or {}).get("episode") is None
            except Exception:  # noqa: BLE001 - its child would refuse it anyway
                logger.warning("order %s: its manifest is unreadable", job_id, exc_info=True)
                return True
            if not kinds[job_id]:
                logger.info("order %s is an agentic one: `reliquary corpus mine-agentic` mines it", job_id)
        return kinds[job_id]

    return takes


def follow_orders(*, list_orders: Callable[[], list[dict] | None], mine: Callable[[str], int],
                  fetch: Callable[[str], None], sleep: Callable[[float], None] = time.sleep,
                  clock: Callable[[], float] = time.monotonic, rounds: int | None = None,
                  takes: Callable[[Mapping], bool] | None = None,
                  own_view: Callable[[str], Mapping | None] | None = None) -> None:
    """Mine open orders one after another; ``rounds`` bounds the loop (tests). ``takes`` keeps the orders this
    loop mines (`single_turn_filter`); None, every listed one. ``own_view``: this hotkey's view of an order priced
    by contract (``contract_standing``)."""
    current: str | None = None
    fetched: set[str] = set()
    # Orders whose child ended at once, skipped while another is open.
    failed: set[str] = set()
    # Orders priced by contract: left (never again), and left uncontracted (when).
    exited: set[str] = set()
    uncontracted: dict[str, float] = {}
    done = 0
    while rounds is None or done < rounds:
        done += 1
        try:
            orders = list_orders()
        except Exception:
            logger.warning("the order list is unreadable; retrying", exc_info=True)
            sleep(IDLE_SECONDS)
            continue
        if orders is None:
            logger.warning("the validator lists no orders (an older validator): pass --job-id")
            return
        if takes is not None:
            orders = [order for order in orders if order.get("state") not in ("open", "starting") or takes(order)]
        skip, held = set(failed) | exited, set()
        for order in orders:
            if order.get("state") != "open":
                continue
            standing = contract_standing(order, own_view)
            job = str(order.get("job_id"))
            if standing == HELD:
                held.add(job)
            elif standing == EXITING:
                exited.add(job)
                skip.add(job)
            elif standing == UNCONTRACTED or (
                    standing == UNKNOWN and clock() - uncontracted.get(job, -math.inf) < UNCONTRACTED_RECHECK_SECONDS):
                skip.add(job)
        job_id, ahead = choose_order(orders, current=current, skip=frozenset(skip), held=frozenset(held))
        if job_id is None:
            if ahead is not None and ahead not in fetched:
                logger.info("no open order; fetching %s for the one starting", ahead)
                try:
                    fetch(ahead)
                    fetched.add(ahead)
                except Exception:
                    logger.warning("fetching %s failed", ahead, exc_info=True)
            failed.clear()
            sleep(IDLE_SECONDS)
            continue
        order = next(o for o in orders if o.get("job_id") == job_id)
        logger.info("mining order %s (%s)", job_id, model_of(order))
        started = clock()
        code = mine(job_id)
        current = model_of(order) or current
        if code == EXITED_EXIT_CODE:
            exited.add(job_id)
            logger.info("order %s left: this hotkey is leaving its contract there", job_id)
        elif code == UNCONTRACTED_EXIT_CODE:
            uncontracted[job_id] = clock()
            logger.info("order %s left: this hotkey holds no contract there", job_id)
        elif code != 0 and clock() - started < QUICK_EXIT_SECONDS:
            logger.warning("order %s ended at once (exit %s); trying another", job_id, code)
            failed.add(job_id)
            sleep(IDLE_SECONDS)
        else:
            logger.info("order %s ended (exit %s)", job_id, code)


def run_child(job_id: str, argv: Sequence[str]) -> int:
    return subprocess.call(child_command(job_id, argv), env=child_env())


def fetch_model(model: str) -> None:
    from huggingface_hub import snapshot_download

    repo, revision = model.split("@", 1)
    snapshot_download(repo, revision=revision)
