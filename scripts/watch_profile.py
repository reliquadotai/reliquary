"""Times the parts of one read of the payout watch. Reads only; prints durations and counts, never a value."""
import asyncio, functools, os, sys, time

from reliquary.ledger import archive_node, plan_check, sources, surplus, watch
from scripts import payout_watch_r2_bundle as bundle

T0 = time.time()


def say(*words):
    print(f"[{time.time() - T0:7.1f}s]", *words, file=sys.stderr, flush=True)


def timed(owner, name, label=None, size=None):
    real = getattr(owner, name)

    @functools.wraps(real)
    async def run(*args, **kwargs):
        start = time.time()
        try:
            found = await real(*args, **kwargs)
        except Exception as exc:
            say(label or name, "failed after", round(time.time() - start, 1), "s:", type(exc).__name__)
            raise
        say(label or name, round(time.time() - start, 1), "s", "" if size is None else size(found))
        return found
    setattr(owner, name, run)


timed(sources.BucketArchives, "refs", "archives", size=lambda found: f"({len(found)} archives)")
timed(sources.BucketArchives, "closings", "closings", size=lambda found: f"({len(found.found)} closings)")
timed(surplus, "drain_evidence", size=lambda found: f"({len(found[1])} jobs asked)")
timed(sources, "read_registry_ceilings", "registry")
timed(plan_check, "executions_on_chain", "executions", size=lambda found: f"({len(found[0])} executed)")
timed(plan_check, "read_burn_surplus", "burn surplus")
timed(plan_check, "recompute", "the whole plan", size=lambda plan: f"({len(plan.owners)} obligations' owners)")
timed(watch, "archive_reaches", "waited for the head")
# The provider's public address: 5 requests a second.
archive_node.BACKUP_REQUESTS_PER_SECOND = 4.5
watch.PLAN_TIMEOUT_SECONDS = 1_100.0
spent = {"owners": [0, 0.0, 0.0, 0.0], "blocks": [0, 0.0, 0.0, 0.0]}


def counted(name, kind):
    real = getattr(plan_check.ArchiveChain, name)

    async def run(self, *args):
        start = time.time()
        found = await real(self, *args)
        row = spent[kind]
        row[0], row[1], row[2], row[3] = row[0] + 1, row[1] + time.time() - start, row[2] or start, time.time()
        return found
    setattr(plan_check.ArchiveChain, name, run)


counted("hotkey_owners", "owners")
counted("block_at", "blocks")
requests = {}


def counting():
    from async_substrate_interface import async_substrate

    real = async_substrate.Websocket.send

    async def send(self, payload):
        host = self.ws_url.split("://", 1)[-1].split("/", 1)[0]
        requests[host] = requests.get(host, 0) + 1
        return await real(self, payload)
    async_substrate.Websocket.send = send


counting()
code = bundle.main(sys.argv[1:])
say("requests", requests)
for kind, (calls, total, first, last) in spent.items():
    say(kind, calls, "calls", round(total, 1), "s added up,", round(last - first, 1), "s from first to last")
say("exit code", code)
sys.exit(0)
