"""Run the payout announcement watch with its bucket key read from one secret, ``PAYOUT_WATCH_R2_BUNDLE``.

Run by ``.github/workflows/payout-watch.yml``'s read step in place of ``python -m reliquary.ledger.watch``, from the
checkout:

``python -m scripts.payout_watch_r2_bundle <watch.json> <the watch's arguments>``

The bundle is one JSON object, replaced whole by its renewal in one write: ``account_id`` (the R2 account, 32
hexadecimal characters), ``access_key_id``, ``secret_access_key`` and ``session_token`` (a temporary key and its
token), and ``expires_at`` (when that token expires: ISO 8601, in UTC). No other field.

- Set (any value but an empty one): every text it holds, at any depth, is masked in the run's log first
  (``::add-mask::``, on this step's own output), before anything reads it, in each form it can reach the log
  (``_forms``). Then it is checked: JSON, one object, each field named once, the five fields and no other, each a text
  UTF-8 can write with no space or control character, the account an R2 account id, the expiry an ISO 8601 time in
  UTC and still to come. Sound, it is the watch's only key: its four other fields become this
  process's ``R2_ACCOUNT_ID``, ``R2_ACCESS_KEY_ID``, ``R2_SECRET_ACCESS_KEY`` and ``R2_SESSION_TOKEN``, in place of
  whatever the step set there, and ``R2_ENDPOINT_URL`` is removed (the bundle's account names the endpoint). Not
  sound, the watch runs with none of those variables and does not read the bucket: where it reads it (``--archives
  r2``, with a payer), it says "cannot read", with what is wrong with the bundle and none of its values, and no other
  key is tried. Without a payer the watch reads no bucket, and the bundle is not said.
- Unset or empty: the step's ``R2_*`` variables, from the four ``PAYOUT_WATCH_R2_*`` secrets, as before the bundle.
  The two are never mixed.

The address of the watch's second archive node (``PAYOUT_WATCH_ARCHIVE_BACKUP``), when the step sets it, holds a
provider's key: that key is masked on its own too, and the watch reads the address from its environment.

The values reach the watch's process alone, as its environment: nothing is written to ``GITHUB_ENV`` or to a step's
outputs, and the bundle itself leaves that environment once read. What the watch prints goes to ``<watch.json>``, as
``> watch.json`` did; this script prints only the masks. Its exit code is the watch's.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from datetime import datetime, timezone

BUNDLE = "PAYOUT_WATCH_R2_BUNDLE"
# The bundle's key fields, each with the variable of the watch's process it becomes (reliquary.infrastructure.storage).
FIELDS = {"account_id": "R2_ACCOUNT_ID", "access_key_id": "R2_ACCESS_KEY_ID",
          "secret_access_key": "R2_SECRET_ACCESS_KEY", "session_token": "R2_SESSION_TOKEN"}
EXPIRES_AT = "expires_at"
NAMES = (*FIELDS, EXPIRES_AT)
# What the step may set beside the bundle: none of it is kept once the bundle is set, sound or not.
REPLACED = (*FIELDS.values(), "R2_ENDPOINT_URL")
ACCOUNT = re.compile(r"[0-9a-fA-F]{32}")
EXIT_USAGE = 64


class _Object(list):
    """A JSON object as its pairs, in order and each kept: a field named twice is seen."""


def _texts(value) -> list[str]:
    """Every text a JSON value holds, at any depth (the fields' names aside), in the order it holds them. Walked with
    a list, not by recursion: ``json.loads`` reads some thousands of levels, deeper than Python's recursion limit."""
    found, pending = [], [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, _Object):
            pending.extend(entry for _, entry in reversed(item))
        elif isinstance(item, list):
            pending.extend(reversed(item))
    return found


NOT_JSON = object()


def _parse(text: str):
    try:
        return json.loads(text, object_pairs_hook=_Object)
    except (ValueError, RecursionError):
        return NOT_JSON


def _escape(value: str) -> str:
    # As the runner reads a command's data back: a line break would end the command and print the rest.
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


# What UTF-8 cannot write: a surrogate on its own (from a JSON escape such as \ud800).
_UNWRITABLE = re.compile(r"[\ud800-\udfff]+")


def _writable(value: str) -> bool:
    return _UNWRITABLE.search(value) is None


def _forms(value: str) -> list[str]:
    """The forms in which a text can reach the run's log, which the runner reads as UTF-8:

    - the text itself, when UTF-8 can write it;
    - when it cannot: the text as Python writes it to stderr, in a repr and in a traceback, each such character as
      ``\\udXXX`` (``backslashreplace``), and each piece of the text around them, which any other writing leaves as
      it is (``replace``, ``ignore``, or ``surrogatepass``, whose bytes are not UTF-8 and which the runner reads as
      U+FFFD);
    - the text as JSON writes it (``json.dumps``: ASCII, escaped), the form the watch's result prints in the log;
    - each line of each, when it has several.
    """
    candidates = [value] if _writable(value) else \
        [value.encode("utf-8", "backslashreplace").decode("utf-8"), *_UNWRITABLE.split(value)]
    candidates.append(json.dumps(value)[1:-1])
    forms = []
    for candidate in candidates:
        lines = candidate.splitlines()
        forms += [candidate, *(lines if len(lines) > 1 else ())]
    return forms


def masks(text: str | None) -> list[str]:
    """The ``::add-mask::`` lines for every text the bundle holds, in each form it can reach the log (``_forms``):
    the whole secret is masked by the runner, its values once apart are not. Every line is one UTF-8 can write."""
    found = _parse(text) if text else None
    values: list[str] = []
    seen: set[str] = set()
    for value in _texts(found):
        for form in _forms(value):
            if form.strip() and form not in seen:
                seen.add(form)
                values.append(form)
    return [f"::add-mask::{_escape(value)}" for value in values]


def _write(line: str) -> None:
    """Print ``line`` whatever the output's encoding: what it cannot write is written as ``backslashreplace`` would."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(line.encode(encoding, "backslashreplace").decode(encoding), flush=True)


def _expiry(value: str) -> datetime | None:
    try:
        when = datetime.fromisoformat(value)
    except ValueError:
        return None
    if when.tzinfo is None or when.utcoffset().total_seconds() != 0:
        return None
    return when


def load(text: str | None, *, now: datetime | None = None) -> tuple[dict[str, str] | None, str | None]:
    """``(variables, None)`` for a sound bundle, ``(None, what is wrong)`` for one that is not, ``(None, None)`` for
    none (unset or empty). What is wrong names the fields, never a value."""
    if not text:
        return None, None
    found = _parse(text)
    if found is NOT_JSON:
        return None, f"{BUNDLE} is not JSON"
    if not isinstance(found, _Object):
        return None, f"{BUNDLE} is not a JSON object"
    names = [name for name, _ in found]
    problems = []
    if len(set(names)) != len(names):
        problems.append("it names a field more than once")
    if set(names) - set(NAMES):
        problems.append(f"it holds a field other than {', '.join(NAMES[:-1])} and {NAMES[-1]}")
    fields = dict(found)
    for name in NAMES:
        value = fields.get(name)
        if name not in fields:
            problems.append(f"it has no {name}")
        elif not isinstance(value, str):
            problems.append(f"its {name} is not a text")
        elif not value:
            problems.append(f"its {name} is empty")
        elif not _writable(value):
            problems.append(f"its {name} is not encodable in UTF-8")
        elif not value.isprintable() or any(c.isspace() for c in value):
            problems.append(f"its {name} holds a space or a control character")
        elif name == "account_id" and not ACCOUNT.fullmatch(value):
            problems.append("its account_id is not an R2 account id (32 hexadecimal characters)")
        elif name == EXPIRES_AT:
            expiry = _expiry(value)
            if expiry is None:
                problems.append(f"its {EXPIRES_AT} is not an ISO 8601 time in UTC")
            elif expiry <= (now or datetime.now(timezone.utc)):
                problems.append(f"it has expired: its {EXPIRES_AT} is not in the future")
    if problems:
        return None, f"{BUNDLE}: {'; '.join(problems)}"
    return {variable: fields[name] for name, variable in FIELDS.items()}, None


def unreadable(problem: str) -> str:
    """What the watch says, as something it cannot read, of a bundle that is not sound."""
    return (f"the bucket key cannot be loaded ({problem}): the archives are not read and the plan is not "
            "recomputed, and no other key is tried")


def _without_bucket(run, said: str):
    """``run`` with the bucket left unread: where the watch would read it, the plan is not recomputed and ``said``
    is the first thing it cannot read."""
    async def without(args):
        if args.archives != "r2":
            return await run(args)
        result = await run(argparse.Namespace(**{**vars(args), "archives": None}))
        result.unread.insert(0, said)
        return result
    return without


def main(argv: list[str], *, now: datetime | None = None, run=None) -> int:
    if not argv:
        print("usage: python -m scripts.payout_watch_r2_bundle <watch.json> <the watch's arguments>",
              file=sys.stderr)
        return EXIT_USAGE
    result_path, watch_argv = argv[0], argv[1:]
    text = os.environ.pop(BUNDLE, None)
    for line in masks(text):
        _write(line)
    variables, problem = load(text, now=now)
    from reliquary.ledger import watch
    from reliquary.ledger.plan_check import ARCHIVE_BACKUP_VARIABLE, address_keys

    # The second archive node's address is masked whole, as the secret it comes from; its key, on its own too.
    for key in address_keys(os.environ.get(ARCHIVE_BACKUP_VARIABLE)):
        _write(f"::add-mask::{_escape(key)}")

    run = run or watch._run
    if text:
        for name in REPLACED:
            os.environ.pop(name, None)
    if variables:
        os.environ.update(variables)
    if problem:
        run = _without_bucket(run, unreadable(problem))
    with open(result_path, "w") as result, contextlib.redirect_stdout(result):
        return watch.main(watch_argv, run=run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
