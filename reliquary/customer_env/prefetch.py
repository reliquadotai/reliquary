"""An eval job's replies on a customer env, scored ahead of the grading that reads them one by one.

``eval/grading.py`` grades in order in one thread, and its source is part of the sealed sets' grader fingerprint
(``eval.protocol.grader_sha256``). So the replies are scored here a few at a time, before they reach it, into the
scorer's memo; a reply with no score here is simply asked again there.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Mapping
from typing import Any

from reliquary.customer_env import is_customer_env

PARALLEL = 4  # the reward host's cores
CHUNK = 64


class PrefetchedRows:
    """``rows`` (a ``JobRows``) unchanged, its customer env replies scored ``CHUNK`` at a time on the way."""

    def __init__(self, rows: Any, gradings: Mapping[str, Mapping], scorer: Any, *, thinking: bool) -> None:
        self._rows, self._gradings, self._scorer, self._thinking = rows, gradings, scorer, thinking

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rows, name)

    def _score(self, row: Any) -> None:
        from reliquary.eval.grading import answer_text
        from reliquary.orders.graders import MAX_ANSWER_CHARS

        grading = self._gradings.get(row.get("problem_id")) if isinstance(row, Mapping) else None
        if grading is None or not is_customer_env(grading.get("grader")):
            return
        answer = answer_text("text", row["completion"], thinking=self._thinking)
        if len(answer) <= MAX_ANSWER_CHARS:
            self._scorer.score_ahead(grading["grader"], grading["reference"], answer)

    async def __aiter__(self):
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(PARALLEL, thread_name_prefix="customer-score") as threads:
            async def ready(chunk):
                await asyncio.gather(*(loop.run_in_executor(threads, self._score, row) for row in chunk),
                                     return_exceptions=True)
                return chunk

            chunk: list = []
            async for row in self._rows:
                chunk.append(row)
                if len(chunk) >= CHUNK:
                    for done in await ready(chunk):
                        yield done
                    chunk = []
            for done in await ready(chunk):
                yield done


def prefetched(rows: Any, sets: Mapping[str, tuple[dict, list[dict]]], *, thinking: bool, scorer: Any = None) -> Any:
    """``rows`` with its customer env replies scored ahead; ``rows`` itself when no set row has such a grader."""
    from reliquary.eval.grading import JobRows

    gradings = {r["problem_id"]: r for _, found in sets.values() for r in found if is_customer_env(r.get("grader"))}
    if not gradings or not isinstance(rows, JobRows):
        return rows
    if scorer is None:
        from reliquary.customer_env.scoring import default_scorer

        scorer = default_scorer()
    return rows if scorer is None else PrefetchedRows(rows, gradings, scorer, thinking=thinking)
