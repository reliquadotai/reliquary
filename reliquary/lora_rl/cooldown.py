"""Which prompts a managed LoRA RL order draws again, from each group's rewards.

Each env is walked whole, pass after pass. A prompt whose group is **solved** (every reward at the top, 1.0 or more)
is blacklisted: no later pass draws it. Every other prompt (signal, or too hard now) comes back on the next pass. A
prompt drawn and waiting for its result (the async loop samples ahead) is drawn after the others. A group with the
same reward everywhere moves no weight (its advantage is zero); it stays in the training pass, which verifies (and so
pays) its samples. The book (blacklist and each env's walk cursor) is saved in the run's log path,
so a resumed run keeps it.
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

SOLVED_REWARD = 1.0
BOOK_FILE = "prompt-book.json"


class PromptBook:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.solved: dict[str, set[int]] = {}            # env -> blacklisted prompts
        self.cursor: dict[str, int] = {}                 # env -> next position of its walk
        self.flying: dict[str, set[int]] = {}            # env -> drawn, result not back yet (not saved)
        self.counts = {"solved": 0, "hard": 0, "signal": 0}
        if self.path is not None and self.path.exists():
            data = json.loads(self.path.read_text())
            self.solved = {env: {int(i) for i in rows} for env, rows in data["solved"].items()}
            self.cursor = {env: int(c) for env, c in data["cursor"].items()}
            self.counts.update(data.get("counts") or {})

    def ready(self, env: str, index: int, *, waiting: bool = True) -> bool:
        """Not solved; with ``waiting`` False, not waiting for its result either."""
        if int(index) in self.solved.get(env, ()):
            return False
        return waiting or int(index) not in self.flying.get(env, ())

    def drawn(self, env: str, index: int) -> None:
        self.flying.setdefault(env, set()).add(int(index))

    def record(self, env: str, index: int, rewards: Sequence[float]) -> str | None:
        """The group's outcome (``solved``, ``hard``, ``signal``); a solved prompt is blacklisted. None under two
        rewards."""
        self.flying.get(env, set()).discard(int(index))
        values = [float(r) for r in rewards]
        if len(values) < 2:
            return None
        if max(values) - min(values) > 1e-9:
            kind = "signal"
        elif min(values) >= SOLVED_REWARD:
            kind = "solved"
            self.solved.setdefault(env, set()).add(int(index))
        else:
            kind = "hard"
        self.counts[kind] += 1
        self.save()
        return kind

    def save(self) -> None:
        if self.path is None:
            return
        data = {"solved": {env: sorted(rows) for env, rows in self.solved.items()}, "cursor": self.cursor,
                "counts": self.counts}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True))
        os.replace(tmp, self.path)
