"""Everything the agent has played so far, as transitions a learner can train on.

The harness keeps two records of a run: the frames, in the workspace, and a private
line per action beside the environment (`<env_dir>/steps.jsonl`, written by
cc_craftax's act.py). This joins them into one transition per action:

    (x_t, a_t, x_t+1)   x_t the frame before the action, x_t+1 the frame it produced

**One episode per life.** A transition never crosses a death. The action that ends a
life keeps its own row, (x_t, fatal action, death frame): the environment runs without
auto-reset and the harness writes the death frame before it restarts. What is never
formed is death frame -> first frame of the next life, which is the harness's reset
and has no action.

**Frames are content-addressed.** The harness names frames by action number
(`frames/000123.png`). A learned perception is handed the path, and a step-numbered
path is a side channel: P could open its successor by arithmetic
(offline_learning/craftax_drive.py). So every frame is linked into
`<online_dir>/frames/<sha256>.png` and the learner only ever sees those names.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

STEPS = "steps.jsonl"
FIRST_FRAME = "frames/000000.png"  # the Craftax harness; the grid harness's is .txt


@dataclass
class Row:
    """One transition: the action `t` (1-based, the harness's action number)."""

    t: int
    action: str
    x_t: str  # content-addressed path of the frame before the action
    x_t1: str  # ... and of the frame it produced (the death frame, for a fatal action)
    life: int
    segment: int  # pauses taken before this action: update k trains on segment k-1
    reward: float = 0.0
    died: bool = False
    level: bool = False  # first arrival at a new deepest level
    unlocks: list[str] = field(default_factory=list)  # private: analysis only
    first_seen: bool = False  # the first time this action was ever played
    index: int = 0  # row of this transition in its life's trajectory.csv

    @property
    def key(self) -> tuple[str, int]:
        """What rexpure's --pin-train-file names a row by."""
        return (f"episode_{self.life}", self.index)

    @property
    def unlock(self) -> bool:
        return bool(self.unlocks)

    @property
    def identical(self) -> bool:
        return self.x_t == self.x_t1


@dataclass
class Life:
    index: int
    rows: list[Row]
    last: str  # the frame the life ended in (death) or is at now (still alive)
    ended: bool


def read_steps(env_dir: Path, upto: int | None = None) -> list[dict]:
    path = Path(env_dir) / STEPS
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist — the harness writes it (act.py)")
    steps = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if upto is not None:
        steps = [s for s in steps if s["t"] <= upto]
    ts = [s["t"] for s in steps]
    if ts != list(range(1, len(ts) + 1)):
        raise ValueError(f"{path}: actions are not 1..n in order")
    return steps


class FrameStore:
    """Content-addressed hardlinks of the workspace's frames, hashed once each."""

    def __init__(self, workspace: Path, online_dir: Path):
        self.ws = Path(workspace)
        self.dir = Path(online_dir) / "frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = Path(online_dir) / "frame_index.json"
        self.index = (json.loads(self.index_path.read_text())
                      if self.index_path.exists() else {})

    def __call__(self, rel: str) -> str:
        if rel in self.index:
            return self.index[rel]
        src = self.ws / rel
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        dst = self.dir / f"{digest}.png"
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
        self.index[rel] = str(dst.resolve())
        return self.index[rel]

    def save(self) -> None:
        self.index_path.write_text(json.dumps(self.index))


class TextFrames:
    """The grid harness's boards, read as the text P is handed: no path, so no side
    channel through a step-numbered name, and nothing to hash or link."""

    def __init__(self, workspace: Path):
        self.ws = Path(workspace)
        self.cache: dict[str, str] = {}

    def __call__(self, rel: str) -> str:
        if rel not in self.cache:
            self.cache[rel] = (self.ws / rel).read_text().strip() + "\n"
        return self.cache[rel]

    def save(self) -> None:
        pass


def build(steps: list[dict], frame, first: str = FIRST_FRAME) -> list[Life]:
    """Lives of transitions from the per-action record. `frame(rel) -> path` names a
    workspace frame the way the learner will see it.

    `first_seen` is per verb: a click on a cell never clicked before is not a new
    mechanic, and counting it as one would make every click an event row."""
    lives: list[Life] = []
    before, seen = first, set()
    current: Life | None = None
    for s in steps:
        if current is None or current.index != s["life"]:
            current = Life(index=s["life"], rows=[], last="", ended=False)
            lives.append(current)
        died = not s["alive"]
        row = Row(
            t=s["t"], action=s["action"], x_t=frame(before), x_t1=frame(s["after"]),
            life=s["life"], segment=s["segment"], reward=float(s["reward"]), died=died,
            level="level" in s.get("events", []), unlocks=list(s.get("unlocks", [])),
            first_seen=s["action"].split(":")[0] not in seen, index=len(current.rows),
        )
        seen.add(s["action"].split(":")[0])
        current.rows.append(row)
        current.last, current.ended = row.x_t1, died
        before = s["restart"] if died else s["after"]
    return lives


def rows(lives: list[Life]) -> list[Row]:
    return [r for life in lives for r in life.rows]
