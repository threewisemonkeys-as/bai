"""Which 100 transitions an update trains on: ~50 new, ~50 replayed.

Update k closes segment k-1: the ~200 actions since the previous pause. The batch is

  new half (<= 50)     from the closed segment: its event rows first (<= 20), then an
                       action-stratified fill
  replay half (<= 50)  from every earlier segment: forced events (<= 15), then the
                       same fill

and a half that runs short is made up from the other, so the batch is 100 whenever
the buffer holds 100 eligible rows. The first update has no earlier segment: all of
it comes from the first.

Eligibility: a run of more than three identical actions keeps its first two and its
last (the last is where a sleep or a walk ends; sleep is 25-50% of all actions) when
the harness asks for the cap (Craftax does; on the grid a repeated click is a repeated
state change, not a wait, so every row stays), and
rows whose two frames are identical are at most 5% of a batch. Nothing is dropped for
having a short context window: a row near a life's start keeps a shorter one.

Event rows, in priority order: a death (brought with up to 3 rows before it in its
life -- what kills unfolds over several steps, and the fatal row alone is ambiguous),
a first arrival at a new level, the first time an action was ever played (the only
record of a mechanic), and an unlock (reward >= 1). A reward below 1 is health
regenerating; it can pause a session but it does not make a row an event.

Only what the agent could see chooses rows: the reward, the restart, and which action
was played. `level` is the exception -- it is a trigger the operator chose, and it is
also visible in the frame.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from .buffer import Row

N_NEW, N_REPLAY = 50, 50
EVENTS_NEW, EVENTS_REPLAY = 20, 15
DEATH_CONTEXT = 3
IDENTICAL_SHARE = 0.05


def eligible(rows: list[Row], run_cap: bool = True) -> list[Row]:
    """The run cap: of more than three identical actions in a row, keep 2 + 1."""
    if not run_cap:
        return list(rows)
    out: list[Row] = []
    i = 0
    while i < len(rows):
        j = i
        while (j + 1 < len(rows) and rows[j + 1].action == rows[i].action
               and rows[j + 1].life == rows[i].life):
            j += 1
        run = rows[i:j + 1]
        out += run if len(run) <= 3 else run[:2] + run[-1:]
        i = j + 1
    return out


def event_kind(r: Row) -> int | None:
    """Priority of an event row (lower first), or None for an ordinary one."""
    if r.died:
        return 0
    if r.level:
        return 1
    if r.first_seen:
        return 2
    if r.unlock or r.reward >= 1:
        return 3
    return None


class Batch:
    def __init__(self, n_total: int):
        self.keys: list[tuple[str, int]] = []
        self.rows: list[Row] = []
        self.identical_cap = max(1, int(IDENTICAL_SHARE * n_total))
        self.identical = 0

    def add(self, r: Row) -> bool:
        if r.key in set(self.keys):
            return False
        if r.identical:
            if self.identical >= self.identical_cap:
                return False
            self.identical += 1
        self.keys.append(r.key)
        self.rows.append(r)
        return True


def take_events(pool: list[Row], every: dict, batch: Batch, limit: int) -> int:
    """Event rows of `pool`, most important and then most recent first."""
    taken = 0
    for r in sorted((r for r in pool if event_kind(r) is not None),
                    key=lambda r: (event_kind(r), -r.t)):
        group = [r]
        if r.died:
            group = [every[(r.life, r.index - d)] for d in range(DEATH_CONTEXT, 0, -1)
                     if (r.life, r.index - d) in every] + [r]
        group = [g for g in group if g.key not in set(batch.keys)]
        if not group or taken + len(group) > limit:
            continue
        for g in group:
            taken += batch.add(g)
    return taken


def take_stratified(pool: list[Row], batch: Batch, n: int, rng: random.Random) -> int:
    """Round-robin over actions, rarest first, uniform within an action."""
    left = [r for r in pool if r.key not in set(batch.keys)]
    by_action: dict[str, list[Row]] = defaultdict(list)
    for r in left:
        by_action[r.action].append(r)
    for rs in by_action.values():
        rng.shuffle(rs)
    order = sorted(by_action, key=lambda a: (len(by_action[a]), a))
    taken = 0
    while taken < n and any(by_action.values()):
        for a in order:
            if taken >= n:
                break
            while by_action[a]:
                if batch.add(by_action[a].pop()):
                    taken += 1
                    break
    return taken


def select(rows: list[Row], update: int, rng: random.Random,
           n_new: int = N_NEW, n_replay: int = N_REPLAY, run_cap: bool = True) -> dict:
    """The batch for update `update` (1-based), and what it is made of."""
    every = {(r.life, r.index): r for r in eligible(rows, run_cap)}
    pool = list(every.values())
    new = [r for r in pool if r.segment == update - 1]
    old = [r for r in pool if r.segment < update - 1]
    n_total = n_new + n_replay
    batch = Batch(n_total)

    ev_new = take_events(new, every, batch, EVENTS_NEW)
    got_new = ev_new + take_stratified(new, batch, n_new - ev_new, rng)
    ev_old = take_events(old, every, batch, EVENTS_REPLAY)
    got_old = ev_old + take_stratified(old, batch, n_replay - ev_old, rng)
    # A half that ran short is made up from the other.
    if got_new + got_old < n_total:
        got_old += take_stratified(old, batch, n_total - got_new - got_old, rng)
    if got_new + got_old < n_total:
        got_new += take_stratified(new, batch, n_total - got_new - got_old, rng)

    return {
        "update": update,
        "train": [list(k) for k in batch.keys],
        "composition": {
            "new": got_new, "new_events": ev_new, "replay": got_old,
            "replay_events": ev_old, "identical_frames": batch.identical,
            "eligible_new": len(new), "eligible_old": len(old),
            "actions": dict(Counter(r.action for r in batch.rows).most_common()),
            "events": dict(Counter(("death", "level", "first_seen", "unlock")[k]
                                   for r in batch.rows
                                   if (k := event_kind(r)) is not None)),
        },
    }


def segment_rows(rows: list[Row], update: int, run_cap: bool = True) -> list[Row]:
    """The eligible rows of the segment update `update` closes: what the current
    model is scored on before it is retrained (prequential)."""
    return [r for r in eligible(rows, run_cap) if r.segment == update - 1]
