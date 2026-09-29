#!/usr/bin/env python3
"""Human Craftax trajectories -> load_transitions-compatible drives, in two modalities.

The six human trajectories are the only record of human play this environment has (the
Drive link off the Craftax README, decoded by `cc_craftax/craftax-code/tools/humans.py`).
Unlike the AutumnBench human logs, which are action-only and have to be REPLAYED to
recover their frames, these pickles carry the full `EnvState` per step -- so X_t and
X_t+1 are read straight off disk and nothing here touches the engine's step function.

Two observation modalities, emitted from one pass over the states:

**ints** -- the integer preimage of `render_craftax_text`. Three 9x11 channels (the
same map/item/mob views the text renderer builds, under the same light mask, with the
same -1-for-darkness rule) plus a status vector, and NOTHING named. This is
deliberately the exact information the package's own text renderer has: it makes
`craftax_gold_perception.py` -- which is just the renderer's own lookup tables applied
to these integers -- an exact gold P, and so a real ceiling rather than an approximate
one.

**pixels** -- the path to the 704x832 frame `make_craftax_pixel_renderer` draws at
BLOCK_PIXEL_SIZE_HUMAN, which is what the Claude-Code agent in `cc_craftax` was given.
P receives the path and must open it. Nothing else in the learner changes: the whole
spine is string-typed, and `validate.run_perceive` hands `perceive()` whatever string
sits in the Observation column. The path is the only text P or F ever sees of a pixel
state, so it is named by the frame's content (`frames/<sha256>.png`, one flat store)
and says nothing about which drive or step it came from -- see the step-counter note
below, which a `<drive>/<step>.png` name would break.

`text` is also available (`--obs text`) as the package's own named rendering -- the
weakest arm scientifically, useful as a smoke-test upper bound.

**These two modalities do not carry the same information**, and the asymmetry is the
environment's rather than ours: the HUD in the pixel frame shows five meters and the
inventory, while the text channel additionally states xp, the three attributes, the
light level, the learned spells, ladder state and boss vulnerability. Trimming `ints`
to match the HUD would buy comparability at the cost of the exact gold P, which is the
worse trade. Say so wherever the two arms are compared.

Run it under the Craftax venv -- the package is not installed in the repo venv:

    cc_craftax/craftax-code/.env-venv/bin/python offline_learning/craftax_drive.py \
        --out offline_learning/craftax_data/run1_100 \
        --train run1:0:100 --test run6:0:100 --test run1:101:201

The first --test window is the primary held-out set (`test_run`): run6 is a different
world whose opening plays exactly run1's eight verbs, so it measures transfer to a new
map without also measuring mechanics the training window never shows. (run2's opening
is refused by the schema gate -- it spawns with an untrusted item in view.) The six runs
are six worlds; nothing records who played them, so no split here is a split by person.

The learner then reads the CSVs from the repo venv as usual, via the emitted
`dataset_paths.json`.

No step counter goes into an observation, on purpose: `validate.strip_autumn_obs_metadata`
documents the Step: stamp as a pure side channel, because contrastive-FD decoy frames
drawn from other moments are otherwise identifiable by their stamp alone. Craftax
observations carry no header at all, so there is nothing to strip and
`--keep-obs-metadata` makes no difference to them. In the pixel arm the stamp would
hide in the file name instead: with `test_d0/000042.png` the true next frame is
`000043.png` by arithmetic, and a P could open its successor off disk. Content-named
frames close both.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# JAX will otherwise take every core on the box to render a 9x11 window.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")

CSV_FIELDS = ["Step", "Action", "Reasoning", "Observation", "Auxiliary_Observation",
              "Reward", "Done"]

OBS_VARIANTS = ("ints", "pixels", "text")
DEFAULT_OBS = ("ints", "pixels")


class DriveError(RuntimeError):
    """Something about the source data is wrong. Never degrade, always raise."""


def shim() -> None:
    """Make a 2024 pickle loadable by a 2026 jax and a renamed package.

    The same three shims `tools/humans.py` documents. The third one -- that the stored
    achievement indices are an OLDER enum -- does not bite here: nothing in this file
    reads `state.achievements`, and the Action enum is unaffected (verified against the
    recorded position deltas; see `audit_actions`).
    """
    import craftax.craftax.constants as constants  # noqa: PLC0415
    import craftax.craftax.craftax_state as state  # noqa: PLC0415
    from jax._src.core import ShapedArray  # noqa: PLC0415

    sys.modules.setdefault("craftax.craftax_state", state)
    sys.modules.setdefault("craftax.constants", constants)
    update = ShapedArray.update
    ShapedArray.update = lambda self, **kw: update(
        self, **{k: v for k, v in kw.items() if k != "named_shape"}
    )


# --------------------------------------------------------------------------- #
# The ints modality
# --------------------------------------------------------------------------- #


def _views(state, C, jnp, jax):
    """The three 9x11 channels and the light mask, exactly as render_craftax_text
    builds them (renderer.py:915-1105). Reproduced rather than imported because the
    renderer only ever emits names, and the whole point of this modality is that it
    does not."""
    obs_dim = jnp.array([C.OBS_DIM[0], C.OBS_DIM[1]], dtype=jnp.int32)
    pad = C.MAX_OBS_DIM + 2
    tl = state.player_position - obs_dim // 2 + pad

    def window(plane, fill):
        return jax.lax.dynamic_slice(
            jnp.pad(plane, (pad, pad), constant_values=fill), tl, C.OBS_DIM)

    level = state.player_level
    blocks = window(state.map[level], C.BlockType.OUT_OF_BOUNDS.value)
    items = window(state.item_map[level], C.ItemType.NONE.value)
    lit = window(state.light_map[level], 0.0) > 0.05

    # Mobs: 5 classes x 8 types, flattened to one id per cell (0 = none, else 1+id),
    # matching the renderer's `mob_class_index * 8 + type_id` identifier.
    mobs = [[0] * C.OBS_DIM[1] for _ in range(C.OBS_DIM[0])]
    classes = (state.melee_mobs, state.passive_mobs, state.ranged_mobs,
               state.mob_projectiles, state.player_projectiles)
    half = (C.OBS_DIM[0] // 2, C.OBS_DIM[1] // 2)
    for class_index, group in enumerate(classes):
        position = group.position[level]
        mask = group.mask[level]
        type_id = group.type_id[level]
        for i in range(len(mask)):
            if not bool(mask[i]):
                continue
            r = int(position[i][0]) - int(state.player_position[0]) + half[0]
            c = int(position[i][1]) - int(state.player_position[1]) + half[1]
            if 0 <= r < C.OBS_DIM[0] and 0 <= c < C.OBS_DIM[1]:
                mobs[r][c] = 1 + class_index * 8 + int(type_id[i])
    return blocks, items, mobs, lit


def _status(state, C, is_boss_vulnerable) -> list:
    """The status vector, in the order render_craftax_text prints its fields.

    Dtype-preserving, because the renderer's f-strings are: a float32 field prints as
    `repr(float(x))` (`9.0`, `0.9910125732421875`) and an int32 field as an int. JSON
    keeps that distinction (`9.0` vs `9`) and round-trips a float's repr exactly, so a
    value written here is printed back by the gold P byte for byte. Rounding, or
    collapsing 9.0 to 9, would quietly make `ints` a lossy preimage.
    """
    inv = state.inventory

    def n(x):
        kind = getattr(getattr(x, "dtype", None), "kind", "i")
        return float(x) if kind == "f" else int(x)

    out = [n(inv.wood), n(inv.stone), n(inv.coal), n(inv.iron), n(inv.diamond),
           n(inv.sapphire), n(inv.ruby), n(inv.sapling), n(inv.torches),
           n(inv.arrows), n(inv.books),
           n(inv.pickaxe), n(inv.sword), n(state.sword_enchantment),
           n(inv.bow), n(state.bow_enchantment)]
    out += [n(inv.potions[i]) for i in range(6)]
    out += [n(inv.armour[i]) for i in range(4)]
    out += [n(state.armour_enchantments[i]) for i in range(4)]
    out += [n(state.player_health), n(state.player_food), n(state.player_drink),
            n(state.player_energy), n(state.player_mana), n(state.player_xp),
            n(state.player_dexterity), n(state.player_strength),
            n(state.player_intelligence)]
    out += [n(state.player_direction), n(state.light_level),
            int(bool(state.is_sleeping)), int(bool(state.is_resting)),
            int(bool(state.learned_spells[0])), int(bool(state.learned_spells[1]))]
    level = int(state.player_level)
    cleared = int(state.monsters_killed[level]) >= C.MONSTERS_KILLED_TO_CLEAR_LEVEL
    out += [level, int(cleared), int(bool(is_boss_vulnerable(state)))]
    return out


def obs_ints(state, C, jnp, jax, is_boss_vulnerable) -> str:
    """Three 9x11 integer channels + a status vector. -1 everywhere a cell is dark,
    which is the renderer's own "Darkness" rule and hides all three channels at once."""
    blocks, items, mobs, lit = _views(state, C, jnp, jax)
    g0, g1, g2 = [], [], []
    for r in range(C.OBS_DIM[0]):
        row0, row1, row2 = [], [], []
        for c in range(C.OBS_DIM[1]):
            if bool(lit[r, c]):
                row0.append(int(blocks[r, c]))
                row1.append(int(items[r, c]))
                row2.append(int(mobs[r][c]))
            else:
                row0.append(-1)
                row1.append(-1)
                row2.append(-1)
        g0.append(row0)
        g1.append(row1)
        g2.append(row2)

    def grid(rows):
        return "[" + ",".join(json.dumps(r, separators=(",", ":")) for r in rows) + "]"

    return (f"GRID0\n{grid(g0)}\nGRID1\n{grid(g1)}\nGRID2\n{grid(g2)}\n"
            f"VEC\n{json.dumps(_status(state, C, is_boss_vulnerable), separators=(',', ':'))}")


# --------------------------------------------------------------------------- #
# Which ids can be trusted
# --------------------------------------------------------------------------- #

# The id ranges every Craftax schema in the public history agrees on.
#
# The pickles predate the package restructure (2451ae8, 2024-03-26) -- they name
# `craftax.craftax_state` -- and they carry at least one id NO public schema has: an item
# id of 7, in every run from step 0, where ItemType has 2 entries at the initial commit
# (dc61751, 2024-02-02) and 5 from the public release (e8ccb43) through 1.6.1. So they
# were written under a private pre-release schema. What the public history does
# establish: dc61751 and 1.6.1 agree on BlockType 0-19 and Action 0-41, and dc61751's
# two items are a prefix of today's five. From block id 20 up, dc61751 still had the
# ladders and torch as BLOCKS (LADDER_DOWN=20, TORCH_ON_PATH=23, ...), so every later id
# means something else today.
#
# Outside these ranges the damage is silent in the pixel arm: the renderer gathers
# textures by id (`full_map_item_textures[item_index]`, renderer.py:290), and a JAX
# gather clamps an out-of-range index instead of raising -- item 7 would be drawn as
# whatever the last item texture is.
# The text renderer does raise -- which is how this was found -- but only for ids past
# the end of an enum, not for ids that are in range and reinterpreted.
#
# The data narrows it further. Item 7 is static in every run -- one cell on the surface,
# two on level 8, from step 0, never changing -- and sits on no ladder cell, so it is not
# today's LADDER_DOWN_BLOCKED (4, which never occurs: this schema opened ladders without
# a kill count). Items 2 and 3 are very likely today's LADDER_DOWN / LADDER_UP -- every 2
# sits on a `down_ladders` cell and every 3 on an `up_ladders` cell across all 36,698
# states of run1 and run2 -- but no current window needs them, so they stay untrusted
# until one does.
STABLE_BLOCK_IDS = 20
STABLE_ITEM_IDS = 2
STABLE_ACTION_IDS = 42

# The mob identifiers render_craftax_text names (class * 8 + type_id). 11-15 name
# nothing -- no class reaches them -- and the renderer returns None for them, so one of
# these in a cell would crash the text arm and clamp silently in the pixel arm.
NAMED_MOB_IDS = frozenset(range(11)) | frozenset(range(16, 40))

GOLD = Path(__file__).resolve().parent / "craftax_gold_perception.py"


def ids_in_view(state, C, jnp, jax) -> dict:
    """Every block, item and mob identifier the 9x11 view of this state carries --
    lit or not, since an id under darkness is still in the state the pixel renderer
    draws from."""
    blocks, items, mobs, _lit = _views(state, C, jnp, jax)
    return {
        "blocks": {int(v) for v in jnp.unique(blocks).tolist()},
        "items": {int(v) for v in jnp.unique(items).tolist()},
        "mobs": {m - 1 for row in mobs for m in row if m > 0},
    }


def untrusted(ids: dict) -> list[str]:
    """What, if anything, in one state's view falls outside the trusted schema."""
    bad = [f"block {b}" for b in sorted(ids["blocks"]) if b >= STABLE_BLOCK_IDS]
    bad += [f"item {i}" for i in sorted(ids["items"]) if i >= STABLE_ITEM_IDS]
    bad += [f"mob {m}" for m in sorted(ids["mobs"]) if m not in NAMED_MOB_IDS]
    return bad


def load_gold():
    if not GOLD.exists():
        raise DriveError(
            f"{GOLD.name} is missing -- generate it with "
            "offline_learning/scripts/gen_craftax_gold_perception.py")
    ns: dict = {}
    exec(GOLD.read_text(), ns)  # noqa: S102 -- exactly what validate.run_perceive does
    return ns["perceive"]


def selfcheck(C, jnp, jax, is_boss_vulnerable, render_text) -> dict:
    """Is `obs_ints` the integer preimage of `render_craftax_text`? Prove it before
    writing a single row.

    Checked as `gold(obs_ints(s)) == render_craftax_text(s)` on states from TODAY'S
    engine, never on the human pickles: this is a property of the code in this file, and
    the pickles' schema is only partly known (see STABLE_BLOCK_IDS), so a mismatch on
    them could not be told apart from a schema difference.

    The surface alone never exercises darkness or items, so every underground level is
    visited too, with the player standing on that level's up-ladder: world generation
    lights a patch around it and leaves the rest dark, so one 9x11 view straddles both,
    and the ladder itself is an item. Noops let mobs spawn. The check refuses to pass if
    any of the three branches went unexercised, since then it proved nothing about it.
    """
    from craftax.craftax_env import make_craftax_env_from_name  # noqa: PLC0415

    gold = load_gold()
    env = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
    params = env.default_params
    step = jax.jit(env.step)
    tally = {"states": 0, "dark_cells": 0, "item_cells": 0, "mob_cells": 0,
             "levels": []}
    for seed in (0, 1):
        key = jax.random.PRNGKey(seed)
        _, base = env.reset(key, params)
        for level in range(int(base.map.shape[0])):
            state = base if level == 0 else base.replace(
                player_level=jnp.asarray(level, dtype=base.player_level.dtype),
                player_position=base.up_ladders[level])
            for k in range(16):
                if k % 4 == 0:
                    obs = obs_ints(state, C, jnp, jax, is_boss_vulnerable)
                    got, want = gold([obs]), render_text(state)
                    if got != want:
                        diff = next((f"{a!r} != {b!r}" for a, b in
                                     zip(got.splitlines(), want.splitlines()) if a != b),
                                    "lengths differ")
                        raise DriveError(
                            f"selfcheck: ints is not the preimage of the text render "
                            f"(seed {seed}, level {level}, step {k}): {diff}")
                    g0 = obs.split("GRID0\n", 1)[1].split("\n", 1)[0]
                    g1 = obs.split("GRID1\n", 1)[1].split("\n", 1)[0]
                    g2 = obs.split("GRID2\n", 1)[1].split("\n", 1)[0]
                    cells = [json.loads(g) for g in (g0, g1, g2)]
                    for r in range(C.OBS_DIM[0]):
                        for c in range(C.OBS_DIM[1]):
                            tally["dark_cells"] += cells[0][r][c] == -1
                            tally["item_cells"] += cells[1][r][c] > 0
                            tally["mob_cells"] += cells[2][r][c] > 0
                    tally["states"] += 1
                noop_key = jax.random.fold_in(key, 1000 * level + k)
                _, state, _, done, _ = step(noop_key, state, 0, params)
                if bool(done):
                    break
            if level not in tally["levels"]:
                tally["levels"].append(level)
    for branch in ("dark_cells", "item_cells", "mob_cells"):
        if not tally[branch]:
            raise DriveError(f"selfcheck exercised no {branch}, so it proves nothing "
                             "about that branch")
    return tally


# --------------------------------------------------------------------------- #
# Windows over a run
# --------------------------------------------------------------------------- #


@dataclass
class Window:
    """One named slice of one human run: `run1:0:100` -> drive `train_d0`."""

    drive: str
    run: str
    start: int
    stop: int
    role: str  # "train" | "test"

    @property
    def spec(self) -> str:
        return f"{self.run}:{self.start}:{self.stop}"


def parse_window(raw: str, drive: str, role: str) -> Window:
    parts = raw.split(":")
    if len(parts) != 3:
        raise DriveError(f"{raw!r} is not <run>:<start>:<stop>")
    run, start, stop = parts[0], int(parts[1]), int(parts[2])
    if stop <= start:
        raise DriveError(f"{raw!r} is empty: stop must exceed start")
    return Window(drive=drive, run=run, start=start, stop=stop, role=role)


def audit_actions(actions, states, names) -> dict:
    """Do the recorded action indices still mean what today's enum says?

    The achievement indices in these pickles are an older enum -- `tools/humans.py`
    documents that trap. This is the corresponding check for actions, and it is cheap
    because the four movement verbs have a signature nothing else has: each must move
    the player by its own unit vector whenever it moves it at all. A move that lands on
    (0,0) is a blocked move and is not evidence either way.

    A window that contains no movement at all yields no evidence either way, which is
    why the run-level audit in `main` is the one that gates: over a whole run there are
    thousands of moves, and a per-window count of zero says nothing.
    """
    expected = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
    moved, agreed, blocked = 0, 0, 0
    for i, a in enumerate(actions):
        want = expected.get(names[int(a)])
        if want is None:
            continue
        p1, p2 = states[i].player_position, states[i + 1].player_position
        delta = (int(p2[0]) - int(p1[0]), int(p2[1]) - int(p1[1]))
        if delta == (0, 0):
            blocked += 1
            continue
        moved += 1
        agreed += int(delta == want)
    return {"moves": moved, "agreeing": agreed, "disagreeing": moved - agreed,
            "blocked": blocked}


def episodes_of(window: Window, done) -> list[tuple[int, int]]:
    """Split a window at death boundaries, the way the Autumn recipe splits at resets.

    A human death restarts the world, so the state after a `done` step belongs to a
    different life and the pair across that seam is not a transition. Returns absolute
    [start, stop) spans, each of which becomes its own episode_<n> directory -- which
    also stops `load_transitions`' context walk from stepping over the seam.
    """
    spans, start = [], window.start
    for t in range(window.start, window.stop):
        if bool(done[t]):
            spans.append((start, t + 1))
            start = t + 1
    if start < window.stop:
        spans.append((start, window.stop))
    return spans


# --------------------------------------------------------------------------- #
# Emit
# --------------------------------------------------------------------------- #


def write_episode(rows: list[dict], ep_dir: Path) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10_000_000)
    with (ep_dir / "trajectory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def emit(window: Window, data: dict, out_root: Path, variants: tuple[str, ...],
         renderers: dict, force: bool) -> dict:
    """Write one drive, in every requested modality. Returns its manifest entry."""
    states, actions, rewards, done = (data["state"], data["action"],
                                      data["reward"], data["done"])
    if window.stop + 1 > len(states):
        raise DriveError(
            f"{window.spec}: needs states up to {window.stop} but {window.run} has "
            f"{len(states) - 1} steps")

    spans = episodes_of(window, done)
    names = renderers["action_names"]
    # Counted off the action array, not off the rows: the row loop runs once per
    # modality and skips episodes that already exist, so counting there would double
    # under `--obs ints,pixels` and under-count on a re-run.
    counts: dict = {}
    for lo, hi in spans:
        for t in range(lo, hi):
            if int(actions[t]) >= STABLE_ACTION_IDS:
                raise DriveError(f"{window.spec}: step {t} plays action id "
                                 f"{int(actions[t])}, outside the trusted schema")
            verb = names[int(actions[t])]
            counts[verb] = counts.get(verb, 0) + 1

    # Every state the window will write -- the terminal one included -- must sit inside
    # the trusted schema, and this runs before any row is written so a refused window
    # leaves nothing half-built behind.
    seen = {"blocks": set(), "items": set(), "mobs": set()}
    for lo, hi in spans:
        for t in range(lo, hi + 1):
            ids = renderers["view_ids"](states[t])
            bad = untrusted(ids)
            if bad:
                raise DriveError(
                    f"{window.spec}: step {t} shows {', '.join(bad)} -- outside the id "
                    "range every public Craftax schema agrees on, so neither its name "
                    "nor its texture can be trusted (see STABLE_BLOCK_IDS)")
            for kind in seen:
                seen[kind] |= ids[kind]
    frames_written = 0

    for variant in variants:
        drive_dir = out_root / variant / "drives" / window.drive
        for index, (lo, hi) in enumerate(spans):
            ep_dir = drive_dir / f"episode_{index}"
            if (ep_dir / "trajectory.csv").exists() and not force:
                continue
            rows = []
            for t in range(lo, hi + 1):
                terminal = t == hi
                action = "" if terminal else names[int(actions[t])]
                rows.append({
                    "Step": t - lo,
                    "Action": action,
                    "Reasoning": "human",
                    "Observation": renderers[variant](states[t], window, t),
                    "Auxiliary_Observation": "",
                    "Reward": 0.0 if terminal else float(rewards[t]),
                    "Done": terminal or bool(done[t]),
                })
            write_episode(rows, ep_dir)
            if variant == "pixels":
                frames_written += len(rows)

    return {
        "drive": window.drive, "role": window.role, "source": window.spec,
        "run": window.run, "start": window.start, "stop": window.stop,
        "episodes": [{"index": i, "start": lo, "stop": hi, "transitions": hi - lo}
                     for i, (lo, hi) in enumerate(spans)],
        "transitions": sum(hi - lo for lo, hi in spans),
        "action_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "ids_in_view": {kind: sorted(v) for kind, v in seen.items()},
        "action_enum_evidence": audit_actions(actions[window.start:window.stop],
                                              states[window.start:window.stop + 1],
                                              names),
        "frames_written": frames_written,
    }


def dataset_paths(out_root: Path, variant: str, manifest: dict, names) -> dict:
    """The --run/--test-run strings, in the shape human_replay.py emits.

    No context_source_run: these drives are full episodes, so `load_transitions`
    resolves the K-step window inside the same CSV and the verbatim backfill gate --
    which exists for 2-row curated slices -- has nothing to do. At n=100 there is no
    pool size to control, so slicing would add a failure mode and buy nothing.

    `test_run` is the FIRST --test window alone, not all of them joined. `build_data`
    pools every --test-run directory into one balanced sample, which is right for
    human_replay's test drives (same regime, different users) and wrong here, where
    each test window is a different KIND of held-out -- another world, or a later
    stretch of the training world. Pooled, they would report one number that means
    neither. `test_runs` names every test drive so each can be scored on its own.
    """
    base = (out_root / variant / "drives").resolve()
    tests = [d for d in manifest["drives"] if d["role"] == "test"]
    return {
        "run": ",".join(str(base / d["drive"]) for d in manifest["drives"]
                        if d["role"] == "train"),
        "test_run": str(base / tests[0]["drive"]) if tests else "",
        "test_runs": {d["drive"]: {"path": str(base / d["drive"]), "source": d["source"]}
                      for d in tests},
        "actions": ",".join(names),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--human-dir", default=str(Path.home() / "craftax-human"),
                        help="directory of run*.pbz2 (default ~/craftax-human)")
    parser.add_argument("--out", required=True, help="dataset root to write")
    parser.add_argument("--train", action="append", default=[], metavar="RUN:START:STOP",
                        help="a training window, repeatable (e.g. run1:0:100)")
    parser.add_argument("--test", action="append", default=[], metavar="RUN:START:STOP",
                        help="a held-out window, repeatable")
    parser.add_argument("--obs", default=",".join(DEFAULT_OBS),
                        help=f"comma-separated subset of {OBS_VARIANTS}")
    parser.add_argument("--force", action="store_true",
                        help="rewrite episodes that already exist")
    args = parser.parse_args()

    variants = tuple(dict.fromkeys(filter(None, args.obs.split(","))))
    for v in variants:
        if v not in OBS_VARIANTS:
            raise DriveError(f"{v!r} is not one of {OBS_VARIANTS}")
    if not args.train:
        raise DriveError("at least one --train window is required")

    windows = [parse_window(w, f"train_d{i}", "train")
               for i, w in enumerate(args.train)]
    windows += [parse_window(w, f"test_d{i}", "test")
                for i, w in enumerate(args.test)]

    # A window [start, stop) writes states start..stop INCLUSIVE -- its terminal row is
    # the state after its last action -- so run1:0:100 and run1:100:200 share state 100,
    # as the closing row of one and the opening row of the other. Across the split that
    # is a held-out frame the learner has seen; refuse it rather than rely on a test to
    # notice afterwards.
    for i, a in enumerate(windows):
        for b in windows[i + 1:]:
            if a.run == b.run and a.start <= b.stop and b.start <= a.stop:
                earlier = a if a.start <= b.start else b
                raise DriveError(
                    f"{a.spec} ({a.drive}) and {b.spec} ({b.drive}) share states: a "
                    "window writes start..stop inclusive, so the later one must start "
                    f"after the earlier one's stop (e.g. {b.run}:{earlier.stop + 1}:...)")

    shim()
    import contextlib  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    import io  # noqa: PLC0415

    import craftax.craftax.constants as C  # noqa: PLC0415
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from craftax.craftax.game_logic import is_boss_vulnerable  # noqa: PLC0415
    from craftax.craftax.renderer import (  # noqa: PLC0415
        make_craftax_pixel_renderer,
        render_craftax_text,
    )
    from craftax.environment_base.util import load_compressed_pickle  # noqa: PLC0415
    from PIL import Image as PILImage  # noqa: PLC0415

    out_root = Path(args.out).resolve()
    names = tuple(a.name.lower() for a in C.Action)

    pixel_renderer = None
    if "pixels" in variants:
        with contextlib.redirect_stdout(io.StringIO()):
            pixel_renderer = jax.jit(make_craftax_pixel_renderer(C.BLOCK_PIXEL_SIZE_HUMAN))

    def as_pixels(state, window: Window, t: int) -> str:
        # Named by content, never by drive/step: the name is all of a pixel state
        # that ever reaches a prompt (see the module docstring).
        frame = np.asarray(pixel_renderer(state))
        if frame.max() <= 1.0:
            frame = frame * 255.0
        buf = io.BytesIO()
        PILImage.fromarray(frame.astype(np.uint8)).save(buf, format="PNG")
        png = buf.getvalue()
        path = out_root / "pixels" / "frames" / f"{hashlib.sha256(png).hexdigest()}.png"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png)
        return str(path)

    renderers = {
        "action_names": names,
        "ints": lambda s, w, t: obs_ints(s, C, jnp, jax, is_boss_vulnerable),
        "pixels": as_pixels,
        "text": lambda s, w, t: render_craftax_text(s),
        "view_ids": lambda s: ids_in_view(s, C, jnp, jax),
    }

    # Before any pickle is opened: the pickles cost minutes to load, and a build that
    # would fail the equivalence check should fail in seconds, not after them.
    print("selfcheck: ints vs render_craftax_text on today's engine ...", flush=True)
    check = selfcheck(C, jnp, jax, is_boss_vulnerable, render_craftax_text)
    print(f"selfcheck: {check['states']} states over levels {check['levels']} -- "
          f"{check['dark_cells']} dark, {check['item_cells']} item, "
          f"{check['mob_cells']} mob cells, all identical", flush=True)

    # One load per source run: these pickles cost minutes and gigabytes to decompress
    # (run1 is 23,225 steps), so every window and every modality is served from it.
    manifest = {"source": str(Path(args.human_dir).expanduser()),
                "variants": list(variants), "drives": []}
    audits: dict = {}
    manifest["ints_selfcheck"] = check
    manifest["trusted_schema"] = {"block_ids_below": STABLE_BLOCK_IDS,
                                  "item_ids_below": STABLE_ITEM_IDS,
                                  "action_ids_below": STABLE_ACTION_IDS}
    for run in dict.fromkeys(w.run for w in windows):
        path = Path(args.human_dir).expanduser() / f"{run}.pbz2"
        if not path.exists():
            raise DriveError(f"no such run: {path}")
        started = time.time()
        print(f"{run}: loading {path.name} ...", flush=True)
        data = load_compressed_pickle(str(path))
        print(f"{run}: {len(data['action'])} steps in {time.time() - started:.0f}s",
              flush=True)

        # Gate the whole run before writing any of it. Over 23,000 steps there are
        # thousands of movement steps to check the enum against; a single window may
        # contain none at all, which is why this is not done per window.
        audit = audit_actions(data["action"], data["state"], names)
        if audit["disagreeing"]:
            raise DriveError(
                f"{run}: recorded action indices disagree with today's Action enum "
                f"({audit['disagreeing']} of {audit['moves']} movement steps move the "
                "player the wrong way). The stored indices are an older enum -- do not "
                "build a dataset from them.")
        if not audit["moves"]:
            raise DriveError(f"{run}: no movement steps, so the Action enum is unverifiable")
        print(f"{run}: action enum verified on {audit['moves']} movement steps "
              f"({audit['blocked']} blocked)", flush=True)
        audits[run] = audit

        for window in [w for w in windows if w.run == run]:
            entry = emit(window, data, out_root, variants, renderers, args.force)
            manifest["drives"].append(entry)
            print(f"  {window.drive} <- {window.spec}: {entry['transitions']} "
                  f"transitions, {len(entry['action_counts'])} distinct verbs "
                  f"{entry['action_counts']}", flush=True)
        del data

    manifest["drives"].sort(key=lambda d: (d["role"] != "train", d["drive"]))
    manifest["action_enum_audit"] = audits
    manifest["actions"] = list(names)
    for variant in variants:
        root = out_root / variant
        root.mkdir(parents=True, exist_ok=True)
        (root / "MANIFEST.json").write_text(json.dumps(
            {**manifest, "variant": variant}, indent=2) + "\n")
        (root / "dataset_paths.json").write_text(json.dumps(
            dataset_paths(out_root, variant, manifest, names), indent=2) + "\n")
        print(f"{variant}: {root}")

    def total(role):
        return sum(d["transitions"] for d in manifest["drives"] if d["role"] == role)

    print(f"\ntrain {total('train')} transitions | test {total('test')} transitions | "
          f"{len(names)} actions in the enum")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
