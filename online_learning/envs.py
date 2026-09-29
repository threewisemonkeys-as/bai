"""What differs between the harnesses the online learner serves.

The learner reads a run from the harness's private record and the workspace's frames
and never asks what game it is. What it does need per harness is small: how a frame
is handed to P (a content-addressed image path, or the board's own text), the seed P
the search starts from, the interpreter the agent's `./perceive` runs P under (the
gate runs candidates there too), the action space F is told about, and the names a
blind arm must not be handed by its own model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

BAI = Path(__file__).resolve().parents[1]

CRAFTAX_ACTIONS = (
    "noop,left,right,up,down,do,sleep,place_stone,place_table,place_furnace,"
    "place_plant,make_wood_pickaxe,make_stone_pickaxe,make_iron_pickaxe,"
    "make_wood_sword,make_stone_sword,make_iron_sword,rest,descend,ascend,"
    "make_diamond_pickaxe,make_diamond_sword,make_iron_armour,make_diamond_armour,"
    "shoot_arrow,make_arrow,cast_fireball,cast_iceball,place_torch,drink_potion_red,"
    "drink_potion_green,drink_potion_blue,drink_potion_pink,drink_potion_cyan,"
    "drink_potion_yellow,read_book,enchant_sword,enchant_armour,make_torch,"
    "level_up_dexterity,level_up_strength,level_up_intelligence,enchant_bow").split(",")

# A click is one action per cell: the ID universe counts every cell of the board.
GRID_CELLS = 64 * 64


def verb(action: str) -> str:
    """`click:3,4` -> `click`; every other action is its own verb."""
    return action.split(":")[0]


@dataclass(frozen=True)
class Profile:
    name: str
    invdyn_env: str  # the observation family offline_learning's prompts describe
    seed_p: Path
    agent_python: Path
    names: re.Pattern
    frames_as_text: bool  # P is handed the board's text, not a path to an image
    run_cap: bool  # thin runs of one repeated action (a sleep, a walk) before sampling

    def actions(self, played: list[str]) -> list[str]:
        """The verb whitelist rexpure is given, from the actions played so far."""
        if self.name == "craftax":
            return list(CRAFTAX_ACTIONS)
        seen = sorted({verb(a) for a in played})
        return [a for a in seen if a not in ("click", "reset")] + \
            [a for a in ("click", "reset") if a in seen]

    def id_universe(self, actions: list[str]) -> int:
        """N for the set loss's eps/N floor: every distinct action F could name."""
        return len([a for a in actions if a != "click"]) + (GRID_CELLS if "click" in actions
                                                            else 0)


PROFILES = {
    "craftax": Profile(
        name="craftax", invdyn_env="craftax_pixels",
        seed_p=BAI / "offline_learning" / "craftax_pixels_seed_perception.py",
        agent_python=BAI / "cc_craftax" / "craftax-code" / ".agent-venv" / "bin" / "python",
        # The reflection LM names the game unprompted ("CRAFTER-LIKE GRID WORLD" opened
        # the pilot's shipped D).
        names=re.compile(r"craftax|crafter|minecraft", re.IGNORECASE),
        frames_as_text=False,
        run_cap=True,
    ),
    "grid": Profile(
        name="grid", invdyn_env="hexgrid",
        seed_p=BAI / "offline_learning" / "hexgrid_seed_perception.py",
        agent_python=BAI / "cc_grid" / "grid-code" / ".agent-venv" / "bin" / "python",
        # The benchmark and every one of its games' ids: a model that recognises the
        # board must not write the name into what the agent reads.
        names=re.compile(
            r"arc[-_ ]?agi(?:[-_ ]?3)?|arc[-_ ]?prize|abstraction and reasoning"
            r"|(?-i:\bARC\b)|\b(?:ar25|bp35|cd82|cn04|dc22|ft09|g50t|ka59|lf52|lp85|ls20"
            r"|m0r0|r11l|re86|s5i5|sb26|sc25|sk48|sp80|su15|tn36|tr87|tu93|vc33|wa30)\b",
            re.IGNORECASE),
        frames_as_text=True,
        # A repeated click pumps, pushes or steps again: each one moves the board.
        run_cap=False,
    ),
}
