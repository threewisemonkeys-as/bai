"""The online learner on the grid harness (cc_grid): boards as text, clicks as actions."""

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "offline_learning"))

from invdyn_core import (  # noqa: E402
    default_knowledge_for,
    infer_env_name,
    is_hexgrid,
    observation_schema,
    parse_grid,
)
from online_learning import buffer, drives, sampler  # noqa: E402
from online_learning.envs import PROFILES  # noqa: E402
from validate import action_verb, load_transitions  # noqa: E402


def board(fill: str, mark: tuple[int, int] | None = None, value: str = "3") -> str:
    rows = [[fill] * 64 for _ in range(64)]
    if mark:
        x, y = mark
        rows[y][x] = value
    return "\n".join("".join(r) for r in rows) + "\n"


def fake_run(tmp_path: Path) -> tuple[Path, Path]:
    """A workspace and env dir as the grid harness leaves them: 5 actions, one level
    cleared at action 3, one life lost at action 5."""
    ws, env = tmp_path / "ws", tmp_path / "env"
    (ws / "frames").mkdir(parents=True)
    env.mkdir()
    (ws / "frames" / "000000.txt").write_text(board("5"))
    plan = [("a1", {}), ("click:4,7", {}), ("click:4,7", {"level": True}), ("a2", {}),
            ("a2", {"died": True})]
    steps = []
    for t, (action, ev) in enumerate(plan, start=1):
        (ws / "frames" / f"{t:06d}.txt").write_text(board("5", (t, t)))
        died = ev.get("died", False)
        if died:
            (ws / "frames" / f"{t:06d}-restart.txt").write_text(board("5", (0, 0)))
        steps.append({
            "t": t, "action": action, "reward": 1.0 if ev.get("level") else 0.0,
            "alive": not died, "life": 1, "level": 1 if t >= 3 else 0,
            "events": (["reward", "level"] if ev.get("level") else [])
            + (["death"] if died else []),
            "unlocks": ["level_1"] if ev.get("level") else [],
            "after": f"frames/{t:06d}.txt",
            "restart": f"frames/{t:06d}-restart.txt" if died else "",
            "segment": 0, "paused": False,
        })
    (env / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    return ws, env


def test_a_board_is_recognised_parsed_and_described():
    b = board("5", (10, 3), "c")
    assert is_hexgrid(b) and not is_hexgrid("frames/000001.png")
    assert not is_hexgrid("[[1, 2], [3, 4]]")
    grid = parse_grid(b)
    assert len(grid) == 64 and grid[3][10] == 12, "grid[y][x], hex value"
    schema = observation_schema("hexgrid", "observation")
    assert "64 lines" in schema and "`observation`" in schema
    assert "ARC" not in schema and "palette" not in schema.lower()


def test_the_action_knowledge_is_the_harness_own_and_column_first():
    said = default_knowledge_for("hexgrid", ["a1", "a2", "click", "reset"])
    assert "a1, a2, click:X,Y, reset" in said
    assert "X is the column and Y the row" in said
    assert "ROW COL" not in said, "the autumn sentence leaked into the grid family"


def test_a_click_is_a_click_to_the_whitelist():
    assert action_verb("click:3,40") == "click" and action_verb("click 3 4") == "click"
    assert action_verb("a3") == "a3" and action_verb("noop") == "noop"


def test_the_grid_profile_counts_every_cell_and_names_nothing():
    grid = PROFILES["grid"]
    played = ["a2", "click:1,2", "a1", "click:5,5", "reset"]
    assert grid.actions(played) == ["a1", "a2", "click", "reset"]
    assert grid.id_universe(["a1", "a2", "click", "reset"]) == 3 + 64 * 64
    assert grid.id_universe(["a1", "a2"]) == 2
    text, n = grid.names.subn("game", "Looks like ARC-AGI-3's ls20; an arc of cells")
    assert n == 2 and "arc of cells" in text


def test_the_buffer_reads_boards_as_text_and_keeps_lives_apart(tmp_path):
    ws, env = fake_run(tmp_path)
    lives = buffer.build(buffer.read_steps(env), buffer.TextFrames(ws), "frames/000000.txt")
    rows = buffer.rows(lives)
    assert len(lives) == 1 and len(rows) == 5
    assert all(is_hexgrid(r.x_t) and is_hexgrid(r.x_t1) for r in rows)
    assert rows[0].x_t == board("5")
    assert rows[2].level and rows[4].died and lives[0].ended
    # First sight is per verb: the second click on a new cell is not a new mechanic.
    assert [r.first_seen for r in rows] == [True, True, False, True, False]


def test_the_drive_loads_as_the_hexgrid_family(tmp_path):
    ws, env = fake_run(tmp_path)
    lives = buffer.build(buffer.read_steps(env), buffer.TextFrames(ws), "frames/000000.txt")
    drive = drives.write(lives, tmp_path / "drive")
    grid = PROFILES["grid"]
    actions = grid.actions([r.action for r in buffer.rows(lives)])
    trs = load_transitions([drive], set(actions), recursive=True)
    assert len(trs) == 5 and infer_env_name(trs) == "hexgrid"
    assert sorted({t.action for t in trs}) == ["a1", "a2", "click:4,7"]
    sel = sampler.select(buffer.rows(lives), 1, random.Random(1))
    assert sel["train"], "no rows were eligible"


def test_a_run_of_one_click_is_kept_whole_on_the_grid(tmp_path):
    """Craftax thins a run of one action (a sleep); on the grid each repeat moves the
    board, so the grid profile keeps every row for training and for prequential."""
    ws, env = fake_run(tmp_path)
    steps = buffer.read_steps(env)
    for s in steps:
        s["action"] = "click:4,7"
    rows = buffer.rows(buffer.build(steps, buffer.TextFrames(ws), "frames/000000.txt"))
    assert len(sampler.eligible(rows, PROFILES["craftax"].run_cap)) == 3
    assert len(sampler.eligible(rows, PROFILES["grid"].run_cap)) == 5
    assert len(sampler.segment_rows(rows, 1, PROFILES["grid"].run_cap)) == 5
