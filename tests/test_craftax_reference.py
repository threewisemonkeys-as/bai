"""The Craftax pieces of the learner's core, and Arm B's reference P.

Phase 2 of the Craftax pilot scores each modality's reference P through the learner's
own scorers (`offline_learning/scripts/eval_craftax_reference.py`). That rests on three
things tested here: the core recognises a Craftax observation, F is told Craftax's
action space instead of Autumn's, and the pixel reference P reads what it claims to.

The pixel-reference tests read the built dataset and skip without it (see
tests/test_craftax_drive.py for the build command). The rest need nothing.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import invdyn_core as C  # noqa: E402
from validate import run_perceive  # noqa: E402

DATA = REPO / "offline_learning" / "craftax_data" / "run1_100"
REF = REPO / "offline_learning" / "craftax_pixel_reference_perception.py"
csv.field_size_limit(10_000_000)

needs_data = pytest.mark.skipif(
    not (DATA / "pixels" / "MANIFEST.json").exists(),
    reason="craftax_data/run1_100 not built (see tests/test_craftax_drive.py)",
)


def trs(*xs):
    return [SimpleNamespace(x_t=x) for x in xs]


# --------------------------------------------------------------------------- #
# Environment detection and the action space F is told
# --------------------------------------------------------------------------- #


INTS_OBS = "GRID0\n[[2,2],[5,2]]\nGRID1\n[[0,0],[0,0]]\nGRID2\n[[0,0],[0,0]]\nVEC\n[0]"
PNG_OBS = "/data/pixels/frames/" + "a" * 64 + ".png"


def test_craftax_observations_are_recognised():
    """One env name per ENCODING: each gets a different OBSERVATION SCHEMA, so they
    can no more share a name than autumn and ARC can."""
    assert C.infer_env_name(trs(INTS_OBS)) == "craftax_ints"
    assert C.infer_env_name(trs(PNG_OBS)) == "craftax_pixels"
    assert C.infer_env_name(trs("Map:\n-5, -4: grass\n")) == "craftax_text"


def test_other_families_are_unchanged():
    """The ints grids are JSON, so they contain the "[[" autumn keys on -- the craftax
    check has to come first without stealing autumn or ARC frames."""
    assert C.infer_env_name(trs('Task: x\n[["black","gold"],["black","blue"]]')) == "autumn"
    assert C.infer_env_name(trs("State: NOT_FINISHED\n<grid_0>\n[0, 1]\n[1, 0]")) == "arc_agi"
    assert C.infer_env_name(trs("")) is None


def test_craftax_default_knowledge_is_its_verb_list():
    verbs = ["noop", "left", "right", "up", "down", "do", "make_wood_pickaxe"]
    text = C.default_knowledge_for("craftax_ints", verbs)
    assert text == "The available actions are: " + ", ".join(verbs) + "."
    assert "click" not in text
    assert C.default_knowledge_for("craftax_pixels", verbs) == text
    with pytest.raises(ValueError):
        C.default_knowledge_for("craftax_ints", None)


def test_autumn_default_knowledge_is_untouched():
    assert C.default_knowledge_for("autumn") == C._AUTUMN_DEFAULT_KNOWLEDGE
    assert C.default_knowledge_for(None) == C._AUTUMN_DEFAULT_KNOWLEDGE
    assert "click ROW COL" in C._AUTUMN_DEFAULT_KNOWLEDGE


def test_set_default_knowledge_reaches_the_prompts(monkeypatch):
    """Every predictor formats DEFAULT_KNOWLEDGE at call time, so one assignment has
    to change what F reads. Checked on the set-mode window prompt the ID scorer uses."""
    seen = {}

    async def fake_llm(cfg, prompt, **kw):
        seen["prompt"] = prompt
        return "<actions>\ndo\n</actions>", 0.0

    monkeypatch.setattr(C, "_llm_call", fake_llm)
    monkeypatch.setattr(C, "DEFAULT_KNOWLEDGE", C.DEFAULT_KNOWLEDGE)  # restored after
    C.set_default_knowledge(C.default_knowledge_for("craftax_ints", ["do", "noop"]))
    win = {"prev": [], "z_t": "a", "z_t1": "b", "nxt": []}
    import asyncio

    pred, *_ = asyncio.run(C.predict_action_set_from_window(
        None, win, "", ["do", "noop"], asyncio.Semaphore(1)))
    assert pred == ["do"]
    assert "The available actions are: do, noop." in seen["prompt"]
    assert "click ROW COL" not in seen["prompt"]


def test_each_encoding_gets_its_own_schema():
    """The schema is what the proposer writes parsing code against; showing it another
    encoding's format is the cross-env leak observation_schema exists to prevent."""
    ints = C.observation_schema("craftax_ints")
    pixels = C.observation_schema("craftax_pixels")
    assert "GRID0" in ints and "VEC" in ints and "-1 in ALL THREE grids" in ints
    assert "PNG" in pixels and "Image.open" in pixels
    for other in ("skyblue", "<grid_0>", "palette"):  # autumn / ARC formats
        assert other not in ints and other not in pixels
    assert "GRID0" not in pixels and "PNG" not in ints
    # the pixel arm's P gets a path into a directory of frames; say what is off limits
    assert "never open a neighbouring frame" in pixels
    # and autumn is untouched
    assert "skyblue" in C.observation_schema("autumn")


def test_belief_template_carries_the_running_action_space(monkeypatch):
    """The belief template formats DEFAULT_KNOWLEDGE in at import, so the craftax
    action space has to be spliced in when the templates are built."""
    monkeypatch.setattr(C, "DEFAULT_KNOWLEDGE", C.DEFAULT_KNOWLEDGE)
    C.set_default_knowledge(C.default_knowledge_for("craftax_ints", ["do", "noop"]))
    t = C.build_reflection_templates("craftax_ints")
    assert "The available actions are: do, noop." in t["world_knowledge"]
    assert "click ROW COL" not in t["world_knowledge"]
    C.set_default_knowledge(C._AUTUMN_DEFAULT_KNOWLEDGE)
    assert "click ROW COL" in C.build_reflection_templates("autumn")["world_knowledge"]


def test_window_images_can_be_trimmed_to_the_centre():
    """A K=9 window is 20 states; one real frame each, per shown mistake, is past any
    per-request image limit."""
    win = {"prev": [], "nxt": [], "x_t": "T", "x_t1": "T1",
           "prev_raw": [f"p{i}" for i in range(9)], "nxt_raw": [f"n{i}" for i in range(9)]}
    assert len(C._window_frames_near(win, None)) == 20
    assert [lbl for lbl, _ in C._window_frames_near(win, 0)] == ["t", "t+1"]
    assert [raw for _, raw in C._window_frames_near(win, 1)] == ["p8", "T", "T1", "n0"]


# --------------------------------------------------------------------------- #
# Arm B's reference P
# --------------------------------------------------------------------------- #


def ref_code() -> str:
    return REF.read_text()


def test_reference_survives_junk():
    for junk in ("", "not a path", "/nonexistent/x.png", "GRID0\n[[1]]"):
        out, err = run_perceive(ref_code(), junk)
        assert err is None and out, junk


def pixel_text_pairs():
    for drive in sorted((DATA / "pixels" / "drives").iterdir()):
        for ep in sorted(drive.glob("episode_*")):
            px = list(csv.DictReader((ep / "trajectory.csv").open()))
            tx = list(csv.DictReader(
                (DATA / "text" / "drives" / drive.name / ep.name / "trajectory.csv").open()))
            assert len(px) == len(tx)
            yield from zip(px, tx)


# gold text name -> the names the agent's library may give it
AGREES = {"grass": {"grass"}, "tree": {"tree"}, "stone": {"stone"}, "sand": {"sand"},
          "water": {"water"}, "path": {"path", "path_m"}, "lava": {"lava"},
          "coal": {"coal"}, "iron": {"iron"}, "crafting_table": {"table"},
          "furnace": {"furnace"}, "plant": {"plant"}, "Darkness": {"void", "dark"}}


@needs_data
@pytest.mark.slow
def test_reference_reads_the_human_frames():
    """The two numbers Phase 2 reports about the reference: it reads the player's
    facing on every frame (the one thing changed from the agent's reader), and it
    names at least 95% of the other map cells the way the gold text render does."""
    if not (DATA / "text").exists():
        pytest.skip("text arm not emitted")
    code = ref_code()
    facing = frames = agree = cells = 0
    for p, t in pixel_text_pairs():
        out, err = run_perceive(code, p["Observation"])
        assert err is None, err
        lines = out.splitlines()
        assert len(lines) == 11 and lines[10].startswith("HUD: ")
        grid = [ln.split(": ", 1)[1].split(" ") for ln in lines[1:10]]
        assert all(len(row) == 11 for row in grid)
        want_dir = re.search(r"Direction: (\w+)", t["Observation"]).group(1)
        facing += grid[4][5] == "player_" + want_dir
        frames += 1
        gold = dict(re.findall(r"^(-?\d+, -?\d+): (.+)$", t["Observation"], re.M))
        for r in range(9):
            for c in range(11):
                if (r, c) == (4, 5):
                    continue
                name = gold[f"{c - 5}, {r - 4}"]
                mob = re.match(r"(\w+) on ", name)
                ok = ({mob.group(1).lower()} if mob else AGREES.get(name, {name}))
                agree += grid[r][c] in ok
                cells += 1
    assert frames and facing == frames
    assert agree / cells >= 0.95, f"{agree}/{cells}"


# --------------------------------------------------------------------------- #
# Image observations through the prompt/decoy plumbing
# --------------------------------------------------------------------------- #


def test_non_image_observations_are_unaffected():
    assert C.image_observation_path(INTS_OBS) is None
    assert C.image_observation_path(PNG_OBS) is None  # well-formed but not on disk
    assert C.grid_pil(INTS_OBS) is None


@needs_data
def test_image_observations_reach_the_prompt_as_frames():
    """--image-mode renders the parsed grid; a pixel observation has no grid to parse,
    so without this the P-writer would be shown nothing of the modality it writes for."""
    frames = sorted((DATA / "pixels" / "frames").iterdir())
    raw = str(frames[0])
    assert C.image_observation_path(raw) == raw
    assert C.grid_pil(raw).size == (704, 832)
    b64, media_type = C.grid_b64(raw)
    assert media_type == "image/jpeg"  # 0.5 MB PNGs, a dozen per prompt
    assert 0 < len(b64) < len(raw_bytes_b64(raw))


def raw_bytes_b64(path):
    import base64
    return base64.b64encode(Path(path).read_bytes()).decode()


@needs_data
def test_decoys_rank_by_picture_for_image_observations():
    """Frame paths are content hashes, so character similarity would rank hard decoys
    at random and the pixel arm would quietly lose them."""
    rows = list(pixel_rows())
    near = C._frame_sim(rows[0], rows[1])
    far = C._frame_sim(rows[0], rows[60])
    assert near > far, (near, far)
    assert C._frame_sim(rows[0], rows[0]) == 1.0


def pixel_rows():
    ep = DATA / "pixels" / "drives" / "train_d0" / "episode_0" / "trajectory.csv"
    for row in csv.DictReader(ep.open()):
        yield row["Observation"]
