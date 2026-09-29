"""The Craftax human-trajectory drives, and the gold P that measures Arm A.

These read the built dataset rather than building it: constructing it needs the Craftax
package (which lives in `cc_craftax/craftax-code/.env-venv`, not the repo venv) and a
six-minute decompression of a 23,000-step pickle. So the dataset is an artifact, and
these tests check the artifact's contract. They skip when it has not been built.

    cc_craftax/craftax-code/.env-venv/bin/python offline_learning/craftax_drive.py \
        --out offline_learning/craftax_data/run1_100 \
        --train run1:0:100 --test run6:0:100 --test run1:101:201 --obs ints,pixels,text

The schema-gate tests at the bottom need no dataset: `untrusted` is a pure function.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "offline_learning" / "craftax_data" / "run1_100"
GOLD = ROOT / "offline_learning" / "craftax_gold_perception.py"

csv.field_size_limit(10_000_000)

needs_data = pytest.mark.skipif(
    not (DATA / "ints" / "MANIFEST.json").exists(),
    reason="craftax_data/run1_100 not built (see module docstring)",
)


def manifest(variant: str = "ints") -> dict:
    return json.loads((DATA / variant / "MANIFEST.json").read_text())


def drives(variant: str) -> list[Path]:
    return sorted((DATA / variant / "drives").iterdir())


def rows_of(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def episode_pairs(variant: str):
    """(drive name, episode dir) for every episode of a modality."""
    for drive in drives(variant):
        for ep in sorted(drive.glob("episode_*")):
            yield drive.name, ep


def load_gold():
    ns: dict = {}
    exec(GOLD.read_text(), ns)  # noqa: S102 -- this is what validate.run_perceive does
    return ns["perceive"]


# --------------------------------------------------------------------------- #
# The ceiling claim
# --------------------------------------------------------------------------- #


@needs_data
def test_gold_perception_reproduces_the_text_render_exactly():
    """Arm A's ceiling is a ceiling only if it recovers ALL of the render.

    `ints` is the integer preimage of `render_craftax_text`, so a P applying the
    renderer's own tables must land on the render byte for byte. Anything less and the
    ceiling understates what a learned P could in principle reach; anything more would
    mean `ints` carries information the render does not.
    """
    perceive = load_gold()
    checked = 0
    for drive, ep in episode_pairs("ints"):
        text_ep = DATA / "text" / "drives" / drive / ep.name / "trajectory.csv"
        if not text_ep.exists():
            continue
        ints_rows = rows_of(ep / "trajectory.csv")
        text_rows = rows_of(text_ep)
        assert len(ints_rows) == len(text_rows), drive
        for n, (ir, tr) in enumerate(zip(ints_rows, text_rows)):
            got = perceive([ir["Observation"]])
            assert got == tr["Observation"], f"{drive} {ep.name} step {n}"
            checked += 1
    assert checked > 0, "no drive had both the ints and text modalities"


def test_gold_perception_survives_junk():
    """`perceive` must never raise and never return empty, whatever it is handed."""
    perceive = load_gold()
    for junk in ("", "GRID0", "not an observation", "GRID0\n[[1]]\nVEC\n[]", "[[]]"):
        out = perceive([junk])
        assert isinstance(out, str) and out


# --------------------------------------------------------------------------- #
# The data contract the learner reads
# --------------------------------------------------------------------------- #


@needs_data
@pytest.mark.parametrize("variant", ["ints", "pixels", "text"])
def test_csv_matches_the_load_transitions_contract(variant):
    if not (DATA / variant).exists():
        pytest.skip(f"{variant} not emitted")
    from offline_learning.human_replay import CSV_FIELDS

    for drive, ep in episode_pairs(variant):
        rows = rows_of(ep / "trajectory.csv")
        assert list(rows[0].keys()) == CSV_FIELDS, drive
        assert len(rows) >= 2, drive
        # Action on row i leads to row i+1's Observation; the last row closes the
        # episode and carries no action.
        assert rows[-1]["Action"] == ""
        assert rows[-1]["Done"] == "True"
        for n, row in enumerate(rows[:-1]):
            assert row["Action"], f"{drive} row {n} has no action"
            assert row["Observation"], f"{drive} row {n} has no observation"
            assert row["Step"] == str(n)


@needs_data
def test_transitions_load_with_a_temporal_window():
    """What the learner actually gets: one transition per consecutive row pair, with
    the K-step context resolved inside the episode and never across its edges."""
    from offline_learning.validate import load_transitions

    whitelist = set(manifest()["actions"])
    for drive in drives("ints"):
        transitions = load_transitions([drive], whitelist, context_k=9)
        expected = sum(d["transitions"] for d in manifest()["drives"]
                       if d["drive"] == drive.name)
        assert len(transitions) == expected, drive.name
        for t in transitions:
            assert t.x_t and t.x_t1 and t.action
            assert len(t.ctx_prev) <= 9 and len(t.ctx_next) <= 9


@needs_data
def test_no_step_counter_leaks_into_an_observation():
    """A step stamp in the observation is a pure side channel: contrastive-FD decoys
    drawn from other moments become identifiable by their stamp alone. `validate`
    documents this for the Autumn header; Craftax observations must simply never
    contain one."""
    for variant in ("ints", "text"):
        if not (DATA / variant).exists():
            continue
        for drive, ep in episode_pairs(variant):
            for row in rows_of(ep / "trajectory.csv"):
                assert not re.search(r"\bStep:\s*\d+", row["Observation"]), drive


@needs_data
def test_pixel_paths_carry_no_drive_or_step():
    """The path is the only text of a pixel state that reaches P or F. Named
    `<drive>/<step>.png` it would be the step stamp again -- the true next frame of
    `000042.png` is `000043.png` by arithmetic, and P could open it off disk -- so a
    frame is named by the sha256 of its own bytes and nothing else."""
    if not (DATA / "pixels").exists():
        pytest.skip("pixels not emitted")
    import hashlib

    store = (DATA / "pixels" / "frames").resolve()
    checked = 0
    for _drive, ep in episode_pairs("pixels"):
        for row in rows_of(ep / "trajectory.csv"):
            path = Path(row["Observation"])
            assert path.parent == store, path
            assert re.fullmatch(r"[0-9a-f]{64}\.png", path.name), path
            if checked % 25 == 0:  # hashing every frame is the slow part
                assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem
            checked += 1
    assert checked
    # and nothing else lives in the store for a P to list its way to
    assert all(re.fullmatch(r"[0-9a-f]{64}\.png", f.name) for f in store.iterdir())


@needs_data
def test_ints_observation_shape():
    """Three 9x11 channels and a 48-slot status vector, with darkness masking all
    three channels of a cell at once."""
    for _drive, ep in episode_pairs("ints"):
        for row in rows_of(ep / "trajectory.csv"):
            got = {}
            for key in ("GRID0", "GRID1", "GRID2", "VEC"):
                m = re.search(rf"^{key}\n(.+?)$", row["Observation"], re.M)
                assert m, key
                got[key] = json.loads(m.group(1))
            for key in ("GRID0", "GRID1", "GRID2"):
                assert len(got[key]) == 9
                assert all(len(r) == 11 for r in got[key])
            assert len(got["VEC"]) == 48
            for r in range(9):
                for c in range(11):
                    dark = [got[k][r][c] == -1 for k in ("GRID0", "GRID1", "GRID2")]
                    assert len(set(dark)) == 1, "darkness must mask all three channels"


@needs_data
def test_pixel_observations_are_real_frames():
    if not (DATA / "pixels").exists():
        pytest.skip("pixels not emitted")
    png = pytest.importorskip("PIL.Image")
    seen = 0
    for _drive, ep in episode_pairs("pixels"):
        for row in rows_of(ep / "trajectory.csv"):
            path = Path(row["Observation"])
            assert path.is_file(), path
            if seen % 25 == 0:  # decoding every frame is the slow part
                assert png.open(path).size == (704, 832)
            seen += 1
    assert seen


@needs_data
def test_dataset_paths_point_at_the_drives():
    """`test_run` is ONE drive -- the primary held-out set -- because build_data pools
    every --test-run dir, and the test drives here are different kinds of held-out."""
    for variant in manifest()["variants"]:
        paths = json.loads((DATA / variant / "dataset_paths.json").read_text())
        assert paths["run"] and paths["test_run"]
        assert "," not in paths["test_run"]
        for d in paths["run"].split(","):
            assert Path(d).is_dir(), d
        assert Path(paths["test_run"]).is_dir()
        assert paths["test_runs"]["test_d0"]["path"] == paths["test_run"]
        for entry in paths["test_runs"].values():
            assert Path(entry["path"]).is_dir(), entry
        assert len(paths["actions"].split(",")) == 43


@needs_data
def test_train_and_test_come_from_different_windows():
    """Held-out has to be held out. The primary test drive is another world; the
    secondary is a later, non-overlapping window of the training run."""
    m = manifest()
    train = [d for d in m["drives"] if d["role"] == "train"]
    test = [d for d in m["drives"] if d["role"] == "test"]
    assert train and test
    for a in train:
        for b in test:
            if a["run"] != b["run"]:
                continue
            # A window writes start..stop inclusive, so touching windows share a state.
            assert a["stop"] < b["start"] or b["stop"] < a["start"], (
                f"{a['source']} overlaps {b['source']}")


@needs_data
def test_frames_are_not_shared_between_train_and_test():
    """The strongest form of the leakage gate `validate_human_data.py` applies to the
    Autumn pools: no observation string may appear on both sides of the split."""
    m = manifest()
    by_role: dict[str, set] = {"train": set(), "test": set()}
    for drive, ep in episode_pairs("ints"):
        role = next(d["role"] for d in m["drives"] if d["drive"] == drive)
        if role not in by_role:
            continue
        for row in rows_of(ep / "trajectory.csv"):
            by_role[role].add(row["Observation"])
    assert not (by_role["train"] & by_role["test"])


@needs_data
def test_action_enum_was_verified_on_real_evidence():
    """The stored achievement indices are an older enum. The action indices are not --
    but that is a claim, and the manifest has to carry the evidence for it."""
    for run, audit in manifest()["action_enum_audit"].items():
        assert audit["moves"] > 100, f"{run}: too little movement to verify the enum"
        assert audit["disagreeing"] == 0, run


@needs_data
def test_selfcheck_ran_and_exercised_every_branch():
    """The ints/text equivalence was proven on today's engine before any row was
    written -- and on states that reached darkness, items and mobs, which the surface
    windows of the dataset never do."""
    check = manifest()["ints_selfcheck"]
    assert check["states"] > 0
    assert check["dark_cells"] > 0
    assert check["item_cells"] > 0
    assert check["mob_cells"] > 0
    assert len(check["levels"]) > 1


@needs_data
def test_every_written_id_is_inside_the_trusted_schema():
    from offline_learning.craftax_drive import untrusted

    for d in manifest()["drives"]:
        ids = {kind: set(v) for kind, v in d["ids_in_view"].items()}
        assert not untrusted(ids), d["source"]


# --------------------------------------------------------------------------- #
# The schema gate -- no dataset needed
# --------------------------------------------------------------------------- #


def test_untrusted_passes_the_stable_range():
    from offline_learning.craftax_drive import untrusted

    assert untrusted({"blocks": set(range(20)), "items": {0, 1},
                      "mobs": {0, 8, 16}}) == []


def test_untrusted_refuses_what_the_public_history_disagrees_on():
    """Block 20 was LADDER_DOWN at the initial commit and is STALAGMITE today; item 7
    is the id that exposed the drift (run1, near step 20,000) and exists in no public
    schema; mob 11 is named by no class."""
    from offline_learning.craftax_drive import untrusted

    assert untrusted({"blocks": {2, 20}, "items": set(), "mobs": set()}) == ["block 20"]
    assert untrusted({"blocks": set(), "items": {7}, "mobs": set()}) == ["item 7"]
    assert untrusted({"blocks": set(), "items": {2}, "mobs": set()}) == ["item 2"]
    assert untrusted({"blocks": set(), "items": set(), "mobs": {11}}) == ["mob 11"]


# --------------------------------------------------------------------------- #
# The permuted ints arm
# --------------------------------------------------------------------------- #
PERMUTED = DATA / "ints_permuted"
GOLD_PERMUTED = ROOT / "offline_learning" / "craftax_gold_perception_permuted.py"

needs_permuted = pytest.mark.skipif(
    not (PERMUTED / "MANIFEST.json").exists(),
    reason="ints_permuted not built (offline_learning/scripts/permute_craftax_ints.py)",
)


@needs_permuted
def test_permuted_arm_is_a_relabelling_and_nothing_more():
    """The permuted arm exists because the ints are only anonymous to a model that has
    not seen Craftax: a search wrote out the real block table, ids that appear nowhere
    in the data included. Relabelling has to destroy the value of remembering the game
    WITHOUT changing what the arm carries -- so every code book is a bijection, one key
    for every drive, and -1 (unobservable) is left alone."""
    key = json.loads((PERMUTED / "MANIFEST.json").read_text())["permutation"]["key"]
    for name in ("blocks", "items", "mobs", "vec", "channels"):
        assert sorted(key[name]) == list(range(len(key[name]))), name
    assert len(key["vec"]) == 48 and len(key["channels"]) == 3
    # a relabelling, not a redaction: same shape, same darkness convention, same rows
    for drive, ep in episode_pairs("ints"):
        plain = rows_of(ep / "trajectory.csv")
        perm = rows_of(PERMUTED / "drives" / drive / ep.name / "trajectory.csv")
        assert len(plain) == len(perm)
        for a, b in zip(plain, perm):
            assert {k: v for k, v in a.items() if k != "Observation"} == \
                   {k: v for k, v in b.items() if k != "Observation"}
            ga = json.loads(re.search(r"^GRID0\n(.+?)$", a["Observation"], re.M).group(1))
            gb = json.loads(re.search(r"^GRID0\n(.+?)$", b["Observation"], re.M).group(1))
            assert len(gb) == len(ga) and all(len(r) == 11 for r in gb)
            assert [[c == -1 for c in r] for r in ga] == [[c == -1 for c in r] for r in gb]


@needs_permuted
def test_permuted_gold_still_reproduces_the_text_render():
    """The ceiling must be untouched: a bijection loses nothing, so the gold P for the
    permuted arm has to recover the package's own render byte for byte, exactly as the
    unpermuted one does."""
    ns: dict = {}
    exec(GOLD_PERMUTED.read_text(), ns)  # noqa: S102
    perceive = ns["perceive"]
    checked = 0
    for drive, ep in episode_pairs("ints"):
        perm = rows_of(PERMUTED / "drives" / drive / ep.name / "trajectory.csv")
        text = rows_of(DATA / "text" / "drives" / drive / ep.name / "trajectory.csv")
        for a, b in zip(perm, text):
            assert perceive([a["Observation"]]) == b["Observation"]
            checked += 1
    assert checked
    assert perceive(["junk"]) == "unparseable observation"


@needs_permuted
def test_permuted_arm_hides_the_enum_it_was_built_to_hide():
    """The tell was a module naming ids it could not have seen. Under the key those ids
    mean something else, so remembering Craftax is worse than useless."""
    key = json.loads((PERMUTED / "MANIFEST.json").read_text())["permutation"]["key"]
    assert key["blocks"][2] != 2 or key["blocks"][5] != 5  # grass / tree moved
    assert key["channels"] != [0, 1, 2]  # which grid is which moved too
    assert key["vec"][30] != 30  # and the status slots
