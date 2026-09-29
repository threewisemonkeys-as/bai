"""Causality, target semantics and cache separation for history-aware native FD."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offline_learning"))
import probing_common as C  # noqa: E402
import probing_eval as E  # noqa: E402
import probing_history as H  # noqa: E402


def test_history_cache_separates_same_current_different_ordered_pasts(tmp_path):
    code = "def perceive(h): return '|'.join(h)"
    encoded = {"a": C.json_text(["A", "B", "CURRENT"]),
               "b": C.json_text(["B", "A", "CURRENT"]),
               "c": C.json_text(["CURRENT"])}
    values = C.perceive(H.history_adapter(code), encoded, cache_dir=tmp_path)
    assert {k: v["output"] for k, v in values.items()} == {
        "a": "A|B|CURRENT", "b": "B|A|CURRENT", "c": "CURRENT"}
    assert all(v["error"] is None for v in values.values())
    assert C.perceive(H.history_adapter(code), encoded, cache_dir=tmp_path) == values


@pytest.fixture
def dataset(tmp_path):
    observations = {k: C.json_text([[k]]) for k in ("PAST", "CURRENT", "NEXT", "LATER")}
    code = "def perceive(h): return 'len=' + str(len(h)) + '; ' + '|'.join(h)"
    artifact = {"perception": code, "perception_sha256": C.digest(code),
                "knowledge": "RULES", "knowledge_sha256": C.digest("RULES")}
    window = {"id": "window", "context_frame_ids": ["PAST", "CURRENT"],
              "future_frame_ids": ["NEXT", "LATER"], "past_actions": ["left"],
              "future_actions": ["noop", "right"], "drive_id": "test", "user_id": "user",
              "row_index": 4, "changed": {"1": True}, "target_seen_in_train": {"1": False},
              "context_seen_in_train": False}
    manifest = {"config": {"horizons": [1], "perception_runtime": C.perception_runtime(2.0)},
        "games": {"toy": {"frames": {k: {"observation": v, "grid": v, "grid_sha256": C.digest(v)}
                                    for k, v in observations.items()},
            "example_frame_ids": [], "reconstruction_queries": [], "program": {"background": "black"},
            "windows": [window], "runs": [{"arm": "Plain", "seed": 1,
                "artifacts": {"1": artifact}, "checkpoints": [{"label": "final", "candidate_idx": 1}]}]}}}
    baseline = list(E.study_jobs(manifest, cache_dir=tmp_path / "baseline",
        forward_modes={"learned_native"}, reconstruction_modes=set(), checkpoint_labels={"final"}))
    baseline[0]["job_id"] = C.digest(baseline[0])
    return manifest, {("toy", "window"): baseline[0]}


def test_inputs_are_causal_and_target_includes_observed_history(dataset, tmp_path):
    manifest, references = dataset
    job, = H.history_jobs(manifest, references, tmp_path / "history")
    assert job["input_perception_frame_ids"] == [["PAST"], ["PAST", "CURRENT"]]
    assert job["target_perception_frame_ids"] == ["PAST", "CURRENT", "NEXT"]
    assert 'len=2;' in job["start"]
    assert 'len=3;' in job["target"]
    assert "PAST" in job["target"] and "CURRENT" in job["target"] and "NEXT" in job["target"]
    assert "NEXT" not in job["prompt"] and "LATER" not in job["prompt"]
    assert "LATER" not in job["target"]
    assert job["history_changes_prompt"] and job["history_changes_target"]


def test_mutating_future_changes_target_but_not_prompt(dataset, tmp_path):
    manifest, references = dataset
    before, = H.history_jobs(manifest, references, tmp_path / "a")
    changed = copy.deepcopy(manifest)
    frame = changed["games"]["toy"]["frames"]["NEXT"]
    frame["grid"] = frame["observation"] = C.json_text([["CHANGED_NEXT"]])
    frame["grid_sha256"] = C.digest(frame["grid"])
    ref = copy.deepcopy(references)
    ref[("toy", "window")]["target"] = "len=1; " + frame["observation"]
    ref[("toy", "window")]["target_grid_sha256"] = frame["grid_sha256"]
    after, = H.history_jobs(changed, ref, tmp_path / "b")
    assert before["prompt"] == after["prompt"]
    assert before["target"] != after["target"]
    assert "CHANGED_NEXT" not in after["prompt"]


def test_history_length_increments_at_target_without_reset():
    context = [str(i) for i in range(10)]
    inputs, target = H.history_frames({"context_frame_ids": context,
        "past_actions": ["noop"] * 9, "future_frame_ids": ["10", "11"], "future_actions": ["noop"] * 2})
    assert list(map(len, inputs)) == list(range(1, 11))
    assert target == [str(i) for i in range(11)]


def test_changed_reference_fails_before_requests(dataset, tmp_path):
    manifest, references = dataset
    references[("toy", "window")]["prompt"] += "corrupted"
    with pytest.raises(ValueError, match="singleton control"):
        list(H.history_jobs(manifest, references, tmp_path / "bad"))
