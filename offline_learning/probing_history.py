"""Native FD-1 with causal observation histories on both sides of perception.

This separate preparation path preserves the frozen singleton evaluator and its
source hashes. It uses the same isolated perception worker, API client and scorer.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from probing_common import (
    SCHEMA_VERSION, digest, file_digest, forward_prompt, json_text, perceive,
    perception_runtime, read_json, read_jsonl, write_json,
)
from probing_eval import artifact_groups, prepared_protocol
from probing_manifest import verify_manifest

HISTORY_POLICY = {
    "mode": "causal_window_prefix",
    "input": "P([X_window_start, ..., X_i]) for each observed input state i",
    "target": "P([X_window_start, ..., X_t, X_t+1])",
    "extra_observations_before_window": False,
    "future_observations_in_prompt": False,
    "perception_program_modified": False,
}


def history_adapter(code: str) -> str:
    """Transport an ordered history through the existing single-string worker.

    The original program executes in its own fresh namespace and receives the
    decoded list of observations. Nothing is appended to or edited in that program.
    Encoding the entire list also makes the existing observation cache key include
    every history frame, in order, rather than only the last frame.
    """
    return (
        "import json as _history_json\n"
        f"_history_source = {code!r}\n"
        "def perceive(transport):\n"
        "    observations = _history_json.loads(transport[-1])\n"
        "    if not isinstance(observations, list) or not observations or not all(isinstance(x, str) for x in observations):\n"
        "        raise ValueError('history must be a nonempty list of observations')\n"
        "    namespace = {}\n"
        "    exec(_history_source, namespace)\n"
        "    return namespace['perceive'](observations)\n"
    )


def history_frames(window: dict) -> tuple[list[list[str]], list[str]]:
    context = window["context_frame_ids"]
    if not context or len(context) != len(window["past_actions"]) + 1:
        raise ValueError("context/action alignment mismatch")
    if not window["future_frame_ids"] or not window["future_actions"]:
        raise ValueError("FD-1 requires one future transition")
    return ([context[:i + 1] for i in range(len(context))],
            context + window["future_frame_ids"][:1])


def select_reference_jobs(reference: Path) -> dict[tuple[str, str], dict]:
    prepared_protocol(reference)
    selected = {}
    for job in read_jsonl(reference / "jobs.jsonl"):
        if (job["kind"] == "forward" and job["mode"] == "learned_native"
                and job["horizon"] == 1 and job["arm"] == "Plain"
                and any(cp["label"] == "final" for cp in job["checkpoints"])):
            key = (job["game"], job["query_id"])
            if key in selected:
                raise ValueError(f"duplicate reference query: {key}")
            selected[key] = job
    return selected


def history_jobs(manifest: dict, reference_jobs: dict, cache_dir: Path):
    """Reconstruct and verify the singleton control before replacing both sides."""
    expected = {(game, window["id"]) for game, data in manifest["games"].items()
                for window in data["windows"]}
    if expected != set(reference_jobs):
        raise ValueError("reference and manifest FD-1 query coverage differ")
    timeout = manifest["config"]["perception_runtime"]["frame_timeout_s"]
    for game, data in sorted(manifest["games"].items()):
        print(f"[{game}] preparing history-aware inputs and targets", flush=True)
        runs = [run for run in data["runs"] if run["arm"] == "Plain"]
        if len(runs) != 1:
            raise ValueError(f"expected one Plain run: {game}")
        groups = list(artifact_groups(runs[0], {"final"}))
        if len(groups) != 1:
            raise ValueError(f"expected one final P/K pair: {game}")
        artifact = groups[0]["artifact"]
        if (digest(artifact["perception"]) != artifact["perception_sha256"]
                or digest(artifact["knowledge"]) != artifact["knowledge_sha256"]):
            raise ValueError("artifact content hash mismatch")
        frames = data["frames"]
        sequences, layouts, singleton_observations = {}, {}, {}
        for window in data["windows"]:
            inputs, target = history_frames(window)
            keys = []
            for ids in inputs + [target]:
                observations = [frames[fid]["observation"] for fid in ids]
                encoded = json_text(observations)
                key = digest(encoded)
                sequences[key] = encoded
                keys.append(key)
                singleton_observations.update({fid: frames[fid]["observation"] for fid in ids})
            layouts[window["id"]] = (inputs, target, keys)
        original = perceive(artifact["perception"], singleton_observations,
                            timeout=timeout, cache_dir=cache_dir / "singleton")
        historical = perceive(history_adapter(artifact["perception"]), sequences,
                              timeout=timeout, cache_dir=cache_dir / "history")
        for window in data["windows"]:
            reference = reference_jobs[(game, window["id"])]
            ctx = window["context_frame_ids"]
            target_id = window["future_frame_ids"][0]
            expected_fields = {
                "input_frame_ids": ctx, "target_frame_id": target_id,
                "past_actions": window["past_actions"],
                "future_actions": window["future_actions"][:1],
                "drive_id": window["drive_id"], "row_index": window["row_index"],
                "user_id": window["user_id"],
                "perception_sha256": artifact["perception_sha256"],
                "knowledge_sha256": artifact["knowledge_sha256"],
                "target_grid_sha256": frames[target_id]["grid_sha256"],
            }
            if any(reference[key] != value for key, value in expected_fields.items()):
                raise ValueError(f"reference source mismatch: {game}/{window['id']}")
            old_states = [original[fid]["output"] for fid in ctx]
            old_prompt = forward_prompt(old_states, window["past_actions"],
                window["future_actions"][:1], artifact["knowledge"], [], native=True)
            if (old_prompt != reference["prompt"] or original[target_id]["output"] != reference["target"]
                    or original[ctx[-1]]["output"] != reference["start"]):
                raise ValueError(f"singleton control no longer reproduces: {game}/{window['id']}")
            inputs, target_ids, keys = layouts[window["id"]]
            values = [historical[key] for key in keys]
            errors = sorted({value["error"] for value in values if value["error"]})
            if any(not value["output"] for value in values):
                errors.append("empty perception output")
            states = [value["output"] for value in values[:-1]]
            target = values[-1]["output"]
            prompt = forward_prompt(states, window["past_actions"], window["future_actions"][:1],
                                    artifact["knowledge"], [], native=True)
            job = {key: value for key, value in reference.items()
                   if key not in {"job_id", "request_key", "protocol_sha256", "preset_response"}}
            job.update({"prompt": prompt, "start": states[-1], "target": target,
                "native_static": states[-1] == target, "representation_errors": errors,
                "perception_history_mode": HISTORY_POLICY["mode"],
                "input_perception_frame_ids": inputs, "target_perception_frame_ids": target_ids,
                "reference_job_id": reference["job_id"],
                "reference_prompt_sha256": digest(reference["prompt"]),
                "reference_target_sha256": digest(reference["target"]),
                "history_changes_prompt": prompt != reference["prompt"],
                "history_changes_target": target != reference["target"],
                "history_changes_start": states[-1] != reference["start"]})
            yield job


def prepare_history(manifest: dict, reference: Path, out: Path, model: dict) -> dict:
    verify_manifest(manifest)
    runtime = manifest["config"]["perception_runtime"]
    if perception_runtime(runtime["frame_timeout_s"]) != runtime:
        raise ValueError("perception runtime changed; rebuild the manifest")
    if not all(data["audit"]["replay_status"] == "verified" for data in manifest["games"].values()):
        raise ValueError("history evaluation requires replay-verified source trajectories")
    reference_jobs = select_reference_jobs(reference)
    reference_protocol = read_json(reference / "protocol.json")
    implementation = {name: file_digest(Path(__file__).with_name(name)) for name in
        ("probing_history.py", "probing_eval.py", "probing_common.py", "probing_perception.py", "probing_formats.py")}
    implementation["scripts/eval_probing_history.py"] = file_digest(
        Path(__file__).with_name("scripts") / "eval_probing_history.py")
    config = {"arms": ["Plain"], "checkpoints": ["final"], "forward_modes": ["learned_native"],
              "reconstruction_modes": [], "horizons": [1], "examples": 0,
              "max_prompt_chars": 131072, "model": model, "perception_history": HISTORY_POLICY}
    protocol = {"schema_version": SCHEMA_VERSION, "config": config,
        "manifest_sha256": manifest["manifest_sha256"], "implementation": implementation,
        "reference_arm": "Plain", "games": sorted(manifest["games"]),
        "source_verification": True, "replay_verified": True,
        "evaluation_population": manifest["config"]["split"],
        "reference_protocol_sha256": reference_protocol["protocol_sha256"],
        "reference_jobs_sha256": file_digest(reference / "jobs.jsonl")}
    protocol["protocol_sha256"] = digest(protocol)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists() and read_json(out / "protocol.json") != protocol:
        raise ValueError("output directory belongs to a different protocol")
    write_json(out / "protocol.json", protocol)
    keys, count, impacts = set(), 0, defaultdict(Counter)
    prompt_chars, max_chars = 0, 0
    tmp = out / "jobs.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as stream:
        for job in history_jobs(manifest, reference_jobs, out / "perception_cache"):
            job["protocol_sha256"] = protocol["protocol_sha256"]
            job["job_id"] = digest(job)
            job["request_key"] = digest({"prompt": job["prompt"], "model": model,
                "manifest": manifest["manifest_sha256"], "implementation": implementation,
                "perception_history": HISTORY_POLICY})
            if len(job["prompt"]) > config["max_prompt_chars"]:
                raise ValueError("history prompt exceeds character budget")
            if job["request_key"] not in keys:
                prompt_chars += len(job["prompt"])
            max_chars = max(max_chars, len(job["prompt"]))
            keys.add(job["request_key"])
            stream.write(json_text(job) + "\n")
            count += 1
            impact = impacts[job["game"]]
            impact["queries"] += 1
            for field in ("history_changes_prompt", "history_changes_target", "history_changes_start"):
                impact[field] += job[field]
            impact["perception_errors"] += bool(job["representation_errors"])
            impact["native_static"] += job["native_static"]
    tmp.replace(out / "jobs.jsonl")
    cached = sum((out / "calls" / f"{key}.json").exists() for key in keys)
    prepared = {"jobs": count, "by_mode": {"forward/Plain/learned_native": count},
        "unique_model_requests": len(keys), "cached_requests": cached,
        "uncached_requests": len(keys) - cached, "max_prompt_characters": max_chars,
        "unique_prompt_characters": prompt_chars, "jobs_sha256": file_digest(out / "jobs.jsonl"),
        "protocol_sha256": protocol["protocol_sha256"], "horizons": [1],
        "all_singleton_controls_reproduced": True}
    write_json(out / "prepared.json", prepared)
    write_json(out / "history_impact.json", {"policy": HISTORY_POLICY, "per_game": dict(impacts)})
    return prepared
