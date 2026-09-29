#!/usr/bin/env python3
"""One world-model update: the hook a harness's `run.py --pause-hook` runs at a pause.

    run.py ... --pause-hook "/home/ays57/bai/.venv/bin/python /home/ays57/bai/online_learning/update.py"

`--env grid` for the grid-game harness (cc_grid); the default is Craftax's (envs.py).

appends `--env-dir <env_dir> --workspace <ws> --update <k> --result <json>`. Update k
closes segment k-1 (the actions since the previous pause) and:

  1. reads the run so far (buffer.py) and writes it as a drive (drives.py);
  2. scores the model the agent has been using on the closed segment (prequential.py);
  3. picks 100 rows, ~50 new and ~50 replayed (sampler.py);
  4. runs rexpure on them, warm-started from the current model;
  5. screens the candidates, best first: the game's name is redacted, and P must run
     in the agent's interpreter on recent frames, fast, with output that varies;
  6. ships the first that passes into `<ws>/model/`, atomically.

Everything it writes, except `model/`, lives in `<env_dir>/online/`, outside the
workspace. It never raises past main(): a failed update leaves the previous model
where it was, and says so in the result.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAI = HERE.parent
sys.path.insert(0, str(BAI))

from online_learning import buffer, drives, sampler  # noqa: E402
from online_learning.envs import CRAFTAX_ACTIONS, PROFILES  # noqa: E402

REXPURE = BAI / "offline_learning" / "rexpure_optimize.py"
REFLECTION_MODEL = "claude-opus-5-5"  # the reflector for runs started from 2026-09-28
# The Craftax harness's, kept under their old names for the scripts that import them.
ACTIONS = ",".join(CRAFTAX_ACTIONS)
NAMES = PROFILES["craftax"].names
AGENT_PYTHON = PROFILES["craftax"].agent_python

# Runs a candidate P the way the agent's ./perceive will: under the agent's
# interpreter (numpy + Pillow only), on real frames, timed.
GATE = r"""
import json, sys, time
job = json.load(sys.stdin)
ns = {}
try:
    exec(job["code"], ns)
    fn = ns["perceive"]
    outs, slowest = [], 0.0
    for f in job["frames"]:
        t0 = time.perf_counter()
        out = fn([f])
        slowest = max(slowest, time.perf_counter() - t0)
        outs.append(out if isinstance(out, str) else str(out))
    print(json.dumps({"ok": True, "distinct": len(set(outs)), "slowest": slowest,
                      "empty": sum(not o.strip() for o in outs)}))
except BaseException as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}))
"""

# The same for a recursive P: perceive(prev, observation) over consecutive frames of one
# life from prev = "", as ./perceive calls it; a state over the cap fails it, as it
# would fail every transition in training.
GATE_RECURSIVE = r"""
import json, sys, time
job = json.load(sys.stdin)
try:
    code = compile(job["code"], "<perception>", "exec")
    outs, slowest, prev = [], 0.0, ""
    for f in job["frames"]:
        t0 = time.perf_counter()
        ns = {}
        exec(code, ns)  # afresh per frame, as in training: prev is its only memory
        out = ns["perceive"](prev, f)
        slowest = max(slowest, time.perf_counter() - t0)
        prev = out if isinstance(out, str) else str(out)
        if len(prev) > job["cap"]:
            raise ValueError(f"state of {len(prev)} chars, over the cap of {job['cap']}")
        outs.append(prev)
    print(json.dumps({"ok": True, "distinct": len(set(outs)), "slowest": slowest,
                      "empty": sum(not o.strip() for o in outs),
                      "longest": max(map(len, outs), default=0)}))
except BaseException as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}))
"""


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env-dir", required=True, type=Path)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--update", required=True, type=int)
    ap.add_argument("--result", required=True, type=Path)
    ap.add_argument("--env", choices=sorted(PROFILES), default="craftax",
                    help="which harness the run is from (envs.py)")
    # the learner, per notes/online-eval-impl-plan.md
    ap.add_argument("--max-nodes", type=int, default=5)
    ap.add_argument("--n-new", type=int, default=sampler.N_NEW)
    ap.add_argument("--n-replay", type=int, default=sampler.N_REPLAY)
    ap.add_argument("--context-k", type=int, default=None,
                    help="temporal window (default 3; 0 under --recursive-p)")
    ap.add_argument("--perception-history", type=int, default=1)
    ap.add_argument("--recursive-p", action="store_true",
                    help="learn perceive(prev, observation), run along each life, in "
                         "place of the window (rexpure --recursive-p)")
    ap.add_argument("--state-cap", type=int, default=3000)
    ap.add_argument("--burn-in", type=int, default=None)
    ap.add_argument("--propose-batch", type=int, default=2)
    ap.add_argument("--p-edits", action=argparse.BooleanOptionalAction, default=True,
                    help="P's proposals come back as patches, not full rewrites "
                         "(rexpure --p-edits; the default since 2026-09-28)")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--task-model", default="claude-haiku-4-5:nothink")
    ap.add_argument("--reflection-model", default=None,
                    help=f"default {REFLECTION_MODEL}; a run that began before that default "
                         "keeps the model it started with (see reflector())")
    ap.add_argument("--client", default="vllm",
                    help="'vllm' = the local Claude CLI proxy (HOSTED_VLLM_API_BASE)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--no-prequential", action="store_true")
    ap.add_argument("--gate-frames", type=int, default=20)
    ap.add_argument("--gate-seconds", type=float, default=2.0)
    a = ap.parse_args()
    if a.recursive_p:
        if a.context_k not in (None, 0):
            ap.error("--recursive-p replaces the window: drop --context-k")
        if a.perception_history != 1:
            ap.error("--recursive-p replaces --perception-history")
        a.context_k = 0
    elif a.context_k is None:
        a.context_k = 3
    a.profile = PROFILES[a.env]
    a.actions = a.profile.actions([])  # the grid's are read off the run in run()
    return a


def cfg_of(a) -> dict:
    return {"actions": a.actions, "env": a.profile.invdyn_env,
            "id_n_actions": a.profile.id_universe(a.actions),
            "context_k": a.context_k, "k_choices": 5,
            "cfd_decoys": 3, "id_eps": 0.1, "task_model": a.task_model, "client": a.client,
            "timeout": a.timeout, "concurrency": a.concurrency,
            "perception_history": a.perception_history,
            "recursive": ({"state_cap": a.state_cap, "burn_in": a.burn_in}
                          if a.recursive_p else None)}


def rexpure_argv(a, drive: Path, selection: Path, ship: Path, out: Path) -> list[str]:
    """The optimizer's command line for one update (also rebuilt by replay_prompt_ab.py)."""
    argv = [
        sys.executable, "-u", str(REXPURE), "--run", str(drive), "--pin-train-file", str(selection),
        "--actions", ",".join(a.actions),
        "--id-n-actions", str(a.profile.id_universe(a.actions)),
        "--context-k", str(a.context_k), "--perception-history", str(a.perception_history),
        "--max-nodes", str(a.max_nodes), "--contrastive-fd", "--cfd-hard-decoys",
        "--composite", "min", "--id-set-loss", "--id-eps", "0.1", "--fd-scorer", "none",
        "--task-model", a.task_model,
        "--reflection-model", a.reflection_model, "--client", a.client,
        "--reflection-client", a.client, "--llm-timeout", str(a.timeout),
        "--hedge-delay", "0", "--reflection-timeout", str(a.timeout),
        "--reflection-hedge-delay", "0", "--propose-batch", str(a.propose_batch),
        "--concurrency", str(a.concurrency), "--seed", str(a.update), "--out-dir", str(out),
        "--start-perception", str(ship / "perceive.py" if (ship / "perceive.py").exists()
                                  else a.profile.seed_p),
    ]
    if (ship / "world.md").exists():
        argv += ["--start-beliefs", str(ship / "world.md")]
    argv.append("--p-edits" if a.p_edits else "--no-p-edits")
    if a.recursive_p:
        argv += ["--recursive-p", "--state-cap", str(a.state_cap)]
        if a.burn_in is not None:
            argv += ["--burn-in", str(a.burn_in)]
    return argv


def rexpure(a, drive: Path, selection: Path, ship: Path, out: Path) -> tuple[int, dict]:
    argv = rexpure_argv(a, drive, selection, ship, out)
    with (out / "rexpure.log").open("w") as log:
        code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                              cwd=BAI).returncode
    summary = out / f"test_summary_rexpure_seed{a.update}.json"
    return code, (json.loads(summary.read_text()) if summary.exists() else {})


def candidates(out: Path, seed: int) -> list[dict]:
    path = out / f"rexpure_run_seed{seed}" / "candidates.jsonl"
    if not path.exists():
        return []
    cands = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(cands, key=lambda c: -c.get("train_score", 0.0))


def redact(text: str, names=None) -> tuple[str, int]:
    # identifier-safe: the name also turns up inside P's variable names
    return (names or NAMES).subn("game", text)


def gate(code: str, frames: list[str], limit: float, cap: int | None = None,
         python: Path | None = None) -> dict:
    """cap set = a recursive P: frames must then be consecutive frames of one life.
    `frames` are what P is handed: image paths for Craftax, board text for the grid."""
    script = GATE if cap is None else GATE_RECURSIVE
    python = python or AGENT_PYTHON
    proc = subprocess.run([str(python), "-c", script], input=json.dumps(
        {"code": code, "frames": frames, "cap": cap}), capture_output=True, text=True,
        timeout=300)
    try:
        got = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-500:]}
    if got.get("ok"):
        if got["distinct"] < 2:
            got.update(ok=False, error="constant output")
        elif got["slowest"] > limit:
            got.update(ok=False, error=f"too slow: {got['slowest']:.2f}s")
    return got


def ship_to(ws: Path, ship: Path, code: str, beliefs: str, version: dict) -> None:
    """The online store and the workspace's `model/`, the latter atomically."""
    ship.mkdir(parents=True, exist_ok=True)
    (ship / "perceive.py").write_text(code)
    (ship / "world.md").write_text(beliefs)
    tmp, live, old = ws / "model.tmp", ws / "model", ws / "model.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    (tmp / "perceive.py").write_text(code)
    (tmp / "world.md").write_text(beliefs)
    (tmp / "VERSION").write_text(json.dumps(version, indent=2) + "\n")
    if live.exists():
        live.rename(old)
    tmp.rename(live)
    shutil.rmtree(old, ignore_errors=True)


def reflector(a, online: Path) -> str:
    """The reflection model, fixed for the life of a run in `online/reflection_model`.

    The hook is re-invoked at every pause, so a changed default would otherwise switch a
    run's reflector mid-run. A run with updates but no pin predates the pin, and those all
    used claude-opus-5.
    """
    pin = online / "reflection_model"
    if a.reflection_model:
        model = a.reflection_model
    elif pin.exists():
        model = pin.read_text().strip()
    elif any(int(d.name) < a.update for d in (online / "updates").glob("[0-9][0-9][0-9]")):
        model = "claude-opus-5"
    else:
        model = REFLECTION_MODEL
    if not pin.exists():
        online.mkdir(parents=True, exist_ok=True)
        pin.write_text(model + "\n")
    return model


def run(a) -> dict:
    started = time.monotonic()
    online = a.env_dir / "online"
    a.reflection_model = reflector(a, online)
    out = online / "updates" / f"{a.update:03d}"
    out.mkdir(parents=True, exist_ok=True)
    ship = online / "ship"
    result: dict = {"update": a.update, "shipped": False, "cost_usd": 0.0,
                    "reflection_model": a.reflection_model}

    record = json.loads((a.env_dir / "result.json").read_text())
    pauses = record.get("pauses", [])
    at = pauses[a.update - 1]["at"] if len(pauses) >= a.update else record["actions_used"]
    result["at"] = at

    steps = buffer.read_steps(a.env_dir, upto=at)
    if a.profile.frames_as_text:
        store, first = buffer.TextFrames(a.workspace), "frames/000000.txt"
    else:
        store, first = buffer.FrameStore(a.workspace, online), buffer.FIRST_FRAME
    lives = buffer.build(steps, store, first)
    store.save()
    rows = buffer.rows(lives)
    a.actions = a.profile.actions([s["action"] for s in steps])
    drive = drives.write(lives, online / "drive")
    result["buffer"] = {"transitions": len(rows), "lives": len(lives)}

    cfg = cfg_of(a)
    costs = {}
    if (ship / "perceive.py").exists() and not a.no_prequential:
        from online_learning import prequential  # noqa: PLC0415 -- heavy import
        keys = [r.key for r in sampler.segment_rows(rows, a.update, a.profile.run_cap)]
        pre = prequential.score((ship / "perceive.py").read_text(),
                                (ship / "world.md").read_text(), drive, keys, cfg,
                                seed=a.update, out=out)
        result["prequential"] = pre
        costs["prequential"] = pre.get("cost_usd", 0.0)

    selection = sampler.select(rows, a.update, random.Random(a.update),
                               n_new=a.n_new, n_replay=a.n_replay,
                               run_cap=a.profile.run_cap)
    (out / "selection.json").write_text(json.dumps(selection, indent=1))
    result["composition"] = selection["composition"]
    if not selection["train"]:
        result["error"] = "no eligible rows"
        return result

    code, summary = rexpure(a, drive, out / "selection.json", ship, out)
    result["rexpure_exit"] = code
    costs.update({f"rexpure_{k}": v for k, v in (summary.get("cost_usd") or {}).items()})
    result["best_train_score"] = summary.get("best_train_score")
    result["cost_usd"] = round(sum(costs.values()), 4)
    result["costs"] = costs

    if a.recursive_p:
        # a recursive P is run along a life: the latest life's last frames, in order
        last = next((lf for lf in reversed(lives) if lf.rows), None)
        life = ([last.rows[0].x_t] + [r.x_t1 for r in last.rows]) if last else []
        frames, cap = life[-a.gate_frames:], a.state_cap
    else:
        frames, cap = [r.x_t1 for r in rows[-a.gate_frames:]], None
    screened = []
    for cand in candidates(out, a.update):
        p, n_p = redact(cand.get("perception", ""), a.profile.names)
        d, n_d = redact(cand.get("world_knowledge", ""), a.profile.names)
        verdict = gate(p, frames, a.gate_seconds, cap, a.profile.agent_python)
        screened.append({"idx": cand["idx"], "train_score": cand.get("train_score"),
                         "redactions": n_p + n_d, **verdict})
        if verdict.get("ok"):
            version = {"update": a.update, "through_action": at,
                       "perception_history": a.perception_history}
            if a.recursive_p:  # ./perceive runs it along the current life
                version["recursive"] = {"state_cap": a.state_cap, "burn_in": a.burn_in}
            ship_to(a.workspace, ship, p, d, version)
            result.update(shipped=True, ship={"idx": cand["idx"],
                                              "train_score": cand.get("train_score"),
                                              "redactions": n_p + n_d})
            break
    result["screened"] = screened
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


def main() -> int:
    a = parse()
    if a.client == "vllm":
        os.environ.setdefault("HOSTED_VLLM_API_BASE", "http://127.0.0.1:8000/v1")
        os.environ.setdefault("HOSTED_VLLM_API_KEY", "local-proxy")
    # the proxy holds a request through a usage-limit window; retry enough to outlast it
    os.environ.setdefault("LLM_RETRIES", "40")
    os.environ.setdefault("LLM_TIMEOUT_S", str(a.timeout))
    os.environ.setdefault("LLM_HEDGE_DELAY_S", "0")
    try:
        result = run(a)
        code = 0
    except Exception as exc:  # the harness carries on regardless; say what broke
        traceback.print_exc()
        result = {"update": a.update, "shipped": False, "cost_usd": 0.0,
                  "error": f"{type(exc).__name__}: {exc}"}
        code = 1
    a.result.parent.mkdir(parents=True, exist_ok=True)
    a.result.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "screened"}, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
