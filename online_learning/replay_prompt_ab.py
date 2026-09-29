#!/usr/bin/env python3
"""Paired replay of one online update's reflection step: OLD prompt vs NEW prompt.

For each proposal the update made, both arms start from the same parent and the same
stored evaluation of it (resume_batches.jsonl, i.e. the exact F outputs the run built
its prompt from):

  old  -- the prompt the run actually sent (reflection_calls.jsonl), re-proposed;
          the run's own child (process_log new_score) is kept as one more old sample.
  new  -- the prompt the CURRENT code builds from that same stored evaluation. The
          cFD renderings it now shows are recomputed locally (P on each option; no LLM).

Both arms use the reflector the run used, and every child is scored by the same F on
the same transitions of the train batch (fingerprint-checked against the run), so the
prompt is the only difference. One child score is noisy: read the paired deltas, not
single rows.

--p-edits (default) asks both arms for P's change as a diff: the new arm through the
template, the old arm by swapping only its closing format line (its own steering
sentence is kept). --subset N scores every child on the same N transitions, and the
parent's score on them comes from its stored evaluation, so each child also has a gain
over its parent. Proposals run on --workers threads; one process per update.

    uv run python online_learning/replay_prompt_ab.py \\
        --launch ~/agent-runs/20260925-211320 --update 9 --subset 40 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAI = HERE.parent
sys.path.insert(0, str(BAI))
sys.path.insert(0, str(BAI / "offline_learning"))

import invdyn_core as core  # noqa: E402
import rexpure_optimize as rex  # noqa: E402
from online_learning import buffer, drives  # noqa: E402
from online_learning import update as U  # noqa: E402
from validate import make_config  # noqa: E402


def rebuild(launch: Path, u: int, scratch: Path, p_edits: bool):
    """The update's train batch, adapter and templates, exactly as its optimizer had them."""
    (env_dir,) = [d for d in (launch / ".envs").iterdir() if d.is_dir()]
    online = env_dir / "online"
    out = online / "updates" / f"{u:03d}"
    record = json.loads((env_dir / "result.json").read_text())
    at = record["pauses"][u - 1]["at"]
    store = buffer.FrameStore(launch / env_dir.name, online)  # read-only unless save()d
    lives = buffer.build(buffer.read_steps(env_dir, upto=at), store)
    drive = drives.write(lives, scratch / "drive")

    sys_argv = sys.argv
    sys.argv = ["update.py", "--recursive-p", "--env-dir", str(env_dir), "--workspace",
                str(launch / env_dir.name), "--update", str(u), "--result", "/dev/null"]
    try:
        a = U.parse()
    finally:
        sys.argv = sys_argv
    # the reflector this update actually used, as its optimizer logged it
    log = (out / "rexpure.log").read_text()
    a.reflection_model = log.split("reflection_lm = ", 1)[1].split()[0]
    if a.client == "vllm":
        os.environ.setdefault("HOSTED_VLLM_API_BASE", "http://127.0.0.1:8000/v1")
        os.environ.setdefault("HOSTED_VLLM_API_KEY", "local-proxy")
    os.environ.setdefault("LLM_RETRIES", "40")
    os.environ.setdefault("LLM_TIMEOUT_S", str(a.timeout))
    os.environ.setdefault("LLM_HEDGE_DELAY_S", "0")
    argv = U.rexpure_argv(a, drive, out / "selection.json", online / "ship", scratch)
    args = rex.build_parser().parse_args(argv[3:])  # drop [python, -u, rexpure_optimize.py]
    if args.reflection_model is None:
        args.reflection_model = args.task_model

    train, _test, pool, context_k, whitelist, transitions, id_n = rex.build_data(
        args, random.Random(args.seed))
    run_dir = out / f"rexpure_run_seed{u}"
    want = json.loads((run_dir / "resume_state.json").read_text())["train_fingerprint"]
    got = core._train_fingerprint(train)
    if got != want:
        raise SystemExit(f"rebuilt train batch {got} != the run's {want}")
    env_name = core.infer_env_name(transitions)
    if (env_name or "").startswith("craftax"):
        core.set_default_knowledge(core.default_knowledge_for(
            env_name, [x for x in args.actions.split(",") if x.strip()]))
    recursive = (core.Recursive(state_cap=args.state_cap, burn_in=args.burn_in)
                 if args.recursive_p else None)
    task_cfg = make_config(args.task_model, args.client,
                           provider_order=args.task_provider_order,
                           reasoning_json=args.task_reasoning_json)
    refl_cfg = make_config(args.reflection_model, args.reflection_client or args.client,
                           provider_order=args.reflection_provider_order,
                           hedge_delay_s=args.reflection_hedge_delay,
                           timeout_s=args.reflection_timeout,
                           reasoning_json=args.reflection_reasoning_json)
    adapter = core.InvDynAdapter(
        task_cfg, pool, concurrency=args.concurrency, fd_scorer=args.fd_scorer,
        fd_weight=args.fd_weight, fd_reflect=args.fd_reflect, analyze_mistakes=False,
        context_k=context_k, reuse_traces=True,
        gate_train_x=rex._gate_inputs(train, args.perception_history, recursive),
        id_set_loss=args.id_set_loss, id_eps=args.id_eps, id_n_actions=id_n,
        credited_scoring=args.credited_scoring, composite=args.composite,
        softmin_tau=args.softmin_tau, contrastive_fd=args.contrastive_fd,
        cfd_raw_targets=args.cfd_raw_targets, no_id=args.no_id,
        reflect_max_failures=args.reflect_max_failures,
        reflect_raw_prefix=args.reflect_raw_prefix, image_cls=core.Image,
        perception_history=args.perception_history, recursive=recursive)
    templates = core.build_reflection_templates(
        env_name, no_id=args.no_id, perception_history=args.perception_history,
        recursive=recursive, contrastive_fd=args.contrastive_fd,
        cfd_raw_targets=args.cfd_raw_targets,
        fd_scorer=args.fd_scorer if args.fd_weight > 0 else "none",
        composite=args.composite, p_edits=p_edits)
    return dict(train=train, adapter=adapter, templates=templates, refl_cfg=refl_cfg,
                run_dir=run_dir, recursive=recursive, args=args)


def proposals(run_dir: Path, train) -> list[dict]:
    """(parent, component, stored parent batch, logged old prompt, logged child score)."""
    plog = [json.loads(ln) for ln in (run_dir / "process_log.jsonl").open()]
    calls = [json.loads(ln) for ln in (run_dir / "reflection_calls.jsonl").open()]
    batches = {}
    for ln in (run_dir / "resume_batches.jsonl").open():
        d = json.loads(ln)
        trajs = [dict(st, tr=train[j]["tr"]) for j, st in enumerate(d["trajectories"])]
        batches[d["cand_idx"]] = (d["candidate"], core.EvaluationBatch(
            outputs=d["outputs"], scores=d["scores"], trajectories=trajs))
    # reflection_calls is appended in COMPLETION order, which --propose-batch > 1
    # scrambles, so match each iteration to the unused call for its component whose
    # prompt contains the parent's full component text.
    rows, used = [], set()
    for rec in [r for r in plog if r.get("components")]:
        (comp,) = rec["components"]
        parent, batch = batches[rec["selected"]]
        body = parent.get(comp, "")
        # the call's own component label is unreliable too (stale thread context), so
        # read the component off the template's opening line
        cands = [j for j, c in enumerate(calls)
                 if j not in used and _component_of(_text(c["prompt"])) == comp]
        full = [j for j in cands if body and body in _text(calls[j]["prompt"])]
        if not (full or cands):
            raise SystemExit(f"it={rec['i']}: no logged {comp} call left to pair with")
        j = (full or cands)[0]
        used.add(j)
        call = calls[j]
        rows.append(dict(iteration=rec["i"], parent_idx=rec["selected"], component=comp,
                         parent=parent, batch=batch, old_prompt=call["prompt"],
                         parent_score=rec.get("selected_score"),
                         logged_child=rec.get("new_score")))
    return rows


def add_cfd_renders(batch, train, code: str, recursive) -> None:
    """The fields the new prompt reads and the old code never stored: P's output for
    every contrastive option (exactly as evaluate() renders it) and the true index."""
    for t, inst in zip(batch.trajectories, train):
        opts = inst.get("cfd_options") or []
        if not opts or t.get("cfd_score") is None or t.get("cfd_rendered"):
            continue
        truth = (inst["tr"].x_t1 or "").strip()
        t["cfd_true_idx"] = next((i + 1 for i, o in enumerate(opts)
                                  if (o or "").strip() == truth), None)
        rend = []
        for o in opts:
            z, e = core.render_recursive_option(code, t["z_t"], o, recursive.state_cap)
            rend.append("(perception error)" if e else (z.strip() or "(empty)"))
        t["cfd_rendered"] = rend


# The old perception template's closing instruction: its steering sentence, then the
# full-module format line that --p-edits swaps for the diff request.
_OLD_P_REWRITE = "Rewrite the FULL module so"
_OLD_P_FORMAT = "Provide the complete module within ``` blocks."


def old_prompt_as_edit(prompt: str) -> str:
    """The logged old perception prompt asking for a diff instead of a full rewrite, with
    its own steering kept (only the verb and the format line change)."""
    if prompt.count(_OLD_P_REWRITE) != 1 or prompt.count(_OLD_P_FORMAT) != 1:
        raise SystemExit("old perception prompt: closing instruction not found")
    diff_ask = core._P_EDIT_ASK.split(". ", 1)[1]  # drop "Change the module to improve..."
    return (prompt.replace(_OLD_P_REWRITE, "Change the module so")
            .replace(_OLD_P_FORMAT, diff_ask))


def _component_of(prompt: str) -> str:
    return "world_knowledge" if "WORLD KNOWLEDGE block" in prompt[:200] else "perception"


def _text(prompt) -> str:
    return core._flatten_prompt(prompt)[0] if not isinstance(prompt, str) else prompt


def score(adapter, train, child) -> dict:
    b = adapter.evaluate(train, child, capture_traces=True)
    tr = b.trajectories or []
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return {"score": mean([s for s in b.scores if s is not None]),
            "id": mean([t.get("id_score", 0.0) for t in tr]),
            "cfd": mean([t["cfd_score"] for t in tr if t.get("cfd_score") is not None])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", type=Path, required=True)
    ap.add_argument("--update", type=int, required=True)
    ap.add_argument("--reps", type=int, default=1, help="proposals per (arm, parent)")
    ap.add_argument("--subset", type=int, default=0,
                    help="score children on this many fixed train transitions (0 = all)")
    ap.add_argument("--p-edits", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry", action="store_true", help="build and save both prompts only")
    a = ap.parse_args()
    out = a.out or (BAI / "logs" / "prompt_ab" / f"{a.launch.name}_u{a.update:03d}")
    out.mkdir(parents=True, exist_ok=True)
    ctx = rebuild(a.launch, a.update, out / "scratch", a.p_edits)
    train, adapter, templates = ctx["train"], ctx["adapter"], ctx["templates"]
    idx = (sorted(random.Random(1000 + a.update).sample(range(len(train)), a.subset))
           if 0 < a.subset < len(train) else list(range(len(train))))
    sub = [train[i] for i in idx]
    rows_path = out / "rows.jsonl"
    done = {(r["iteration"], r["arm"], r["rep"])
            for r in map(json.loads, rows_path.open())} if rows_path.exists() else set()
    lm = core.make_reflection_lm(ctx["refl_cfg"])
    lock = threading.Lock()

    tasks = []
    for p in proposals(ctx["run_dir"], train):
        comp = p["component"]
        add_cfd_renders(p["batch"], train, p["parent"]["perception"], ctx["recursive"])
        records = adapter.make_reflective_dataset(p["parent"], p["batch"], [comp])[comp]
        new_prompt = core.render_reflection_prompt(templates[comp], p["parent"].get(comp, ""),
                                                   records)
        old_prompt = p["old_prompt"]
        if a.p_edits and comp == "perception":
            old_prompt = old_prompt_as_edit(_text(old_prompt))
        (out / f"it{p['iteration']}_old.txt").write_text(_text(old_prompt))
        (out / f"it{p['iteration']}_new.txt").write_text(_text(new_prompt))
        ps = [p["batch"].scores[i] for i in idx]
        p["parent_sub"] = sum(ps) / len(ps)
        print(f"it={p['iteration']} {comp}: parent {p['parent_idx']} "
              f"(h={p['parent_score']:.3f}, subset {p['parent_sub']:.3f}) | prompt chars "
              f"old {len(_text(old_prompt))} new {len(_text(new_prompt))}", flush=True)
        for arm, prompt in (("old", old_prompt), ("new", new_prompt)):
            for rep in range(a.reps):
                if (p["iteration"], arm, rep) not in done:
                    tasks.append((p, arm, rep, prompt))
    if a.dry:
        return

    def run(task):
        p, arm, rep, prompt = task
        comp = p["component"]
        t0 = time.perf_counter()
        try:
            if a.p_edits and comp == "perception":
                text = core.propose_perception_edit(lm, prompt, p["parent"][comp])
            else:
                text = core._clean_component(comp, core.extract_proposed_text(lm(prompt)))
            (out / f"it{p['iteration']}_{arm}{rep}_{comp}.txt").write_text(text)
            child = dict(p["parent"], **{comp: text})
            res = score(adapter, sub, child) if text.strip() else {
                "score": 0.0, "id": None, "cfd": None}
            err = None
        except Exception as e:  # noqa: BLE001
            res, text, err = {"score": None}, "", f"{type(e).__name__}: {str(e)[:200]}"
        row = {"update": a.update, "iteration": p["iteration"], "component": comp,
               "arm": arm, "rep": rep, "parent_score": p["parent_score"],
               "parent_sub": p["parent_sub"], "n": len(sub), "p_edits": a.p_edits,
               "logged_child": p["logged_child"], "child_chars": len(text),
               "parent_chars": len(p["parent"].get(comp, "")),
               "wall_s": round(time.perf_counter() - t0), "error": err, **res}
        with lock:
            with rows_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  it={p['iteration']} {arm}{rep}: score={_r(res.get('score'))} "
                  f"(parent {p['parent_sub']:.3f}) id={_r(res.get('id'))} "
                  f"cfd={_r(res.get('cfd'))} chars={len(text)} {row['wall_s']}s"
                  + (f" ERROR {err}" if err else ""), flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(run, tasks))
    report(rows_path)
    print(f"[cost] F ${adapter.total_cost:.2f} | reflection ${core._REFLECTION['cost']:.2f}"
          f" | p-edits {dict(core._P_EDITS)}")


def _r(x):
    return None if x is None else round(x, 3)


def report(rows_path: Path) -> None:
    rows = [r for r in map(json.loads, rows_path.open()) if r.get("score") is not None]
    for arm in ("old", "new"):
        xs = [r for r in rows if r["arm"] == arm]
        if xs:
            m = lambda k: statistics.mean([r[k] for r in xs if r.get(k) is not None])  # noqa: E731
            gain = statistics.mean(r["score"] - r["parent_sub"] for r in xs
                                   if r.get("parent_sub") is not None)
            print(f"{arm}: n={len(xs)} score={m('score'):.3f} (gain over parent "
                  f"{gain:+.3f}) id={m('id'):.3f} cfd={m('cfd'):.3f} "
                  f"child_chars={m('child_chars'):.0f}")
    by_it: dict = {}
    for r in rows:
        by_it.setdefault(r["iteration"], {}).setdefault(r["arm"], []).append(r["score"])
    d = [statistics.mean(v["new"]) - statistics.mean(v["old"])
         for v in by_it.values() if v.get("new") and v.get("old")]
    if d:
        print(f"paired new-old per parent: mean {statistics.mean(d):+.3f} over {len(d)} "
              f"parents ({sum(x > 0 for x in d)} up, {sum(x < 0 for x in d)} down)")
    logged = {r["iteration"]: r["logged_child"] for r in rows}
    print("run's own children (old prompt, one draw each):",
          {k: round(v, 3) for k, v in logged.items() if v is not None})


if __name__ == "__main__":
    main()
