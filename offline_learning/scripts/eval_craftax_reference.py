#!/usr/bin/env python3
"""Phase 2 of the Craftax pilot: score each modality's REFERENCE P before any learning.

A learned P is only interpretable against what a known-good P scores through the very
same harness. So this runs the learner's own held-out scorers -- `eval_on` (ID, set
loss) and `eval_cfd_on` (contrastive FD) -- on the exact test split a learner run with
the reference flags would see, with P fixed to:

  raw        no P: F reads the two raw observations directly (the learner's
             `raw-frame` baseline; two states, no window)
  identity   P = identity_perception.py: the raw observation in every window slot.
             This is the --no-perception ablation's P
  reference  ints, ints_permuted -> the gold P for that arm (craftax_gold_perception.py,
                       or the permuted arm's key-inverting twin): the exact inverse of
                       the package's text render, so the ceiling
             pixels -> craftax_pixel_reference_perception.py, the cc_craftax agent's
                       own pixel reader: a reference, not a ceiling
  learned    whatever `--learned <arm>=<path>` points at -- a P a search shipped. It is
             scored HERE rather than read off the learner's own summary so that it faces
             the identical split, decoys and blind floor as the rows above. Beliefs are
             EMPTY unless `--learned-beliefs <arm>=<path>` is given, because every row
             above is beliefs-free and a learned B would make the comparison a
             comparison of two different things. A run ships the PAIR, though, so score
             it both ways: `--rows learned` with the beliefs is the shipped system

and, once per test drive, `blind`: F sees only the actions around the gap, every state
withheld (eval_on's credited-scoring floor). That prompt holds nothing but the actions
and the baked choices, both identical across arms and across P, so it is one number per
drive rather than one per cell.

If the reference row does not clear `blind` and `raw`, the harness is broken, not a
learner. In the pixel arm, `raw` and `identity` show F nothing but content-hash file
names, so they must sit at `blind` -- anything above it would be a leak through the path.

The split is not re-derived: every flag that shapes it goes through
`rexpure_optimize.build_parser()` into `build_data()`, the function a learner run calls,
and the test fingerprint is recorded so Phase 3 can check it drew the same items. Every
arm shares the split exactly -- same rows, same order, same baked choices -- and this is
checked, not assumed.

Contrastive-FD decoys are drawn from the test drive's OWN frames (the rest of that
held-out stretch of play), not from the training pool as the in-run `--cfd-test` does:
test_d0 is another world, and training-world decoys would be rejectable on sight. They
are chosen once on the FIRST arm and carried to every other arm frame by frame, so all
arms answer the identical question; only the encoding differs. (On a hash-named pixel
frame, or a relabelled integer frame, picking decoys per arm would pick different ones.)

Usage (repo venv):

    uv run python offline_learning/scripts/eval_craftax_reference.py \\
        --data offline_learning/craftax_data/run1_100 \\
        --out logs/2026-09-22/craftax_pilot/phase2 \\
        --learned ints=logs/.../ints/best_perception_rexpure_seed1.py \\
        --learned pixels=logs/.../pixels/best_perception_rexpure_seed1.py

F defaults to the learner's reference decoder (gpt-oss-20b on groq via OpenRouter).
`--client vllm --task-model <claude model>` sends F to the local Claude CLI proxy
instead (start it: bash offline_learning/scripts/claude_proxy_ctl.sh start), with the
proxy settings launch_human_origin.py uses: no hedge (a hedge is a second full CLI
call), a 900 s timeout, and retries enough to ride out a subscription limit window.
Numbers under a different F calibrate THAT F only.
"""
from __future__ import annotations

import os as _bos, sys as _bsys  # offline_learning/ on sys.path (flat-import the kept libs)
_bsys.path.insert(0, _bos.path.dirname(_bos.path.dirname(_bos.path.abspath(__file__))))

import argparse
import csv
import json
import os
import random
from pathlib import Path

from invdyn_core import (  # noqa: E402
    CFD_TEST_SEED_OFFSET,
    _train_fingerprint,
    bake_decoys,
    default_knowledge_for,
    eval_cfd_on,
    eval_on,
    load_transitions,
    make_config,
    run_async,
    set_default_knowledge,
    strip_transitions_obs_metadata,
)
from rexpure_optimize import build_data, build_parser  # noqa: E402

OL = Path(__file__).resolve().parents[1]
DEFAULT_ARMS = ("ints", "pixels")
IDENTITY = OL / "identity_perception.py"
REFERENCE_P = {
    "ints": OL / "craftax_gold_perception.py",
    "ints_permuted": OL / "craftax_gold_perception_permuted.py",
    "pixels": OL / "craftax_pixel_reference_perception.py",
}
csv.field_size_limit(10_000_000)


def split_argv(paths: dict, test_dir: str, a) -> list[str]:
    """The flags that shape the split and the ID metric, as a learner run passes them.
    Everything else in the parser keeps its default."""
    return [
        "--run", paths["run"], "--test-run", test_dir, "--actions", paths["actions"],
        "--train-n", str(a.train_n), "--test-n", str(a.test_n),
        "--k-choices", str(a.k_choices), "--context-k", str(a.context_k),
        "--seed", str(a.seed), "--id-set-loss", "--id-eps", str(a.id_eps),
        "--fd-scorer", "none", "--composite", "min",
    ]


def frame_map(src_dir: Path, dst_dir: Path) -> tuple[dict, int]:
    """One arm's observation -> another's, row by row over one drive's CSVs. Two rows
    can share a source string yet differ in the target only through fields the source
    also carries, so a conflict means the drives are misaligned; counted and raised
    rather than papered over."""
    out, conflicts = {}, 0
    for ep in sorted(src_dir.glob("episode_*")):
        a = list(csv.DictReader((ep / "trajectory.csv").open()))
        b = list(csv.DictReader((dst_dir / ep.name / "trajectory.csv").open()))
        if [r["Action"] for r in a] != [r["Action"] for r in b]:
            raise SystemExit(f"{ep}: {src_dir.parent.parent.name} and "
                             f"{dst_dir.parent.parent.name} action columns differ")
        for ra, rb in zip(a, b):
            prev = out.setdefault(ra["Observation"].strip(), rb["Observation"])
            conflicts += prev != rb["Observation"]
    return out, conflicts


def check_aligned(base: list, other: list, arm: str, fmap: dict) -> None:
    """Same items, same order, same choices, and each base frame's twin in `arm`."""
    if len(base) != len(other):
        raise SystemExit(f"{arm} drew {len(other)} test items, base drew {len(base)}")
    for i, (x, y) in enumerate(zip(base, other)):
        if x["tr"].action != y["tr"].action or x["choices"] != y["choices"]:
            raise SystemExit(f"test item {i}: {arm} disagrees on action/choices")
        for fx, fy in ((x["tr"].x_t, y["tr"].x_t), (x["tr"].x_t1, y["tr"].x_t1)):
            if fmap.get(fx.strip()) != fy:
                raise SystemExit(f"test item {i}: {arm} is not the same transition")


def carry_decoys(src: list, dst: list, fmap: dict) -> int:
    """Give each pixel item the ints item's decoys, frame for frame. Returns how many
    items' pixel options collide with the true next frame (states the ints arm tells
    apart that render identically) -- such an item is answerable only by luck."""
    collided = 0
    for s, d in zip(src, dst):
        truth_i, truth_p = s["tr"].x_t1.strip(), d["tr"].x_t1
        opts = [truth_p if o.strip() == truth_i else fmap[o.strip()]
                for o in s["cfd_options"]]
        collided += sum(o == truth_p for o in opts) > 1
        d["cfd_options"] = opts
    return collided


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(OL / "craftax_data" / "run1_100"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS),
                    help="comma-separated arm directories; the FIRST one is where the "
                         "contrastive decoys are picked and carried from")
    ap.add_argument("--learned", action="append", default=[], metavar="ARM=PATH",
                    help="also score a learned P for that arm, repeatable")
    ap.add_argument("--learned-beliefs", action="append", default=[], metavar="ARM=PATH",
                    help="the world-knowledge block to score the learned P WITH "
                         "(default: empty, like every other row)")
    ap.add_argument("--rows", default="raw,identity,reference,learned",
                    help="which rows to score; a second pass over one row reuses the "
                         "identical split and decoys, so numbers stay comparable")
    ap.add_argument("--drives", default="",
                    help="comma-separated test drives (default: every entry of test_runs)")
    ap.add_argument("--train-n", type=int, default=100)
    ap.add_argument("--test-n", type=int, default=50)
    ap.add_argument("--k-choices", type=int, default=5)
    ap.add_argument("--context-k", type=int, default=9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--id-eps", type=float, default=0.1)
    ap.add_argument("--cfd-decoys", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--task-model", default="openai/gpt-oss-20b")
    ap.add_argument("--task-provider-order", default="groq")
    ap.add_argument("--task-reasoning-json", default='{"effort": "low"}')
    ap.add_argument("--client", default="openrouter",
                    help="'vllm' = the local Claude CLI proxy at HOSTED_VLLM_API_BASE")
    ap.add_argument("--task-hedge-delay", type=float, default=None,
                    help="seconds before a duplicate F request (0 = never; proxy default 0)")
    ap.add_argument("--task-timeout", type=float, default=None,
                    help="per-call F timeout in seconds (proxy default 900)")
    a = ap.parse_args()
    os.environ.setdefault("LLM_TIMEOUT_S", "90")
    os.environ.setdefault("LLM_HEDGE_DELAY_S", "30")
    if a.client == "vllm":
        base = os.environ.setdefault("HOSTED_VLLM_API_BASE", "http://127.0.0.1:8000/v1")
        os.environ.setdefault("HOSTED_VLLM_API_KEY", "local-proxy")
        # the proxy holds a request through a subscription limit (then 503s); the retry
        # backoff caps at 30 s, so allow enough retries to outlast a limit window
        os.environ.setdefault("LLM_RETRIES", "40")
        a.task_hedge_delay = 0.0 if a.task_hedge_delay is None else a.task_hedge_delay
        a.task_timeout = 900.0 if a.task_timeout is None else a.task_timeout
        import urllib.request
        try:
            urllib.request.urlopen(base.rsplit("/", 1)[0] + "/healthz", timeout=5)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"Claude proxy not reachable at {base}: {exc} (start it: "
                             "bash offline_learning/scripts/claude_proxy_ctl.sh start)")

    data, out_root = Path(a.data), Path(a.out)
    arms = [x for x in a.arms.split(",") if x.strip()]
    base_arm = arms[0]
    paths = {arm: json.loads((data / arm / "dataset_paths.json").read_text()) for arm in arms}
    if len({p["actions"] for p in paths.values()}) != 1:
        raise SystemExit("the arms were built with different action enums")
    actions = paths[base_arm]["actions"].split(",")
    set_default_knowledge(default_knowledge_for("craftax", actions))
    cfg = make_config(a.task_model, a.client, provider_order=a.task_provider_order,
                      reasoning_json=a.task_reasoning_json,
                      hedge_delay_s=a.task_hedge_delay, timeout_s=a.task_timeout)
    code = {"identity": IDENTITY.read_text()}
    for arm in arms:
        if arm not in REFERENCE_P:
            raise SystemExit(f"no reference P registered for arm {arm!r}")
        code[("reference", arm)] = REFERENCE_P[arm].read_text()
    for spec in a.learned:
        arm, _, path = spec.partition("=")
        if arm not in arms or not path:
            raise SystemExit(f"--learned wants ARM=PATH with ARM in {arms}: {spec!r}")
        code[("learned", arm)] = Path(path).read_text()
    beliefs = {}
    for spec in a.learned_beliefs:
        arm, _, path = spec.partition("=")
        if arm not in arms or not path:
            raise SystemExit(f"--learned-beliefs wants ARM=PATH: {spec!r}")
        beliefs[arm] = Path(path).read_text()
    rows = [r for r in a.rows.split(",") if r.strip()]
    learned_paths = {spec.split("=", 1)[0]: spec.split("=", 1)[1] for spec in a.learned}
    drives = [d for d in (a.drives.split(",") if a.drives
                          else paths[base_arm]["test_runs"]) if d]

    summary = {"model": a.task_model, "learned": learned_paths, "rows": rows,
               "learned_beliefs": {k: len(v) for k, v in beliefs.items()},
               "k_choices": a.k_choices, "test_n": a.test_n,
               "context_k": a.context_k, "seed": a.seed, "id_eps": a.id_eps,
               "chance_id": 1.0 / a.k_choices, "cfd_decoys": a.cfd_decoys,
               "chance_cfd": 1.0 / (a.cfd_decoys + 1), "drives": {}}
    for drive in drives:
        test_by_arm, fp = {}, {}
        for arm in arms:
            test_dir = paths[arm]["test_runs"][drive]["path"]
            args = build_parser().parse_args(split_argv(paths[arm], test_dir, a))
            _train, test, pool, context_k, whitelist, _tr, id_n = build_data(
                args, random.Random(args.seed))
            test_by_arm[arm] = test
            fp[arm] = _train_fingerprint(test)
        fmaps = {}
        for arm in arms[1:]:
            fmaps[arm], conflicts = frame_map(
                Path(paths[base_arm]["test_runs"][drive]["path"]),
                Path(paths[arm]["test_runs"][drive]["path"]))
            if conflicts:
                raise SystemExit(f"{drive}: {conflicts} {base_arm} frames map to two "
                                 f"{arm} frames")
            check_aligned(test_by_arm[base_arm], test_by_arm[arm], arm, fmaps[arm])

        # Decoys from this drive's own frames, picked on the base arm, carried onward.
        pool_tr = strip_transitions_obs_metadata(load_transitions(
            [Path(paths[base_arm]["test_runs"][drive]["path"])], set(whitelist)))
        short = bake_decoys(test_by_arm[base_arm], pool_tr, a.cfd_decoys,
                            random.Random(a.seed + CFD_TEST_SEED_OFFSET), hard=True)
        collided = {arm: carry_decoys(test_by_arm[base_arm], test_by_arm[arm], fmaps[arm])
                    for arm in arms[1:]}

        rec = {"source": paths[base_arm]["test_runs"][drive]["source"],
               "n": len(test_by_arm[base_arm]), "test_fingerprint": fp[base_arm],
               "id_n_actions": id_n, "action_pool": pool, "cfd_short": short,
               "cfd_option_collisions": collided, "arms": {}}
        for arm in arms:
            test, od = test_by_arm[arm], out_root / drive / arm
            ref = code[("reference", arm)]
            r: dict = {}
            idk = dict(id_set_loss=True, id_eps=a.id_eps, id_n_actions=id_n,
                       concurrency=a.concurrency)
            if "raw" in rows:
                r["raw"], _ = run_async(eval_on(cfg, "", "", test, raw_mode=True,
                                                log_path=od / "id_raw.json", **idk))
            ps = [("identity", code["identity"]), ("reference", ref)]
            if ("learned", arm) in code:
                ps.append(("learned", code[("learned", arm)]))
            for name, p in [x for x in ps if x[0] in rows]:
                # the blind floor rides along on the first windowed call only (see top)
                first = "blind" not in rec
                # beliefs only ever ride with the learned row, and only when asked for
                b = beliefs.get(arm, "") if name == "learned" else ""
                tag = "learned_with_beliefs" if (name == "learned" and b) else name
                r[tag], _ = run_async(eval_on(
                    cfg, p, b, test, context_k=context_k, credited_scoring=first,
                    log_path=od / f"id_{tag}.json", **idk))
                t = json.loads((od / f"id_{tag}.json").read_text())
                if first:
                    rec["blind"] = t["blind_id_floor_mean"]
                r[f"{tag}_hit_rate"] = t["hit_rate"]
                r[f"{tag}_mean_set_size"] = t["mean_set_size"]
            cfd_who = [("reference", ref)] if "reference" in rows else []
            if ("learned", arm) in code and "learned" in rows:
                cfd_who.append(("learned", code[("learned", arm)]))
            for who, p in cfd_who:
                for mode, raw in (("perceived", False), ("raw", True)):
                    # the raw-target question is candidate-independent, so it is the same
                    # number for every P: score it once, off the reference
                    if raw and who != "reference":
                        continue
                    b = beliefs.get(arm, "") if who == "learned" else ""
                    suffix = "_learned_with_beliefs" if (who == "learned" and b) else (
                        "" if who == "reference" else "_learned")
                    key = f"cfd_{mode}{suffix}"
                    r[key], _ = run_async(eval_cfd_on(
                        cfg, p, b, test, concurrency=a.concurrency, context_k=context_k,
                        raw_targets=raw,
                        log_path=od / f"cfd_{who}{suffix or ''}_{mode}.json"))
            rec["arms"][arm] = r
            print(f"[{drive} {arm}] " + " | ".join(
                f"{k}={v:.2f}" for k, v in r.items() if isinstance(v, float)), flush=True)
        summary["drives"][drive] = rec
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nID is the set score (chance {summary['chance_id']:.2f}); "
          f"cFD chance {summary['chance_cfd']:.2f}; model {a.task_model}")
    cols = [c for c in ("blind", "raw", "identity", "reference") if c == "blind" or c in rows]
    if learned_paths and "learned" in rows:
        cols += ["learned", "learned_with_beliefs"]
    cols += ["cfd_perceived", "cfd_raw", "cfd_perceived_learned",
             "cfd_perceived_learned_with_beliefs"]
    print("".join(f"{h:>11}" for h in ["drive", "arm", *cols]))
    for drive, rec in summary["drives"].items():
        for arm, r in rec["arms"].items():
            row = [drive, arm] + [rec["blind"] if c == "blind" else r.get(c) for c in cols]
            if all(x is None for x in row[2:]):
                continue
            print("".join(f"{x:>11.2f}" if isinstance(x, float)
                          else f"{str(x if x is not None else '-'):>11}" for x in row))
    print(f"\n-> {out_root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
