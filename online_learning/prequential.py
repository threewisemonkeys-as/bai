"""Score the current model on play it has not been trained on, before it is retrained.

The closed segment's rows are new to every learner so far, so the model the agent was
using while it played them is scored on them first: inverse dynamics (ID, set loss)
and contrastive forward dynamics (cFD, hard decoys), with the shipped P and D together
-- the pair the agent had. This is the online generalisation curve.

rexpure's own `start-P` test baseline is NOT this: it scores P with empty beliefs.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offline_learning"))

from invdyn_core import (  # noqa: E402
    Recursive,
    bake_choices,
    bake_test_decoys,
    default_knowledge_for,
    eval_cfd_on,
    eval_on,
    load_transitions,
    make_config,
    run_async,
    set_default_knowledge,
)


def score(code: str, beliefs: str, drive: Path, keys: list[tuple[str, int]], cfg: dict,
          seed: int, out: Path) -> dict:
    actions = cfg["actions"]
    set_default_knowledge(default_knowledge_for(cfg.get("env", "craftax_pixels"), actions))
    rec = cfg.get("recursive")
    recursive = Recursive(state_cap=rec["state_cap"], burn_in=rec["burn_in"]) if rec else None
    transitions = load_transitions([Path(drive)], set(actions), context_k=cfg["context_k"],
                                   recursive=recursive is not None)
    by_src = {t.src: t for t in transitions}
    trs = [by_src[tuple(k)] for k in keys if tuple(k) in by_src]
    if not trs:
        return {"n": 0}
    rng = random.Random(seed)
    action_pool = sorted({t.action for t in transitions})
    baked = bake_choices(trs, action_pool, cfg["k_choices"], rng)
    bake_test_decoys(baked, transitions, cfg["cfd_decoys"], seed, hard=True)
    task = make_config(cfg["task_model"], cfg["client"], hedge_delay_s=0.0,
                       timeout_s=cfg["timeout"])
    os.environ.setdefault("LLM_TIMEOUT_S", str(cfg["timeout"]))
    id_acc, id_cost = run_async(eval_on(
        task, code, beliefs, baked, concurrency=cfg["concurrency"],
        context_k=cfg["context_k"], id_set_loss=True, id_eps=cfg["id_eps"],
        id_n_actions=cfg.get("id_n_actions") or len(actions),
        perception_history=cfg["perception_history"],
        recursive=recursive, log_path=Path(out) / "prequential_id.json"))
    cfd, cfd_cost = run_async(eval_cfd_on(
        task, code, beliefs, baked, concurrency=cfg["concurrency"],
        context_k=cfg["context_k"], perception_history=cfg["perception_history"],
        recursive=recursive, log_path=Path(out) / "prequential_cfd.json"))
    return {"n": len(trs), "id": id_acc, "cfd": cfd, "cfd_chance": 1 / (cfg["cfd_decoys"] + 1),
            "cost_usd": id_cost + cfd_cost}
