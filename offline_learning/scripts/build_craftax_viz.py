#!/usr/bin/env python3
"""Run the existing optimizer/evaluation HTML viewers on a saved Craftax pilot.

    .venv/bin/python offline_learning/scripts/build_craftax_viz.py \
        logs/2026-09-22/craftax_pilot

Writes <pilot>/viz/index.html, one optimizer page per run, and eval.html. Reuses
build_optim_viz's model, process tree, charts, and observation renderer, and the
build_forward_eval_viz page shell. No model calls. Existing result files are read
only. Each page embeds gzip-compressed data and opens directly in a modern browser.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import html
import io
import json
import math
import random
import sys
from functools import lru_cache
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

OL = Path(__file__).resolve().parents[1]
REPO = OL.parent
sys.path.insert(0, str(OL))
import build_optim_viz as optim  # noqa: E402
from invdyn_core import (CFD_TEST_SEED_OFFSET, _train_fingerprint, bake_decoys,
                        id_set_metrics, load_transitions, strip_transitions_obs_metadata)  # noqa: E402
from rexpure_optimize import build_data, build_parser  # noqa: E402
from eval_craftax_reference import carry_decoys, check_aligned, frame_map  # noqa: E402

LABELS = {"raw": "Raw (two states)", "identity": "Identity + context",
          "reference": "Reference P", "learned": "Learned P",
          "learned_with_beliefs": "Learned P + beliefs",
          "reference_raw": "Reference P → raw options",
          "reference_perceived": "Reference P → perceived options",
          "learned_perceived": "Learned P → perceived options",
          "learned_learned_with_beliefs_perceived": "Learned P + beliefs → perceived options"}


@contextlib.contextmanager
def cache_perception():
    """Overlapping windows reuse deterministic P(history), just as the scorer does."""
    import invdyn_core as core
    original = core.run_perceive

    @lru_cache(maxsize=8192)
    def cached(code, history):
        return original(code, history)

    core.run_perceive = lambda code, obs: cached(code, (obs,) if isinstance(obs, str) else tuple(obs))
    try:
        yield
    finally:
        core.run_perceive = original


def read(path):
    return json.loads(path.read_text())


def check_close(actual, expected, label):
    if expected is None or not math.isclose(actual, expected, abs_tol=1e-8):
        raise ValueError(f"{label}: reconstructed {actual}, recorded {expected}")


def write_page(template, model, out):
    """Compress repeated windows/prompts; retain ordinary global JS event handlers."""
    data = json.dumps(model, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    encoded = base64.b64encode(gzip.compress(data, mtime=0)).decode()
    page = template.replace("__TITLE__", html.escape(model["title"])).replace("__DATA__", "window.VIZ_DATA")
    page = page.replace("<script>", '<script type="text/plain" id="viewer-app">', 1)
    loader = '''<div id="loading" style="position:fixed;top:0;left:0;background:white;padding:12px;z-index:100">Loading embedded report…</div>
<script>
(async()=>{try{
 const bytes=Uint8Array.from(atob('__PACKED__'),c=>c.charCodeAt(0));
 window.VIZ_DATA=JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
 const script=document.createElement('script');script.textContent=document.getElementById('viewer-app').textContent;
 document.body.appendChild(script);document.getElementById('loading').remove();
}catch(e){document.getElementById('loading').textContent='Could not load report: '+e.message;console.error(e)}})();
</script>'''.replace("__PACKED__", encoded)
    out.write_text(page.replace("</body>", loader + "\n</body>"))
    print(f"Wrote {out} ({out.stat().st_size / 1048576:.1f} MiB)", flush=True)


def split(data_root, arm, drive, train_n, test_n, *, seed=1, context_k=9, k_choices=5, training=False):
    paths = read(data_root / arm / "dataset_paths.json")
    flags = ["--run", paths["run"], "--test-run", paths["test_runs"][drive]["path"],
             "--actions", paths["actions"], "--seed", str(seed), "--train-n", str(train_n),
             "--test-n", str(test_n), "--context-k", str(context_k), "--k-choices", str(k_choices),
             "--id-set-loss", "--fd-scorer", "none", "--composite", "min"]
    if training:
        flags += ["--contrastive-fd", "--cfd-hard-decoys"]
    args = build_parser().parse_args(flags)
    with contextlib.redirect_stdout(io.StringIO()):
        batches = build_data(args, random.Random(seed))
    return args, batches


def training_pages(root, data_root, out):
    pages = []
    for checkpoint in sorted(root.glob("*/*/rexpure_run_seed*/resume_state.json")):
        run_dir = checkpoint.parent
        run = run_dir.parent
        phase, arm = run.parent.name, run.name
        seed = int(run_dir.name.rsplit("seed", 1)[1])
        summary = read(run / f"test_summary_rexpure_seed{seed}.json")
        # Every Craftax pilot candidate was evaluated on the same full training set.
        preds = optim.load_predictions(run_dir)
        counts = Counter(ch for ch, _ in preds)
        if len(set(counts.values())) != 1:
            raise ValueError(f"Unequal candidate coverage in {run_dir}: {counts}")
        n_train = next(iter(counts.values()))
        args, (train, test, *_) = split(data_root, arm, "test_d0", n_train, summary["n_test"],
                                      seed=seed, context_k=summary["context_k"], training=True)
        saved = read(checkpoint)
        if _train_fingerprint(train) != saved["train_fingerprint"]:
            raise ValueError(f"Training fingerprint mismatch: {run_dir}")
        viz_args = SimpleNamespace(**vars(args), run_dir=str(run_dir), tie_train_val=True,
                                   val_n=n_train, stratified_split=False, swap_click_train=False)
        viz_args.env_name = "craftax"
        model = optim.build_model(viz_args)
        expected_rows = [optim.content_hash(x["tr"].x_t, x["tr"].x_t1, x["tr"].action) for x in train]
        if expected_rows != [v["tr_hash"] for v in model["val"]]:
            raise ValueError(f"Visualizer training observations differ from optimizer split: {run_dir}")
        if len(model["cells"]) != n_train * len(model["candidates"]):
            raise ValueError(f"Incomplete prediction join: {run_dir}")
        for c in model["candidates"]:
            scores = [model["cells"][f'{i},{c["idx"]}']["score"] for i in range(n_train)]
            check_close(sum(scores) / n_train, c["score"], f"{run_dir} candidate {c['idx']}")
        if any(r["best_prompt_exact"] is not True for r in model["test"]):
            raise ValueError(f"Reconstructed test features differ from saved trace: {run_dir}")
        best = max(model["candidates"], key=lambda c: c["score"])
        best["role"] = "Best"
        model["title"] = f"Craftax · {phase} · {arm} · seed {seed}"
        model["verify"]["detail"] = (f"{n_train} training observations × {len(model['candidates'])} candidates joined; "
                                      "scores, test actions/choices and perceived features verified")
        filename = f"{phase}_{arm}_seed{seed}.html"
        write_page(optim.HTML, model, out / filename)
        pages.append({"file": filename, "phase": phase, "arm": arm, "seed": seed,
                      "train_n": n_train, "test_n": len(test), "candidates": len(model["candidates"]),
                      "best_score": best["score"], "test_score": model["test_acc"]})
    return pages


def evaluation_payload(root, data_root):
    optim.IMAGE_POOL.clear()
    batches, groups = {}, []
    summary_checks = 0
    for phase in sorted(p for p in root.iterdir() if p.is_dir() and list(p.glob("test_*/*/id_*.json"))):
        summary = read(phase / "summary.json") if (phase / "summary.json").exists() else {}
        for drive_dir in sorted(phase.glob("test_*")):
            drive = drive_dir.name
            drive_meta = summary.get("drives", {}).get(drive, {})
            arm_dirs = sorted(p for p in drive_dir.iterdir() if p.is_dir())
            for arm_dir in arm_dirs:
                arm = arm_dir.name
                files = sorted(arm_dir.glob("id_*.json")) + sorted(arm_dir.glob("cfd_*.json"))
                if not files:
                    continue
                first = read(files[0])
                n = summary.get("test_n", len(first["records"]))
                cfg = (drive, summary.get("seed", 1), summary.get("context_k", 9),
                       summary.get("k_choices", 5), n, summary.get("cfd_decoys", 3))
                if cfg not in batches:
                    drive_batches = {}
                    for a in ("ints", "ints_permuted", "pixels"):
                        _, (_, test, *_) = split(data_root, a, drive, 100, n, seed=cfg[1],
                                                context_k=cfg[2], k_choices=cfg[3])
                        drive_batches[a] = test
                    paths = read(data_root / "ints" / "dataset_paths.json")
                    source_dir = Path(paths["test_runs"][drive]["path"])
                    pool = strip_transitions_obs_metadata(load_transitions([source_dir], set(paths["actions"].split(","))))
                    bake_decoys(drive_batches["ints"], pool, cfg[5], random.Random(cfg[1] + CFD_TEST_SEED_OFFSET), hard=True)
                    for a in ("ints_permuted", "pixels"):
                        other = read(data_root / a / "dataset_paths.json")
                        fmap, conflicts = frame_map(source_dir, Path(other["test_runs"][drive]["path"]))
                        if conflicts:
                            raise ValueError(f"Ambiguous frame mapping: {a}/{drive}")
                        check_aligned(drive_batches["ints"], drive_batches[a], a, fmap)
                        carry_decoys(drive_batches["ints"], drive_batches[a], fmap)
                    batches[cfg] = drive_batches
                test = batches[cfg][arm]
                if drive_meta and _train_fingerprint(batches[cfg]["ints"]) != drive_meta["test_fingerprint"]:
                    raise ValueError(f"Test fingerprint mismatch: {phase}/{drive}")
                group = {"key": f"{phase.name}/{drive}/{arm}", "phase": phase.name, "drive": drive,
                         "arm": arm, "model": summary.get("model", "not recorded"),
                         "partial": not bool(summary), "source": drive_meta.get("source", ""),
                         "blind": drive_meta.get("blind"), "context_k": cfg[2], "conditions": [],
                         "windows": [optim.window_payload(item["tr"]) for item in test],
                         "options": [[optim.grid_summary(o) for o in item["cfd_options"]] for item in test]}
                paths = read(data_root / arm / "dataset_paths.json")
                for path in files:
                    trace = read(path)
                    task, name = path.stem.split("_", 1)
                    recs = trace["records"]
                    if len(recs) != len(test) or [r["idx"] for r in recs] != list(range(len(test))):
                        raise ValueError(f"Unexpected trace coverage: {path}")
                    rows = []
                    for item, r in zip(test, recs):
                        tr = item["tr"]
                        if r.get("truth", r.get("action")) != tr.action:
                            raise ValueError(f"Action alignment mismatch: {path} #{r['idx']}")
                        row = dict(r)
                        row["action"] = tr.action
                        if task == "id":
                            if trace["raw_mode"] and (r["z_t"] != tr.x_t[:6000] or r["z_t1"] != tr.x_t1[:6000]):
                                raise ValueError(f"Raw observation alignment mismatch: {path} #{r['idx']}")
                            if r["choices"] != item["choices"]:
                                raise ValueError(f"Choice alignment mismatch: {path} #{r['idx']}")
                            score = id_set_metrics(r["truth"], r["pred"], trace["id_eps"], trace["id_n_actions"])
                            check_close(score["score"], r["id_score"], f"{path} #{r['idx']} ID")
                            prompt, exact, _ = optim.reconstruct_test_prompts(
                                r, None, tr, trace["perception"], trace["beliefs"],
                                0 if trace["raw_mode"] else cfg[2], id_set_loss=True,
                                env_name="craftax", actions=paths["actions"].split(","))
                            if exact is not True:
                                raise ValueError(f"Saved features mismatch: {path} #{r['idx']}")
                            # Raw modes store only the extracted reasoning; windowed modes store the full response.
                            row.update(score=r["id_score"], prompt=prompt, response=r["reasoning"],
                                       prompt_note="Reconstructed with the evaluator's set-action template; saved centre features verified.",
                                       response_note="Saved reasoning only" if trace["raw_mode"] else "Saved full response")
                        else:
                            opts = item["cfd_options"]
                            truth = [i + 1 for i, o in enumerate(opts) if o.strip() == tr.x_t1.strip()]
                            predicted = r["pred_index"]
                            check_close(float(predicted in truth), r["score"], f"{path} #{r['idx']} cFD")
                            if len(opts) != r["n_options"]:
                                raise ValueError(f"Decoy count mismatch: {path}")
                            row.update(prompt=r["cfd_prompt"], response=r["cfd_response"], true_options=truth,
                                       prompt_note="Original saved prompt", response_note="Saved full response")
                        rows.append(row)
                    avg = sum(r["score"] for r in rows) / len(rows)
                    check_close(avg, trace["acc" if task == "id" else "cfd_score"], str(path))
                    key = name if task == "id" else {
                        "reference_perceived": "cfd_perceived", "reference_raw": "cfd_raw",
                        "learned_perceived": "cfd_perceived_learned",
                        "learned_learned_with_beliefs_perceived": "cfd_perceived_learned_with_beliefs"}[name]
                    if summary:
                        check_close(avg, drive_meta["arms"][arm][key], f"{phase.name}/{drive}/{arm}/{key}")
                        summary_checks += 1
                    group["conditions"].append({"task": task, "name": name, "label": LABELS.get(name, name),
                        "score": avg, "n": len(rows), "rows": rows, "source": str(path.relative_to(root)),
                        "perception": trace.get("perception", ""), "beliefs": trace.get("beliefs", ""),
                        "hit_rate": trace.get("hit_rate"), "mean_set_size": trace.get("mean_set_size"),
                        "strict_accuracy": trace.get("strict_singleton_accuracy"), "chance": trace.get("chance")})
                groups.append(group)
                print(f"Verified {group['key']}: {len(group['conditions'])} conditions", flush=True)
    return {"title": "Craftax pilot · baselines and held-out evaluation", "groups": groups,
            "images": dict(optim.IMAGE_POOL), "summary_checks": summary_checks}


def evaluation_page(root, data_root, out):
    from build_forward_eval_viz import HTML as shell
    payload = evaluation_payload(root, data_root)
    # Keep the existing evaluation viewer's layout, styling, filters and detail drawer.
    # Its raw-vs-learned-only JS is replaced by an adapter for Craftax's many conditions.
    template = shell.split("<script>", 1)[0]
    template = template.replace("Dynamics evaluation viewer", "Craftax evaluation")
    template = template.replace('<main>', '<main><div id="overview" class="tablewrap" style="margin-bottom:16px"></div>')
    template = template.replace('<option value="fd">forward dynamics (FD)</option><option value="id">inverse dynamics (ID)</option>',
                                '<option value="id">inverse dynamics (ID)</option><option value="cfd">contrastive FD</option>')
    template = template.replace('<select id="changeFilter">', '<select id="changeFilter" style="display:none">')
    template = template.replace("all exact results", "all scores").replace("exact correct", "full credit").replace("exact wrong", "less than full credit")
    template += '<script>\nconst DATA=__DATA__;\nconst D=DATA;\n' + optim.OBSERVATION_JS
    template += (Path(__file__).with_name("craftax_eval_viewer.js")).read_text() + '\n</script>\n</body></html>'
    write_page(template, payload, out / "eval.html")
    return {"groups": len(payload["groups"]), "conditions": sum(len(g["conditions"]) for g in payload["groups"]),
            "records": sum(c["n"] for g in payload["groups"] for c in g["conditions"]),
            "summary_checks": payload["summary_checks"]}


def write_index(root, out, training, evaluation):
    esc = html.escape
    rows = ''.join(f'<tr><td>{esc(p["phase"])}</td><td><a href="{p["file"]}">{esc(p["arm"])}</a></td>'
                   f'<td>{p["candidates"]}</td><td>{p["train_n"]}</td><td>{p["best_score"]:.3f}</td>'
                   f'<td>{p["test_score"]:.3f}</td></tr>' for p in training)
    doc = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Craftax pilot visualizations</title><style>body{{font:15px/1.6 system-ui;background:#f4f6f8;color:#17202a;max-width:1050px;margin:40px auto;padding:0 20px}}
a{{color:#1769d2}}section{{background:white;padding:24px;margin:20px 0;border:1px solid #dce2e8;border-radius:10px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #ddd}}code{{font-size:12px}}</style>
<h1>Craftax pilot</h1><p>Training, baselines and evaluation from <code>{esc(str(root.relative_to(REPO) if root.is_relative_to(REPO) else root))}</code>.</p>
<section><h2><a href="eval.html">Baselines and held-out evaluation →</a></h2>
<p>Compare raw observations, identity, reference perception, learned perception, and learned perception with beliefs.
Browse ID and contrastive FD scores, individual predictions, context windows, prompts and responses.</p>
<p>{evaluation['groups']} phase / drive / modality groups · {evaluation['conditions']} saved conditions · {evaluation['records']} scored records.
Phase 2's unfinished run is labelled partial. Different decoder configurations and evaluation passes remain separate.</p></section>
<section><h2>Training procedure</h2><p>Open a modality for the score curve, transition × candidate matrix, search tree, proposer calls, learned code and beliefs, and held-out ID predictions.</p>
<table><thead><tr><th>Run</th><th>Observation</th><th>Candidates</th><th>Train rows</th><th>Best train score</th><th>Held-out ID score</th></tr></thead><tbody>{rows}</tbody></table>
<p>Training uses min(ID set score, contrastive FD), with the constant-perception gate. Held-out columns above are the original training-run ID evaluations; the baseline viewer contains the separate evaluation passes.</p></section>
<p>All pages embed their data and PNG frames; no server or model access is needed. Regenerate with:</p>
<pre><code>.venv/bin/python offline_learning/scripts/build_craftax_viz.py {esc(str(root.relative_to(REPO) if root.is_relative_to(REPO) else root))}</code></pre></html>'''
    (out / "index.html").write_text(doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("--data", type=Path, default=OL / "craftax_data/run1_100")
    p.add_argument("--out", type=Path)
    p.add_argument("--only", choices=("all", "training", "eval"), default="all")
    a = p.parse_args()
    root, data_root = a.pilot.resolve(), a.data.resolve()
    out = (a.out or root / "viz").resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = read(manifest_path) if manifest_path.exists() else {}
    with cache_perception():
        if a.only in ("all", "training"):
            manifest["training"] = training_pages(root, data_root, out)
        if a.only in ("all", "eval"):
            manifest["evaluation"] = evaluation_page(root, data_root, out)
    if manifest_path.exists():
        manifest = {**read(manifest_path), **manifest}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if "training" in manifest and "evaluation" in manifest:
        write_index(root, out, manifest["training"], manifest["evaluation"])
        print(f"Open {out / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
