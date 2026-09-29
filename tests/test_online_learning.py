"""The learner side of the online world-model arm (online_learning/)."""

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "offline_learning"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from online_learning import buffer, drives, sampler  # noqa: E402
from validate import load_transitions  # noqa: E402


def step(t, action, life=1, segment=0, reward=0.0, alive=True, events=(), unlocks=()):
    return {"t": t, "action": action, "reward": reward, "alive": alive, "life": life,
            "level": 0, "max_level": 0, "health": 9.0, "unlocks": list(unlocks),
            "events": list(events), "after": f"frames/{t:06d}.png",
            "restart": f"frames/{t:06d}-restart.png" if not alive else "",
            "segment": segment, "paused": False}


def fake_run(n=260, death_at=120, pause_every=100, seed=0):
    """A synthetic record: one death, a pause every `pause_every` actions."""
    rng = random.Random(seed)
    acts = ["left", "right", "up", "down", "do", "noop", "sleep"]
    out, life = [], 1
    for t in range(1, n + 1):
        a = "sleep" if 40 <= t < 60 else rng.choice(acts)
        died = t == death_at
        out.append(step(t, a, life=life, segment=(t - 1) // pause_every,
                        reward=1.0 if t % 37 == 0 else 0.0, alive=not died,
                        events=["death"] if died else [],
                        unlocks=["collect_wood"] if t == 37 else []))
        if died:
            life += 1
    return out


def ident(rel):
    return f"/f/{rel.rsplit('/', 1)[-1]}"


def test_lives_never_cross_a_death_and_keep_the_fatal_row():
    lives = buffer.build(fake_run(), ident)
    assert [life.index for life in lives] == [1, 2]
    first, second = lives
    fatal = first.rows[-1]
    assert fatal.died and fatal.x_t1 == "/f/000120.png" and first.last == "/f/000120.png"
    assert second.rows[0].x_t == "/f/000120-restart.png", "the new life starts after the reset"
    assert all(r.life == 1 for r in first.rows) and first.ended and not second.ended


def test_the_drive_round_trips_through_load_transitions(tmp_path):
    lives = buffer.build(fake_run(), ident)
    drive = drives.write(lives, tmp_path)
    trs = load_transitions([drive], None, context_k=3)
    by_src = {t.src: t for t in trs}
    rows = buffer.rows(lives)
    assert len(trs) == len(rows), "a row was lost or invented"
    for r in rows:
        t = by_src[r.key]
        assert (t.x_t, t.action, t.x_t1) == (r.x_t, r.action, r.x_t1)
    fatal = by_src[("episode_1", 119)]
    assert fatal.x_t1 == "/f/000120.png" and fatal.ctx_next == []
    # a row near a life's start is kept, with a shorter window
    assert by_src[("episode_2", 0)].ctx_prev == []


def test_the_batch_is_half_new_half_replay_and_reproducible():
    rows = buffer.rows(buffer.build(fake_run(), ident))
    a = sampler.select(rows, 3, random.Random(3))
    b = sampler.select(rows, 3, random.Random(3))
    assert a == b
    c = a["composition"]
    assert c["new"] + c["replay"] == 100 and len(a["train"]) == 100
    assert c["new"] <= 50 + (50 - c["replay"]) and c["new_events"] <= 20
    assert c["replay_events"] <= 15 and c["identical_frames"] <= 5
    segs = {tuple(k): r.segment for r in rows for k in [r.key]}
    assert sum(segs[tuple(k)] == 2 for k in a["train"]) == c["new"]


def test_the_first_update_takes_everything_from_the_first_segment():
    rows = buffer.rows(buffer.build(fake_run(), ident))
    sel = sampler.select(rows, 1, random.Random(1))
    assert sel["composition"]["replay"] == 0
    assert {r.segment for r in rows if list(r.key) in sel["train"]} == {0}


def test_a_death_brings_the_rows_before_it():
    rows = buffer.rows(buffer.build(fake_run(), ident))
    sel = sampler.select(rows, 2, random.Random(2))
    keys = [tuple(k) for k in sel["train"]]
    assert ("episode_1", 119) in keys
    assert all(("episode_1", i) in keys for i in (116, 117, 118))


def test_long_runs_are_capped_but_the_newest_rows_are_kept():
    rows = buffer.rows(buffer.build(fake_run(), ident))
    kept = sampler.eligible(rows)
    sleeps = [r.t for r in kept if 40 <= r.t < 60]
    assert sleeps == [40, 41, 59], "a long run keeps its first two and its last"
    last_segment = [r.t for r in sampler.segment_rows(rows, 3)]
    assert last_segment[-1] == 260, "the newest rows are not deferred"


def test_steps_must_be_contiguous(tmp_path):
    (tmp_path / "steps.jsonl").write_text(
        "\n".join(json.dumps(s) for s in fake_run(10)[:3] + fake_run(10)[4:]))
    with pytest.raises(ValueError):
        buffer.read_steps(tmp_path)


def test_rexpure_trains_on_exactly_the_pinned_rows(tmp_path):
    from rexpure_optimize import build_data, build_parser

    lives = buffer.build(fake_run(), ident)
    drive = drives.write(lives, tmp_path)
    sel = sampler.select(buffer.rows(lives), 3, random.Random(3))
    (tmp_path / "sel.json").write_text(json.dumps(sel))
    args = build_parser().parse_args([
        "--run", str(drive), "--pin-train-file", str(tmp_path / "sel.json"),
        "--actions", "left,right,up,down,do,noop,sleep", "--context-k", "3",
        "--id-set-loss", "--fd-scorer", "none", "--composite", "min"])
    train, test, *_ = build_data(args, random.Random(0))
    assert [inst["tr"].src for inst in train] == [tuple(k) for k in sel["train"]]
    assert test == []


# ------------------------------------------------------------------ --recursive-p
def test_a_recursive_load_makes_one_run_per_life(tmp_path):
    lives = buffer.build(fake_run(), ident)
    drive = drives.write(lives, tmp_path)
    trs = load_transitions([drive], None, recursive=True)
    runs = {id(t.episode): t.episode for t in trs}
    assert len(runs) == len(lives)
    frames = sorted(ep.frames for ep in runs.values())
    want = sorted([life.rows[0].x_t] + [r.x_t1 for r in life.rows] for life in lives)
    assert frames == want, "a run is exactly a life, death frame included"


def test_rexpure_pins_rows_that_carry_their_life(tmp_path):
    from rexpure_optimize import build_data, build_parser

    lives = buffer.build(fake_run(), ident)
    drive = drives.write(lives, tmp_path)
    sel = sampler.select(buffer.rows(lives), 3, random.Random(3))
    (tmp_path / "sel.json").write_text(json.dumps(sel))
    args = build_parser().parse_args([
        "--run", str(drive), "--pin-train-file", str(tmp_path / "sel.json"),
        "--actions", "left,right,up,down,do,noop,sleep", "--context-k", "0",
        "--recursive-p", "--id-set-loss", "--fd-scorer", "none", "--composite", "min"])
    train, *_ = build_data(args, random.Random(0))
    for inst in train:
        tr = inst["tr"]
        assert tr.episode.frames[tr.pos] == tr.x_t and tr.episode.frames[tr.pos + 1] == tr.x_t1


def _update_args(monkeypatch, *argv):
    from online_learning import update

    monkeypatch.setattr(sys, "argv", ["update.py", "--env-dir", "e", "--workspace", "w",
                                      "--update", "1", "--result", "r", *argv])
    return update.parse()


def test_recursive_p_takes_the_window_out(monkeypatch):
    assert _update_args(monkeypatch).context_k == 3
    a = _update_args(monkeypatch, "--recursive-p", "--burn-in", "50")
    assert (a.context_k, a.burn_in) == (0, 50)
    from online_learning import update
    assert update.cfg_of(a)["recursive"] == {"state_cap": 3000, "burn_in": 50}
    with pytest.raises(SystemExit):
        _update_args(monkeypatch, "--recursive-p", "--context-k", "3")


def test_the_recursive_gate_runs_p_along_the_frames(monkeypatch):
    from online_learning import update

    monkeypatch.setattr(update, "AGENT_PYTHON", Path(sys.executable))
    frames = ["a", "b", "c"]
    count = "def perceive(prev, observation):\n    return str(int(prev or 0) + 1)\n"
    got = update.gate(count, frames, 2.0, cap=100)
    assert got["ok"] and got["distinct"] == 3
    grow = "def perceive(prev, observation):\n    return prev + 'x' * 40\n"
    assert "over the cap" in update.gate(grow, frames, 2.0, cap=100)["error"]
    counter = ("N = []\ndef perceive(prev, observation):\n"
               "    N.append(1)\n    return str(len(N))\n")
    assert update.gate(counter, frames, 2.0, cap=100)["distinct"] == 1, "globals carried"
    frame_p = "def perceive(h):\n    return h[-1]\n"
    assert not update.gate(frame_p, frames, 2.0, cap=100)["ok"]
    assert update.gate(frame_p, frames, 2.0)["ok"], "the frame gate is unchanged"
