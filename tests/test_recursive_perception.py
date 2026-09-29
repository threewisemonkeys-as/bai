"""--recursive-p: perceive(prev, observation) applied along each episode run.

S_t = P(S_t-1, X_t) from S = "", and the two-state objectives read S_t and S_t+1 in
place of P(X_t) and P(X_t+1). These tests pin what makes that safe: runs are cut at the
same boundaries as the context walk, P never receives an action, a state depends only
on frames up to its own, a memoryless seed reproduces the frame path exactly, and every
contrastive option carries the same memory as the truth.
"""
from __future__ import annotations

import asyncio
import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import invdyn_core as C  # noqa: E402
import rexpure_optimize as R  # noqa: E402
import validate as V  # noqa: E402

SPEC = C.Recursive()
# P that writes out everything it was given: prev, then the observation
ECHO = "def perceive(prev, observation):\n    return (prev + '|' if prev else '') + observation\n"
COUNT = "def perceive(prev, observation):\n    return str(int(prev or 0) + 1)\n"
FRAME = "def perceive(h):\n    return 'P(' + h[-1] + ')'\n"


@pytest.fixture(autouse=True)
def _fresh_scan_cache():
    C._SCAN_CACHE.clear()
    C._SCAN_ORDER.clear()
    yield
    C._SCAN_CACHE.clear()
    C._SCAN_ORDER.clear()


def _write_run(root: Path, rows, name="episode_0"):
    d = root / name
    d.mkdir(parents=True)
    with (d / "trajectory.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Observation", "Action", "Done"])
        w.writeheader()
        for obs, action, done in rows:
            w.writerow({"Observation": obs, "Action": action, "Done": done})
    return root


# o0..o2 is one run (o2 is the frame a fatal action produced); o3..o5 is the next
ROWS = [("o0", "left", ""), ("o1", "right", ""), ("o2", "left", "true"),
        ("o3", "left", ""), ("o4", "right", ""), ("o5", "", "")]


def _load(tmp_path, rows=ROWS, whitelist=None, **kw):
    root = _write_run(tmp_path / "run", rows)
    trs = V.load_transitions([root], whitelist, recursive=True, **kw)
    return sorted(trs, key=lambda t: t.src[1])


# ------------------------------------------------------------------ episode runs
def test_every_transition_sits_at_its_frames_in_its_run(tmp_path):
    trs = _load(tmp_path)
    assert [t.src[1] for t in trs] == [0, 1, 3, 4]
    for t in trs:
        assert t.episode.frames[t.pos] == t.x_t
        assert t.episode.frames[t.pos + 1] == t.x_t1
        assert t.episode.actions[t.pos] == t.action


def test_runs_split_at_a_done_row_and_keep_its_frame(tmp_path):
    a, b, c, d = _load(tmp_path)
    assert a.episode is b.episode and c.episode is d.episode
    assert a.episode is not c.episode
    assert a.episode.frames == ["o0", "o1", "o2"]
    assert c.episode.frames == ["o3", "o4", "o5"]
    assert (c.pos, d.pos) == (0, 1)


def test_runs_split_at_an_action_outside_the_whitelist(tmp_path):
    rows = [("o0", "left", ""), ("o1", "jump", ""), ("o2", "left", ""), ("o3", "", "")]
    trs = _load(tmp_path, rows, whitelist={"left"})
    assert [(t.x_t, t.episode.frames, t.pos) for t in trs] == [
        ("o0", ["o0", "o1"], 0), ("o2", ["o2", "o3"], 0)]


def test_a_plain_load_attaches_no_run(tmp_path):
    root = _write_run(tmp_path / "run", ROWS)
    assert all(t.episode is None for t in V.load_transitions([root], None))


def test_metadata_stripping_reaches_the_run_frames(tmp_path):
    hdr = "Task: x\nStep: {}\n" + V._OBS_METADATA_MARKER + "\n"
    rows = [(hdr.format(i) + f'[["c{i}"]]', "left", "") for i in range(3)] + [
        (hdr.format(3) + '[["c3"]]', "", "")]
    trs = V.strip_transitions_obs_metadata(_load(tmp_path, rows))
    assert trs[0].episode.frames == [f'[["c{i}"]]' for i in range(4)]
    assert all(t.episode.frames[t.pos] == t.x_t for t in trs)


# ------------------------------------------------------------------ the scan
def test_states_count_from_the_start_of_each_run(tmp_path):
    got = [C.recursive_pair(COUNT, t, SPEC) for t in _load(tmp_path)]
    assert got == [("1", "2", None), ("2", "3", None), ("1", "2", None), ("2", "3", None)]


def test_a_state_holds_only_its_own_past_and_no_action(tmp_path):
    trs = _load(tmp_path)
    for t in trs:
        z_t, z_t1, err = C.recursive_pair(ECHO, t, SPEC)
        assert err is None
        assert z_t.split("|") == t.episode.frames[: t.pos + 1]
        assert z_t1.split("|") == t.episode.frames[: t.pos + 2]
        for s in (z_t, z_t1):
            assert "left" not in s and "right" not in s


def test_module_globals_do_not_carry_memory_between_frames(tmp_path):
    counter = ("SEEN = []\n"
               "def perceive(prev, observation):\n"
               "    SEEN.append(observation)\n"
               "    return str(len(SEEN))\n")
    assert [C.recursive_pair(counter, t, SPEC)[:2] for t in _load(tmp_path)] == [
        ("1", "1")] * 4


def test_one_scan_serves_the_whole_run(tmp_path, monkeypatch):
    calls = []
    real = C.scan_states
    monkeypatch.setattr(C, "scan_states",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    a, b, c, d = _load(tmp_path)
    for t in (a, b, a, b):
        C.recursive_pair(COUNT, t, SPEC)
    assert len(calls) == 1
    C.recursive_pair(COUNT, c, SPEC)
    C.recursive_pair(ECHO, a, SPEC)  # another P is another scan
    assert len(calls) == 3


def test_burn_in_starts_the_recursion_that_many_steps_back(tmp_path):
    rows = [(f"o{i}", "left", "") for i in range(8)] + [("o8", "", "")]
    trs = _load(tmp_path, rows)
    spec = C.Recursive(burn_in=2)
    assert C.recursive_pair(ECHO, trs[5], spec)[0] == "o3|o4|o5"
    assert C.recursive_pair(COUNT, trs[5], spec)[:2] == ("3", "4")
    assert C.recursive_pair(COUNT, trs[1], spec)[:2] == ("2", "3")  # run start is closer


def test_a_crash_breaks_only_the_states_after_it(tmp_path):
    boom = ("def perceive(prev, observation):\n"
            "    if observation == 'o2':\n        raise KeyError('x')\n"
            "    return observation\n")
    a, b, c, _ = _load(tmp_path)
    assert C.recursive_pair(boom, a, SPEC) == ("o0", "o1", None)
    z_t, z_t1, err = C.recursive_pair(boom, b, SPEC)
    assert (z_t, z_t1) == ("o1", "")
    assert "step 2" in err and "KeyError" in err
    assert C.recursive_pair(boom, c, SPEC)[2] is None  # the next run is unaffected


def test_an_output_over_the_cap_is_an_error_not_a_truncation(tmp_path):
    t = _load(tmp_path)[0]
    long = "def perceive(prev, observation):\n    return 'x' * 50\n"
    _, _, err = C.recursive_pair(long, t, C.Recursive(state_cap=10))
    assert "state cap of 10" in err
    assert C.recursive_pair(long, t, C.Recursive(state_cap=50))[2] is None


def test_a_transition_without_a_run_is_refused():
    with pytest.raises(ValueError, match="recursive=True"):
        C.recursive_pair(COUNT, C.Transition("a", "b", "left"), SPEC)


# ------------------------------------------------------------------ the seed
def test_a_frame_seed_is_wrapped_to_ignore_prev(tmp_path):
    wrapped = C.wrap_memoryless_seed(FRAME)
    assert wrapped.startswith(FRAME.rstrip("\n")) and "_perceive_frame" in wrapped
    for t in _load(tmp_path):
        assert C.recursive_pair(wrapped, t, SPEC) == (
            C.run_perceive(FRAME, t.x_t)[0], C.run_perceive(FRAME, t.x_t1)[0], None)


@pytest.mark.parametrize("code", [ECHO, COUNT, "", "def perceive(*a):\n    return ''\n",
                                  "this is not python ("])
def test_recursive_empty_and_broken_code_pass_through(code):
    assert C.wrap_memoryless_seed(code) == code


# ------------------------------------------------------------------ evaluate()
def _stub_f(monkeypatch, seen):
    async def action_set(cfg, z_t, z_t1, beliefs, choices, sem):
        seen.append(("id", z_t, z_t1))
        return ["left"], "", 0.0

    async def next_state(cfg, z_t, action, beliefs, sem):
        seen.append(("fd", z_t, action))
        return z_t, 0.0

    async def true_next(cfg, win, z_t, action, beliefs, opts, sem, rendered=None):
        seen.append(("cfd", z_t, tuple(rendered or ())))
        return 1, 0.0, "", ""

    monkeypatch.setattr(C, "predict_action_set", action_set)
    monkeypatch.setattr(C, "predict_next_state", next_state)
    monkeypatch.setattr(C, "predict_true_next_frame", true_next)


def _adapter(**over):
    kw = dict(cfg=None, action_pool=["left", "right"], composite="min",
              fd_scorer="textdiff", fd_weight=0.5, contrastive_fd=True,
              id_set_loss=True, id_n_actions=2)
    kw.update(over)
    return C.InvDynAdapter(**kw)


def test_a_memoryless_seed_shows_f_exactly_what_the_frame_path_does(tmp_path, monkeypatch):
    trs = _load(tmp_path)
    batch = [{"tr": t, "choices": ["left", "right"], "cfd_options": [t.x_t1, "o9"]}
             for t in trs]
    frame_seen, rec_seen = [], []
    _stub_f(monkeypatch, frame_seen)
    _adapter(gate_train_x=["o0", "o1"]).evaluate(
        batch, {"perception": FRAME, "world_knowledge": ""})
    _stub_f(monkeypatch, rec_seen)
    _adapter(recursive=SPEC, gate_train_x=trs).evaluate(
        batch, {"perception": C.wrap_memoryless_seed(FRAME), "world_knowledge": ""})
    assert sorted(frame_seen) == sorted(rec_seen) and frame_seen


def test_evaluate_reads_the_states_and_renders_options_from_s_t(tmp_path, monkeypatch):
    trs = _load(tmp_path)
    b = trs[1]  # o1 -> o2, one step into its run
    seen = []
    _stub_f(monkeypatch, seen)
    out = _adapter(recursive=SPEC, gate_train_x=trs).evaluate(
        [{"tr": b, "choices": ["left", "right"], "cfd_options": ["o9", "o2"]}],
        {"perception": ECHO, "world_knowledge": ""}, capture_traces=True)
    assert ("id", "o0|o1", "o0|o1|o2") in seen
    assert ("fd", "o0|o1", "right") in seen
    # every option is P(S_t, option): the truth gets no memory the decoy lacks
    assert ("cfd", "o0|o1", ("o0|o1|o9", "o0|o1|o2")) in seen
    t = out.trajectories[0]
    assert (t["z_t"], t["z_t1"]) == ("o0|o1", "o0|o1|o2")
    assert t["carried"] == pytest.approx(0.0)  # "o0|o1|o2" is one token


def test_same_frames_with_a_different_past_are_not_served_from_cache(tmp_path, monkeypatch):
    rows = [("A", "left", ""), ("B", "left", ""), ("A", "left", ""), ("B", "", "")]
    trs = _load(tmp_path, rows)
    first, third = trs[0], trs[2]
    assert (first.x_t, first.x_t1) == (third.x_t, third.x_t1)
    seen = []
    _stub_f(monkeypatch, seen)
    out = _adapter(recursive=SPEC, gate_train_x=trs, contrastive_fd=False).evaluate(
        [{"tr": first, "choices": ["left", "right"]},
         {"tr": third, "choices": ["left", "right"]}],
        {"perception": ECHO, "world_knowledge": ""}, capture_traces=True)
    assert [t["z_t"] for t in out.trajectories] == ["A", "A|B|A"]


def test_the_constant_output_gate_reads_the_states(tmp_path):
    trs = _load(tmp_path)
    a = _adapter(recursive=SPEC, gate_train_x=trs)
    assert a._constant_p_gate("def perceive(prev, observation):\n    return 'k'\n") == (True, "k")
    assert a._constant_p_gate(COUNT)[0] is False


# ------------------------------------------------------------------ reflection
def _reflect(tmp_path, comp, no_id=False, with_correct=False):
    trs = _load(tmp_path, [(f"o{i}", "left" if i % 2 else "right", "") for i in range(7)]
                + [("o7", "", "")])

    def traj_of(t, pred, score):
        z_t, z_t1, _ = C.recursive_pair(ECHO, t, SPEC)
        return {"tr": t, "z_t": z_t, "z_t1": z_t1, "choices": ["left", "right"],
                "pred": pred, "reasoning": "r", "perc_err": None, "id_score": score,
                "fd_score": 1.0, "z_hat": "", "win": None, "cfd_score": score,
                "cfd_pred": 0 if score else 2, "cfd_ambiguous": False}

    trajs, scores = [traj_of(trs[5], ["right"], 0.0)], [0.0]
    if with_correct:  # trs[4] is a "right" step, predicted as a singleton
        trajs.append(traj_of(trs[4], ["right"], 1.0))
        scores.append(1.0)
    a = _adapter(recursive=SPEC, gate_train_x=trs, no_id=no_id)
    batch = C.EvaluationBatch(outputs=[None] * len(trajs), scores=scores, trajectories=trajs)
    recs = a.make_reflective_dataset({"perception": ECHO, "world_knowledge": "wk"},
                                     batch, [comp])[comp]
    return C.render_reflection_prompt("<curr_param>\n<side_info>", "P", recs)


@pytest.mark.parametrize("comp", ["perception", "world_knowledge"])
@pytest.mark.parametrize("no_id", [False, True])
def test_the_reflector_sees_s_t_and_s_t1_and_nothing_earlier(tmp_path, comp, no_id):
    text = _reflect(tmp_path, comp, no_id=no_id)
    # the transition's own states, o0..o5 -> o0..o6 under ECHO
    assert "o0|o1|o2|o3|o4|o5|o6" in text
    # no earlier state appears on its own: every state shown is S_t or S_t+1
    for earlier in ("o0|o1|o2|o3|o4\n", "o0|o1|o2|o3\n", "o0|o1\n"):
        assert earlier not in text
    assert "memory trace" not in text and "S[t-" not in text


@pytest.mark.parametrize("no_id", [False, True])
def test_correct_cases_carry_the_recursive_labels(tmp_path, no_id):
    text = _reflect(tmp_path, "world_knowledge", no_id=no_id, with_correct=True)
    assert "Every scored question answered correctly." in text
    assert "o0|o1|o2|o3|o4" in text  # the correct case's S_t
    assert "perceive(state_1)" not in text and "perceive(state_2)" not in text
    assert "### S_t = perceive(S_t-1, X_t)\no0|o1|o2|o3|o4\n" in text


def test_carried_fraction():
    assert C.carried_fraction("a b c", "a b c") == 1.0
    assert C.carried_fraction("a b c", "a b d e") == 0.5
    assert C.carried_fraction("x", "") == 0.0


# ------------------------------------------------------------------ templates
def test_frame_runs_keep_the_templates_byte_identical():
    assert C.build_reflection_templates("autumn", recursive=None) == \
        C.build_reflection_templates("autumn")


@pytest.mark.parametrize("no_id", [False, True])
def test_the_recursive_contract_is_stated(no_id):
    t = C.build_reflection_templates("autumn", no_id=no_id,
                                     recursive=C.Recursive(state_cap=1234))
    assert C._P_CONTRACT not in t["perception"]
    assert "perceive(prev: str, observation: str)" in t["perception"]
    assert "under 1234 characters" in t["perception"]
    assert "RECURSIVE perception module" in t["world_knowledge"]


# ------------------------------------------------------------------ guards
@pytest.mark.parametrize("kw,msg", [
    (dict(context_k=3), "--context-k 0"),
    (dict(context_k=3, perception_history=2), "--context-k 0"),
    (dict(fd_scorer="exact"), "carried memory"),
])
def test_adapter_guards(kw, msg):
    with pytest.raises(ValueError, match=msg):
        _adapter(recursive=SPEC, **kw)


@pytest.mark.parametrize("argv,msg", [
    (["--recursive-p"], "--context-k 0"),
    (["--recursive-p", "--context-k", "0"], "exact"),
    (["--recursive-p", "--context-k", "0", "--fd-scorer", "none",
      "--state-cap", "0"], "--state-cap"),
    (["--burn-in", "5"], "only apply with --recursive-p"),
    (["--state-cap", "10"], "only apply with --recursive-p"),
])
def test_rejected_recursive_flags(argv, msg, tmp_path, capsys):
    parser = R.build_parser()
    args = parser.parse_args(["--run", str(tmp_path)] + argv)
    with pytest.raises(SystemExit):
        R.validate_args(parser, args)
    assert msg in capsys.readouterr().err


def test_accepted_recursive_flags(tmp_path):
    parser = R.build_parser()
    args = parser.parse_args(["--run", str(tmp_path), "--recursive-p", "--context-k", "0",
                              "--fd-scorer", "none", "--contrastive-fd", "--burn-in", "50"])
    R.validate_args(parser, args)


def test_gate_inputs_are_the_transitions():
    tr = C.Transition("a", "b", "left")
    assert R._gate_inputs([{"tr": tr}], 1, SPEC) == [tr]


# ------------------------------------------------------------------ held-out evals
def test_eval_helpers_use_the_states(tmp_path, monkeypatch):
    trs = _load(tmp_path)
    b = trs[1]
    seen = []
    _stub_f(monkeypatch, seen)
    item = {"tr": b, "choices": ["left", "right"], "cfd_options": ["o9", "o2"]}
    acc, _ = asyncio.run(C.eval_on(None, ECHO, "", [item], id_set_loss=True,
                                   id_n_actions=2, recursive=SPEC))
    asyncio.run(C.eval_fd_on(None, ECHO, "", [item], "textdiff", recursive=SPEC))
    asyncio.run(C.eval_cfd_on(None, ECHO, "", [item], recursive=SPEC))
    assert ("id", "o0|o1", "o0|o1|o2") in seen
    assert ("fd", "o0|o1", "right") in seen
    assert ("cfd", "o0|o1", ("o0|o1|o9", "o0|o1|o2")) in seen
