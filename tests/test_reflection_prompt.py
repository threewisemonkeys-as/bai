"""The reflection prompt states the task and shows the evidence; it never says how to fix
a miss.

The reflector transcribes whatever explanation its prompt verbalizes, so every canned
"surface X" / "preserve Y" line became a directive the next module or block obeyed. These
tests keep the templates and the per-example records free of that advice, and check that
a contrastive (cFD) miss carries what F actually saw and chose, which used to be replaced
by a canned sentence.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import invdyn_core as C  # noqa: E402

# Phrases the old prompts used to steer the reflector. None may come back.
STEERING = re.compile(
    r"surface (?:whatever|that|the)|make the features|preserve|do not abstract"
    r"|revise the|refine the|moves whenever|decision-relevant|several steps away"
    r"|AUDIT|TABULATE|EXPECTED to contain|viewport|<changes>|CONTRASTIVE:"
    r"|keep that intact|what made this|root cause|when suggesting improvements",
    re.I,
)

OBJECTIVES = [
    dict(),
    dict(contrastive_fd=True, composite="min"),
    dict(no_id=True, contrastive_fd=True, composite="min"),
    dict(fd_scorer="textdiff", contrastive_fd=True, composite="min"),
]


@pytest.mark.parametrize("env", ["autumn", "arc_agi", "craftax_ints", "craftax_pixels", None])
@pytest.mark.parametrize("obj", OBJECTIVES)
@pytest.mark.parametrize("recursive", [None, C.Recursive(state_cap=3000)])
def test_templates_carry_no_advice(env, obj, recursive):
    for comp, text in C.build_reflection_templates(env, recursive=recursive, **obj).items():
        m = STEERING.search(text)
        assert not m, f"{comp}/{env}/{obj}: steering phrase {m.group(0)!r}"


def test_objective_names_only_the_scored_terms():
    ref = C.build_reflection_templates("autumn", contrastive_fd=True, composite="min")
    for text in ref.values():
        assert "which action was taken" in text
        assert "candidate next observations" in text
        assert "every answer is correct" in text
    abl = C.build_reflection_templates("autumn", no_id=True, contrastive_fd=True,
                                       composite="min")
    for text in abl.values():
        assert "which action was taken" not in text
        assert "every answer is correct" not in text  # one question left
    legacy = C.build_reflection_templates("autumn")
    assert "candidate next observations" not in legacy["perception"]


def test_the_only_size_cap_is_the_real_one():
    t = C.build_reflection_templates("craftax_ints", recursive=C.Recursive(state_cap=3000))
    assert "3000 characters" in t["perception"] and "2000" not in t["perception"]


# ------------------------------------------------------------------ the examples
def _tr(x_t="A", x_t1="B", action="left"):
    return C.Transition(x_t=x_t, x_t1=x_t1, action=action)


def _traj(**over):
    t = {
        "tr": _tr(), "z_t": "hp=9\nx=3\ny=4\nfacing=up", "z_t1": "hp=9\nx=2\ny=4\nfacing=left",
        "choices": ["left", "right"], "pred": "right",
        "reasoning": "F thought it moved right", "perc_err": None,
        "id_score": 0.0, "fd_score": 1.0, "z_hat": "", "win": None,
        "cfd_score": 0.0, "cfd_pred": 2, "cfd_true_idx": 1, "cfd_ambiguous": False,
        "cfd_rendered": ["hp=9\nx=2\ny=4\nfacing=left", "hp=9\nx=4\ny=4\nfacing=right",
                         "hp=8\nx=2\ny=4\nfacing=left", "hp=9\nx=3\ny=5\nfacing=down"],
        "cfd_response": "<reasoning>left moves west, so x drops</reasoning><option>2</option>",
    }
    t.update(over)
    return t


def _text(comp, trajs, **adapter_kw):
    kw = dict(cfg=None, action_pool=["left", "right"], composite="min",
              fd_scorer="none", contrastive_fd=True, analyze_mistakes=False,
              gate_train_x=["A", "B"])
    kw.update(adapter_kw)
    a = C.InvDynAdapter(**kw)
    batch = C.EvaluationBatch(outputs=[None] * len(trajs), scores=[0.0] * len(trajs),
                              trajectories=trajs)
    recs = a.make_reflective_dataset(
        {"perception": "def perceive(h): return h[-1]", "world_knowledge": "wk"},
        batch, [comp])[comp]
    return C.render_reflection_prompt("<curr_param>\n<side_info>", "P", recs)


@pytest.mark.parametrize("comp", ["perception", "world_knowledge"])
def test_records_carry_no_advice(comp):
    trajs = [_traj(), _traj(cfd_ambiguous=True, cfd_tied_decoy="RAW DECOY"),
             _traj(id_score=1.0, perc_err="ValueError: bad")]
    for kw in (dict(), dict(id_set_loss=True), dict(no_id=True)):
        text = _text(comp, trajs, **kw)
        m = STEERING.search(text)
        assert not m, f"{comp}/{kw}: steering phrase {m.group(0)!r}"


@pytest.mark.parametrize("comp", ["perception", "world_knowledge"])
def test_a_cfd_miss_shows_what_f_saw_and_chose(comp):
    text = _text(comp, [_traj()])
    assert "F picked candidate 2 of 4; the true next observation is candidate 1." in text
    assert "-x=2" in text and "+x=4" in text, "the diff of the pick against the truth"
    assert "facing" in text and "hp=9\n" not in text.split("## Next state")[1].split("##")[0]
    assert "left moves west, so x drops" in text, "F's cFD reasoning"
    assert "next-state choice: wrong." in text


def test_a_tie_shows_the_raw_decoy_to_the_p_writer_only():
    t = _traj(cfd_ambiguous=True, cfd_tied_decoy="RAW DECOY")
    assert "RAW DECOY" in _text("perception", [t])
    assert "RAW DECOY" not in _text("world_knowledge", [t])


def test_the_diff_is_capped():
    a = "\n".join(f"row{i}=" + "a" * 50 for i in range(200))
    b = "\n".join(f"row{i}=" + "b" * 50 for i in range(200))
    d = C._line_diff(a, b)
    assert len(d) < C._CFD_DIFF_CAP + 100 and "more characters of diff" in d
    assert C._line_diff("x y z", "x q z") == "- y\n+ q"
    assert C._line_diff("same", "same") == "(identical)"


@pytest.mark.parametrize("env", ["autumn", "arc_agi", "craftax_ints", "craftax_pixels", None])
def test_the_schema_names_the_argument_perceive_actually_gets(env):
    rec = C.build_reflection_templates(env, recursive=C.Recursive(state_cap=3000))
    assert "observation_history" not in rec["perception"]
    assert "the string `observation` that perceive() is given" in rec["perception"]
    plain = C.build_reflection_templates(env)
    assert "the string `observation_history[-1]` that perceive() is given" in plain["perception"]
