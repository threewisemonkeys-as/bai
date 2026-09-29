"""--p-edits (P proposed as a patch) and the reflection transport's timeout handling.

Both exist because of the same measurement on the 236YW online run: every perception
proposal rewrote a ~60k-char module in full, and every rewrite that ran past 600 s was cut
off and sent again, because litellm's responses->chat bridge drops `timeout` and the
OpenAI SDK under it retries a timeout twice on its own. The transport tests pin the
deadline and the retry count; the rest pin how a patch reply turns into a module.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import litellm
import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import invdyn_core as C  # noqa: E402
from explore import mixed_improve as M  # noqa: E402

PARENT = '''def helper(x):
    return x + 1


def perceive(prev, observation):
    n = helper(0)
    return f"n={n}"
'''

PATCH = '''```diff
@@ -5,3 +5,3 @@
 def perceive(prev, observation):
-    n = helper(0)
+    n = helper(41)
     return f"n={n}"
```'''


def test_a_diff_reply_is_applied_to_the_parent():
    module, kind, err = C.apply_perception_reply(PARENT, "Reasoning first.\n\n" + PATCH)
    assert (kind, err) == ("diff", "")
    assert "helper(41)" in module and "def helper(x)" in module


def test_several_diff_blocks_apply_in_order():
    second = PATCH.replace("helper(0)", "helper(41)").replace("+    n = helper(41)",
                                                              "+    n = helper(42)")
    module, kind, _ = C.apply_perception_reply(PARENT, PATCH + "\n\nand then\n\n" + second)
    assert kind == "diff" and "helper(42)" in module


def test_an_unlabelled_fence_holding_a_diff_counts_as_a_diff():
    module, kind, _ = C.apply_perception_reply(PARENT, PATCH.replace("```diff", "```"))
    assert kind == "diff" and "helper(41)" in module


def test_a_whole_module_is_still_accepted():
    full = PARENT.replace("helper(0)", "helper(7)")
    module, kind, err = C.apply_perception_reply(PARENT, f"```python\n{full}```")
    assert (kind, err) == ("full", "") and "helper(7)" in module


def test_a_patch_that_does_not_match_is_a_failure_with_a_reason():
    bad = PATCH.replace("-    n = helper(0)", "-    n = helper(99)")
    module, kind, err = C.apply_perception_reply(PARENT, bad)
    assert module is None and kind == "diff" and "not found" in err


def test_a_snippet_is_not_mistaken_for_a_module():
    module, _, err = C.apply_perception_reply(PARENT, "```python\nx = 1\n```")
    assert module is None and "perceive" in err


# What a 236YW replay reflector sent back in a plain ```python block: only the
# entry point, its helpers left in the parent. Taken as the whole module, every call
# raised NameError, the wrapper caught it, and P became a constant (child score 0.0).
FRAGMENT = '''def perceive(prev="", observation=None) -> str:
    try:
        return _perceive(prev, observation)
    except Exception:
        try:
            return _degraded(_parse_prev(prev), "ERR_exception")
        except Exception:
            return "G t=0 ERR_perception_failed"
'''


def test_a_perceive_fragment_is_not_taken_for_the_whole_module():
    module, kind, err = C.apply_perception_reply(PARENT, f"```python\n{FRAGMENT}```")
    assert module is None and kind == "full"
    assert "_degraded, _parse_prev, _perceive" in err and "```diff" in err


def test_a_fragment_gets_the_repair_call():
    prompts = []

    def lm(prompt):
        prompts.append(prompt)
        return f"```python\n{FRAGMENT}```" if len(prompts) == 1 else PATCH

    assert "helper(41)" in C.propose_perception_edit(lm, "PROMPT", PARENT)
    assert "_perceive" in prompts[1]


def test_a_module_that_does_not_parse_is_rejected():
    module, _, err = C.apply_perception_reply(PARENT, "```python\ndef perceive(:\n```")
    assert module is None and "parse" in err


@pytest.mark.parametrize("code", [
    PARENT,
    "import numpy as np\nimport os.path\ndef perceive(p, o):\n    return str(np.zeros(1))",
    "def perceive(p, o):\n    global K\n    K = 1\n    return f'{K}'",
    "def perceive(p, o):\n    try:\n        pass\n    except ValueError as e:\n        return str(e)\n"
    "    return ''.join(c for c in o if c)",
    "from math import *\ndef perceive(p, o):\n    return str(floor(1.5))",
    "class S:\n    pass\ndef perceive(p, o):\n    match o:\n        case {'a': a, **rest}:"
    "\n            return str(a) + str(rest)\n        case [x, *xs]:\n            return str(xs)"
    "\n    return len(o) and __name__",
])
def test_complete_modules_have_no_unbound_names(code):
    assert C._unbound_names(code) == []


def test_every_236yw_perception_has_no_unbound_names():
    import json
    updates = Path.home() / "agent-runs/20260925-211320/.envs/236YW/online/updates"
    files = sorted(updates.glob("*/rexpure_run_seed*/candidates.jsonl"))
    if not files:
        pytest.skip("236YW run dir not on this machine")
    for f in files:
        for line in f.read_text().splitlines():
            p = json.loads(line).get("perception") or ""
            if "def perceive" in p:
                assert C._unbound_names(p) == [], f


def test_a_failed_patch_gets_one_repair_call_that_quotes_the_error():
    bad = PATCH.replace("-    n = helper(0)", "-    n = helper(99)")
    prompts = []

    def lm(prompt):
        prompts.append(prompt)
        return bad if len(prompts) == 1 else PATCH

    before = dict(C._P_EDITS)
    module = C.propose_perception_edit(lm, "PROMPT", PARENT)
    assert "helper(41)" in module and len(prompts) == 2
    assert prompts[1].startswith("PROMPT") and "not found" in prompts[1]
    assert "helper(99)" in prompts[1]  # the failed patch is shown back
    assert C._P_EDITS["repair"] == before.get("repair", 0) + 1


def test_a_second_failure_raises_so_the_iteration_adds_no_node():
    bad = PATCH.replace("-    n = helper(0)", "-    n = helper(99)")
    with pytest.raises(ValueError, match="p-edits"):
        C.propose_perception_edit(lambda p: bad, "PROMPT", PARENT)


def test_the_repair_note_rides_along_a_multimodal_prompt():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "PROMPT"}]}]
    out = C._append_prompt(msgs, "NOTE")
    assert out[-1]["content"][-1] == {"type": "text", "text": "NOTE"}
    assert msgs[-1]["content"] == [{"type": "text", "text": "PROMPT"}]  # not mutated


def test_the_template_asks_for_a_patch_only_under_the_flag():
    plain = C.build_reflection_templates("craftax_pixels")
    edits = C.build_reflection_templates("craftax_pixels", p_edits=True)
    assert "Rewrite the full module" in plain["perception"]
    assert "unified diff" in edits["perception"]
    assert "Rewrite the full module" not in edits["perception"]
    assert edits["world_knowledge"] == plain["world_knowledge"]


# --- transport ---------------------------------------------------------------

async def _noop():
    return None


def _cfg(timeout_s):
    from validate import make_config
    return make_config("claude-opus-5", "vllm", timeout_s=timeout_s, hedge_delay_s=0)


def test_the_deadline_reaches_the_chat_call_and_the_sdk_does_not_retry(monkeypatch):
    seen = []

    async def fake(**kw):
        seen.append(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr(litellm, "aresponses", fake)
    monkeypatch.setattr(M, "_MOCK_MODE", False)  # another test file may leave it on
    monkeypatch.setenv("LLM_RETRIES", "0")
    with pytest.raises(RuntimeError):
        M.run_async(M._llm_call(_cfg(1800), "hi"))
    assert seen[0]["timeout"] == seen[0]["request_timeout"] == 1800
    assert seen[0]["max_retries"] == 0


def test_a_timed_out_request_is_resent_once_not_llm_retries_times(monkeypatch):
    calls = []

    async def fake(**kw):
        calls.append(1)
        raise litellm.Timeout("timed out", model="m", llm_provider="hosted_vllm")

    monkeypatch.setattr(litellm, "aresponses", fake)
    monkeypatch.setattr(M, "_MOCK_MODE", False)  # another test file may leave it on
    monkeypatch.setenv("LLM_RETRIES", "40")
    monkeypatch.setattr(asyncio, "sleep", lambda *_: _noop())
    with pytest.raises(litellm.Timeout):
        M.run_async(M._llm_call(_cfg(5), "hi"))
    assert len(calls) == 2


def test_other_failures_keep_the_full_retry_budget(monkeypatch):
    calls = []

    async def fake(**kw):
        calls.append(1)
        raise RuntimeError("429")

    monkeypatch.setattr(litellm, "aresponses", fake)
    monkeypatch.setattr(M, "_MOCK_MODE", False)  # another test file may leave it on
    monkeypatch.setenv("LLM_RETRIES", "3")
    monkeypatch.setattr(asyncio, "sleep", lambda *_: _noop())
    with pytest.raises(RuntimeError):
        M.run_async(M._llm_call(_cfg(5), "hi"))
    assert len(calls) == 4
