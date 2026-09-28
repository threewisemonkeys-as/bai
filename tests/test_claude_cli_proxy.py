"""The Claude CLI proxy's request translation: images, thinking, and result parsing.

The proxy turns an OpenAI-shaped request into a CLI invocation. Two things the Craftax
pilot added are easy to break silently, which is why they are pinned here:

  images     -- the pixel arm's proposer is shown the actual frames. Image parts only
                travel through the CLI's stream-json input, so a request carrying them
                switches input AND output format, and the reply then has to be dug out
                of an event stream rather than read as one JSON object.
  `:nothink` -- `--effort low` does nothing for Haiku, which otherwise spends ~17k
                hidden thinking tokens per call. The suffix sets MAX_THINKING_TOKENS=0
                for that request alone, so one proxy can serve a thinking-free scorer
                and a thinking reflection model at the same time.

Everything here is a pure function: no CLI, no network, no subscription.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import claude_cli_proxy as P  # noqa: E402

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n fake").decode()
DATA_URI = f"data:image/png;base64,{PNG}"


def request(content, model="claude-opus-5"):
    return P.ChatRequest(model=model, messages=[P.ChatMessage(role="user", content=content)])


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": DATA_URI}},   # OpenAI chat
    {"type": "input_image", "image_url": DATA_URI},          # responses API
])
def test_both_image_part_shapes_are_accepted(part):
    """litellm sends one shape or the other depending on which API it bridges from."""
    req = request([{"type": "text", "text": "look"}, part])
    assert req.messages[0].text() == "look"
    assert P.render_images(req) == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}
    ]


def test_images_keep_the_callers_order():
    """The prompt text refers to them as [IMAGE-1], [IMAGE-2], ... in this order."""
    parts = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}{i}"}}
             for i in "12"]
    got = P.render_images(request([*parts, {"type": "text", "text": "t"}]))
    assert [b["source"]["data"][-1] for b in got] == ["1", "2"]


def test_remote_image_urls_are_refused():
    """A proxy that fetched URLs would make outbound requests for its caller."""
    with pytest.raises(P.HTTPException) as e:
        P.render_images(request([{"type": "image_url",
                                  "image_url": {"url": "https://example.com/x.png"}}]))
    assert e.value.status_code == 400
    with pytest.raises(P.HTTPException):
        P.render_images(request([{"type": "image_url",
                                  "image_url": {"url": "data:application/pdf;base64,AA=="}}]))


def test_unknown_content_parts_still_refused():
    with pytest.raises(P.HTTPException):
        request([{"type": "input_audio", "data": "x"}]).messages[0].text()


def test_only_image_requests_switch_to_stream_json():
    """A text-only request must keep the plain --print path byte for byte."""
    plain = P.claude_command("claude", "claude-opus-5", "sys")
    assert "--input-format" not in plain
    assert plain[plain.index("--output-format") + 1] == "json"
    streamed = P.claude_command("claude", "claude-opus-5", "sys", stream_json=True)
    assert streamed[streamed.index("--input-format") + 1] == "stream-json"
    assert streamed[streamed.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in streamed  # the CLI requires it with stream-json output


# --------------------------------------------------------------------------- #
# Thinking
# --------------------------------------------------------------------------- #


def test_nothink_suffix_is_not_passed_as_an_effort():
    assert P.split_model_effort("claude-haiku-4-5:nothink") == ("claude-haiku-4-5", "nothink")
    cmd = P.claude_command("claude", "claude-haiku-4-5:nothink", "sys")
    assert "--effort" not in cmd
    assert cmd[cmd.index("--model") + 1] == "claude-haiku-4-5"


def test_effort_levels_still_work():
    assert P.split_model_effort("claude-opus-5:medium") == ("claude-opus-5", "medium")
    cmd = P.claude_command("claude", "claude-opus-5:medium", "sys")
    assert cmd[cmd.index("--effort") + 1] == "medium"
    with pytest.raises(P.HTTPException):
        P.split_model_effort("claude-opus-5:turbo")


def test_thinking_is_disabled_only_inside_the_request(tmp_path):
    """MAX_THINKING_TOKENS has to reach the CLI through the request-local env, since
    the proxy also serves models that should keep thinking."""
    creds = tmp_path / "creds.json"
    creds.write_text("{}")
    with P.isolated_cli_environment(tmp_path, creds, {"MAX_THINKING_TOKENS": "0"}) as (_d, env):
        assert env["MAX_THINKING_TOKENS"] == "0"
    with P.isolated_cli_environment(tmp_path, creds) as (_d, env):
        assert "MAX_THINKING_TOKENS" not in env


# --------------------------------------------------------------------------- #
# Reading the CLI's reply
# --------------------------------------------------------------------------- #


def test_plain_json_reply_is_unchanged():
    payload = {"type": "result", "result": "hello", "is_error": False,
               "usage": {"input_tokens": 3, "output_tokens": 1}}
    assert P.parse_cli_json(json.dumps(payload))["result"] == "hello"
    assert P.parse_cli_json("log noise\n" + json.dumps(payload))["result"] == "hello"
    assert P.parse_cli_json("") is None


def test_result_is_picked_out_of_an_event_stream():
    stream = "\n".join(json.dumps(e) for e in [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}},
        {"type": "result", "subtype": "success", "result": "final", "is_error": False,
         "usage": {"input_tokens": 10, "output_tokens": 2}, "total_cost_usd": 0.01},
    ])
    got = P.parse_cli_json(stream)
    assert got["result"] == "final"
    assert P.openai_response(got, "m")["choices"][0]["message"]["content"] == "final"
    assert P.openai_response(got, "m")["usage"]["total_tokens"] == 12


def test_a_stream_that_never_reported_a_result_is_not_mistaken_for_one():
    stream = "\n".join(json.dumps(e) for e in [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"content": []}},
    ])
    assert P.parse_cli_json(stream) is None


def test_a_usage_limit_refusal_is_still_recognised_in_a_stream():
    """The proxy HOLDS these instead of failing; missing one would burn the caller's
    retry budget on a limit window."""
    stream = json.dumps({"type": "result", "is_error": True, "duration_api_ms": 0,
                         "result": "You've hit your session limit · resets 12:40pm"})
    payload = P.parse_cli_json(stream)
    assert P.is_usage_limit(payload)
