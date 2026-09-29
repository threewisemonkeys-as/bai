#!/usr/bin/env python3
"""Expose a logged-in Claude CLI as an isolated OpenAI-compatible chat endpoint.

Each request runs with a fresh empty HOME, Claude config directory, project directory, and
working directory. Only the subscription credential is copied into that temporary config.
Claude Code filesystem settings, CLAUDE.md files, memory, tools, hooks, plugins, skills, MCP
servers, and session persistence are disabled.

Two extras the offline learners need:
  IMAGES -- a request whose content carries `image_url`/`input_image` parts (data URIs
    only; the proxy never fetches a URL) is sent through the CLI's stream-json input,
    which takes Anthropic image blocks. Text-only requests keep the plain --print path
    byte for byte.
  `<model>:nothink` -- runs that request with MAX_THINKING_TOKENS=0. Needed because
    `--effort low` does nothing for Haiku, which otherwise spends ~17k hidden thinking
    tokens (167 s) on a 20k-char prompt against 1k (13 s) with thinking off. One proxy
    can then serve a thinking-free scorer and a thinking reflection model at once.

    uv run python offline_learning/scripts/claude_cli_proxy.py
    curl -s http://127.0.0.1:8000/healthz
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

DEFAULT_SYSTEM_PROMPT = "You are Claude, an AI assistant."
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ANSI_RE = re.compile(r"(?:\x1B[@-_][0-?]*[ -/]*[@-~]|\r)")
CLI_SETTINGS = json.dumps({"disableAllHooks": True}, separators=(",", ":"))
AUTH_ENV_KEYS = {
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
}


DATA_URI_RE = re.compile(r"^data:(image/[A-Za-z0-9.+-]+);base64,(.+)$", re.DOTALL)
IMAGE_MEDIA_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}


def _image_block(part: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI/responses image part -> an Anthropic image block. Data URIs only: a
    proxy that fetched remote URLs would make outbound requests on a caller's behalf."""
    raw = part.get("image_url") or part.get("url") or part.get("image")
    url = raw.get("url") if isinstance(raw, dict) else raw
    m = DATA_URI_RE.match(url.strip()) if isinstance(url, str) else None
    if m is None:
        raise HTTPException(
            status_code=400,
            detail="Image parts must be base64 data URIs (data:image/...;base64,...)",
        )
    media_type, data = m.group(1), "".join(m.group(2).split())
    if media_type not in IMAGE_MEDIA_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {media_type}")
    return {"type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data}}


class ChatMessage(BaseModel):
    role: str
    # OpenAI allows either a plain string or a list of content parts; litellm's
    # responses->chat bridge (what the offline learners send) always uses the list form.
    content: str | list[dict[str, Any]]

    def _split(self) -> tuple[list[str], list[dict[str, Any]]]:
        if isinstance(self.content, str):
            return [self.content], []
        texts, images = [], []
        for part in self.content:
            kind = part.get("type")
            if kind in ("text", "input_text"):
                texts.append(str(part.get("text", "")))
            elif kind in ("image_url", "input_image"):
                images.append(_image_block(part))
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported content part type for the Claude CLI proxy: {kind!r}",
                )
        return texts, images

    def text(self) -> str:
        return "\n".join(self._split()[0])

    def images(self) -> list[dict[str, Any]]:
        return self._split()[1]


class ChatRequest(BaseModel):
    model: str = "sonnet"
    messages: list[ChatMessage] | None = None
    prompt: str | None = None


def render_images(request: ChatRequest) -> list[dict[str, Any]]:
    """Every image block of the request, in the order the caller listed them -- the
    order its text refers to them in ("[IMAGE-1 ...]")."""
    return [block for message in (request.messages or []) for block in message.images()]


def render_prompt(request: ChatRequest) -> str:
    """Accept standard chat messages while retaining the supplied prompt-only shorthand."""
    if request.messages:
        if len(request.messages) == 1 and request.messages[0].role == "user":
            prompt = request.messages[0].text()
        else:
            prompt = "\n\n".join(
                f"<{message.role}>\n{message.text()}\n</{message.role}>"
                for message in request.messages
            )
    else:
        prompt = request.prompt or ""
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Provide a non-empty messages list or prompt")
    return prompt


def scrub_terminal_output(raw_text: str) -> str:
    """Remove terminal control sequences that should not appear in an API response."""
    if not raw_text:
        return ""
    clean_text = ANSI_RE.sub("", raw_text)
    for phrase in (
        "Analyzing project structure...",
        "Checking workspace layout...",
        "Claude Code loaded.",
        "✔ Done",
        "Working...",
    ):
        clean_text = clean_text.replace(phrase, "")
    return clean_text.strip()


EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
NOTHINK = "nothink"  # not an effort level: a request-local MAX_THINKING_TOKENS=0


def split_model_effort(model: str) -> tuple[str, str | None]:
    """`claude-opus-5:medium` -> ("claude-opus-5", "medium"); `...:nothink` ->
    (base, "nothink"), which suppresses thinking instead of setting an effort; no
    suffix -> env default CLAUDE_PROXY_EFFORT (unset = the CLI's own default,
    adaptive thinking)."""
    base, _, effort = model.partition(":")
    effort = effort or os.getenv("CLAUDE_PROXY_EFFORT", "")
    if effort and effort not in (*EFFORT_LEVELS, NOTHINK):
        raise HTTPException(status_code=400, detail=f"Invalid effort level: {effort!r}")
    return base, (effort or None)


def claude_command(cli_path: str, model: str, system_prompt: str,
                   stream_json: bool = False) -> list[str]:
    """The CLI argv. stream_json switches input AND output to stream-json, which is the
    only input format that carries image blocks; its result arrives as one event of the
    output stream (parse_cli_json reads either shape)."""
    if not MODEL_RE.fullmatch(model):
        raise HTTPException(status_code=400, detail=f"Invalid Claude model name: {model!r}")
    base, effort = split_model_effort(model)
    return [
        cli_path,
        "--print",
        "--model",
        base,
        "--max-turns",
        "1",
        *(["--effort", effort] if effort and effort != NOTHINK else []),
        *(["--input-format", "stream-json", "--verbose"] if stream_json else []),
        "--output-format",
        "stream-json" if stream_json else "json",
        "--no-session-persistence",
        "--safe-mode",
        "--setting-sources",
        "",
        "--settings",
        CLI_SETTINGS,
        "--tools",
        "",
        "--disable-slash-commands",
        "--permission-mode",
        "dontAsk",
        "--system-prompt",
        system_prompt,
    ]


# ---- the credential's one lineage ------------------------------------------------------
# An OAuth access token lasts ~8 h and a refresh ROTATES the refresh token. Every request
# runs on a throwaway copy of the operator's credential, so a CLI that refreshed inside
# its copy used to take the new tokens with it into rmtree -- leaving the operator's file
# holding a refresh token the server had already retired. Every later request then failed
# "OAuth session expired and could not be refreshed", and the limit hold (which catches
# that too) froze whatever was waiting on the proxy until a human logged in again
# (22 h on 2026-08-28, 10.7 h on 2026-09-28). Two rules close it:
#   WRITE-BACK -- a request whose copy comes back fresher than the operator's file is
#     written back (atomically, under a lock), so a refresh is never lost.
#   REFRESH-AHEAD -- the proxy itself refreshes the operator's file well before expiry,
#     one refresh at a time, and holds new requests while the file is inside the margin,
#     so request CLIs never have a reason to refresh on their own.

def credential_expiry(path: Path) -> float:
    """When a stored login's access token runs out, as POSIX seconds; 0 if unreadable."""
    try:
        oauth = json.loads(path.read_text()).get("claudeAiOauth") or {}
        return float(oauth.get("expiresAt") or 0) / 1000
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0


@contextmanager
def _credential_lock(credentials_file: Path) -> Iterator[None]:
    """Serialises writers of the operator's file across processes (proxy restarts, the
    game harness). Not the CLI's own lock: the CLI never sees this file directly."""
    import fcntl
    lock = credentials_file.parent / ".credentials.proxy.lock"
    with open(lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_back_credential(copy: Path, credentials_file: Path) -> bool:
    """Replace the operator's credential with `copy` if `copy` expires later. True if it
    did. The copy is only ever a descendant of the operator's file, so later == newer."""
    fresh = credential_expiry(copy)
    if not fresh:
        return False
    with _credential_lock(credentials_file):
        if fresh <= credential_expiry(credentials_file):
            return False
        staged = credentials_file.with_name(f".credentials.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(copy, staged)
            staged.chmod(0o600)
            os.replace(staged, credentials_file)
        finally:
            staged.unlink(missing_ok=True)
    print(f"[proxy] {time.strftime('%H:%M:%S')} credential written back, expires "
          f"{time.strftime('%m-%d %H:%M', time.localtime(fresh))}", flush=True)
    return True


def _default_credentials_file() -> Path:
    override = os.getenv("CLAUDE_PROXY_CREDENTIALS_FILE")
    if override:
        return Path(override).expanduser()
    config_dir = os.getenv("CLAUDE_CONFIG_DIR")
    if config_dir:
        return Path(config_dir).expanduser() / ".credentials.json"
    return Path.home() / ".claude" / ".credentials.json"


@contextmanager
def isolated_cli_environment(
    runtime_root: Path,
    credentials_file: Path,
    extra_env: dict[str, str] | None = None,
    force_refresh: bool = False,
) -> Iterator[tuple[Path, dict[str, str]]]:
    """Create request-local config/project state and remove it after the CLI exits.
    force_refresh marks the copy's access token expired, so the CLI must refresh it."""
    request_root = Path(tempfile.mkdtemp(prefix="request-", dir=runtime_root))
    request_root.chmod(0o700)
    config_dir = request_root / "config"
    project_dir = request_root / "project"
    home_dir = request_root / "home"
    cache_dir = request_root / "cache"
    data_dir = request_root / "data"
    temp_dir = request_root / "tmp"
    try:
        for directory in (config_dir, project_dir, home_dir, cache_dir, data_dir, temp_dir):
            directory.mkdir(mode=0o700)

        # Authentication is the only user-level Claude file admitted into the request sandbox.
        if credentials_file.is_file():
            destination = config_dir / ".credentials.json"
            shutil.copyfile(credentials_file, destination)
            destination.chmod(0o600)
            if force_refresh:
                stored = json.loads(destination.read_text())
                stored["claudeAiOauth"]["expiresAt"] = 0
                destination.write_text(json.dumps(stored))

        env = os.environ.copy()
        for key in tuple(env):
            if (
                key.startswith(("CLAUDE_", "ANTHROPIC_"))
                and key not in AUTH_ENV_KEYS
            ):
                env.pop(key)
        for key in ("PWD", "OLDPWD", "INIT_CWD"):
            env.pop(key, None)
        env.update({
            "HOME": str(home_dir),
            "PWD": str(project_dir),
            "XDG_CONFIG_HOME": str(home_dir / ".config"),
            "XDG_CACHE_HOME": str(cache_dir),
            "XDG_DATA_HOME": str(data_dir),
            "TMPDIR": str(temp_dir),
            "CLAUDE_CONFIG_DIR": str(config_dir),
            "CLAUDE_PROJECT_DIR": str(project_dir),
            "CLAUDE_CODE_TMPDIR": str(temp_dir),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1",
            "CLAUDE_CODE_DISABLE_AGENT_VIEW": "1",
            "CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD": "0",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "DISABLE_BUG_COMMAND": "1",
        })
        env.update(extra_env or {})
        yield project_dir, env
    finally:
        try:
            write_back_credential(config_dir / ".credentials.json", credentials_file)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"[proxy] credential write-back failed: {exc!r}", flush=True)
        shutil.rmtree(request_root, ignore_errors=True)


# The CLI's refusal texts seen so far: "You've hit your usage limit ..." (2026-08-25 01:10)
# and "You've hit your session limit · resets 12:40pm" (2026-08-25 08:30, exit status 1 with
# the JSON payload on stdout). Match the family, not one phrasing.
LIMIT_RE = re.compile(r"hit your \w+ limit|usage limit|session limit|rate limit|limit (?:will )?reset|resets? \d|resets? at"
                      r"|quota|out of (?:extra )?usage|too many requests", re.IGNORECASE)


AUTH_RE = re.compile(r"Failed to authenticate|OAuth (?:session|token)|could not be refreshed"
                     r"|invalid_grant|Please run /login", re.IGNORECASE)


def is_usage_limit(payload: dict[str, Any]) -> bool:
    """A subscription usage-limit refusal: the CLI reports an error without having made
    an API call (duration_api_ms == 0), or says so in the result text."""
    if not payload.get("is_error"):
        return False
    text = str(payload.get("result", ""))
    return payload.get("duration_api_ms") == 0 or bool(LIMIT_RE.search(text))


def parse_cli_json(text: str) -> dict[str, Any] | None:
    """The CLI prints its JSON result on stdout even when it exits non-zero (session-limit
    refusals exit 1). Accept a bare object, one with leading log noise, or -- under
    --output-format stream-json -- the `result` event of the event stream."""
    text = text.strip()
    if not text:
        return None
    if text.lstrip().startswith("{") and "\n" in text:
        events = []
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                events.append(obj)
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is not None:
            return result
        if len(events) > 1:  # a stream that ended without its result event
            return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        i = text.find("{")
        if i <= 0:
            return None
        try:
            obj = json.loads(text[i:])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def openai_response(payload: dict[str, Any], model: str) -> dict[str, Any]:
    if payload.get("is_error"):
        detail = scrub_terminal_output(str(payload.get("result", payload)))
        raise HTTPException(status_code=502, detail=f"Claude CLI error: {detail}")
    content = payload.get("result")
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(status_code=502, detail="Claude CLI returned no result text")

    cli_usage = payload.get("usage") or {}
    prompt_tokens = int(cli_usage.get("input_tokens") or 0)
    prompt_tokens += int(cli_usage.get("cache_creation_input_tokens") or 0)
    prompt_tokens += int(cli_usage.get("cache_read_input_tokens") or 0)
    completion_tokens = int(cli_usage.get("output_tokens") or 0)
    return {
        "id": f"chatcmpl-claude-cli-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": scrub_terminal_output(content),
            },
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cost": float(payload.get("total_cost_usd") or 0.0),
        },
    }


def create_app(
    *,
    cli_path: str | None = None,
    credentials_file: str | Path | None = None,
    runtime_parent: str | Path | None = None,
    max_concurrency: int = 4,
    timeout_s: float = 600.0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    limit_hold_s: float = 2700.0,
    limit_poll_s: float = 300.0,
    refresh_margin_s: float = 1800.0,
    refresh_check_s: float = 60.0,
    refresh_model: str = "claude-haiku-4-5",
    alert_after_s: float = 900.0,
    alert_cmd: str | None = None,
    refresh_backoff_s: float = 120.0,
    disconnect_poll_s: float = 1.0,
) -> FastAPI:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")

    resolved_cli = cli_path or shutil.which("claude") or "claude"
    resolved_credentials = (
        Path(credentials_file).expanduser() if credentials_file else _default_credentials_file()
    )
    resolved_runtime_parent = Path(runtime_parent or tempfile.gettempdir())
    semaphore = asyncio.Semaphore(max_concurrency)
    refresh_lock = asyncio.Lock()
    # auth_failing_since: first time a refresh or request failed on authentication, reset
    # by the next success; alerted: whether that stretch has been reported yet.
    auth = {"failing_since": None, "alerted": False, "last_refresh": None, "next_try": 0.0}

    def auth_ok() -> None:
        if auth["failing_since"] is not None:
            print(f"[proxy] {time.strftime('%H:%M:%S')} authentication recovered after "
                  f"{time.time() - auth['failing_since']:.0f}s", flush=True)
        auth["failing_since"], auth["alerted"] = None, False

    def auth_failed(detail: str) -> None:
        now = time.time()
        auth["failing_since"] = auth["failing_since"] or now
        stalled = now - auth["failing_since"]
        if stalled >= alert_after_s and not auth["alerted"]:
            auth["alerted"] = True
            message = (f"claude proxy: authentication failing for {stalled / 60:.0f} min "
                       f"({detail[:160]}); requests are held. Log in again "
                       f"(`claude /login`) -- no restart needed.")
            print(f"[proxy] {time.strftime('%H:%M:%S')} ALERT {message}", flush=True)
            if alert_cmd:
                import subprocess
                subprocess.Popen(alert_cmd, shell=True,
                                 env={**os.environ, "CLAUDE_PROXY_ALERT": message},
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    async def refresh_credential() -> bool:
        """One forced refresh of the operator's file through a cheap CLI call; the
        write-back in isolated_cli_environment lands the new tokens. Caller holds
        refresh_lock. True if the file now expires outside the margin. After a failure
        the next attempt waits refresh_backoff_s: a dead login fails every time."""
        if time.time() < auth["next_try"]:
            return False
        before = credential_expiry(resolved_credentials)
        command = claude_command(resolved_cli, refresh_model, system_prompt)
        try:
            _rc, out, err = await run_cli(command, "Reply with OK.",
                                          {"MAX_THINKING_TOKENS": "0"}, force_refresh=True)
        except Exception as exc:  # a keepalive must never take the proxy down
            out, err = "", repr(exc)
        after = credential_expiry(resolved_credentials)
        if after > before and after - time.time() > refresh_margin_s:
            auth["last_refresh"] = time.time()
            auth_ok()
            return True
        detail = scrub_terminal_output(str((parse_cli_json(out) or {}).get("result") or err or out))
        print(f"[proxy] {time.strftime('%H:%M:%S')} REFRESH FAILED: {detail[:300]!r}", flush=True)
        auth["next_try"] = time.time() + refresh_backoff_s
        auth_failed(detail)
        return False

    def needs_refresh() -> bool:
        return (resolved_credentials.is_file()
                and credential_expiry(resolved_credentials) - time.time() < refresh_margin_s)

    async def ensure_fresh() -> None:
        """Called before every request copies the credential: inside the margin, wait
        for (or perform) the one refresh instead of letting N request CLIs race to
        rotate the same refresh token."""
        if not needs_refresh():
            return
        async with refresh_lock:
            if needs_refresh():
                await refresh_credential()

    async def keep_fresh() -> None:
        while True:
            await asyncio.sleep(refresh_check_s)
            try:
                await ensure_fresh()
            except Exception as exc:
                print(f"[proxy] keep_fresh error: {exc!r}", flush=True)

    @asynccontextmanager
    async def lifespan(api: FastAPI):
        runtime_root = Path(tempfile.mkdtemp(
            prefix=f"claude-cli-proxy-{os.getuid()}-",
            dir=resolved_runtime_parent,
        ))
        runtime_root.chmod(0o700)
        api.state.runtime_root = runtime_root
        keeper = asyncio.create_task(keep_fresh()) if refresh_check_s > 0 else None
        try:
            yield
        finally:
            if keeper:
                keeper.cancel()
            shutil.rmtree(runtime_root, ignore_errors=True)

    api = FastAPI(title="Isolated Claude CLI subscription proxy", lifespan=lifespan)

    @api.get("/healthz")
    async def healthz() -> dict[str, Any]:
        executable = (
            Path(resolved_cli).is_file()
            if os.path.sep in resolved_cli
            else shutil.which(resolved_cli) is not None
        )
        return {
            "status": "ok" if executable else "error",
            "claude_cli": resolved_cli,
            "claude_cli_found": executable,
            "credential_file_found": resolved_credentials.is_file(),
            "credential_expires_in_s": round(credential_expiry(resolved_credentials) - time.time()),
            "last_refresh": auth["last_refresh"],
            "auth_failing_for_s": (round(time.time() - auth["failing_since"])
                                   if auth["failing_since"] else None),
            "max_concurrency": max_concurrency,
            "timeout_s": timeout_s,
            "isolation": {
                "fresh_config_per_request": True,
                "fresh_project_per_request": True,
                "filesystem_setting_sources": [],
                "tools": False,
                "user_project_hooks": False,
                "session_persistence": False,
            },
        }

    async def run_cli(command: list[str], stdin_text: str,
                      extra_env: dict[str, str] | None = None,
                      force_refresh: bool = False) -> tuple[int, str, str]:
        with isolated_cli_environment(
            api.state.runtime_root, resolved_credentials, extra_env, force_refresh,
        ) as (project_dir, env):
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=project_dir,
                env=env,
                start_new_session=True,  # its own group, so a kill reaches its children
            )

            def kill() -> None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(stdin_text.encode("utf-8")), timeout=timeout_s,
                )
            except TimeoutError:
                kill()
                await process.communicate()
                raise HTTPException(status_code=504, detail=f"Claude CLI timed out after {timeout_s:g}s")
            except asyncio.CancelledError:
                # the caller hung up (see chat_completions): stop paying for the answer
                kill()
                await process.wait()
                raise
        return (process.returncode,
                scrub_terminal_output(stdout.decode("utf-8", errors="replace")),
                scrub_terminal_output(stderr.decode("utf-8", errors="replace")))

    async def client_gone(raw: Request) -> None:
        while not await raw.is_disconnected():
            await asyncio.sleep(disconnect_poll_s)

    @api.post("/v1/chat/completions")
    async def chat_completions(request: ChatRequest, raw: Request) -> dict[str, Any]:
        """complete(), abandoned the moment the caller disconnects. uvicorn does not cancel
        a handler whose client went away, so without this a caller's timeout left the CLI
        running to the end: on the 236YW online run, 59 reflections were paid for twice
        or more after their callers had given up and re-sent them."""
        t_req = time.time()
        stage: dict[str, str] = {"at": "queued"}
        work = asyncio.ensure_future(complete(request, stage))
        watch = asyncio.ensure_future(client_gone(raw))
        try:
            await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not work.done():
                work.cancel()
                try:
                    await work
                except asyncio.CancelledError:
                    pass
            watch.cancel()
        if work.cancelled():
            print(f"[proxy] {time.strftime('%H:%M:%S')} CLIENT GONE model={request.model} "
                  f"after {time.time() - t_req:.1f}s while {stage['at']}"
                  + (": CLI killed" if stage["at"] == "running" else ""), flush=True)
            raise HTTPException(status_code=499, detail="client disconnected")
        return work.result()

    async def complete(request: ChatRequest, stage: dict[str, str]) -> dict[str, Any]:
        prompt = render_prompt(request)
        images = render_images(request)
        command = claude_command(resolved_cli, request.model, system_prompt,
                                 stream_json=bool(images))
        # images first, in the caller's order, then the text that refers to them
        stdin_text = json.dumps({"type": "user", "message": {
            "role": "user", "content": [*images, {"type": "text", "text": prompt}],
        }}) + "\n" if images else prompt
        _base, effort = split_model_effort(request.model)
        extra_env = {"MAX_THINKING_TOKENS": "0"} if effort == NOTHINK else None
        t_req = time.time()
        t_queue = None
        try:
            async with semaphore:
                t_queue = time.time() - t_req
                stage["at"] = "running"
                # A subscription usage limit makes the CLI refuse instantly. Instead of
                # failing the request (the learners retry with a 30 s cap and burn their
                # budget), HOLD it: poll the CLI every limit_poll_s until it works again
                # or limit_hold_s elapses, then return 503 so the caller's retry re-enters
                # the hold. A held slot keeps its semaphore, so the whole proxy pauses.
                while True:
                    await ensure_fresh()
                    rc, stdout_text, stderr_text = await run_cli(
                        command, stdin_text, extra_env)
                    # parse the JSON regardless of exit status: a session-limit refusal is
                    # rc=1 WITH a full JSON payload (is_error, duration_api_ms=0) on stdout
                    payload = parse_cli_json(stdout_text)
                    limited = (payload is not None and is_usage_limit(payload)) or bool(
                        LIMIT_RE.search(stderr_text + stdout_text))
                    if not limited:
                        if payload is not None and not payload.get("is_error"):
                            auth_ok()
                        break
                    waited = time.time() - t_req
                    detail = (payload or {}).get("result") if payload else (stderr_text or stdout_text)
                    if AUTH_RE.search(str(detail)):
                        # Not a limit that resets on its own: try the one refresh now
                        # (a fresh login on disk is picked up by the next copy anyway).
                        auth_failed(str(detail))
                        async with refresh_lock:
                            if not await refresh_credential():
                                await asyncio.sleep(limit_poll_s)
                        if waited >= limit_hold_s:
                            raise HTTPException(status_code=503,
                                                detail=f"Claude authentication failing; held {waited:.0f}s: {str(detail)[:300]}")
                        continue
                    print(f"[proxy] {time.strftime('%H:%M:%S')} USAGE LIMIT (held {waited:.0f}s): "
                          f"{str(detail)[:300]!r}", flush=True)
                    if waited >= limit_hold_s:
                        raise HTTPException(status_code=503,
                                            detail=f"Claude usage limit; held {waited:.0f}s: {str(detail)[:300]}")
                    await asyncio.sleep(limit_poll_s)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"Claude CLI executable not found: {resolved_cli}") from exc
        if rc != 0 and not (payload and not payload.get("is_error")):
            detail = stderr_text or stdout_text or f"exit status {rc}"
            print(f"[proxy] {time.strftime('%H:%M:%S')} CLI FAILED rc={rc}: {detail[-600:]!r}", flush=True)
            raise HTTPException(status_code=502, detail=f"Claude CLI failed: {detail[-4000:]}")
        if payload is None:
            print(f"[proxy] {time.strftime('%H:%M:%S')} CLI BAD JSON: {stdout_text[-600:]!r}", flush=True)
            raise HTTPException(status_code=502, detail=f"Claude CLI returned invalid JSON: {stdout_text[-1000:]}")
        if payload.get("is_error"):
            print(f"[proxy] {time.strftime('%H:%M:%S')} CLI ERROR: {str(payload.get('result'))[:600]!r}", flush=True)
        result = openai_response(payload, request.model)
        u = result["usage"]
        dump_dir = os.getenv("CLAUDE_PROXY_DUMP_DIR")
        if dump_dir:
            try:
                d = Path(dump_dir)
                d.mkdir(parents=True, exist_ok=True)
                stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
                (d / f"{stem}.json").write_text(json.dumps({
                    "model": request.model, "wall_s": round(time.time() - t_req, 1),
                    "usage": u, "prompt": prompt,
                    "response": result["choices"][0]["message"]["content"],
                }, indent=1))
            except OSError:
                pass
        # one line per completed request: queue wait, CLI wall, sizes, nominal cost
        print(
            f"[proxy] {time.strftime('%H:%M:%S')} model={request.model} "
            f"queue={t_queue or 0:.1f}s wall={time.time() - t_req:.1f}s "
            f"prompt_chars={len(prompt)} images={len(images)} "
            f"in_tok={u['prompt_tokens']} out_tok={u['completion_tokens']} "
            f"out_chars={len(result['choices'][0]['message']['content'])} cost=${u['cost']:.4f}",
            flush=True,
        )
        return result

    return api


def _refresh_settings() -> dict[str, Any]:
    """Refresh-ahead + alert knobs. CLAUDE_PROXY_REFRESH_CHECK_SECONDS=0 disables the
    keeper; CLAUDE_PROXY_ALERT_CMD is a shell command run once per auth stall with the
    message in $CLAUDE_PROXY_ALERT (e.g. a curl to ntfy.sh)."""
    return {
        "refresh_margin_s": float(os.getenv("CLAUDE_PROXY_REFRESH_MARGIN_SECONDS", "1800")),
        "refresh_check_s": float(os.getenv("CLAUDE_PROXY_REFRESH_CHECK_SECONDS", "60")),
        "refresh_model": os.getenv("CLAUDE_PROXY_REFRESH_MODEL", "claude-haiku-4-5"),
        "alert_after_s": float(os.getenv("CLAUDE_PROXY_ALERT_AFTER_SECONDS", "900")),
        "alert_cmd": os.getenv("CLAUDE_PROXY_ALERT_CMD") or None,
    }


app = create_app(
    cli_path=os.getenv("CLAUDE_CLI") or None,
    credentials_file=os.getenv("CLAUDE_PROXY_CREDENTIALS_FILE") or None,
    runtime_parent=os.getenv("CLAUDE_PROXY_RUNTIME_PARENT") or None,
    max_concurrency=int(os.getenv("CLAUDE_PROXY_MAX_CONCURRENCY", "4")),
    timeout_s=float(os.getenv("CLAUDE_PROXY_TIMEOUT_SECONDS", "600")),
    system_prompt=os.getenv("CLAUDE_PROXY_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
    limit_hold_s=float(os.getenv("CLAUDE_PROXY_LIMIT_HOLD_SECONDS", "2700")),
    limit_poll_s=float(os.getenv("CLAUDE_PROXY_LIMIT_POLL_SECONDS", "300")),
    **_refresh_settings(),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--claude-cli", default=os.getenv("CLAUDE_CLI") or None)
    parser.add_argument(
        "--credentials-file",
        default=os.getenv("CLAUDE_PROXY_CREDENTIALS_FILE") or None,
        help="subscription credential copied into each request-local config",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=int(os.getenv("CLAUDE_PROXY_MAX_CONCURRENCY", "4")),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("CLAUDE_PROXY_TIMEOUT_SECONDS", "1800")),
    )
    args = parser.parse_args()

    import uvicorn

    direct_app = create_app(
        cli_path=args.claude_cli,
        credentials_file=args.credentials_file,
        runtime_parent=os.getenv("CLAUDE_PROXY_RUNTIME_PARENT") or None,
        max_concurrency=args.max_concurrency,
        timeout_s=args.timeout,
        system_prompt=os.getenv("CLAUDE_PROXY_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        limit_hold_s=float(os.getenv("CLAUDE_PROXY_LIMIT_HOLD_SECONDS", "2700")),
        limit_poll_s=float(os.getenv("CLAUDE_PROXY_LIMIT_POLL_SECONDS", "300")),
        **_refresh_settings(),
    )
    uvicorn.run(direct_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
