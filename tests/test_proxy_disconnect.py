"""The Claude CLI proxy stops a request's CLI when the caller hangs up.

uvicorn does not cancel a handler whose client disconnected, so a caller that timed out
used to leave its `claude --print` running to the end, billed. On the 236YW online run,
every reflection past the caller's 600 s deadline was re-sent while the abandoned copy
kept generating: 59 extra Opus calls, $125. These run the proxy under real uvicorn (the
disconnect is a transport event TestClient cannot produce) with a fake CLI that records
its pid and a child's, then sleeps.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import claude_cli_proxy as P  # noqa: E402

SLOW_CLI = r'''#!{python}
import json, subprocess, sys, time
sys.stdin.read()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
with open({pids!r}, "a") as f:
    f.write(json.dumps({{"cli": __import__("os").getpid(), "child": child.pid}}) + "\n")
time.sleep({sleep})
child.kill()
print(json.dumps({{"type": "result", "is_error": False, "duration_api_ms": 5,
                  "result": "OK", "usage": {{"input_tokens": 1, "output_tokens": 1}}}}))
'''


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a killed child of a dead parent may linger as a zombie until reaped
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


@pytest.fixture
def proxy(tmp_path, capsys):
    def start(sleep: float, **kw):
        pids = tmp_path / "pids.jsonl"
        cli = tmp_path / "claude"
        cli.write_text(SLOW_CLI.format(python=sys.executable, pids=str(pids), sleep=sleep))
        cli.chmod(0o755)
        creds = tmp_path / "home" / ".credentials.json"
        creds.parent.mkdir()
        creds.write_text(json.dumps({"claudeAiOauth": {
            "accessToken": "at", "refreshToken": "rt-0",
            "expiresAt": int((time.time() + 5 * 3600) * 1000)}}))
        app = P.create_app(cli_path=str(cli), credentials_file=creds, runtime_parent=tmp_path,
                           refresh_check_s=0, disconnect_poll_s=0.1, **kw)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                               log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.05)
        started.append((server, thread))
        return f"http://127.0.0.1:{port}/v1/chat/completions", pids

    started = []
    yield start
    for server, thread in started:
        server.should_exit = True
        thread.join(10)


def ask(url, timeout):
    return httpx.post(url, json={"model": "claude-haiku-4-5", "prompt": "hi"}, timeout=timeout)


def wait_for(cond, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_a_caller_that_gives_up_takes_the_cli_and_its_children_with_it(proxy, capsys):
    url, pids = proxy(sleep=60)
    with pytest.raises(httpx.ReadTimeout):
        ask(url, timeout=1.0)
    assert wait_for(pids.exists)
    procs = json.loads(pids.read_text().splitlines()[0])
    assert wait_for(lambda: not alive(procs["cli"]) and not alive(procs["child"]), 5), procs
    assert wait_for(lambda: "CLIENT GONE" in capsys.readouterr().out)


def test_a_caller_that_waits_gets_its_answer(proxy):
    url, _ = proxy(sleep=0.5)
    r = ask(url, timeout=30)
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "OK"


def test_a_caller_that_gives_up_in_the_queue_never_starts_a_cli(proxy):
    url, pids = proxy(sleep=3, max_concurrency=1)
    first = threading.Thread(target=lambda: ask(url, timeout=30), daemon=True)
    first.start()
    assert wait_for(pids.exists)
    with pytest.raises(httpx.ReadTimeout):
        ask(url, timeout=0.5)  # queued behind the first, then gone
    first.join()
    time.sleep(0.5)
    assert len(pids.read_text().splitlines()) == 1
