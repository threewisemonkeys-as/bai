"""The Claude CLI proxy keeps ONE lineage of the subscription credential.

Every request runs on a throwaway copy of the operator's credential. A refresh rotates
the refresh token, so a CLI that refreshed inside its copy used to take the only live
refresh token into rmtree -- and every later request failed "OAuth session expired and
could not be refreshed" until a human logged in (22 h on 2026-08-28, 10.7 h on
2026-09-28, the latter freezing an online Craftax run behind its update hook).

Pinned here, with a fake CLI that refreshes the way the real one does (rewrites
$CLAUDE_CONFIG_DIR/.credentials.json when the access token has expired):
  write-back    -- a fresher copy replaces the operator's file; a staler one never does
  refresh-ahead -- inside the margin, the proxy refreshes once before a request runs
  alert         -- a login that cannot refresh fires CLAUDE_PROXY_ALERT_CMD once
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "offline_learning" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import claude_cli_proxy as P  # noqa: E402

FAKE_CLI = r'''#!{python}
import json, os, sys, time
from pathlib import Path
sys.stdin.read()
creds = Path(os.environ["CLAUDE_CONFIG_DIR"]) / ".credentials.json"
stored = json.loads(creds.read_text())
oauth = stored["claudeAiOauth"]
with open({log!r}, "a") as log:
    log.write(json.dumps({{"expired": oauth["expiresAt"] <= time.time() * 1000,
                          "refresh": oauth["refreshToken"]}}) + "\n")
if oauth["expiresAt"] <= time.time() * 1000:
    if oauth["refreshToken"] == "dead":
        print(json.dumps({{"type": "result", "is_error": True, "duration_api_ms": 0,
                          "result": "Failed to authenticate: OAuth session expired and could not be refreshed"}}))
        sys.exit(1)
    n = int(oauth["refreshToken"].split("-")[1]) + 1
    oauth.update(accessToken=f"at-{{n}}", refreshToken=f"rt-{{n}}",
                 expiresAt=int((time.time() + 8 * 3600) * 1000))
    creds.write_text(json.dumps(stored))
print(json.dumps({{"type": "result", "is_error": False, "duration_api_ms": 5,
                  "result": "OK", "usage": {{"input_tokens": 1, "output_tokens": 1}}}}))
'''


def credential(path: Path, hours: float, refresh: str = "rt-0") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "at", "refreshToken": refresh,
        "expiresAt": int((time.time() + hours * 3600) * 1000)}}))
    return path


def fake_cli(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "calls.jsonl"
    cli = tmp_path / "claude"
    cli.write_text(FAKE_CLI.format(python=sys.executable, log=str(log)))
    cli.chmod(0o755)
    return cli, log


def calls(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def app(tmp_path, cli, creds, **kw):
    kw.setdefault("refresh_check_s", 0)  # no background keeper: tests drive it
    return P.create_app(cli_path=str(cli), credentials_file=creds,
                        runtime_parent=tmp_path, **kw)


def ask(client):
    return client.post("/v1/chat/completions",
                       json={"model": "claude-haiku-4-5", "prompt": "hi"})


def test_a_fresher_copy_is_written_back_and_a_staler_one_is_not(tmp_path):
    master = credential(tmp_path / "home" / ".credentials.json", hours=1)
    assert P.write_back_credential(credential(tmp_path / "a.json", hours=8, refresh="rt-1"), master)
    assert json.loads(master.read_text())["claudeAiOauth"]["refreshToken"] == "rt-1"
    assert not P.write_back_credential(credential(tmp_path / "b.json", hours=2, refresh="rt-x"), master)
    assert json.loads(master.read_text())["claudeAiOauth"]["refreshToken"] == "rt-1"
    assert not P.write_back_credential(tmp_path / "missing.json", master)
    assert (master.stat().st_mode & 0o777) == 0o600


def test_a_refresh_inside_a_request_survives_the_request(tmp_path):
    """The bug itself: the margin is off so the request CLI refreshes on its own."""
    cli, log = fake_cli(tmp_path)
    master = credential(tmp_path / "home" / ".credentials.json", hours=-1)
    with TestClient(app(tmp_path, cli, master, refresh_margin_s=-1e9)) as client:
        assert ask(client).status_code == 200
        assert ask(client).status_code == 200
    first, second = calls(log)
    assert first == {"expired": True, "refresh": "rt-0"}
    # the second request inherited the rotated token instead of the retired one
    assert second == {"expired": False, "refresh": "rt-1"}
    assert P.credential_expiry(master) > time.time() + 7 * 3600


def test_inside_the_margin_the_proxy_refreshes_once_before_the_request(tmp_path):
    cli, log = fake_cli(tmp_path)
    master = credential(tmp_path / "home" / ".credentials.json", hours=0.2)  # 12 min left
    with TestClient(app(tmp_path, cli, master, refresh_margin_s=1800)) as client:
        assert ask(client).status_code == 200
        assert ask(client).status_code == 200
        health = client.get("/healthz").json()
    refresh, *requests = calls(log)
    assert refresh == {"expired": True, "refresh": "rt-0"}  # forced, not waited for
    assert requests == [{"expired": False, "refresh": "rt-1"}] * 2
    assert health["credential_expires_in_s"] > 7 * 3600 and health["last_refresh"]


def test_outside_the_margin_nothing_is_refreshed(tmp_path):
    cli, log = fake_cli(tmp_path)
    master = credential(tmp_path / "home" / ".credentials.json", hours=5)
    before = master.read_text()
    with TestClient(app(tmp_path, cli, master)) as client:
        assert ask(client).status_code == 200
    assert calls(log) == [{"expired": False, "refresh": "rt-0"}]
    assert master.read_text() == before


def test_a_dead_login_is_held_and_alerted_once(tmp_path):
    cli, log = fake_cli(tmp_path)
    master = credential(tmp_path / "home" / ".credentials.json", hours=-1, refresh="dead")
    alerts = tmp_path / "alerts.txt"
    proxy = app(tmp_path, cli, master, limit_hold_s=0.3, limit_poll_s=0.05,
                refresh_backoff_s=0, alert_after_s=0,
                alert_cmd=f'echo "$CLAUDE_PROXY_ALERT" >> {alerts}')
    with TestClient(proxy) as client:
        r = ask(client)
        health = client.get("/healthz").json()
    assert r.status_code == 503 and "authentication" in r.json()["detail"]
    assert health["auth_failing_for_s"] is not None
    for _ in range(50):
        if alerts.exists():
            break
        time.sleep(0.05)
    lines = alerts.read_text().splitlines()
    assert len(lines) == 1 and "claude /login" in lines[0]
    assert P.credential_expiry(master) < time.time()  # nothing was written back
