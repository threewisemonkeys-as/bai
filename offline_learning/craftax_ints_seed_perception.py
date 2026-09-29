"""
Contract: perceive(observation_history) -> str must never raise.
"""

import json
import re


def _parse(obs: str):
    """Extract the observation's four labelled JSON values: GRID0, GRID1, GRID2 (each a
    9x11 grid of integers) and VEC (a flat list of numbers).

    Each marker sits on its own line with its JSON value on the next line. Returns None
    on failure (caller degrades gracefully, never raises)."""
    if not obs:
        return None
    out = {}
    for key in ("GRID0", "GRID1", "GRID2", "VEC"):
        m = re.search(r"^" + key + r"\n(.+?)$", obs, re.M)
        if m is None:
            return None
        try:
            out[key] = json.loads(m.group(1))
        except Exception:
            return None
    return out


def perceive(observation_history: list[str]) -> str:
    obs = observation_history[-1] if observation_history else ""
    state = _parse(obs)
    if state is None:
        return ""

    return ""
