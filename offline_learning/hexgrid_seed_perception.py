"""
Contract: perceive(observation_history) -> str must never raise.
"""


def _load(obs: str):
    """Parse a board: lines of hex digits, one per cell, as grid[y][x] ints.

    Returns None on failure (caller degrades gracefully, never raises)."""
    if not obs:
        return None
    try:
        return [[int(c, 16) for c in line] for line in obs.split()]
    except Exception:
        return None


def perceive(observation_history: list[str]) -> str:
    obs = observation_history[-1] if observation_history else ""
    grid = _load(obs)
    if grid is None:
        return ""

    return ""
