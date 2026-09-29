"""
Contract: perceive(observation_history) -> str must never raise.
"""

import numpy as np
from PIL import Image


def _load(obs: str):
    """Open the frame the observation points at, as an (H, W, 3) uint8 array.

    The observation is a path to one PNG and nothing else. Returns None on failure
    (caller degrades gracefully, never raises)."""
    if not obs:
        return None
    try:
        return np.asarray(Image.open(obs.strip()).convert("RGB"))
    except Exception:
        return None


def perceive(observation_history: list[str]) -> str:
    obs = observation_history[-1] if observation_history else ""
    frame = _load(obs)
    if frame is None:
        return ""

    return ""
