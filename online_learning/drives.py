"""The buffer as a drive rexpure reads: `train_d0/episode_<life>/trajectory.csv`.

The same columns as offline_learning/craftax_drive.py. The WHOLE buffer is written,
every update, so a transition's context window comes from its real neighbours; which
rows are trained on is chosen separately (sampler.py -> --pin-train-file).

A life's rows are its frames in order, each with the action taken from it. The last
row is the frame the life is at now, with no action: for a life that ended it is the
death frame, marked Done, so no transition leaves it.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from .buffer import Life

CSV_FIELDS = ["Step", "Action", "Reasoning", "Observation", "Auxiliary_Observation",
              "Reward", "Done"]


def write(lives: list[Life], out: Path) -> Path:
    drive = Path(out) / "train_d0"
    if drive.exists():
        shutil.rmtree(drive)
    for life in lives:
        ep = drive / f"episode_{life.index}"
        ep.mkdir(parents=True)
        with (ep / "trajectory.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            for i, r in enumerate(life.rows):
                assert r.index == i
                w.writerow({"Step": i, "Action": r.action, "Reasoning": "agent",
                            "Observation": r.x_t, "Auxiliary_Observation": "",
                            "Reward": r.reward, "Done": False})
            w.writerow({"Step": len(life.rows), "Action": "", "Reasoning": "agent",
                        "Observation": life.last, "Auxiliary_Observation": "",
                        "Reward": 0.0, "Done": life.ended})
    return drive
