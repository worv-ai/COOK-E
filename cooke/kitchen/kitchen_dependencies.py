"""Resolve optional kitchen dependencies independently of layout placement."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def robocasa_root() -> Path:
    override = os.environ.get("ROBOCASA_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    candidates = [ROOT / "third_party/robocasa", ROOT / "robocasa", ROOT.parent / "robocasa"]
    return next((p for p in candidates if (p / "robocasa/environments").is_dir()), candidates[0])


def panda_model() -> Path:
    override = os.environ.get("MUJOCO_MENAGERIE")
    candidates = (
        [Path(override).expanduser()]
        if override
        else [ROOT / "third_party/mujoco_menagerie", ROOT.parent / "mujoco_menagerie"]
    )
    return next(
        (p / "franka_emika_panda/panda.xml" for p in candidates if (p / "franka_emika_panda/panda.xml").is_file()),
        candidates[0] / "franka_emika_panda/panda.xml",
    )


def kitchen_python(explicit: Path | None = None) -> Path:
    """The Python that builds the kitchens: the benchmark's own (robosuite is in requirements/benchmark.txt), unless
    COOKE_KITCHEN_PYTHON (or the older name ROBOCASA_PYTHON) names another."""
    selected = explicit or os.environ.get("COOKE_KITCHEN_PYTHON") or os.environ.get("ROBOCASA_PYTHON")
    if selected:
        return Path(selected).expanduser().absolute()
    return Path(sys.executable)
