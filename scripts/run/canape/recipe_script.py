"""Which canape scenario script (and so which task directory and layout) an episode uses.

CANAPE_SCRIPT names the script relative to the repository: the benchmark's recipe, configs/tasks/canape/recipe.yaml.
"""

import os
from pathlib import Path

import yaml

RECIPE = "configs/tasks/canape/recipe.yaml"
SCRIPTS = (RECIPE,)


def script_path() -> str:
    path = os.environ.get("CANAPE_SCRIPT") or RECIPE
    if path not in SCRIPTS:
        raise ValueError(f"CANAPE_SCRIPT must be one of {SCRIPTS}")
    return path


def script() -> dict:
    return yaml.safe_load(Path(script_path()).read_text())


def scenario_path() -> str:
    return script()["layout"]


def task_dir() -> Path:
    return Path(script()["task_dir"])
