"""S'mores time limit: the registry's qualified horizon (configs/tasks/smores/horizons.json).

The benchmark layout is ``ingredient_mats`` (experiment ``task.scene_layout: ingredient_mats`` with ``task.smores.top_cracker:
false``): the ingredient mat with three s'mores; its horizon is twice the one-human completion time.
"""
from __future__ import annotations

import json
import math

from cooke.runtime.run_spec import ROOT
from cooke.runtime import shared_physics

REGISTRY = "configs/tasks/smores/horizons.json"
LAYOUT = "ingredient_mats"
VARIANT_OPTIONS = {LAYOUT: dict(top_cracker=False)}


def recipe_options(spec):
    """Recipe options selected by the experiment."""
    return dict(top_cracker=bool(spec.get("smores_top_cracker", True)))


def variant_of(spec):
    layout = spec.get("scene_layout")
    if layout not in VARIANT_OPTIONS:
        raise ValueError(f"smores needs task.scene_layout: {LAYOUT}, not {layout}")
    if any(recipe_options(spec)[key] != value for key, value in VARIANT_OPTIONS[layout].items()):
        raise ValueError(f"smores scene layout {layout} requires recipe options {VARIANT_OPTIONS[layout]}")
    return layout


def resolve_horizon(config, variant=LAYOUT):
    """The layout's qualified horizon record."""
    entry = (config.get("variants") or {}).get(variant)
    if entry is None:
        raise ValueError(f"smores layout {variant} has no registry horizon entry")
    own = entry.get("horizon", {})
    if own.get("status") != "qualified":
        raise ValueError(f"smores layout {variant} has no qualified horizon")
    return dict(variant=variant, status="qualified", provisional=False, simulation_s=entry["simulation_s"],
                solo_s=own["solo_s"], rule=own.get("rule"), recipe_options=entry.get("recipe_options"))


def require_qualified(spec, root=ROOT):
    config = json.loads((root / REGISTRY).read_text())
    record = resolve_horizon(config, variant_of(spec))
    if not math.isclose(spec["sim_cap_s"], 2 * record["solo_s"], abs_tol=1e-9):
        raise ValueError("H+R and score must use twice the qualified one-human time")
    if spec["sim_cap_s"] != record["simulation_s"]:
        raise ValueError("task registry and H+R horizon disagree")
    selected = shared_physics.settings()
    if selected["name"] != "fixed-0.5ms":
        raise ValueError("the benchmark requires the fixed-0.5ms physics")
    return record
