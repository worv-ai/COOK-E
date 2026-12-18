"""One physics setting for every task, condition and runner: ``physics`` in configs/benchmark/settings.yaml.

Every runner calls :func:`apply` on each model it steps, right after loading it and before it derives its physics
sub-steps, and then steps :func:`substeps` fixed steps per 10 ms control tick. No runner changes the timestep during
an episode (no contact-dependent refinement), so Sandwich, Cleanup, Fruit Skewer and Canape integrate the same way
in solo, pair and H+R: ``physics.use``. Experiments do not set physics (run_spec refuses a ``physics`` block).
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "configs/benchmark/settings.yaml"
CONTROL_DT = 0.01
INTEGRATORS = {"Euler": 0, "RK4": 1, "implicit": 2, "implicitfast": 3}
CONES = {"pyramidal": 0, "elliptic": 1}
SOLVERS = {"PGS": 0, "CG": 1, "Newton": 2}
MULTICCD_OFF = 1 << 19
KEYS = (
    "timestep_s",
    "integrator",
    "cone",
    "impratio",
    "solver",
    "iterations",
    "ls_iterations",
    "noslip_iterations",
    "ccd_iterations",
    "tolerance",
    "multiccd",
)


def settings(name: str | None = None) -> dict:
    """The selected physics setting (a copy, with its ``name``), checked."""
    block = yaml.safe_load(SETTINGS.read_text())["physics"]
    name = name or block["use"]
    if name not in block["candidates"]:
        raise ValueError(f"physics setting must be one of {sorted(block['candidates'])}, not {name!r}")
    chosen = dict(block["candidates"][name])
    if sorted(chosen) != sorted(KEYS):
        raise ValueError(f"physics setting {name} must set exactly {KEYS}")
    dt = chosen["timestep_s"]
    if not (isinstance(dt, float) and dt > 0 and math.isclose(CONTROL_DT / dt, round(CONTROL_DT / dt), abs_tol=1e-9)):
        raise ValueError("physics timestep_s must divide the 10 ms control tick into whole steps")
    if chosen["integrator"] not in INTEGRATORS or chosen["cone"] not in CONES or chosen["solver"] not in SOLVERS:
        raise ValueError("physics integrator, cone or solver is not a MuJoCo option name")
    if type(chosen["multiccd"]) is not bool:
        raise ValueError("physics multiccd must be a boolean")
    return dict(chosen, name=name)


def apply(model, chosen: dict | None = None) -> dict:
    """Set ``model.opt`` to the shared physics setting; returns the setting applied."""
    chosen = chosen or settings()
    opt = model.opt
    opt.timestep = chosen["timestep_s"]
    opt.integrator = INTEGRATORS[chosen["integrator"]]
    opt.cone = CONES[chosen["cone"]]
    opt.impratio = chosen["impratio"]
    opt.solver = SOLVERS[chosen["solver"]]
    opt.iterations = chosen["iterations"]
    opt.ls_iterations = chosen["ls_iterations"]
    opt.noslip_iterations = chosen["noslip_iterations"]
    opt.ccd_iterations = chosen["ccd_iterations"]
    opt.tolerance = chosen["tolerance"]
    flags = int(opt.disableflags)
    opt.disableflags = flags & ~MULTICCD_OFF if chosen["multiccd"] else flags | MULTICCD_OFF
    return chosen


def substeps(control_dt: float = CONTROL_DT, chosen: dict | None = None) -> int:
    """Physics steps per control tick (exact: settings() checks that the timestep divides the tick)."""
    chosen = chosen or settings()
    return max(1, round(control_dt / chosen["timestep_s"]))


def record(model) -> dict:
    """What ``model`` steps with, for episode.json (read back from the model, not from the file)."""
    opt = model.opt
    names = {v: k for k, v in INTEGRATORS.items()}, {v: k for k, v in CONES.items()}, {v: k for k, v in SOLVERS.items()}
    return dict(
        setting=settings()["name"],
        timestep_s=float(opt.timestep),
        integrator=names[0].get(int(opt.integrator)),
        cone=names[1].get(int(opt.cone)),
        impratio=float(opt.impratio),
        solver=names[2].get(int(opt.solver)),
        iterations=int(opt.iterations),
        ls_iterations=int(opt.ls_iterations),
        noslip_iterations=int(opt.noslip_iterations),
        ccd_iterations=int(opt.ccd_iterations),
        tolerance=float(opt.tolerance),
        multiccd=not int(opt.disableflags) & MULTICCD_OFF,
    )
