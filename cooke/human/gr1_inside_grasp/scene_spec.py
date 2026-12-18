"""Scene-dependent rules of the GR1 pick-and-place pipeline, derived from a compiled scene, never typed per scene.

The pipeline was written for the pork-ribs layout061 island. These values used to be literals there:
- human-side limits: GR1 base x <= front edge - 0.14, lower-body front x <= front edge + 0.025 (layout061: front
  edge 0.18 -> 0.04 / 0.205); here the front edge is the smallest x of the worktop collision geoms;
- fixed supports: bodies whose name contains "counter" or "board"; free supports: "board" (+ "plate" here, so a
  goal on the plate can release onto it);
- the other robot that must stay still: Panda ("panda_") or the YAM dual arm ("yam_");
- last-resort fixture contact tier: the scenario's in-play fixtures (kind: fixture, on the table).
:func:`apply` writes them into ``gr1_pick_place.base_planner`` before planning/execution run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

LAYOUT061_FRONT_X = 0.18
BASE_OFFSET = 0.04 - LAYOUT061_FRONT_X
LOWER_OFFSET = 0.205 - LAYOUT061_FRONT_X
WORKTOP_PREFIX = "kitchen_preparation_counter_island_top"


@dataclass
class SceneSpec:
    prefix: str
    table_front_x: float
    worktop_z: float
    table_xy_bounds: list
    human_side_base_x_max: float
    human_side_lower_x_max: float
    human_side_x_sign: float = 1.0
    support_fixed_tokens: tuple = ("counter", "board")
    support_free_tokens: tuple = ("board", "plate")
    kitchen_robot_joint_prefixes: tuple = ("panda_", "yam_")
    fixture_contact_bodies: list = field(default_factory=list)

    def to_json(self) -> dict:
        out = asdict(self)
        out["sha256"] = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()
        return out


def _aabb(model, data, geom):
    rot = data.geom_xmat[geom].reshape(3, 3)
    half = np.abs(rot) @ model.geom_size[geom][:3]
    return data.geom_xpos[geom] - half, data.geom_xpos[geom] + half


def derive(model, data, config, prefix: str = "prop_") -> SceneSpec:
    tops = [
        g
        for g in range(model.ngeom)
        if (model.geom(g).name or "").startswith(WORKTOP_PREFIX)
        and (model.geom_contype[g] or model.geom_conaffinity[g])
        and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    if not tops:
        raise ValueError("scene_spec: no worktop collision boxes " + WORKTOP_PREFIX + "*")
    lo = np.min([_aabb(model, data, g)[0] for g in tops], axis=0)
    hi = np.max([_aabb(model, data, g)[1] for g in tops], axis=0)
    base_x = float(data.xpos[model.body("base").id, 0])
    sign = 1.0 if base_x <= (lo[0] + hi[0]) / 2 else -1.0
    front = float(lo[0] if sign > 0 else -hi[0])
    fixtures = []
    for name, spec in config["objects"].items():
        if spec.get("kind") != "fixture" or spec.get("removed"):
            continue
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + name)
        if body >= 0 and lo[0] <= data.xpos[body][0] <= hi[0] and lo[1] <= data.xpos[body][1] <= hi[1]:
            fixtures.append(prefix + name)
    return SceneSpec(
        prefix=prefix,
        table_front_x=front,
        worktop_z=float(hi[2]),
        table_xy_bounds=[[float(lo[0]), float(lo[1])], [float(hi[0]), float(hi[1])]],
        human_side_base_x_max=round(front + BASE_OFFSET, 6),
        human_side_lower_x_max=round(front + LOWER_OFFSET, 6),
        human_side_x_sign=sign,
        fixture_contact_bodies=sorted(fixtures),
    )


def apply(spec: SceneSpec | dict) -> None:
    from cooke.human.gr1_pick_place import base_planner

    s = spec if isinstance(spec, dict) else asdict(spec)
    base_planner.HUMAN_SIDE_BASE_X_MAX_M = float(s["human_side_base_x_max"])
    base_planner.HUMAN_SIDE_LOWER_X_MAX_M = float(s["human_side_lower_x_max"])
    base_planner.HUMAN_SIDE_X_SIGN = float(s.get("human_side_x_sign", 1.0))
    base_planner.SUPPORT_FIXED_TOKENS = tuple(s["support_fixed_tokens"])
    base_planner.SUPPORT_FREE_TOKENS = tuple(s["support_free_tokens"])
    base_planner.KITCHEN_ROBOT_JOINT_PREFIXES = tuple(s["kitchen_robot_joint_prefixes"])


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
