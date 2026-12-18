"""One current-pose palm-to-object weld and its narrowly scoped contact exception."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


PALMS = {"r": "rh_palm", "l": "lh_palm"}
HAND_ROOTS = {"r": "r_hand_pitch", "l": "l_hand_pitch"}
WELD_PREFIX = "gr1_pick_place_weld_"


def weld_name(hand: str, object_name: str) -> str:
    return f"{WELD_PREFIX}{hand}_{object_name}"


def _body_name(object_name: str) -> str:
    return object_name if object_name.startswith("prop_") else "prop_" + object_name


def inject_welds(xml_path: str | Path, props) -> str:
    """Write a scene beside ``xml_path`` with an inactive weld for each hand and prop.

    ``props`` contains scenario object names or full MuJoCo body names. The output stays beside the input so
    relative mesh/include paths keep their meaning. Existing welds are not duplicated.
    """
    source = Path(xml_path)
    tree = ET.parse(source)
    root = tree.getroot()
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    existing = {elem.get("name") for elem in equality.findall("weld")}
    names = tuple(dict.fromkeys(str(name) for name in props))
    if not names:
        raise ValueError("inject_welds needs at least one movable prop")
    for hand, palm in PALMS.items():
        for name in names:
            key = weld_name(hand, name)
            if key not in existing:
                ET.SubElement(
                    equality,
                    "weld",
                    name=key,
                    body1=palm,
                    body2=_body_name(name),
                    active="false",
                    relpose="0 0 0 1 0 0 0",
                    solref="0.01 1",
                    solimp="0.95 0.99 0.001",
                )
    dest = source.with_name(source.stem + "_pick_place.xml")
    tree.write(dest, encoding="unicode")
    return str(dest)


def _subtree(model, body_id: int) -> np.ndarray:
    inside = np.zeros(model.nbody, dtype=bool)
    inside[body_id] = True
    for child in range(body_id + 1, model.nbody):
        inside[child] = inside[int(model.body_parentid[child])]
    return np.flatnonzero(inside)


def _collision_geoms(model, body_id: int) -> np.ndarray:
    bodies = _subtree(model, body_id)
    geoms = np.flatnonzero(np.isin(model.geom_bodyid, bodies))
    return geoms[(model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)]


def _relative_pose(data, body1: int, body2: int) -> np.ndarray:
    rotation1 = data.xmat[body1].reshape(3, 3)
    rotation2 = data.xmat[body2].reshape(3, 3)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (rotation1.T @ rotation2).reshape(-1))
    return np.r_[rotation1.T @ (data.xpos[body2] - data.xpos[body1]), quat]


class WeldManager:
    """Manage exactly one weld; a released pair stays masked until hand clearance.

    Only standard 1/1 collision masks can be remapped safely. The active hand
    changes to 2/1 and the target to 4/5: their pair disappears while each still
    collides with the 1/1 world, Panda, other hand, and other props.
    """

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.equalities: dict[tuple[str, str], int] = {}
        for eq in range(model.neq):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq) or ""
            if not name.startswith(WELD_PREFIX):
                continue
            rest = name[len(WELD_PREFIX) :]
            hand, separator, object_name = rest.partition("_")
            if separator and hand in PALMS and object_name:
                self.equalities[(hand, object_name)] = eq
        preexisting = [pair for pair, eq in self.equalities.items() if data.eq_active[eq]]
        if len(preexisting) > 1:
            raise RuntimeError(f"multiple injected welds already active: {preexisting}")
        self.palms = {h: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for h, name in PALMS.items()}
        self.hands = {h: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for h, name in HAND_ROOTS.items()}
        self.active: tuple[str, str] | None = preexisting[0] if preexisting else None
        self.pending: tuple[str, str] | None = None
        self.saved_masks: dict[int, tuple[int, int]] = {}
        self.events: list[dict] = []
        marked = {
            geom: (int(model.geom_contype[geom]), int(model.geom_conaffinity[geom]))
            for geom in range(model.ngeom)
            if (int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])) in ((2, 1), (4, 5))
        }
        if marked:
            candidates = []
            for pair in self.equalities:
                hand_geoms, target_geoms = self._geoms(*pair)
                hand_ids = set(int(g) for g in hand_geoms)
                target_ids = set(int(g) for g in target_geoms)
                if (
                    hand_ids
                    and target_ids
                    and hand_ids.isdisjoint(target_ids)
                    and (hand_ids | target_ids) == set(marked)
                    and all(marked.get(g) == (2, 1) for g in hand_ids)
                    and all(marked.get(g) == (4, 5) for g in target_ids)
                ):
                    candidates.append(pair)
            if len(candidates) != 1 or (self.active is not None and candidates[0] != self.active):
                raise RuntimeError("ambiguous or incomplete injected weld contact masks")
            self.saved_masks = {geom: (1, 1) for geom in marked}
            if self.active is None:
                self.pending = candidates[0]
        elif self.active is not None:
            raise RuntimeError("active injected weld has no verified contact masks")

    def _geoms(self, hand: str, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        if hand not in PALMS:
            raise ValueError(f"unknown hand {hand!r}")
        if (hand, object_name) not in self.equalities:
            raise ValueError(f"no injected weld for {hand}/{object_name}")
        root = self.hands[hand]
        target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, _body_name(object_name))
        if root < 0 or self.palms[hand] < 0 or target < 0:
            raise ValueError("missing palm, hand collision root, or target body")
        return _collision_geoms(self.model, root), _collision_geoms(self.model, target)

    def attach(self, hand: str, object_name: str) -> np.ndarray:
        """Attach at the current relative pose; never move qpos or snap the prop."""
        if self.active is not None or self.pending is not None:
            raise RuntimeError("one active or pending hand/object pair is allowed")
        hand_geoms, target_geoms = self._geoms(hand, object_name)
        if not len(hand_geoms) or not len(target_geoms):
            raise ValueError("hand and target need collision geoms")
        all_geoms = np.r_[hand_geoms, target_geoms]
        unsupported = [
            int(g)
            for g in all_geoms
            if (int(self.model.geom_contype[g]), int(self.model.geom_conaffinity[g])) != (1, 1)
        ]
        if unsupported:
            raise ValueError(f"unsupported collision masks on geoms {unsupported}; expected 1/1")
        eq = self.equalities[(hand, object_name)]
        target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, _body_name(object_name))
        relative = _relative_pose(self.data, self.palms[hand], target)
        self.model.eq_data[eq, :] = 0.0
        self.model.eq_data[eq, 3:10] = relative
        self.model.eq_data[eq, 10] = 1.0
        for geom in all_geoms:
            g = int(geom)
            self.saved_masks[g] = (1, 1)
        self.model.geom_contype[hand_geoms], self.model.geom_conaffinity[hand_geoms] = 2, 1
        self.model.geom_contype[target_geoms], self.model.geom_conaffinity[target_geoms] = 4, 5
        self.data.eq_active[eq] = 1
        self.active = (hand, object_name)
        self.events.append({"time": float(self.data.time), "action": "attach", "hand": hand, "object": object_name})
        return relative

    def release(self, hand: str, object_name: str | None = None) -> None:
        """Release the weld, restoring this pair's contacts after clearance."""
        if self.active is None:
            raise RuntimeError("no active weld")
        active_hand, active_object = self.active
        if hand != active_hand or (object_name is not None and object_name != active_object):
            raise ValueError("release does not match the active weld")
        self.data.eq_active[self.equalities[self.active]] = 0
        self.pending = self.active
        self.active = None
        self.events.append({"time": float(self.data.time), "action": "release", "hand": hand, "object": active_object})

    def clearance(self, hand: str, object_name: str) -> float:
        """Conservative bounding-sphere clearance for restoring contact masks."""
        hand_geoms, target_geoms = self._geoms(hand, object_name)
        distances = np.linalg.norm(
            self.data.geom_xpos[hand_geoms, None, :] - self.data.geom_xpos[None, target_geoms, :], axis=2
        )
        distances -= self.model.geom_rbound[hand_geoms, None] + self.model.geom_rbound[None, target_geoms]
        return float(distances.min())

    def actual_clearance(self, hand: str, object_name: str, distmax: float = 0.021) -> float:
        """Nearest signed surface gap using MuJoCo's actual geom distance."""
        hand_geoms, target_geoms = self._geoms(hand, object_name)
        minimum = float("inf")
        for hand_geom in hand_geoms:
            for target_geom in target_geoms:
                sphere_gap = (
                    np.linalg.norm(self.data.geom_xpos[hand_geom] - self.data.geom_xpos[target_geom])
                    - self.model.geom_rbound[hand_geom]
                    - self.model.geom_rbound[target_geom]
                )
                if sphere_gap > distmax:
                    continue
                distance = mujoco.mj_geomDistance(
                    self.model,
                    self.data,
                    int(hand_geom),
                    int(target_geom),
                    distmax,
                    None,
                )
                minimum = min(minimum, float(distance))
        return minimum

    def update(self, retreat_m: float = 0.03) -> bool:
        """Restore pending masks once bounding spheres have separated."""
        if self.pending is None or self.clearance(*self.pending) < retreat_m:
            return False
        self._restore_masks()
        hand, name = self.pending
        self.events.append({"time": float(self.data.time), "action": "contacts_restored", "hand": hand, "object": name})
        self.pending = None
        return True

    def _restore_masks(self) -> None:
        for geom, (contype, affinity) in self.saved_masks.items():
            self.model.geom_contype[geom] = contype
            self.model.geom_conaffinity[geom] = affinity
        self.saved_masks.clear()

    def reset(self) -> None:
        """Clear all injected welds and restore every modified collision mask."""
        for eq in self.equalities.values():
            self.data.eq_active[eq] = 0
        self._restore_masks()
        self.active = self.pending = None
