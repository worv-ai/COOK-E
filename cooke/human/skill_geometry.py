from __future__ import annotations

from dataclasses import dataclass, field
import math
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human import scripted_human as sh

PREFIX = sh.PREFIX

RACK_SIDE_REACH_M = 0.44
RACK_SIDE_DEPTH_M = 0.04
LEVER_BEYOND_M = 0.20

LEVER_HOME_SIDE_M = 0.04
HANDOVER_GRIP_S = 0.8
SAUCES = ("ketchup", "mustard", "hot_sauce")


def by_hand_from_labels(targets: dict) -> dict:
    """Group labeled hand goals; preserve structured motion constraints."""
    out: dict = {}
    for label, value in targets.items():
        if value is None:
            continue
        hand, _, axis = label.partition("_")
        out.setdefault("l" if hand == "left" else "r", {})[axis] = (
            float(value) if axis in ("x", "y", "z", "gripper") else value
        )
    return out


def rotation_about(axis, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    return Rotation.from_rotvec(axis / max(np.linalg.norm(axis), 1e-9) * float(angle_rad)).as_matrix()


@dataclass
class SkillScene:
    """What the skills read from v7: the items by kind (the state engine's naming) and the places."""

    model: object
    data: object
    items: dict
    plate: str = "plate"
    board: str = "cutting_board"
    toaster: str | None = None
    fixtures: object = None
    handover_xy: tuple = (0.58, 0.10)
    _boxes: dict = field(default_factory=dict)
    engine: object = None
    _offers: dict = field(default_factory=dict)

    @classmethod
    def from_engine(cls, model, data, engine, fixtures=None, **kw) -> "SkillScene":
        items = {
            it["name"]: dict(
                kind=it["kind"],
                ingredient=it["ingredient"],
                colour=it.get("colour"),
                cut_of=it.get("cut_of"),
                movable=it.get("movable", False),
            )
            for it in engine.items
        }
        if "toaster" not in kw:
            toasters = {c["name"] for c in getattr(engine, "containers", {}).get("toaster", [])}
            person = data.xpos[model.body("base").id][:2] if toasters else None
            kw["toaster"] = min(
                toasters,
                key=lambda name: (float(np.linalg.norm(data.xpos[model.body(PREFIX + name).id][:2] - person)), name),
                default=None,
            )
        plate = getattr(engine, "serving_plate", None)
        kw.setdefault("plate", plate["name"] if isinstance(plate, dict) else (plate or "plate"))
        return cls(model, data, items, fixtures=fixtures, engine=engine, **kw)

    def in_play(self, name: str) -> bool:
        """False for a parked body (cut_effect: an uncut whole's slices, or a whole after it was cut) or one with no
        geometry at all (nothing to plan on)."""
        return bool(self.model.body_gravcomp[self.body(name)] < 0.5) and bool(self.geoms(name))

    def body(self, name: str | None) -> int:
        if name is None:
            return -1
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_XBODY, PREFIX + name)

    def of(self, ingredient: str) -> list[str]:
        return [n for n, it in self.items.items() if it["ingredient"] == ingredient]

    def breads(self, colour: str | None = None) -> list[str]:
        return [
            n for n, it in self.items.items() if it["kind"] == "bread" and (colour is None or it["colour"] == colour)
        ]

    def geoms(self, name: str) -> list[int]:
        if name not in self._boxes:
            root = self.body(name)
            tree = set(sh._subtree(self.model, root).tolist())
            mine = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in tree]
            colliding = [g for g in mine if self.model.geom_contype[g] or self.model.geom_conaffinity[g]]
            if not colliding:
                return mine
            self._boxes[name] = colliding
        return self._boxes[name]

    def box(self, name: str):
        from cooke.kitchen.props import geom_points

        geoms = self.geoms(name)
        cream = getattr(getattr(self.fixtures, "spread", None), "cream", None)
        if cream is not None:
            target = next((b for b in cream.targets if b["name"] == PREFIX + name), None)
            if target is not None:
                enabled = cream.collision_enabled[target["mask_slice"]]
                geoms = list(set(geoms) | {g for g, active in zip(target["geoms"], enabled) if active})
        p = geom_points(self.model, self.data, geoms)
        if p.size == 0:
            nan = np.full(3, np.nan)
            return nan, nan
        return p.min(0), p.max(0)

    def centre(self, name: str) -> np.ndarray:
        lo, hi = self.box(name)
        return (lo + hi) / 2

    def top(self, name: str) -> float:
        return float(self.box(name)[1][2])

    def inside_xy(self, name: str, container: str, margin: float = 0.0) -> bool:
        c = self.centre(name)
        lo, hi = self.box(container)
        return bool(lo[0] - margin < c[0] < hi[0] + margin and lo[1] - margin < c[1] < hi[1] + margin)

    def finger_touch(self, name: str) -> bool:
        """A robot jaw touches the item (kitchen_robots.finger_owner)."""
        from cooke.robot.kitchen_robots import finger_owner

        mine = set(self.geoms(name))
        m, d = self.model, self.data
        for i in range(int(d.ncon)):
            g1, g2 = int(d.contact.geom1[i]), int(d.contact.geom2[i])
            for a, b in ((g1, g2), (g2, g1)):
                if a in mine and finger_owner((m.body(int(m.geom_bodyid[b])).name or "").lower()) is not None:
                    return True
        return False


def handover_pose(scene: SkillScene, item: str) -> bool:
    """An exposed, upright item held still in the shared hand-over area (world metres).

    A passing carry, a low placement and an inverted sauce pour are not offers.
    The jaw stays closed until the human has grasped the exposed part.
    """
    if not scene.in_play(item) or not scene.finger_touch(item):
        return False
    c = scene.centre(item)
    lo, _ = scene.box(item)
    if np.linalg.norm(c[:2] - scene.handover_xy) > 0.065:
        return False
    if not scene.top(scene.plate) + 0.10 < lo[2] < scene.top(scene.plate) + 0.32:
        return False
    if scene.items[item]["kind"] == "sauce" and tilt_deg(scene, item) > 25:
        return False
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_XBODY, scene.body(item), velocity, 0)
    return bool(np.linalg.norm(velocity[3:]) < 0.025 and np.linalg.norm(velocity[:3]) < 0.25)


def update_offers(scene: SkillScene) -> None:
    """Require a continuous 0.8 s hold-out, sampled on simulation ticks, before offering a take."""
    now = float(scene.data.time)
    state = getattr(scene.engine, "state", None) or {}
    candidates = (
        {n for n, who in state["holders"].items() if who and who[0] == "robot"}
        if "holders" in state
        else set(scene.items)
    )
    for item in set(scene._offers) | (candidates & scene.items.keys()):
        spec = scene.items[item]
        if item not in candidates or spec["kind"] in ("tool", "support") or not handover_pose(scene, item):
            scene._offers.pop(item, None)
            continue
        c = scene.centre(item)
        since, anchor, last = scene._offers.get(item, (now, c, now))
        if now < last or now - last > 0.05 or np.linalg.norm(c - anchor) > 0.015:
            since, anchor = now, c
        scene._offers[item] = (since, anchor, now)


def robot_offers(scene: SkillScene, item: str) -> bool:
    offer = scene._offers.get(item)
    now = float(scene.data.time)
    return bool(
        offer and 0 <= now - offer[2] <= 0.05 and now - offer[0] >= HANDOVER_GRIP_S and handover_pose(scene, item)
    )


def top_plate_item(scene: SkillScene) -> str | None:
    """The top food on the serving plate, using the engine's contact/placement order, including loose pieces."""
    engine = scene.engine
    if engine is None:
        return None
    state = engine.state or engine.observe()
    food = [
        i
        for i, it in enumerate(engine.items)
        if state["where"].get(it["name"]) == "serving_plate"
        and it["kind"] in ("bread", "cheese", "filling")
        and scene.in_play(it["name"])
    ]
    if not food:
        return None
    rot = scene.data.xmat[engine.item_bodies].reshape(-1, 3, 3)
    pos = scene.data.xpos[engine.item_bodies] + np.einsum("nij,nj->ni", rot, engine.item_centres)
    ordered = sorted(food, key=lambda i: pos[i][2])
    item = engine.items[ordered[-1]]["name"]
    lo, hi = scene.box(item)
    for other in scene.items:
        if other == item or not scene.in_play(other):
            continue
        olo, ohi = scene.box(other)
        if np.all(np.minimum(hi[:2], ohi[:2]) - np.maximum(lo[:2], olo[:2]) > 0.005) and olo[2] >= hi[2] - 0.003:
            return None
    return item if not scene.finger_touch(item) else None


def toaster_slots(scene: SkillScene, half: str | None = None) -> list[dict]:
    """The toaster's slots: ``centre`` (world, of the floor geom), ``axis`` (its long horizontal axis) and ``floor``
    (the world height a slice stands on); with ``half``, only that half's slots (a dual-control toaster)."""
    m, d = scene.model, scene.data
    root = scene.body(scene.toaster)
    if root < 0:
        return []
    tree = set(sh._subtree(m, root).tolist())
    out = []
    slides = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE}
    carriages = tree & slides
    floors = [g for g in range(m.ngeom) if m.geom_bodyid[g] in carriages and (m.geom(g).name or "").endswith("_plate")]
    if not floors:
        floors = [g for g in range(m.ngeom) if m.geom_bodyid[g] in tree and "slotfloor" in (m.geom(g).name or "")]
    for g in floors:
        R = d.geom_xmat[g].reshape(3, 3)
        size = m.geom_size[g]
        axis = R[:, int(np.argmax(size * np.linalg.norm(R[:2], axis=0)))]
        out.append(dict(centre=d.geom_xpos[g].copy(), axis=axis[:2] / max(np.linalg.norm(axis[:2]), 1e-9),
                        floor=float(d.geom_xpos[g][2] + np.abs(R[2]) @ size), support_geom=m.geom(g).name))  # fmt: skip
    if half is not None:
        out = [s for s in out if half_of(scene, s["centre"]) == half]
    return out


def _lever_handle(scene: SkillScene, j: int) -> np.ndarray:
    """World top-centre of lever joint ``j``'s handle: its collision parts outside the housing's footprint."""
    from cooke.kitchen.props import geom_points

    m, d = scene.model, scene.data
    root = scene.body(scene.toaster)
    tree = set(sh._subtree(m, m.jnt_bodyid[j]).tolist())
    levers = {int(m.jnt_bodyid[k]) for k in range(m.njnt) if m.body_rootid[m.jnt_bodyid[k]] == root}
    housing = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and m.geom_bodyid[g] not in levers
               and (m.geom_contype[g] or m.geom_conaffinity[g])]  # fmt: skip
    hp = geom_points(m, d, housing)
    hlo, hhi = hp.min(0), hp.max(0)
    parts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in tree and (m.geom_contype[g] or m.geom_conaffinity[g]):
            p = geom_points(m, d, [g])
            c = (p.min(0) + p.max(0)) / 2
            if not (hlo[0] <= c[0] <= hhi[0] and hlo[1] <= c[1] <= hhi[1]):
                parts.append(p)
    if not parts:
        parts = [geom_points(m, d, [g for g in range(m.ngeom) if m.geom_bodyid[g] in tree])]
    p = np.concatenate(parts)
    lo, hi = p.min(0), p.max(0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])


def lever(scene: SkillScene):
    """(joint id, world top-centre of the lever handle) of the person's toaster lever: the vertical slide with the
    shortest travel whose handle is nearest to him (a dual-control toaster has one lever per half, at its own end; the
    lever bodies' origins both sit near the housing's middle, so the handles are compared, not the bodies)."""
    m, d = scene.model, scene.data
    root = scene.body(scene.toaster)
    person = d.xpos[m.body("base").id][:2]
    best = None
    for j in range(m.njnt):
        b = m.jnt_bodyid[j]
        if m.body_rootid[b] != root or b == root or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE:
            continue
        if abs(d.xaxis[j][2]) < 0.9 or _has_plate(m, b):
            continue
        travel = float(m.jnt_range[j][1] - m.jnt_range[j][0])
        handle = _lever_handle(scene, j)
        key = (round(travel, 3), float(np.linalg.norm(handle[:2] - person)))
        if best is None or key < best[1]:
            best = (j, key, handle)
    if best is None:
        return None, None
    return best[0], best[2]


def _has_plate(m, body: int) -> bool:
    return any((m.geom(g).name or "").endswith("_plate") for g in range(m.ngeom) if m.geom_bodyid[g] == body)


def toaster_fixture(scene: SkillScene):
    """The fixture rule (fixture_functions._RoboDojoToaster) of the scene's toaster, or None."""
    if scene.toaster is None:
        return None
    for f in getattr(scene.fixtures, "fixtures", None) or []:
        if f.name == scene.toaster or f.name.endswith(scene.toaster):
            return f
    return None


def half_of(scene: SkillScene, point) -> str | None:
    """The tag (a, b, ...) of the dual-control toaster's half whose slots hold world ``point``; None for a toaster with
    one lever or a point outside every half."""
    f = toaster_fixture(scene)
    groups = getattr(f, "groups", None) or []
    if len(groups) < 2:
        return None
    root = scene.body(scene.toaster)
    d = scene.data
    local = (np.asarray(point, float) - d.xpos[root]) @ d.xmat[root].reshape(3, 3)
    for g in groups:
        if g.box is not None and np.all(local[:2] >= g.box[0][:2]) and np.all(local[:2] <= g.box[1][:2]):
            return g.tag
    return None


def person_half(scene: SkillScene) -> str | None:
    """The tag of the half the person's lever drives (the human-side slots belong to the human
    lever, the robot-side ones to the robot lever); None for a toaster with one lever."""
    f = toaster_fixture(scene)
    groups = getattr(f, "groups", None) or []
    if len(groups) < 2:
        return None
    j, _ = lever(scene)
    return next((g.tag for g in groups if g.lever is not None and g.lever[0] == j), None)


def heater_key(scene: SkillScene, info: dict | None = None) -> str | None:
    """A physical toaster and its independently controlled group, matching State Engine keys."""
    if scene.toaster is None:
        return None
    half = info["half"] if info is not None and "half" in info else person_half(scene)
    label = next(c["label"].split("/")[0] for c in scene.engine.containers["toaster"] if c["name"] == scene.toaster)
    return label + ("/" + half if half is not None else "")


def in_toaster(scene: SkillScene, name: str, half: str | None = None) -> bool:
    """``name`` stands in a toaster slot (of half ``half`` when given)."""
    from cooke.kitchen.effects.toast import toaster_contains

    c = scene.centre(name)
    fixture = toaster_fixture(scene)
    if fixture is not None and hasattr(fixture, "box"):
        if not toaster_contains(fixture, scene.data, c, half=half):
            return False
    else:
        lo, hi = scene.box(scene.toaster)
        if not lo[2] - 0.01 <= c[2] <= hi[2] + 0.01:
            return False
    return any(np.linalg.norm(c[:2] - s["centre"][:2]) < 0.03 for s in toaster_slots(scene, half))


def rack_side_goal(home, current, item_lateral: float, side: str):
    """The stances (x, y, yaw, height in H), in order of preference, from which the H+R model person takes a rack
    slice for the FAR toaster slot when he comes back from the toaster's side; None to keep the planned step.

    The far slot is at the edge of the arm's reach: the low insertion pose is reachable only when the hand took the
    slice reaching across the body (the hand turned ~43 deg toward the rack), which the H / H-H reference person does
    by accident: his full step to the rack fails the path check at its end and the half step leaves him 0.44 m to the
    working hand's side of the slice (solo seed 205: stance x -0.133, slice x 0.307). The model person's base stands
    6 mm nearer the worktop there (0.659 against 0.665), so the same plan keeps its depth, the whole step passes and
    he takes the slice from straight in front (x 0.30): no upright insertion pose is reachable ('no reachable upright
    insertion pose', 8 of 20 paid H+R runs, +8 s) -- or, after a lever press (depth 0.650), the gait's
    lifted thigh comes 3.9 mm from the worktop (margin 5 mm), no step is made at all, and the retaken slice fails at
    'down into the slot' (6 of 20 runs). So he walks only as far as the reference's stance, on purpose. The depths:
    RACK_SIDE_DEPTH_M in front of home first, then half of it and the home depth (the reach's own search goes on)."""
    home, current = np.asarray(home, float), np.asarray(current, float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    outward = 1.0 if side == "l" else -1.0
    lateral = float(item_lateral) + outward * RACK_SIDE_REACH_M
    beyond = (float((current[:2] - home[:2]) @ left) - lateral) * outward
    if beyond <= 0.03:
        return None
    return [
        np.r_[home[:2] + lateral * left + depth * fwd, home[2], current[3]]
        for depth in (RACK_SIDE_DEPTH_M, RACK_SIDE_DEPTH_M / 2, 0.0)
    ]


def lever_side_goal(home, current, handle):
    """The stance (a one-item list, as _goal_stance_frames takes them) from which the H+R model person presses the
    toaster lever when he stands more than LEVER_BEYOND_M beyond it, or None to press from where he stands.

    ``handle``: the lever handle in H. After loading the far slot with his left hand he stood 0.335 m beyond the lever
    (stance x -0.74, lever x -0.405): 12 presses in 4 jobs reached the lever and did not latch
    it (65 s; a free probe: 3 of 3 presses from there fail the same way). From the reference person's
    stance (x -0.365, 0.04 m on the home side of the lever) and from 0.16 m beyond it (x -0.564) the press latches."""
    home, current, handle = np.asarray(home, float), np.asarray(current, float), np.asarray(handle, float)
    left = np.array([-math.sin(home[2]), math.cos(home[2])])
    lever = float((handle[:2] - home[:2]) @ left)
    away = 1.0 if lever >= 0 else -1.0
    if (float((current[:2] - home[:2]) @ left) - lever) * away <= LEVER_BEYOND_M:
        return None
    return [np.r_[home[:2] + (lever - away * LEVER_HOME_SIDE_M) * left, home[2], current[3]]]


def far_slot(scene: SkillScene, slot: dict) -> bool:
    """Another slot of the person's half is nearer to him than ``slot``."""
    person = scene.data.xpos[scene.model.body("base").id][:2]
    reach = float(np.linalg.norm(np.asarray(slot["centre"][:2]) - person))
    return any(
        float(np.linalg.norm(np.asarray(s["centre"][:2]) - person)) < reach - 0.01
        for s in toaster_slots(scene, person_half(scene))
    )


def free_slot(scene: SkillScene):
    """The empty slot of the person's half nearest to him (any slot on a one-lever toaster)."""
    taken = [scene.centre(n) for n in scene.breads() if in_toaster(scene, n)]
    person = scene.data.xpos[scene.model.body("base").id][:2]
    last = getattr(scene, "last_slot_xy", None)

    def order(s):
        return (
            0 if last is not None and np.linalg.norm(s["centre"][:2] - last) < 0.01 else 1,
            float(np.linalg.norm(s["centre"][:2] - person)),
        )

    for s in sorted(toaster_slots(scene, person_half(scene)), key=order):
        from cooke.tasks.sandwich.state import slot_resource

        if slot_resource(s) in getattr(scene, "reserved_slots", set()):
            continue
        if not any(np.linalg.norm(c[:2] - s["centre"][:2]) < 0.03 for c in taken):
            return s
    return None


def toasting(scene: SkillScene, half: str | None = None) -> bool:
    """The scene's toaster (or, with ``half``, that half of a dual-control toaster) toasting (any half without)."""
    f = toaster_fixture(scene)
    if f is not None:
        groups = getattr(f, "groups", None)
        if groups:
            return any(getattr(g, "toasting", False) for g in groups if half is None or g.tag == half)
        return bool(getattr(f, "toasting", False))
    return False


def toaster_popping(scene: SkillScene, half: str | None = None) -> bool:
    """Heating complete does not mean the lift has finished its return stroke."""
    f = toaster_fixture(scene)
    if f is None:
        return False
    groups = getattr(f, "groups", None)
    if groups:
        return any(getattr(g, "popping", None) is not None for g in groups if half is None or g.tag == half)
    return getattr(f, "popping", None) is not None


def standing(scene: SkillScene, name: str) -> bool:
    lo, hi = scene.box(name)
    return (hi[2] - lo[2]) > 0.06


def in_rack(scene: SkillScene, name: str) -> bool:
    """A standing slice in the State Engine's observed bread-shelf region."""
    state = getattr(scene.engine, "state", None) or {}
    return state.get("where", {}).get(name) == "bread_shelf" and standing(scene, name)


def bottom_bread(scene: SkillScene, where: str | None = None) -> str | None:
    """Read the State Engine's supported bottom on the chosen surface."""
    return scene.engine.assembly(where)["bottom"]


def stack(scene: SkillScene, bread: str) -> list[str]:
    """Read supported food from the State Engine for motion planning."""
    return [name for name in scene.engine.supported_items(bread) if name != bread]


def stack_top(scene: SkillScene, bread: str) -> float:
    held = (scene.engine.state or {}).get("holders", {}) if scene.engine is not None else {}
    return max([scene.top(bread)] + [scene.top(n) for n in stack(scene, bread) if not held.get(n)])


CARRY_CLEAR_M = 0.03
BOTTLE_APPROACH_M = 0.10
LANE_GAP_M = 0.03
EXTRA_OBSTACLES = ("bread_shelf",)


def _obstacles(scene: SkillScene, item: str, bottom: str) -> list[str]:
    """Bodies a carried ``item`` must not touch: every other item in play (minus the sandwich) and the rack."""
    skip = {item, bottom, scene.plate, *stack(scene, bottom)}
    names = [n for n in scene.items if n not in skip and scene.in_play(n)]
    return names + [n for n in EXTRA_OBSTACLES if scene.body(n) >= 0]


def carry_path(scene: SkillScene, item: str, bottom: str, half_x: float) -> dict:
    """Waypoints (world xy) and the bottle-bottom height for carrying ``item`` from its spot to the bread and back:
    up out of the row clear of the neighbours, toward the person into a lane in front of whatever stands between the
    row and the serving plate, across, then forward over the bread; back the same way (the straight carry swept
    through the bread rack)."""
    home, bread = scene.centre(item), scene.centre(bottom)
    y_lo, y_hi = sorted((float(home[1]), float(bread[1])))
    tops, fronts = [float(scene.box(item)[1][2])], []
    for n in _obstacles(scene, item, bottom):
        lo, hi = scene.box(n)
        near = float(np.linalg.norm(((lo + hi) / 2)[:2] - home[:2])) < 0.20
        between = hi[1] > y_lo and lo[1] < y_hi and hi[0] > home[0] - 0.12 and lo[0] < home[0] + 0.12
        if near or between:
            tops.append(float(hi[2]))
        if between:
            fronts.append(float(lo[0]))
    lane_x = min([float(home[0]) - 0.08] + [f - half_x - LANE_GAP_M for f in fronts])
    bottom_z = max(tops) + CARRY_CLEAR_M
    return dict(bottom_z=bottom_z, out=[(lane_x, home[1]), (lane_x, bread[1])],
                back=[(bread[0], bread[1]), (lane_x, bread[1]), (lane_x, home[1]), (home[0], home[1])])  # fmt: skip


def _z_axis(scene: SkillScene, name: str) -> np.ndarray:
    return scene.data.xmat[scene.body(name)].reshape(3, 3)[:, 2].copy()


def bystanders(scene: SkillScene, item: str, bottom: str) -> dict:
    """What must stay put while ``item`` is used: the other bottles, the rack's slices, the sandwich (each body's
    centre and up axis at the skill's start)."""
    names = [n for n in _obstacles(scene, item, bottom) if n not in EXTRA_OBSTACLES]
    names = [n for n in names if scene.items[n]["ingredient"] in SAUCES or scene.items[n]["kind"] == "bread"]
    names += [bottom, *stack(scene, bottom)]
    return {n: (scene.centre(n), _z_axis(scene, n)) for n in names}


BYSTANDER_MOVE_M, BYSTANDER_TILT_DEG = 0.02, 15.0


def knocked(scene: SkillScene, before: dict) -> list[str]:
    """The bystanders that moved more than 2 cm or tipped more than 15 deg since ``before`` (bystanders())."""
    out = []
    for n, (c0, z0) in before.items():
        moved = float(np.linalg.norm(scene.centre(n) - c0))
        tipped = math.degrees(math.acos(float(np.clip(_z_axis(scene, n) @ z0, -1.0, 1.0))))
        if moved > BYSTANDER_MOVE_M or tipped > BYSTANDER_TILT_DEG:
            out.append(n)
    return out


def all_bystanders(scene: SkillScene, item: str) -> dict:
    """Every other live prop, including bowl roots absent from the food catalogue.

    Body origins (world metres) and body up axes avoid AABB centre changes when
    an asymmetric object merely rotates. Sampled throughout the skill.
    """
    names = set(scene.items)
    for j in range(scene.model.njnt):
        if scene.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            name = scene.model.body(int(scene.model.jnt_bodyid[j])).name or ""
            if name.startswith(PREFIX):
                names.add(name[len(PREFIX) :])
    return {
        n: (scene.data.xpos[scene.body(n)].copy(), _z_axis(scene, n))
        for n in sorted(names)
        if n != item and scene.body(n) >= 0 and scene.in_play(n)
    }


def track_bystanders(scene: SkillScene, before: dict, track: dict) -> None:
    """Latch uncommanded 2 cm / 15 degree motion, not a peer's carried item.

    Rebase while the peer actually holds it, not merely when assigned a task.
    After release the last held pose is the reference, so a subsequent fall is
    still detected. Earlier disturbances remain latched and are never erased.
    """
    peer_held = {name for peer in getattr(scene, "schedule_peers", ()) for name in peer.human.attached}
    carried = set(track.get("peer_carried_items", []))
    hits = set(track.get("knocked", []))
    moved_max = track.get("bystander_max_move_m", 0.0)
    tilt_max = track.get("bystander_max_tilt_deg", 0.0)
    for name, (point, up_axis) in before.items():
        if name in peer_held:
            before[name] = (scene.data.xpos[scene.body(name)].copy(), _z_axis(scene, name))
            carried.add(name)
            continue
        moved = float(np.linalg.norm(scene.data.xpos[scene.body(name)] - point))
        tilt = math.degrees(math.acos(float(np.clip(_z_axis(scene, name) @ up_axis, -1, 1))))
        moved_max, tilt_max = max(moved_max, moved), max(tilt_max, tilt)
        if moved > BYSTANDER_MOVE_M or tilt > BYSTANDER_TILT_DEG:
            hits.add(name)
    track.update(
        knocked=sorted(hits),
        peer_carried_items=sorted(carried),
        bystander_max_move_m=moved_max,
        bystander_max_tilt_deg=tilt_max,
    )


def bottle_bystanders(scene: SkillScene) -> dict:
    """The sauce bottles in play (centre and up axis now): a bread skill must leave them standing where they are
    (reaching into the rack, the open hand tipped the ketchup over beside it)."""
    names = [n for n, it in scene.items.items() if it["ingredient"] in SAUCES and scene.in_play(n)]
    return {n: (scene.centre(n), _z_axis(scene, n)) for n in names}


HOVER_OVER_BOTTLES_M = 0.05


def knife_parts(scene: SkillScene, knife: str):
    """(handle centre, blade centre, long axis) of a knife from its collision geoms (thin ones: the blade)."""
    m, d = scene.model, scene.data
    from cooke.kitchen.props import geom_points

    rows = []
    for g in scene.geoms(knife):
        p = geom_points(m, d, [g])
        ext = p.max(0) - p.min(0)
        rows.append((g, (p.max(0) + p.min(0)) / 2, float(np.sort(ext)[0]), float(np.sort(ext)[1])))
    pts = geom_points(m, d, scene.geoms(knife))
    centred = pts - pts.mean(0)
    axis = np.linalg.svd(centred[:, :2], full_matrices=False)[2][0]
    axis = np.array([axis[0], axis[1], 0.0])
    thick = max(r[2] for r in rows)
    blade = [r for r in rows if r[2] <= 0.5 * thick] or rows
    handle = [r for r in rows if r[2] > 0.5 * thick] or rows
    blade_c = np.mean([r[1] for r in blade], axis=0)
    handle_c = np.mean([r[1] for r in handle], axis=0)
    if len(blade) == len(rows):
        proj = centred[:, :2] @ axis[:2]
        ends = [pts[proj > np.percentile(proj, 70)], pts[proj < np.percentile(proj, 30)]]
        heights = [e[:, 2].max() - e[:, 2].min() for e in ends]
        handle_c, blade_c = (
            (ends[0].mean(0), ends[1].mean(0)) if heights[0] > heights[1] else (ends[1].mean(0), ends[0].mean(0))
        )
    return handle_c, blade_c, axis


def blade_geoms(scene: SkillScene, knife: str) -> list[int]:
    """The knife's blade hulls: cut_effect's (``geom_blade``) when the effect runs, else the thin ones."""
    cut = getattr(scene.fixtures, "cut", None) if scene.fixtures is not None else None
    marked = getattr(cut, "geom_blade", None)
    if marked is not None:
        mine = [g for g in scene.geoms(knife) if marked[g] >= 0]
        if mine:
            return mine
    from cooke.kitchen.props import geom_points

    thick = {
        g: float(np.sort(np.ptp(geom_points(scene.model, scene.data, [g]), axis=0))[0]) for g in scene.geoms(knife)
    }
    top = max(thick.values())
    return [g for g, t in thick.items() if t <= 0.5 * top] or list(thick)


def tilt_deg(scene: SkillScene, item: str) -> float:
    R = scene.data.xmat[scene.body(item)].reshape(3, 3)
    return math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))
