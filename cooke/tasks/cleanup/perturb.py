"""The free perturbing robot of the Kitchen Cleanup H-R runner (``cleanup_collab.py --robot-model perturb``).

Why: person-side handling failures show up with a model robot, because only a real
robot model leaves the table in odd states; the free stand-in carries one bottle and does nothing else. This robot
reproduces, for free and seeded, the situations a model robot (Argon) made in H-R runs:

- ``handover``: an object held out to the person in an odd pose (the broom with its bristles level or up,
  358 s; a bottle lying, 224 s; the towel, a bowl, a tool), re-posed while he reaches,
  or held on the robot's side out of his reach (the broom 150 s);
- ``misplace``: an object put in the wrong place (the spoon on the dish tray; a bottle in the bin, the
  turkey bowl in the sauce basket; the spatula in the bin);
- ``knock``: a bottle knocked over, a bowl's leftovers spilled on the table (the turkey
  slices 28 cm from their bowl);
- ``move_tool``: the person's broom, towel or dustpan set down elsewhere, on a crumb zone or past his reach
  (the spatula 0.86 m from him; the towel on the board);
- ``park_arm``: an arm kept over a crumb zone, a container or the thing he works on for 20-80 s;
- ``edge``: a small object pushed to the table's edge (sometimes half over it).

Each disturbance is first tried **through the arms** (the same move_eef path as a model's calls: grasp, lift, carry,
hold or set down, with the planner's refusals and the execution guard); where the arms cannot make the situation (no
grasp within the IK's reach, a refused carry, a knock the contact guard stops) it is applied as an explicit **scene
edit** (a free object's pose rewritten between two physics steps, as cleanup_sweep_diag.py's ``--pose`` does), kept
plausible (only what the paid robot actually did) and logged as such. Every disturbance is logged with its time, kind,
object, how it was made, the pose it ended in and what became of it (``events``; the runner writes
``perturbations.json`` and an episode.json block). Nothing the person holds or is working on is touched.

Seeds vary which disturbances happen, when, and to which objects (:func:`make_plan`); ``--perturb-plan`` fixes a list
for a reproduction. The robot never gives up: after its plan it holds still (all-null turns), so the person's episode
runs to its own end.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.robot import eef_interface as ex
from cooke.robot import model_robot_eef as me
from cooke.runtime import talk_channel
from cooke.kitchen.effects.cleanup import WORKTOP_Z, _inner
from cooke.robot.kitchen_robots import arm_base_xy

from . import rules as cr
from cooke.kitchen.props import geom_points

PREFIX = "prop_"
KINDS = ("handover", "misplace", "knock", "move_tool", "park_arm", "edge", "sweep", "wipe")
WEIGHTS = dict(handover=3.0, misplace=2.0, knock=2.0, move_tool=2.0, park_arm=1.5, edge=1.0)
WORK_KINDS = ("sweep", "wipe")
WORK_POSTPONES = 40
WORK_PAN = "dustpan_r"
STROKE_BACKS = (0.035, 0.025, 0.045)
STROKE_IN = 0.06
STROKE_TURN_DEG = 35.0
STROKE_ROUNDS = 3
RUB_STROKE_M, RUB_SIDE_M, RUB_STROKES = 0.04, 0.025, 10
PLAN_COUNT = (5, 9)
PLAN_WINDOW_S = (8.0, 420.0)
POSTPONE_S, POSTPONES = 15.0, 4
REHOME_S, REHOME_M = 5.0, 0.03
YIELD = False
YIELD_AFTER_S = 2.5
YIELD_PAUSE_S = 20.0
YIELD_BACK_M = 0.15
YIELD_UP_M = 0.40
YIELD_BACK_OF_BASE_M = 0.10
MOVE_REQUEST = re.compile(r"move (your|the) arm|move it|in my way|out of (my|the) way|clear the", re.IGNORECASE)
YIELD_LINE = "Sorry, I'm moving my arm out of your way."
WRONG_PLACES = {"utensil": ["dish_tray"], "sauce_bottle": ["dustbin"], "bowl": ["sauce_bin"],
                "kitchen_tool": ["dustbin", "utensil_cup"]}  # fmt: skip
KNOCKABLE = {"sauce_bottle": "tip", "bowl": "spill"}
EDGE_CLASSES = ("utensil", "kitchen_tool", "bread", "sauce_bottle", "bowl")
PERSON_TOOLS = ("hand_brush", "dish_towel", "dustpan")
TOOL_GRABS = dict(hand_brush=(0.0, 0.02, -0.05), dustpan=(0.05, 0.0, 0.018), dish_towel=(0.0, 0.0, 0.008))
HOVER = 0.06
FINGER_CLEAR = 0.0025
LIFT = 0.12
CARRY_Z = 0.22
SIDE_BACK, SIDE_FRACS = 0.10, (0.55, 0.45, 0.65)
RETRIES = 2
ARRIVED_M = 0.02
OPEN, EMPTY = 0.9, 0.04
HOLD_TIMEOUT_S = (25.0, 90.0)
PARK_S = (20.0, 80.0)
KNOCK_SHOVE = 0.06
FAR_X = (0.80, 0.97)
FAR_MARGIN_M = 0.05
EDGE_IN, EDGE_HALF = 0.03, 0.01
COLLISION_GROUPS = np.array([1, 0, 0, 1, 0, 0], np.uint8)


@dataclass
class Move:
    """One move_eef: the tcp of ``side`` to world (``pos``, ``rot``), the jaw to ``jaw`` (None: as it is)."""

    side: str
    pos: np.ndarray | None
    rot: np.ndarray | None
    jaw: float | None = None
    note: str = ""


@dataclass
class Hold:
    note: str = "holding"


@dataclass
class Edit:
    """A scene edit applied at once (between two physics steps): ``fn() -> description``."""

    fn: object
    note: str = ""


@dataclass
class Result:
    accepted: bool
    why: str = ""
    arrived: bool | None = None
    off_m: float | None = None


@dataclass
class Disturbance:
    kind: str
    obj: str | None
    at_s: float
    params: dict = field(default_factory=dict)
    postponed: int = 0


def make_plan(seed: int, spec: dict, present: set, count: tuple = PLAN_COUNT) -> list[Disturbance]:
    """The seed's disturbances: kinds by WEIGHTS, each with its object and parameters, sorted by start time. Objects
    are not disturbed twice (an arm may be parked any number of times)."""
    rng = np.random.default_rng(int(seed))
    n = int(rng.integers(*count))
    kinds = [k for k in KINDS if k in WEIGHTS]
    p = np.array([WEIGHTS[k] for k in kinds], float)
    p /= p.sum()
    times = np.sort(rng.uniform(*PLAN_WINDOW_S, size=n))
    used, out = set(), []
    classes = {o: cfg["class"] for o, cfg in spec["objects"].items() if o in present}
    tools = [t for t in PERSON_TOOLS if t in present]
    for t in times:
        kind = str(rng.choice(kinds, p=p))
        d = _draw(rng, kind, classes, tools, used, spec)
        if d is None:
            continue
        d.at_s = float(round(t, 1))
        out.append(d)
    return out


def _pick(rng, options, used):
    free = [o for o in options if o not in used]
    return str(rng.choice(free)) if free else None


def _draw(rng, kind, classes, tools, used, spec) -> Disturbance | None:
    if kind == "handover":
        if rng.random() < 0.5 and tools:
            obj = _pick(rng, tools, used)
        else:
            obj = _pick(rng, [o for o, c in classes.items() if c in ("sauce_bottle", "bowl", "kitchen_tool",
                                                                       "utensil", "bread")], used)  # fmt: skip
        if obj is None:
            return None
        used.add(obj)
        poses = dict(hand_brush=["level", "up", "down"], dustpan=["level", "tipped"], dish_towel=["level", "flipped"],
                     sauce_bottle=["lying", "upright", "lying"], bowl=["level", "tipped"], kitchen_tool=["level", "up"],
                     utensil=["level", "up"], bread=["level", "edge"])  # fmt: skip
        key = obj if obj in poses else classes.get(obj, "level")
        return Disturbance(kind, obj, 0.0, dict(pose=str(rng.choice(poses.get(key, ["level"]))),
                                                where="own_side" if rng.random() < 0.25 else "his_side",
                                                hold_s=float(round(rng.uniform(*HOLD_TIMEOUT_S))),
                                                reposes=int(rng.integers(0, 3))))  # fmt: skip
    if kind == "misplace":
        options = [o for o, c in classes.items() if c in WRONG_PLACES]
        obj = _pick(rng, options, used)
        if obj is None:
            return None
        used.add(obj)
        places = [p for p in WRONG_PLACES[classes[obj]] if p in spec["places"]]
        if not places:
            return None
        return Disturbance(kind, obj, 0.0, dict(place=str(rng.choice(places))))
    if kind == "knock":
        obj = _pick(rng, [o for o, c in classes.items() if c in KNOCKABLE], used)
        if obj is None:
            return None
        used.add(obj)
        return Disturbance(kind, obj, 0.0, dict(how=KNOCKABLE[classes[obj]], heading=float(rng.uniform(-180, 180)),
                                                shift=float(rng.uniform(0.04, 0.14)),
                                                pieces=int(rng.integers(1, 4))))  # fmt: skip
    if kind == "move_tool":
        obj = _pick(rng, tools, used)
        if obj is None:
            return None
        used.add(obj)
        zones = list(spec["crumbs"]["zones"])
        to = str(rng.choice(["far", "zone", "zone", "near_turned"]))
        return Disturbance(kind, obj, 0.0, dict(to=to, zone=str(rng.choice(zones)) if zones else None,
                                                yaw=float(rng.uniform(-180, 180)),
                                                far_x=float(rng.uniform(*FAR_X))))  # fmt: skip
    if kind == "park_arm":
        spots = [f"zone:{z}" for z in spec["crumbs"]["zones"]] + [f"place:{p}" for p in cr.bodied_places(spec)]
        spots += ["person"] * 3
        return Disturbance(kind, None, 0.0, dict(over=str(rng.choice(spots)), hold_s=float(round(rng.uniform(*PARK_S))),
                                                 height=float(rng.uniform(0.10, 0.22))))  # fmt: skip
    if kind == "edge":
        obj = _pick(rng, [o for o, c in classes.items() if c in EDGE_CLASSES], used)
        if obj is None:
            return None
        used.add(obj)
        return Disturbance(kind, obj, 0.0, dict(side=float(rng.choice([-1.0, 1.0])), off=bool(rng.random() < 0.2)))
    return None


def parse_plan(text: str, spec: dict) -> list[Disturbance]:
    """``--perturb-plan``: ``kind:object[:key=value,...]@t`` items separated by ``;`` (object ``-`` for park_arm).
    Example: ``handover:hand_brush:pose=level,where=his_side@20;misplace:spoon:place=dish_tray@90``."""
    out = []
    for item in [x.strip() for x in text.split(";") if x.strip()]:
        head, _, at = item.partition("@")
        parts = head.split(":", 2)
        kind, obj = parts[0], (parts[1] if len(parts) > 1 and parts[1] not in ("", "-") else None)
        if kind not in KINDS:
            raise ValueError(f"perturbation kind {kind!r}: one of {KINDS}")
        params = {}
        for kv in parts[2].split(",") if len(parts) > 2 and parts[2] else []:
            k, _, v = kv.partition("=")
            try:
                params[k] = json.loads(v)
            except ValueError:
                params[k] = v
        out.append(Disturbance(kind, obj, float(at or 10.0), params))
    return sorted(out, key=lambda d: d.at_s)


def plan_rows(plan) -> list[dict]:
    return [dict(kind=d.kind, object=d.obj, at_s=d.at_s, **d.params) for d in plan]


class NoCameras:
    """ModelRobotControl's ``cameras`` for a robot that reads the world directly: no snapshot, no render (the perturbing
    robot makes 300-700 calls an episode; three 640 x 480 software renders each would cost hours of CPU)."""

    fixed: dict = {}
    model = None

    def snapshot(self):
        return None

    def render(self, row):
        return {}

    def close(self):
        pass


class PerturbRobot:
    """The provider (model_robot_providers' interface: ``decide``, ``privileged``, ``metadata``, ``spend_summary``)."""

    name = "perturb"

    def __init__(self, seed: int = 0, plan: str | None = None):
        self.seed, self.plan_text = int(seed), plan
        self.rng = np.random.default_rng(int(seed) + 7919)
        self.robot = self.engine = self.spec = self.hands = self.skills = self.clock = None
        self.plan: list[Disturbance] = []
        self.pending: list[Disturbance] = []
        self.events: list[dict] = []
        self.skipped: list[dict] = []
        self.gen, self.started = None, False
        self.current: dict | None = None
        self.last_cmd: Move | None = None
        self.calls, self.moves, self.refusals, self.edits = 0, 0, 0, 0
        self.privileged = None
        self.start_values = {}
        self.table = None
        self.just_edited: list[str] = []
        self.rehome_t = -math.inf
        self.yield_on = YIELD
        self.heard = 0
        self.asked_at: float | None = None
        self.yields = 0
        self.say_next: str | None = None
        self.yielded: set = set()
        self.metadata = dict(provider="scripted", model="perturb", effort="none", seed=self.seed, route="local")

    def bind(self, robot, engine, spec, hands, skills, clock) -> None:
        """``robot``: the ModelRobotControl it answers for; ``engine``: CleanupState; ``hands``: RobotHands (what the
        robot's fingers hold); ``skills``: the person's CleanupSkills (what he holds and works on); ``clock()``: the
        episode's seconds."""
        self.robot, self.engine, self.spec, self.hands, self.skills, self.clock = (
            robot,
            engine,
            spec,
            hands,
            skills,
            clock,
        )
        present = {n for n in engine.records if engine.records[n]["free"]}
        self.plan = parse_plan(self.plan_text, spec) if self.plan_text else make_plan(self.seed, spec, present)
        self.pending = list(self.plan)
        for side in ("left", "right"):
            self.start_values[side] = me.values_from_tcp(robot.frame, robot.robot, *robot.executor.measured_tcp(side))
        self.table = self.worktop_extent()
        self.metadata["plan"] = plan_rows(self.plan)

    def report(self) -> dict:
        return dict(seed=self.seed, plan=plan_rows(self.plan), events=self.events, skipped=self.skipped,
                    calls=self.calls, moves=self.moves, refusals=self.refusals, scene_edits=self.edits,
                    yield_on=self.yield_on, yields=self.yields,
                    table_xy=None if self.table is None else [list(map(float, v)) for v in self.table],
                    note="each disturbance first through the arms (move_eef, the planner's refusals and the guard), "
                         "else an explicit scene edit (a free object's pose rewritten between physics steps)")  # fmt: skip

    def spend_summary(self) -> dict:
        return dict(calls=self.calls, cost_usd=0.0)

    def take_edited(self) -> list[str]:
        """The objects scene edits moved since the last call: the runner counts them as touched by the robot (its
        knock tracker and attribution ledger: the robot's doing, not "physics")."""
        out, self.just_edited = self.just_edited, []
        return out

    @property
    def model(self):
        return self.robot.model

    @property
    def data(self):
        return self.robot.data

    def arm(self, side):
        return self.robot.spec.arms[[a.side for a in self.robot.spec.arms].index(side)]

    def tcp(self, side):
        return self.robot.executor.measured_tcp(side)

    def base_xy(self, side) -> np.ndarray:
        bases = dict(zip([a.side for a in self.robot.spec.arms], arm_base_xy(self.model, self.data, self.robot.spec)))
        return bases[side]

    def nearer_side(self, p) -> str:
        return min(("left", "right"), key=lambda s: float(np.linalg.norm(self.base_xy(s) - np.asarray(p)[:2])))

    def box(self, name):
        return self.engine._box(name)

    def pts(self, name) -> np.ndarray:
        return geom_points(self.model, self.data, self.engine.records[name]["geoms"])

    def body_R(self, name) -> np.ndarray:
        return self.data.xmat[_inner(self.model, name)].reshape(3, 3).copy()

    def local_point(self, name, local) -> np.ndarray:
        b = _inner(self.model, name)
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ np.asarray(local, float)

    def long_axis(self, name) -> np.ndarray:
        p = self.pts(name)
        u = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0]
        return u / max(float(np.linalg.norm(u)), 1e-9)

    def gripper(self, side) -> float:
        return me.gripper_value(self.arm(side), self.robot.executor.finger_q(side))

    def tool_axes(self, side):
        """(approach, jaw) unit vectors in the tcp site's frame (cleanup_robot_check.tool_axes)."""
        m, d, arm = self.model, self.data, self.arm(side)
        site = m.site(arm.tcp_site).id
        Rs = d.site_xmat[site].reshape(3, 3)
        approach = Rs.T @ (d.site_xpos[site] - d.xpos[m.body(arm.flange_body).id])
        jaw = Rs.T @ d.xaxis[m.joint(arm.finger_joints[0]).id]
        return approach / np.linalg.norm(approach), jaw / np.linalg.norm(jaw)

    def finger_local(self, side) -> np.ndarray:
        m, d, arm = self.model, self.data, self.arm(side)
        site = m.site(arm.tcp_site).id
        Rs = d.site_xmat[site].reshape(3, 3)
        pts = np.concatenate([geom_points(m, d, [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(n).id
                                                 and (m.geom_contype[g] or m.geom_conaffinity[g])])
                              for n in arm.finger_bodies])  # fmt: skip
        return (pts - d.site_xpos[site]) @ Rs

    def rotation(self, pitch, roll, yaw) -> np.ndarray:
        values = dict(x=0.0, y=0.0, z=0.0, pitch_deg=float(pitch), roll_deg=float(roll), yaw_deg=float(yaw))
        return me.tcp_from_values(self.robot.frame, self.robot.robot, values)[1]

    def grid(self):
        """Every (pitch, roll, yaw, tcp rotation) the pose searches try (cleanup_robot_check.orientation_grid's range:
        pitch -40..90, back toward the robot, down, out; with pitches 0..90 and four rolls alone no
        top grasp reached the towel 0.44 m from the left base, nor the spatula, and both went by edit)."""
        if getattr(self, "_grid", None) is None:
            self._grid = [(p, r, y, self.rotation(p, r, y)) for p in (-40, -20, 0, 15, 30, 45, 60, 75, 90)
                          for r in (0, 45, -45, 90, -90, 135, -135, 180) for y in range(-180, 180, 15)]  # fmt: skip
        return self._grid

    @staticmethod
    def turn_deg(R1, R2) -> float:
        return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0))))

    def find_poses(self, side, accept, point_fn, prefer=None, limit=400, found=1, apart_deg=20.0):
        """Up to ``found`` (R, point) of the orientations nearest ``prefer`` (default: the least tilt) that pass
        ``accept(R)`` and whose tcp point(s) ``point_fn(R)`` the IK reaches (the executor's probe: the live state, no
        collision check), each at least ``apart_deg`` from the ones before (another way in when one is blocked)."""
        cands = []
        for pitch, roll, yaw, R in self.grid():
            if accept(R):
                cost = self.turn_deg(R, prefer) if prefer is not None else abs(pitch) + abs(roll)
                cands.append((cost, R))
        cands.sort(key=lambda c: c[0])
        probe = self.robot.executor.probe()
        out = []
        for _, R in cands[:limit]:
            if any(self.turn_deg(R, R0) < apart_deg for R0, _ in out):
                continue
            pts = point_fn(R)
            pts = pts if isinstance(pts, list) else [pts]
            if all(probe(side, np.asarray(q, float), R) for q in pts):
                out.append((R, np.asarray(pts[0], float)))
                if len(out) >= found:
                    break
        return out

    def find_pose(self, side, accept, point_fn, prefer=None, limit=400):
        """The first of :meth:`find_poses`, or None (the limit of 400 probes: with the wider grid 120 left the pose
        over the board's zone, found before, unfound in one run)."""
        found = self.find_poses(side, accept, point_fn, prefer, limit, found=1)
        return found[0] if found else None

    def reaches(self, side, p, R) -> bool:
        return bool(self.robot.executor.probe()(side, np.asarray(p, float), np.asarray(R, float)))

    def surface_under(self, name, exclude_self=True) -> float:
        """The top of what lies under ``name``'s middle (the worktop, the board, a tray's floor)."""
        m, d = self.model, self.data
        lo, hi, c = self.box(name)
        geom = np.zeros(1, np.int32)
        body = int(m.body_rootid[self.engine.records[name]["body"]]) if exclude_self else -1
        start = np.r_[c[:2], lo[2] - 0.001]
        dist = mujoco.mj_ray(m, d, start, np.array([0, 0, -1.0]), COLLISION_GROUPS, 1, body, geom)
        return float(start[2] - dist) if dist >= 0 else WORKTOP_Z

    def surface_at(self, xy, below_z: float, exclude=()) -> float:
        m, d = self.model, self.data
        geom = np.zeros(1, np.int32)
        start = np.array([xy[0], xy[1], below_z])
        own = {int(m.body_rootid[self.engine.records[n]["body"]]) for n in exclude}
        for _ in range(6):
            dist = mujoco.mj_ray(m, d, start, np.array([0, 0, -1.0]), COLLISION_GROUPS, 1, -1, geom)
            if dist < 0:
                return WORKTOP_Z
            if int(m.body_rootid[int(m.geom_bodyid[int(geom[0])])]) not in own:
                return float(start[2] - dist)
            start = start - [0.0, 0.0, dist + 0.002]
        return WORKTOP_Z

    def worktop_extent(self):
        """(lo_xy, hi_xy) of the worktop the props stand on: rays cast down on the kitchen's fixtures (collision group
        3, RoboCasa's models; the props are group 0) from the table's middle outward, 2 cm at a time, as long as they
        meet a top within 4 cm of WORKTOP_Z (the smoke run's geom search took one 0.5 m counter piece for the table)."""
        m, d = self.model, self.data
        groups = np.array([0, 0, 0, 1, 0, 0], np.uint8)
        geom = np.zeros(1, np.int32)

        def worktop_at(x, y) -> bool:
            start = np.array([x, y, WORKTOP_Z + 0.30])
            for _ in range(6):
                dist = mujoco.mj_ray(m, d, start, np.array([0.0, 0.0, -1.0]), groups, 1, -1, geom)
                if dist < 0:
                    return False
                if m.body(int(m.body_rootid[int(m.geom_bodyid[int(geom[0])])])).name.startswith(PREFIX):
                    start = start - [0.0, 0.0, dist + 0.002]
                    continue
                return abs(float(start[2] - dist) - WORKTOP_Z) <= 0.04
            return False

        centre = np.array([0.6, 0.0])
        if not worktop_at(*centre):
            return np.array([0.28, -0.70]), np.array([0.95, 0.70])
        extent = []
        for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
            p = centre.copy()
            while worktop_at(*p) and abs(p[axis] - centre[axis]) < 1.5:
                p[axis] += sign * 0.02
            extent.append(float(p[axis] - sign * 0.02))
        return np.array([extent[0], extent[2]]), np.array([extent[1], extent[3]])

    def person_reach_x(self) -> float:
        from .agent import REACH_AHEAD_M

        base = self.data.xpos[self.model.body("base").id]
        return float(base[0] + REACH_AHEAD_M)

    def person_far_x(self) -> float:
        from .agent import REACH_FAR_M

        base = self.data.xpos[self.model.body("base").id]
        return float(base[0] + REACH_FAR_M)

    def person_busy_with(self) -> set:
        h = self.skills.human
        items = set(h.attached)
        cur = self.skills.current
        if cur is not None:
            info = cur.get("info") or {}
            items |= cr.manipulated_items(info) | set(info.get("contents", ()))
        return items

    def person_object(self):
        cur = self.skills.current
        if cur is None:
            return None
        info = cur.get("info") or {}
        name = info.get("grasp") or info.get("item")
        return name if name in self.engine.records else None

    def decide(self, instructions, prompt, jpegs, schema):
        self.calls += 1
        last = str((self.privileged or {}).get("last", ""))
        result = self._result(last)
        t = float(self.clock())
        if self.yield_on and self.heard_move_request(t):
            self.begin_yield(t)
            result = Result(True)
        for _ in range(50):
            if self.gen is None:
                self._start_next(t)
                if self.gen is None and t - self.rehome_t >= REHOME_S:
                    side = self.away_arm()
                    if side is not None and side not in self.yielded:
                        self.rehome_t = t
                        self.current = dict(kind="rehome", object=None, t_start=round(t, 2), calls=0)
                        self.gen, self.started = self.home(side), False
                if self.gen is None:
                    return self._hold("waiting for the next disturbance" if self.pending else "plan done")
                result = Result(True)
            try:
                cmd = self.gen.send(result) if self.started else next(self.gen)
                self.started = True
            except StopIteration:
                self._finish(t)
                continue
            if isinstance(cmd, Edit):
                self.edits += 1
                try:
                    description = cmd.fn()
                except Exception as exc:  # noqa: BLE001  an edit that fails is logged, the disturbance goes on
                    description = f"edit failed: {type(exc).__name__}: {exc}"
                self.current.setdefault("edits", []).append(dict(t=round(t, 2), note=cmd.note, did=description))
                print(json.dumps(dict(t=round(t, 2), perturb_edit=cmd.note, did=description)), flush=True)
                result = Result(True)
                continue
            if isinstance(cmd, Hold):
                self.last_cmd = None
                return self._hold(cmd.note)
            self.last_cmd = cmd
            self.moves += 1
            self.current["calls"] = self.current.get("calls", 0) + 1
            return self._move(cmd)
        return self._hold("too many edits in one call")

    def _result(self, last: str) -> Result:
        cmd = self.last_cmd
        if cmd is None:
            return Result(True)
        refused = (
            "motion not started" in last or "split it" in last or "outside [" in last or "unknown dimension" in last
        )
        if refused:
            self.refusals += 1
            return Result(False, last[:200])
        if cmd.pos is None:
            return Result(True, arrived=None)
        off = float(np.linalg.norm(self.tcp(cmd.side)[0] - cmd.pos))
        return Result(True, arrived=off <= ARRIVED_M, off_m=round(off, 4))

    def _hold(self, note: str):
        targets = {label: None for label in ex.labels()}
        return self._said(dict(tool="move_eef", move_eef=dict(targets=targets, note=f"perturb: {note}"), give_up=None)), {}

    def _said(self, args: dict) -> dict:
        """The call with the line waiting to be said (model_robot._speak delivers a call's ``say``), once."""
        if self.say_next:
            args["say"], self.say_next = self.say_next, None
        return args

    def heard_move_request(self, t: float) -> bool:
        """Whether a yield is due now: he asked it to move its arm (MOVE_REQUEST on his lines) YIELD_AFTER_S ago, and
        it is not yielding already."""
        lines, self.heard = talk_channel.channel().since(self.heard, "person")
        yielding = self.current is not None and self.current.get("kind") == "yield"
        if self.asked_at is None and not yielding and any(MOVE_REQUEST.search(line.text) for line in lines):
            self.asked_at = t
        if self.asked_at is None or t - self.asked_at < YIELD_AFTER_S:
            return False
        self.asked_at = None
        return True

    def begin_yield(self, t: float) -> None:
        """The running disturbance cut short (logged with its outcome so far), the plan pushed back past the pause,
        run_yield started, the answer queued for this call."""
        if self.gen is not None and self.current is not None and self.current.get("kind") != "rehome":
            self.note(outcome=f"cut short, asked to move ({self.current.get('outcome') or 'under way'})")
        self._finish(t)
        self.yields += 1
        for d in self.pending:
            d.at_s = max(d.at_s, t + YIELD_PAUSE_S)
        self.current = dict(t_start=round(t, 2), kind="yield", object=None, params={}, how="arms", outcome=None,
                            calls=0)  # fmt: skip
        self.gen, self.started = self.run_yield(), False
        self.say_next = YIELD_LINE
        print(json.dumps(dict(t=round(t, 2), perturb_start="yield", object=None, params={})), flush=True)

    def run_yield(self):
        """What a hand holds is carried YIELD_BACK_M toward its own side and set down (where it is when that is
        refused), each arm away from its start pose goes home, then the plan waits YIELD_PAUSE_S."""
        homed = []
        for side in ("left", "right"):
            item = next((n for n, s in self.hands.held.items() if s == side), None)
            if item is not None:
                here = self.tcp(side)[0]
                back = np.r_[min(float(here[0]) + YIELD_BACK_M, FAR_X[1]), float(here[1])]
                carried = yield from self.carry(side, item, back, CARRY_Z, "back toward its own side")
                yield from self.set_down(side, item, "set it down out of the person's way" if carried else "set it down here")
                self.note(set_down=dict(item=item, back=bool(carried)))
            home = me.tcp_from_values(self.robot.frame, self.robot.robot, self.start_values[side])[0]
            if item is not None or float(np.linalg.norm(self.tcp(side)[0] - home)) > REHOME_M:
                yield from self.home(side)
                homed.append(side)
            if (yield from self.up_and_back(side)):
                self.yielded.add(side)
        self.note(homed=homed, up_and_back=sorted(self.yielded))
        yield from self.hold_s(YIELD_PAUSE_S, "out of the person's way, the plan waiting")
        up = ", ".join(sorted(self.yielded)) or "neither"
        self.note(outcome=f"arms home ({', '.join(homed) or 'none away'}), up and back ({up}), the plan held "
                          f"{YIELD_PAUSE_S:.0f} s")  # fmt: skip

    def up_and_back(self, side) -> bool:
        """The arm's tcp YIELD_UP_M over the worktop, YIELD_BACK_OF_BASE_M behind its base (toward the robot, +x),
        in an orientation near the present one; False when no such pose is reached."""
        base = self.base_xy(side)
        goal = np.r_[float(base[0]) + YIELD_BACK_OF_BASE_M, float(base[1]), WORKTOP_Z + YIELD_UP_M]
        R_now = self.tcp(side)[1]
        found = self.find_pose(side, lambda R: self.turn_deg(R, R_now) < 90.0, lambda R: goal, prefer=R_now)
        if found is None:
            found = self.find_pose(side, lambda R: True, lambda R: goal - [0.0, 0.0, 0.10], prefer=R_now)
        if found is None:
            return False
        R, at = found
        r = yield from self.move(side, at, R, None, "up and back over its base", retries=1)
        return bool(r.accepted)

    def _move(self, cmd: Move):
        targets = {label: None for label in ex.labels()}
        if cmd.pos is not None:
            v = me.values_from_tcp(self.robot.frame, self.robot.robot, cmd.pos, cmd.rot)
            for axis in ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg"):
                targets[f"{cmd.side}_{axis}"] = round(float(v[axis]), 4)
        if cmd.jaw is not None:
            targets[f"{cmd.side}_gripper"] = float(cmd.jaw)
        kind = self.current["kind"] if self.current else "?"
        obj = self.current.get("object") if self.current else None
        note = f"perturb: {kind} {obj or ''}: {cmd.note}".strip()
        return self._said(dict(tool="move_eef", move_eef=dict(targets=targets, note=note), give_up=None)), {}

    def _start_next(self, t: float) -> None:
        if not self.pending or t < self.pending[0].at_s:
            return
        d = self.pending.pop(0)
        busy = self.person_busy_with()
        where = self.engine.state.get("where", {}) if self.engine.state else {}
        why = None
        if d.obj is not None:
            if d.obj not in self.engine.records or not self.engine.records[d.obj]["free"]:
                why = "not in the scene"
            elif d.obj in busy:
                why = "the person holds or works on it"
            elif d.obj in self.hands.held:
                why = "already in the robot's hand"
            elif self.box(d.obj)[1][2] < WORKTOP_Z - 0.10:
                why = "on the floor"
            elif d.kind in ("misplace", "knock", "edge", "handover") and where.get(d.obj) in self.spec["places"]:
                why = f"already put away ({where.get(d.obj)})"
        waits = WORK_POSTPONES if d.kind in WORK_KINDS else POSTPONES
        if why == "the person holds or works on it" and d.postponed < waits:
            d.postponed += 1
            d.at_s = t + POSTPONE_S
            self.pending.append(d)
            self.pending.sort(key=lambda x: x.at_s)
            return
        if why is not None:
            self.skipped.append(dict(t=round(t, 2), kind=d.kind, object=d.obj, why=why, **d.params))
            print(json.dumps(dict(t=round(t, 2), perturb_skipped=d.kind, object=d.obj, why=why)), flush=True)
            return
        self.current = dict(t_start=round(t, 2), kind=d.kind, object=d.obj, params=dict(d.params), how=None,
                            outcome=None, calls=0)  # fmt: skip
        self.yielded.clear()
        self.gen = getattr(self, f"run_{d.kind}")(d)
        self.started = False
        print(json.dumps(dict(t=round(t, 2), perturb_start=d.kind, object=d.obj, params=d.params)), flush=True)

    def _finish(self, t: float) -> None:
        row = self.current
        self.gen, self.current, self.last_cmd = None, None, None
        if row is None or row.get("kind") == "rehome":
            return
        row["t_end"] = round(t, 2)
        if row.get("object") in self.engine.records:
            row["pose_end"] = self.describe(row["object"])
        self.events.append(row)
        print(json.dumps(dict(t=round(t, 2), perturb_done=row["kind"], object=row.get("object"), how=row.get("how"),
                              outcome=row.get("outcome"))), flush=True)  # fmt: skip

    def describe(self, name: str) -> dict:
        lo, hi, c = self.box(name)
        R = self.body_R(name)
        axis = self.long_axis(name)
        return dict(centre=[round(float(v), 3) for v in c], up=round(float(R[2, 2]), 3),
                    long_axis_tilt_deg=round(math.degrees(math.acos(min(1.0, abs(float(axis[2]))))), 1),
                    bottom_z=round(float(lo[2]), 3), where_last_seen=(self.engine.state.get("where") or {}).get(name),
                    robot_holds=self.hands.held.get(name), person_holds=self.skills.human.held_side(name))  # fmt: skip

    def note(self, **kw) -> None:
        self.current.update(kw)

    def move(self, side, pos, R, jaw=None, note="", retries=RETRIES, up=0.02):
        """One move_eef, sent again ``up`` higher after a refusal (the stand-in's rule). Yields the Move; returns the
        Result of the last try (accepted or not)."""
        pos = None if pos is None else np.asarray(pos, float)
        for k in range(retries + 1):
            r = yield Move(
                side,
                None if pos is None else pos + [0.0, 0.0, up * k],
                R,
                jaw,
                note if not k else f"{note} ({k} higher)",
            )
            if r.accepted:
                return r
        return r

    def jaw(self, side, value, note):
        r = yield Move(side, None, None, value, note)
        return r

    def hold_s(self, seconds: float, note: str, until=None):
        """All-null turns for ``seconds`` of sim time (or until ``until()``); returns True when ``until`` ended it."""
        t0 = float(self.clock())
        while float(self.clock()) - t0 < seconds:
            if until is not None and until():
                return True
            yield Hold(note)
        return False

    def away_arm(self) -> str | None:
        """An arm farther than REHOME_M from its start pose with nothing in its hand, else None."""
        for side in ("left", "right"):
            if side in self.hands.held.values():
                continue
            home = me.tcp_from_values(self.robot.frame, self.robot.robot, self.start_values[side])[0]
            if float(np.linalg.norm(self.tcp(side)[0] - home)) > REHOME_M:
                return side
        return None

    def held_by_robot(self, item, side) -> bool:
        return self.hands.held.get(item) == side

    def top_grasp(self, side, item, point, jaw_dir=None, max_tilt=50.0, opening=1.0, what="it", tries=3):
        """The jaw's middle to ``point`` (world) from above, the jaw closing along ``jaw_dir`` (horizontal world; any if
        None), the fingertips FINGER_CLEAR over what the item lies on: open HOVER back along the approach, in, close.
        A way in that the guard stopped short (in one run a finger met the bin beside the towel 2 mm in, the
        jaw closed on nothing) or a jaw that holds nothing is tried again in the next orientation the IK reaches, the
        jaw turned up to 45 deg off ``jaw_dir``, ``tries`` times in all. Returns True when the robot's fingers hold the
        item (RobotHands)."""
        approach_l, jaw_l = self.tool_axes(side)
        fingers = self.finger_local(side)
        floor = self.surface_under(item)
        jd = None if jaw_dir is None else np.r_[np.asarray(jaw_dir, float)[:2], 0.0]
        if jd is not None:
            jd /= max(float(np.linalg.norm(jd)), 1e-9)

        def accept_within(tol_deg):
            def accept(R):
                a = R @ approach_l
                if float(a[2]) > -math.cos(math.radians(max_tilt)):
                    return False
                return jd is None or abs(float((R @ jaw_l) @ jd)) > math.cos(math.radians(tol_deg))

            return accept

        def points(R):
            at = np.asarray(point, float).copy()
            at[2] = max(at[2], floor + FINGER_CLEAR - float((fingers @ R.T)[:, 2].min()))
            return [at, at - (R @ approach_l) * HOVER]

        cands = self.find_poses(side, accept_within(15.0), points, found=tries)
        if len(cands) < tries:
            seen = [R for R, _ in cands]
            for R, at in self.find_poses(side, accept_within(45.0), points, found=tries):
                if all(self.turn_deg(R, R0) >= 20.0 for R0 in seen) and len(cands) < tries:
                    cands.append((R, at))
        if not cands:
            self.note(grasp=f"no top grasp of {what} within the IK's reach")
            return False
        why = ""
        for k, (R, at) in enumerate(cands):
            again = f" (another way, {k + 1})" if k else ""
            hover = at - (R @ approach_l) * HOVER
            r = yield from self.move(side, hover, R, opening, f"open over {what}{again}")
            if not r.accepted:
                here, R_here = self.tcp(side)
                yield from self.move(side, here + [0, 0, 0.10], R_here, None, "hand up first", retries=0)
                r = yield from self.move(side, hover, R, opening, f"then over {what}", retries=0)
                if not r.accepted:
                    high = np.r_[hover[:2], max(WORKTOP_Z + 0.26, hover[2])]
                    r = yield from self.move(side, high, R, opening, f"high over {what}", retries=0)
                    if r.accepted:
                        r = yield from self.move(side, hover, R, None, f"down over {what}", retries=0)
                    if not r.accepted:
                        why = f"the way over {what} was refused: {r.why}"
                        continue
            hover_tol = 0.035 if self.current is not None and self.current.get("kind") in WORK_KINDS else 0.0
            if r.arrived is False and (r.off_m or 0.0) > max(hover_tol, ARRIVED_M):
                why = f"stopped short over {what} ({r.off_m} m off)"
                yield from self.retreat(side, 0.06)
                continue
            r = yield from self.move(side, at, R, None, f"in to {what}", retries=1, up=0.008)
            if not r.accepted:
                why = f"the way in to {what} was refused: {r.why}"
                continue
            if r.arrived is False:
                why = f"stopped short on the way in to {what} ({r.off_m} m off)"
                yield from self.retreat(side, 0.06)
                continue
            for _ in range(2):
                short = float(self.tcp(side)[0][2] - at[2])
                if short < 0.004:
                    break
                yield from self.move(side, at - [0.0, 0.0, short], R, None, f"{1000 * short:.0f} mm lower", retries=0)
            yield from self.jaw(side, 0.0, f"close on {what}")
            if self.held_by_robot(item, side):
                return True
            why = f"the jaw closed but does not hold {what} (gripper {self.gripper(side):.2f})"
            yield from self.jaw(side, 1.0, "open again")
            yield from self.retreat(side, 0.06)
        self.note(grasp=why)
        return False

    def side_grasp(self, side, item, what="it"):
        """A bottle's level side grasp (HoldOutStandIn's): open behind it, level, in around it, close."""
        lo, hi, c = self.box(item)
        bearing = c[:2] - self.base_xy(side)
        bearing /= max(float(np.linalg.norm(bearing)), 1e-9)

        def axis(yaw):
            return self.rotation(90.0, 0.0, yaw)[:, 0]

        yaw = float(max(range(-180, 181, 5), key=lambda y: float(axis(y)[:2] @ bearing)))
        R = self.rotation(90.0, 0.0, yaw)
        probe = self.robot.executor.probe()
        for frac in SIDE_FRACS:
            g = np.r_[c[:2], lo[2] + frac * (hi[2] - lo[2])]
            pre = g - np.r_[bearing, 0.0] * SIDE_BACK
            if not all(probe(side, q, R) for q in (pre + [0, 0, 0.03], pre, g)):
                continue
            r = yield from self.move(side, pre + [0, 0, 0.03], R, 1.0, f"open, level, behind {what}", retries=0)
            if not r.accepted:
                continue
            r = yield from self.move(side, pre, R, None, f"level with {what}", retries=0)
            if not r.accepted:
                continue
            r = yield from self.move(side, g, R, None, f"in around {what}", retries=0)
            if not r.accepted:
                yield from self.move(side, pre + [0, 0, 0.05], R, None, "back out", retries=0)
                continue
            yield from self.jaw(side, 0.0, f"close on {what}")
            if self.held_by_robot(item, side):
                return True
            yield from self.jaw(side, 1.0, "open again")
            yield from self.move(side, pre + [0, 0, 0.05], R, None, "back out", retries=0)
        self.note(grasp=f"no level side grasp of {what} held")
        return False

    def grasp(self, side, item):
        """The grasp for the item's kind; True when the robot's fingers hold it."""
        cls = (self.spec["objects"].get(item) or {}).get("class") or ("tool" if item in self.spec["tools"] else "")
        lo, hi, c = self.box(item)
        what = f"the {item}"
        if cls == "sauce_bottle":
            up = self.body_R(item)[:, 2]
            if float(up[2]) > 0.5:
                ok = yield from self.side_grasp(side, item, what)
                if ok:
                    return True
                return (yield from self.top_grasp(side, item, np.r_[c[:2], hi[2] - 0.06], what=what))
            axis = self.long_axis(item)
            return (yield from self.top_grasp(side, item, c, jaw_dir=[-axis[1], axis[0]], what=f"the lying {item}"))
        if cls in ("utensil", "kitchen_tool"):
            axis = self.long_axis(item)
            pts = self.pts(item)
            s = (pts - c) @ axis
            across = np.cross(axis, [0.0, 0.0, 1.0])
            ends = []
            for sign in (-1.0, 1.0):
                sel = pts[sign * s > 0.3 * float(np.ptp(s))]
                width = float(np.ptp((sel - c) @ across)) if len(sel) else 1.0
                ends.append((width, sign))
            sign = min(ends)[1]
            end = c + axis * sign * (0.5 * float(np.ptp(s)) - 0.055)
            point = np.r_[end[:2], hi[2] - 0.003]
            return (yield from self.top_grasp(side, item, point, jaw_dir=across, what=f"{what}'s handle"))
        if cls == "bread":
            axis = self.long_axis(item)
            return (yield from self.top_grasp(side, item, np.r_[c[:2], hi[2] - 0.01], jaw_dir=[-axis[1], axis[0]],
                                              what=what))  # fmt: skip
        if cls in ("bowl", "plate"):
            toward = self.base_xy(side) - c[:2]
            toward /= max(float(np.linalg.norm(toward)), 1e-9)
            r = 0.5 * float(min(hi[0] - lo[0], hi[1] - lo[1])) - 0.012
            rim = np.r_[c[:2] + toward * r, hi[2] - 0.012]
            return (yield from self.top_grasp(side, item, rim, jaw_dir=toward, what=f"{what}'s rim"))
        if item in TOOL_GRABS:
            from .skills import broom_geo, grab_local

            point = self.local_point(item, grab_local(self.engine, item) or TOOL_GRABS[item])
            if item == "dish_towel":
                axis = self.long_axis(item)
                jd = np.array([-axis[1], axis[0]])
                jd /= max(float(np.linalg.norm(jd)), 1e-9)
                for k, d in enumerate((0.0, -0.025, 0.025)):
                    label = what if not k else f"{what} ({100 * d:+.1f} cm off its middle)"
                    ok = yield from self.top_grasp(side, item, point + np.r_[jd * d, 0.0], jaw_dir=jd, what=label)
                    if ok:
                        return True
                return False
            handle = self.body_R(item)[:, 2] if item == "hand_brush" else self.body_R(item)[:, 0]
            if item == "hand_brush" and broom_geo(self.engine, item).get("block"):
                handle = self.body_R(item)[:, 0]
            jd = [-handle[1], handle[0]] if abs(float(handle[2])) < 0.9 else None
            return (yield from self.top_grasp(side, item, point, jaw_dir=jd, what=what))
        return (yield from self.top_grasp(side, item, np.r_[c[:2], hi[2] - 0.01], what=what))

    def lift(self, side, dz=LIFT):
        here, R = self.tcp(side)
        for z in (dz, dz * 0.6, 0.04):
            r = yield from self.move(side, here + [0, 0, z], R, None, f"lift {100 * z:.0f} cm", retries=0)
            if r.accepted:
                return True
        return False

    def carry(self, side, item, xy, z_tcp, note="carry", level=False):
        """The held item's centre over ``xy`` with the tcp at ``z_tcp``, in an orientation near the present one;
        ``level``: one that keeps the item's up axis within 8 deg of vertical."""
        here, R_now = self.tcp(side)
        held_at = R_now.T @ (self.box(item)[2] - here)
        up_tcp = R_now.T @ self.body_R(item)[:, 2]
        approach_l = self.tool_axes(side)[0]

        def near(R):
            if self.turn_deg(R, R_now) >= 60.0 or float((R @ approach_l)[2]) >= 0.2:
                return False
            return not level or float((R @ up_tcp)[2]) >= math.cos(math.radians(8.0))

        found = self.find_pose(side, near, lambda R: np.r_[np.asarray(xy)[:2] - (R @ held_at)[:2], z_tcp], prefer=R_now)
        if found is None:
            return False
        R, at = found
        r = yield from self.move(side, at, R, None, note, retries=1)
        if r.accepted:
            return True
        p_now = self.tcp(side)[0]
        mid = np.r_[(p_now[:2] + at[:2]) / 2, max(p_now[2], at[2]) + 0.06]
        r = yield from self.move(side, mid, R, None, f"{note}, on the way", retries=0)
        if not r.accepted:
            return False
        r = yield from self.move(side, at, R, None, note, retries=1)
        return r.accepted

    def lower(self, side, item, bottom_z, note="lower"):
        here, R = self.tcp(side)
        drop = float(self.box(item)[0][2]) - bottom_z
        if drop <= 0.003:
            return True
        r = yield from self.move(side, here - [0, 0, drop], R, None, note, retries=0)
        if not r.accepted:
            r = yield from self.move(side, here - [0, 0, drop * 0.6], R, None, f"{note} (part way)", retries=0)
        return r.accepted

    def retreat(self, side, up=0.08):
        here, R = self.tcp(side)
        for dz in (up, up / 2):
            r = yield from self.move(side, here + [0, 0, dz], R, None, "hand up", retries=0)
            if r.accepted:
                return True
        return False

    def home(self, side):
        v = self.start_values[side]
        pos, R = me.tcp_from_values(self.robot.frame, self.robot.robot, v)
        r = yield from self.move(side, pos, R, 1.0, "back to its start pose", retries=0)
        if r.accepted:
            return True
        here, R_here = self.tcp(side)
        yield from self.move(side, np.r_[here[:2], max(here[2], WORKTOP_Z + 0.27)], R_here, None, "up first", retries=0)
        r = yield from self.move(side, pos, R, 1.0, "then home", retries=0)
        if not r.accepted:
            mid = np.r_[(here[:2] + pos[:2]) / 2, WORKTOP_Z + 0.27]
            yield from self.move(side, mid, R, None, "half way home, high", retries=0)
            r = yield from self.move(side, pos, R, 1.0, "home again", retries=0)
        return r.accepted

    def set_down(self, side, item, note="set it down"):
        """What the hand holds goes down to just over what is under it, the jaw opens, the hand rises."""
        under = self.surface_at(self.box(item)[2][:2], float(self.box(item)[0][2]) - 0.001, exclude=(item,))
        yield from self.lower(side, item, under + 0.01, note)
        yield from self.jaw(side, 1.0, "let go")
        yield from self.retreat(side)

    def take_and_lift(self, side, item):
        ok = yield from self.grasp(side, item)
        if not ok:
            return False
        ok = yield from self.lift(side)
        if not ok or not self.held_by_robot(item, side):
            self.note(grasp=f"not held after the lift (gripper {self.gripper(side):.2f})")
            return False
        return True

    def reorient(self, side, item, want, keep_point=None):
        """The hand turned where it is so that the held item lies as ``want`` says (``level``: its long axis level;
        ``up`` / ``down``: its long axis up / down, a broom's bristles up or down, a utensil's head; ``lying``: a
        bottle's axis level; ``upright``; ``flipped``: upside down; ``tipped``: tilted 60 deg); the item's grasp point
        stays where it is. False when no such orientation is within reach."""
        here, R_now = self.tcp(side)
        axis = self.long_axis(item)
        up = self.body_R(item)[:, 2]
        if item == "hand_brush":
            axis = self.body_R(item)[:, 2]
        targets = []
        if want in ("level", "lying"):
            flat = np.r_[axis[:2], 0.0]
            flat = flat / np.linalg.norm(flat) if np.linalg.norm(flat) > 0.2 else np.array([-1.0, 0.0, 0.0])
            targets = [(axis, flat), (axis, -flat)]
        elif want in ("up", "upright"):
            targets = [(axis if float(axis[2]) >= 0 else -axis, np.array([0.0, 0.0, 1.0]))]
            if item == "hand_brush":
                targets = [(-self.body_R(item)[:, 2], np.array([0.0, 0.0, 1.0]))]
        elif want == "down":
            targets = (
                [(-self.body_R(item)[:, 2], np.array([0.0, 0.0, -1.0]))]
                if item == "hand_brush"
                else [(axis if float(axis[2]) <= 0 else -axis, np.array([0.0, 0.0, -1.0]))]
            )
        elif want == "flipped":
            targets = [(up, -np.array([0.0, 0.0, 1.0]))]
        elif want == "tipped":
            side_dir = np.r_[np.cross(up, [1.0, 0.0, 0.0])[:2], 0.0]
            side_dir = side_dir / max(float(np.linalg.norm(side_dir)), 1e-9)
            tipped = math.cos(math.radians(60)) * np.array([0.0, 0.0, 1.0]) + math.sin(math.radians(60)) * side_dir
            targets = [(up, tipped)]
        else:
            return True
        probe = self.robot.executor.probe()
        for frm, to in targets:
            frm = frm / max(float(np.linalg.norm(frm)), 1e-9)
            to = to / max(float(np.linalg.norm(to)), 1e-9)
            cross = np.cross(frm, to)
            dot = float(np.clip(frm @ to, -1.0, 1.0))
            if np.linalg.norm(cross) < 1e-6:
                R_fix = np.eye(3) if dot > 0 else Rotation.from_rotvec(np.pi * np.array([1.0, 0.0, 0.0])).as_matrix()
            else:
                R_fix = Rotation.from_rotvec(cross / np.linalg.norm(cross) * math.acos(dot)).as_matrix()
            for frac in (1.0, 0.6):
                Rk = Rotation.from_rotvec(Rotation.from_matrix(R_fix).as_rotvec() * frac).as_matrix()
                R_new = Rk @ R_now
                pivot = self.box(item)[2] if keep_point is None else np.asarray(keep_point, float)
                p_new = pivot + Rk @ (here - pivot)
                if p_new[2] < WORKTOP_Z + 0.06 or not probe(side, p_new, R_new):
                    continue
                r = yield from self.move(side, p_new, R_new, None, f"turn it {want} ({frac:.0%})", retries=0)
                if r.accepted:
                    return True
        self.note(reorient=f"no reachable turn to {want}")
        return False

    def qadr(self, name):
        j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{name}_free")
        return (int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])) if j >= 0 else (None, None)

    def contents_of(self, name) -> list[str]:
        """What lies in ``name`` by the last observation (the crumbs in a dustpan, a bowl's leftovers), to go with it
        when it is moved by edit (in one run at 384 s: the loaded dustpan moved onto the board by edit left its
        crumbs behind on the worktop at its old place, where the broom does not reach; a robot carrying the pan
        carries them too)."""
        state = self.engine.state or {}
        out = [c for c, place in (state.get("crumbs") or {}).items() if place == name]
        out += list((state.get("bowl_contents") or {}).get(name, []))
        return [c for c in out if c in self.engine.records and self.engine.records[c]["free"]
                and self.skills.human.held_side(c) is None and c not in self.hands.held]  # fmt: skip

    def _write_pose(self, name, p_new, R_new) -> bool:
        qa, va = self.qadr(name)
        if qa is None:
            return False
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R_new).ravel())
        self.data.qpos[qa : qa + 3] = p_new
        self.data.qpos[qa + 3 : qa + 7] = q
        self.data.qvel[va : va + 6] = 0.0
        self.just_edited.append(name)
        return True

    def edit_pose(self, name, R_delta=None, shift=None, bottom_z=None) -> str:
        """The free object's root turned by ``R_delta`` about its box's centre, moved by ``shift`` (world), its bottom
        put at ``bottom_z`` (else where the turn left it), still; what lies in it (contents_of) goes with it."""
        qa, va = self.qadr(name)
        if qa is None:
            return f"{name}: no free joint"
        rec = self.engine.records[name]
        b = rec["body"]
        lo, hi, c = self.box(name)
        R_body = self.data.xmat[b].reshape(3, 3).copy()
        p_body = self.data.xpos[b].copy()
        R_delta = np.eye(3) if R_delta is None else np.asarray(R_delta, float)
        p_new = c + R_delta @ (p_body - c)
        R_new = R_delta @ R_body
        corners = p_new + rec["corners"] @ R_new.T
        offset = np.zeros(3) if shift is None else np.asarray(shift, float).copy()
        if bottom_z is not None:
            offset[2] += bottom_z - float(corners[:, 2].min() + offset[2])
        contents = self.contents_of(name)
        moved = []
        for other in contents:
            ob = self.engine.records[other]["body"]
            p_o, R_o = self.data.xpos[ob].copy(), self.data.xmat[ob].reshape(3, 3).copy()
            if self._write_pose(other, c + R_delta @ (p_o - c) + offset, R_delta @ R_o):
                moved.append(other)
        self._write_pose(name, p_new + offset, R_new)
        mujoco.mj_forward(self.model, self.data)
        lo2, hi2, c2 = self.box(name)
        return (f"{name} now centred at ({c2[0]:.3f}, {c2[1]:.3f}, {c2[2]:.3f}), bottom z {lo2[2]:.3f}, "
                f"up {float(R_new[2, 2]):.2f}" + (f", with {', '.join(moved)} in it" if moved else ""))  # fmt: skip

    def lay_down_edit(self, name, heading_deg: float, shift_m: float) -> str:
        """A standing bottle laid on its side: turned 90 deg about a horizontal axis (its top toward ``heading``),
        moved ``shift_m`` that way, its lowest point on the worktop (as the paid robot's knocks left them)."""
        h = math.radians(heading_deg)
        to = np.array([math.cos(h), math.sin(h), 0.0])
        axis = np.cross([0.0, 0.0, 1.0], to)
        R_delta = Rotation.from_rotvec(axis / np.linalg.norm(axis) * math.radians(90.0)).as_matrix()
        under = self.surface_at(self.box(name)[2][:2] + to[:2] * shift_m, WORKTOP_Z + 0.05, exclude=(name,))
        return self.edit_pose(name, R_delta, shift=to * shift_m, bottom_z=under + 0.003)

    def place_edit(self, name, place: str) -> str:
        """``name`` put into / onto ``place`` as the paid robot left things: a free spot over its floor, upright or
        (a bottle in the bin, the spoon on the tray) as it lies now, let down from 2 cm up to settle."""
        plo, phi, pc = self.box(place)
        cfg = self.spec["places"][place]
        lo, hi, c = self.box(name)
        half = 0.5 * np.array([hi[0] - lo[0], hi[1] - lo[1]])
        room = (phi[:2] - plo[:2]) / 2 - half - 0.01
        room = np.maximum(room, 0.0)
        xy = pc[:2] + self.rng.uniform(-1.0, 1.0, size=2) * room * 0.7
        others = [n for n in self.engine.records if n not in (name, place) and self.engine.records[n]["free"]
                  and plo[0] <= self.box(n)[2][0] <= phi[0] and plo[1] <= self.box(n)[2][1] <= phi[1]
                  and self.box(n)[0][2] >= plo[2] - 0.02]  # fmt: skip
        top = max([float(self.box(n)[1][2]) for n in others], default=float(plo[2]))
        floor = max(float(plo[2]) + 0.004, self.surface_at(xy, phi[2] + 0.001, exclude=(name,)))
        R_delta = None
        cls = (self.spec["objects"].get(name) or {}).get("class")
        if cls == "sauce_bottle" and cfg.get("mode") == "inside" and self.rng.random() < 0.6:
            h = self.rng.uniform(-math.pi, math.pi)
            axis = np.cross([0.0, 0.0, 1.0], [math.cos(h), math.sin(h), 0.0])
            R_delta = Rotation.from_rotvec(axis / np.linalg.norm(axis) * math.radians(90.0)).as_matrix()
        bottom = max(floor, top if others else floor) + 0.02
        return self.edit_pose(name, R_delta, shift=np.r_[xy - c[:2], 0.0], bottom_z=bottom) + f" (into {place})"

    def move_edit(self, name, xy, yaw_deg: float | None = None, bottom_over: float = 0.004) -> str:
        R_delta = None if yaw_deg is None else Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        under = self.surface_at(np.asarray(xy, float), WORKTOP_Z + 0.05, exclude=(name,))
        c = self.box(name)[2]
        return self.edit_pose(
            name, R_delta, shift=np.r_[np.asarray(xy, float) - c[:2], 0.0], bottom_z=under + bottom_over
        )

    def spill_edit(self, bowl, pieces: int, heading_deg: float, shift_m: float) -> str:
        """Leftovers of ``bowl`` on the table beside it (knocked out): only what still lies
        in it (in one run the turkey bowl already emptied, its slices were taken out of the bin)."""
        still = set(((self.engine.state or {}).get("bowl_contents") or {}).get(bowl, []))
        inside = [p for p, cfg in self.spec["objects"].items() if cfg["class"] == "leftover" and cfg.get("bowl") == bowl
                  and p in self.engine.records and p in still and not self.skills.human.held_side(p)]  # fmt: skip
        c = self.box(bowl)[2]
        done = []
        for k, piece in enumerate(inside[:pieces]):
            h = math.radians(heading_deg + 25.0 * (k - (min(pieces, len(inside)) - 1) / 2))
            xy = c[:2] + np.array([math.cos(h), math.sin(h)]) * (shift_m + 0.03 * k)
            lo_t, hi_t = self.table
            xy = np.clip(xy, lo_t + 0.03, hi_t - 0.03)
            done.append(self.move_edit(piece, xy, yaw_deg=float(self.rng.uniform(-90, 90)), bottom_over=0.01))
        return "; ".join(done) if done else f"no leftovers in the {bowl} to spill"

    def hold_point(self, item, where: str) -> np.ndarray:
        """Where a hand-over is held: on the person's side within his reach (world x 0.52-0.66, y near the item's,
        12-30 cm over the worktop: the paid robot held things 13-33 cm up), or on the robot's own side out of it."""
        c = self.box(item)[2]
        lo_t, hi_t = self.table
        y = float(np.clip(c[1] + self.rng.uniform(-0.10, 0.10), lo_t[1] + 0.12, hi_t[1] - 0.12))
        if where == "own_side":
            x = float(self.rng.uniform(self.person_reach_x() + 0.03, min(hi_t[0] - 0.05, self.person_reach_x() + 0.12)))
        else:
            x = float(self.rng.uniform(0.52, 0.66))
        return np.array([x, y, WORKTOP_Z + float(self.rng.uniform(0.12, 0.30))])

    def run_handover(self, d: Disturbance):
        item, p = d.obj, d.params
        side = self.nearer_side(self.box(item)[2])
        ok = yield from self.take_and_lift(side, item)
        if not ok:
            yield from self.jaw(side, 1.0, "open")
            yield from self.home(side)
            hold = self.hold_point(item, p.get("where", "his_side"))
            yield Edit(lambda: self.set_down_as_edit(item, hold[:2], p.get("pose", "level")),
                       f"{item} set down on the {'robot' if p.get('where') == 'own_side' else 'person'}'s side as "
                       f"{p.get('pose', 'level')} (no grasp reached it)")  # fmt: skip
            self.note(how="scene_edit", outcome="set down by edit: no grasp reached it")
            return
        self.note(how="arms", grasp="held")
        hold = self.hold_point(item, p.get("where", "his_side"))
        here = self.tcp(side)[0]
        ok = yield from self.carry(side, item, hold[:2], max(hold[2], here[2] - 0.02), note="carry it over")
        if not ok:
            probe = self.robot.executor.probe()
            R_now = self.tcp(side)[1]
            way = [here + u * (hold - here) for u in np.linspace(1.0, 0.1, 10)]
            target = next((q for q in way if probe(side, q, R_now)), None)
            if target is not None:
                yield from self.move(side, target, R_now, None, "as far over as it reaches", retries=1)
        if not self.held_by_robot(item, side):
            self.note(outcome="dropped on the way")
            yield from self.home(side)
            return
        turned = yield from self.reorient(side, item, p.get("pose", "level"))
        self.note(turned=turned)
        pose_held = self.describe(item)
        hold_at = self.tcp(side)[0]
        self.note(hold=dict(tcp=[round(float(v), 3) for v in hold_at], item=pose_held,
                            within_his_reach=bool(self.box(item)[2][0] <= self.person_reach_x())))  # fmt: skip
        taken = False
        waited = 0.0
        reposes = int(p.get("reposes", 0))
        hold_s = float(p.get("hold_s", 40.0))
        while waited < hold_s:
            chunk = min(hold_s - waited, self.rng.uniform(8.0, 15.0) if reposes else hold_s - waited)
            ended = yield from self.hold_s(chunk, "holding it out to the person",
                                          until=lambda: not self.held_by_robot(item, side))  # fmt: skip
            waited += chunk
            if ended or not self.held_by_robot(item, side):
                taken = self.skills.human.held_side(item) is not None or self.gripper(side) >= OPEN
                break
            if reposes and waited < hold_s:
                reposes -= 1
                here, R_now = self.tcp(side)
                jitter = self.rng.uniform(-0.03, 0.03, size=3)
                jitter[2] = abs(jitter[2])
                yield from self.move(side, here + jitter, R_now, None, "re-posed a little", retries=0)
                self.note(reposed=self.current.get("reposed", 0) + 1)
        if taken:
            self.note(outcome="taken by the person", taken_t=round(float(self.clock()), 2))
        elif self.held_by_robot(item, side):
            if p.get("where") == "own_side" or self.rng.random() < 0.5:
                yield from self.set_down(side, item, "set it down where it is")
                self.note(outcome="not taken: set down where it was held")
            else:
                yield from self.set_down(side, item, "set it down here")
                self.note(outcome="not taken: set down")
        else:
            self.note(outcome="lost from the hand while held out")
        yield from self.jaw(side, 1.0, "open")
        yield from self.home(side)

    def set_down_as_edit(self, item, xy, pose: str) -> str:
        """The object set down at ``xy`` in the hand-over pose it would have had (a bottle lying, the broom bristles
        up or level), as a scene edit."""
        cls = (self.spec["objects"].get(item) or {}).get("class")
        R_delta = None
        bottom_over = 0.004
        if pose in ("lying", "level") and (cls == "sauce_bottle" or item in ("hand_brush",)):
            axis = self.body_R(item)[:, 2]
            if abs(float(axis[2])) > 0.5:
                h = self.rng.uniform(-math.pi, math.pi)
                ax = np.cross(axis, [math.cos(h), math.sin(h), 0.0])
                R_delta = Rotation.from_rotvec(ax / np.linalg.norm(ax) * math.radians(90.0)).as_matrix()
        if pose == "up" and item == "hand_brush":
            R_delta = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()
        if pose == "flipped":
            R_delta = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()
        under = self.surface_at(np.asarray(xy, float), WORKTOP_Z + 0.05, exclude=(item,))
        c = self.box(item)[2]
        return self.edit_pose(
            item, R_delta, shift=np.r_[np.asarray(xy, float) - c[:2], 0.0], bottom_z=under + bottom_over
        )

    def run_misplace(self, d: Disturbance):
        item, place = d.obj, d.params["place"]
        side = self.nearer_side(self.box(place)[2])
        ok = yield from self.take_and_lift(side, item)
        if ok:
            plo, phi, pc = self.box(place)
            lo, hi, c = self.box(item)
            z_tcp = float(phi[2]) + 0.05 + (self.tcp(side)[0][2] - lo[2])
            spot = pc[:2] + self.rng.uniform(-0.3, 0.3, size=2) * (phi[:2] - plo[:2]) / 2
            ok = yield from self.carry(side, item, spot, min(z_tcp, WORKTOP_Z + 0.32), note=f"over the {place}")
            if ok and self.held_by_robot(item, side):
                floor = self.surface_at(self.box(item)[2][:2], float(self.box(item)[0][2]) - 0.001, exclude=(item,))
                yield from self.lower(side, item, floor + 0.015, f"down into the {place}")
                yield from self.jaw(side, 1.0, "let go")
                yield from self.retreat(side)
                yield from self.home(side)
                self.note(how="arms", outcome=f"put in the {place} by the arms")
                return
            if self.held_by_robot(item, side):
                yield from self.set_down(side, item)
        yield from self.jaw(side, 1.0, "open")
        yield from self.home(side)
        yield Edit(lambda: self.place_edit(item, place), f"{item} put into the {place} (the arms could not: "
                                                        f"{self.current.get('grasp', 'the carry was refused')})")  # fmt: skip
        self.note(how="arms+scene_edit" if self.current.get("grasp") == "held" else "scene_edit",
                  outcome=f"put in the {place} by edit")  # fmt: skip

    def run_knock(self, d: Disturbance):
        item, p = d.obj, d.params
        side = self.nearer_side(self.box(item)[2])
        before = self.describe(item)
        if p["how"] == "tip":
            lo, hi, c = self.box(item)
            h = math.radians(p["heading"])
            to = np.array([math.cos(h), math.sin(h), 0.0])
            yaw = float(max(range(-180, 181, 10), key=lambda y: float(self.rotation(90.0, 0.0, y)[:, 0][:2] @ to[:2])))
            R = self.rotation(90.0, 0.0, yaw)
            start = np.r_[c[:2] - to[:2] * 0.12, lo[2] + 0.6 * (hi[2] - lo[2])]
            end = np.r_[c[:2] + to[:2] * KNOCK_SHOVE, start[2]]
            probe = self.robot.executor.probe()
            if probe(side, start, R) and probe(side, end, R):
                r = yield from self.move(side, start + [0, 0, 0.06], R, 0.0, "the closed hand beside it", retries=1)
                if r.accepted:
                    r = yield from self.move(side, start, R, None, "level with its middle", retries=0)
                if r.accepted:
                    yield from self.move(side, end, R, None, "shoved through it", retries=0)
                    yield from self.move(side, end + [0, 0, 0.10], R, None, "hand up", retries=0)
                yield from self.home(side)
                after = self.describe(item)
                moved = float(np.linalg.norm(np.subtract(after["centre"][:2], before["centre"][:2])))
                if after["up"] < 0.5 or moved > 0.03:
                    self.note(
                        how="arms", outcome=f"knocked by the arm: moved {100 * moved:.1f} cm, up {after['up']:.2f}"
                    )
                    return
                self.note(shove=f"the shove moved it {100 * moved:.1f} cm (up {after['up']:.2f}): not knocked")
            else:
                self.note(shove="no level shove within the IK's reach")
            yield Edit(
                lambda: self.lay_down_edit(item, p["heading"], p["shift"]),
                f"{item} knocked over (laid on its side, {100 * p['shift']:.0f} cm toward {p['heading']:.0f} deg)",
            )
            self.note(how="arms+scene_edit" if self.current.get("shove", "").startswith("the shove") else "scene_edit",
                      outcome="knocked over by edit")  # fmt: skip
            return
        lo, hi, c = self.box(item)
        R = self.rotation(0.0, 0.0, 0.0)
        found = self.find_pose(side, lambda R_: float((R_ @ self.tool_axes(side)[0])[2]) < -0.7,
                               lambda R_: np.r_[c[:2], hi[2] + 0.03])  # fmt: skip
        if found is not None:
            R, at = found
            r = yield from self.move(side, at + [0, 0, 0.08], R, 1.0, "over the bowl", retries=1)
            if r.accepted:
                yield from self.move(side, at, R, None, "down into the bowl", retries=0)
                yield from self.jaw(side, 0.0, "close")
                yield from self.move(side, at + [0, 0, 0.12], R, 1.0, "up again, open", retries=0)
            yield from self.home(side)
        yield Edit(
            lambda: self.spill_edit(item, int(p["pieces"]), p["heading"], p["shift"]),
            f"{int(p['pieces'])} leftover(s) of the {item} spilled on the table beside it",
        )
        none = str((self.current.get("edits") or [{}])[-1].get("did", "")).startswith("no leftovers")
        self.note(
            how="scene_edit", outcome="nothing to spill: the bowl is empty" if none else "leftovers spilled by edit"
        )

    def run_move_tool(self, d: Disturbance):
        tool, p = d.obj, d.params
        lo_t, hi_t = self.table
        if p["to"] == "far":
            x = min(p["far_x"], self.person_far_x() - FAR_MARGIN_M)
            xy = np.array([x, float(np.clip(self.box(tool)[2][1], lo_t[1] + 0.12, hi_t[1] - 0.12))])
        elif p["to"] == "zone" and p.get("zone") in self.spec["crumbs"]["zones"]:
            x0, x1, y0, y1 = self.spec["crumbs"]["zones"][p["zone"]]["box"]
            xy = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) + self.rng.uniform(-0.03, 0.03, size=2)
        else:
            c = self.box(tool)[2]
            xy = np.array(
                [float(np.clip(c[0] + 0.12, 0.45, 0.72)), float(np.clip(c[1] - 0.15, lo_t[1] + 0.1, hi_t[1] - 0.1))]
            )
        side = self.nearer_side(np.r_[xy, 0.0])
        ok = yield from self.take_and_lift(side, tool)
        if ok:
            here = self.tcp(side)[0]
            ok = yield from self.carry(side, tool, xy, max(here[2], WORKTOP_Z + 0.16), note=f"carry it to {p['to']}")
            if ok and self.held_by_robot(tool, side):
                if p["to"] == "near_turned":
                    yield from self.reorient(side, tool, "level")
                yield from self.set_down(side, tool, "set it down there")
                yield from self.home(side)
                self.note(how="arms", outcome=f"set down at ({xy[0]:.2f}, {xy[1]:.2f}) by the arms, {p['to']}")
                return
            if self.held_by_robot(tool, side):
                yield from self.set_down(side, tool)
        yield from self.jaw(side, 1.0, "open")
        yield from self.home(side)
        yaw = p.get("yaw") if p["to"] == "near_turned" else None
        yield Edit(lambda: self.move_edit(tool, xy, yaw_deg=yaw), f"{tool} set down at ({xy[0]:.2f}, {xy[1]:.2f}) "
                                                                 f"({p['to']}; the arms could not)")  # fmt: skip
        self.note(how="arms+scene_edit" if self.current.get("grasp") == "held" else "scene_edit",
                  outcome=f"moved to {p['to']} by edit")  # fmt: skip

    def run_park_arm(self, d: Disturbance):
        p = d.params
        over = p["over"]
        if over == "person":
            name = self.person_object()
            if name is None:
                where = self.engine.state.get("where") or {}
                free = [n for n in self.spec["objects"] if n in self.engine.records and where.get(n) == "table"]
                name = min(free, key=lambda n: self.box(n)[2][0], default=None) if free else None
            if name is None:
                self.note(how="arms", outcome="nothing to park over")
                return
            xy = self.box(name)[2][:2]
            self.note(over_object=name)
        elif over.startswith("zone:"):
            x0, x1, y0, y1 = self.spec["crumbs"]["zones"][over[5:]]["box"]
            xy = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        else:
            xy = self.box(over[6:])[2][:2]
        side = self.nearer_side(np.r_[xy, 0.0])
        z = WORKTOP_Z + float(p.get("height", 0.15))
        found = self.find_pose(side, lambda R: float((R @ self.tool_axes(side)[0])[2]) < -0.5, lambda R: np.r_[xy, z])
        if found is None:
            found = self.find_pose(side, lambda R: True, lambda R: np.r_[xy, z + 0.08])
        if found is None:
            self.note(how="arms", outcome=f"no pose over {over} within reach")
            return
        R, at = found
        r = yield from self.move(side, at, R, 1.0, f"the arm over {over}", retries=1)
        if not r.accepted:
            here, R_here = self.tcp(side)
            yield from self.move(side, here + [0, 0, 0.12], R_here, None, "up first", retries=0)
            r = yield from self.move(side, at, R, 1.0, f"then over {over}", retries=1)
        if r.accepted:
            self.note(how="arms", parked=[round(float(v), 3) for v in at])
            yield from self.hold_s(float(p.get("hold_s", 40.0)), f"the arm kept over {over}")
            self.note(outcome=f"kept over {over} for {p.get('hold_s', 40.0):.0f} s")
        else:
            self.note(how="arms", outcome=f"the way over {over} was refused: {r.why}")
        yield from self.home(side)

    def run_edge(self, d: Disturbance):
        item, p = d.obj, d.params
        lo_t, hi_t = self.table
        c = self.box(item)[2]
        lo, hi, _ = self.box(item)
        half = 0.5 * float(hi[1] - lo[1])
        edge_y = hi_t[1] if p["side"] > 0 else lo_t[1]
        y = edge_y - p["side"] * (half + EDGE_IN if not p.get("off") else EDGE_HALF)
        xy = np.array([float(np.clip(c[0], lo_t[0] + 0.1, hi_t[0] - 0.1)), y])
        side = self.nearer_side(np.r_[xy, 0.0])
        ok = yield from self.take_and_lift(side, item)
        if ok:
            here = self.tcp(side)[0]
            ok = yield from self.carry(side, item, xy, max(here[2], WORKTOP_Z + 0.16), note="carry it to the edge")
            if ok and self.held_by_robot(item, side):
                yield from self.set_down(side, item, "set it down at the edge")
                yield from self.home(side)
                self.note(
                    how="arms", outcome=f"set down at the edge ({'over it' if p.get('off') else 'on it'}) by the arms"
                )
                return
            if self.held_by_robot(item, side):
                yield from self.set_down(side, item)
        yield from self.jaw(side, 1.0, "open")
        yield from self.home(side)
        yield Edit(lambda: self.move_edit(item, xy), f"{item} pushed to the table's edge at y {xy[1]:.2f} "
                                                   f"({'over it' if p.get('off') else 'on it'}; the arms could not)")  # fmt: skip
        self.note(how="arms+scene_edit" if self.current.get("grasp") == "held" else "scene_edit",
                  outcome=f"pushed to the edge by edit ({'over it' if p.get('off') else 'on it'})")  # fmt: skip

    def loose_in(self, zone) -> list[str]:
        st = self.engine.state or {}
        return [c for c, z in (st.get("crumb_zone") or {}).items()
                if z == zone and (st.get("crumbs") or {}).get(c) == "loose" and c in self.engine.records]  # fmt: skip

    def put_back(self, side, tool):
        """The held tool carried over its home (cleanup.state's start position), set down, the arm home."""
        home = np.asarray(self.engine.home[tool], float)
        here = self.tcp(side)[0]
        z = max(here[2], WORKTOP_Z + 0.12)
        ok = yield from self.carry(side, tool, home[:2], z, note=f"the {tool} over its home")
        yield from self.set_down(side, tool, f"the {tool} down at its home" if ok else f"the {tool} down here")
        yield from self.jaw(side, 1.0, "open")
        yield from self.home(side)
        return ok

    def run_sweep(self, d: Disturbance):
        from cooke.kitchen.effects.cleanup import broom_geometry, pan_geometry

        tool, zone = d.obj or "hand_brush", d.params.get("zone")
        crumbs = self.loose_in(zone)
        if not crumbs:
            self.note(how="arms", outcome="nothing to sweep: the zone is swept")
            return
        side = self.nearer_side(np.r_[np.mean([self.box(c)[2][:2] for c in crumbs], axis=0), 0.0])
        self.note(side=side, crumbs=sorted(crumbs))
        ok = yield from self.take_and_lift(side, tool)
        if not ok:
            yield from self.jaw(side, 1.0, "open")
            yield from self.home(side)
            self.note(how="arms", outcome=f"the {tool} was not taken")
            return
        geo = broom_geometry(self.engine.records[tool].get("asset", ""))
        pg = pan_geometry(self.engine.records[WORK_PAN].get("asset", ""))
        p_hand, R_grip = self.tcp(side)
        tip_tcp = R_grip.T @ (self.local_point(tool, geo["tip"]) - p_hand)
        mouth = self.local_point(WORK_PAN, (pg["open_x"], 0.0, 0.0))[:2]
        inside = self.local_point(WORK_PAN, (pg["open_x"] + STROKE_IN, 0.0, 0.0))[:2]
        z = WORKTOP_Z + 0.004
        strokes, refused = 0, 0
        for _ in range(STROKE_ROUNDS):
            loose = sorted(self.loose_in(zone), key=lambda c: -float(np.linalg.norm(self.box(c)[2][:2] - mouth)))
            if not loose:
                break
            for c in loose:
                q = self.box(c)[2][:2]
                way = (mouth - q) / max(float(np.linalg.norm(mouth - q)), 1e-9)
                found = None
                for back in STROKE_BACKS:
                    a, b = np.r_[q - way * back, z], np.r_[inside, z]
                    found = self.find_pose(
                        side, lambda R: self.turn_deg(R, R_grip) < STROKE_TURN_DEG,
                        lambda R, a=a, b=b: [a - R @ tip_tcp + [0, 0, 0.03], a - R @ tip_tcp, b - R @ tip_tcp,
                                             b - R @ tip_tcp + [0, 0, 0.03]], prefer=R_grip, limit=160)  # fmt: skip
                    if found is not None:
                        break
                if found is None:
                    refused += 1
                    continue
                R, _ = found
                pa, pb = a - R @ tip_tcp, b - R @ tip_tcp
                strokes += 1
                r = yield from self.move(side, pa + [0, 0, 0.03], R, None, f"{c}: over the start", retries=1)
                if r.accepted:
                    r = yield from self.move(side, pa, R, None, f"{c}: down", retries=0)
                if r.accepted:
                    yield from self.move(side, pb, R, None, f"{c}: into the pan", retries=0)
                yield from self.move(side, self.tcp(side)[0] + [0, 0, 0.05], self.tcp(side)[1], None, "up", retries=0)
        left = self.loose_in(zone)
        self.note(how="arms", strokes=strokes, strokes_unreached=refused, left=sorted(left))
        if self.held_by_robot(tool, side):
            back = yield from self.put_back(side, tool)
        else:
            back = False
            yield from self.home(side)
        self.note(outcome=f"{len(crumbs) - len(left)} of {len(crumbs)} crumbs into the {WORK_PAN}; the {tool} "
                          f"{'put back' if back else 'not carried home'}")  # fmt: skip

    def run_wipe(self, d: Disturbance):
        tool, stain = d.obj or "dish_towel", d.params.get("stain")
        cover = float(self.spec["wipe"]["coverage"])
        frac = lambda: float(((self.engine.state or {}).get("stains") or {}).get(stain, 0.0))  # noqa: E731
        if frac() >= cover:
            self.note(how="arms", outcome="nothing to wipe: the spill is clean")
            return
        s_c = self.box(stain)[2]
        top = float(self.box(stain)[1][2])
        side = self.nearer_side(s_c)
        self.note(side=side)
        ok = yield from self.take_and_lift(side, tool)
        if not ok:
            yield from self.jaw(side, 1.0, "open")
            yield from self.home(side)
            self.note(how="arms", outcome=f"the {tool} was not taken")
            return
        here = self.tcp(side)[0]
        below = float(here[2] - self.box(tool)[0][2])
        ok = yield from self.carry(side, tool, s_c[:2], max(here[2], top + below + 0.06), note="over the spill")
        pressed = False
        for gap in (0.003, 0.007, 0.011) if ok else ():
            note = f"down on the spill ({1000 * gap:.0f} mm)"
            pressed = yield from self.carry(side, tool, s_c[:2], top + below + gap, note=note)
            if pressed and float(self.box(tool)[0][2]) - top <= 0.013:
                break
            pressed = False
        ok = ok and pressed
        middle = self.tcp(side)[0].copy()
        R = self.tcp(side)[1]
        bearing = self.base_xy(side) - s_c[:2]
        bearing = np.r_[bearing / max(float(np.linalg.norm(bearing)), 1e-9), 0.0]
        across = np.r_[-bearing[1], bearing[0], 0.0]
        k = 0
        for k in range(RUB_STROKES if ok else 0):
            if frac() >= cover:
                break
            offsets = [bearing * RUB_STROKE_M] if k % 2 == 0 else [across * RUB_SIDE_M, -across * RUB_SIDE_M]
            for off in offsets + [np.zeros(3)]:
                yield from self.move(side, middle + off, R, None, f"rub {k + 1}", retries=0)
        wiped = frac()
        yield from self.move(side, self.tcp(side)[0] + np.r_[bearing[:2] * 0.04, 0.03], R, None, "up", retries=0)
        back = (yield from self.put_back(side, tool)) if self.held_by_robot(tool, side) else False
        self.note(how="arms", outcome=f"{100 * wiped:.0f}% wiped ({k + 1} rubs); the {tool} "
                                      f"{'put back' if back else 'not carried home'}")  # fmt: skip

