"""Scripted fruit-skewer demo on the dual YAM (no model): one arm holds a skewer, the other pushes pieces on in order.

Fruit-skewer scene (configs/tasks/fruit-skewer/scene.yaml). Every motion goes through the model path
(yam_pick_probe.Probe: model_robot_exec.EefExecutor, straight Cartesian plans, the penetration guard, RoboProbe's
10 s cap); the pierce rule (tasks/fruit_skewer/pierce.py, environment physics) runs once per control tick. Nothing is
attached to a hand: the skewer and the pieces are held by finger contact only.

1. The right arm picks a skewer by its handle and holds it level, tip toward the left arm (-y).
2. For each piece in ``--order``: the left arm picks it from its bowl (top-down, the jaw across the piece so its
   channel is free), turns it so the channel lies along the stick, lines it up a few cm in front of the tip (closed loop
   on the measured poses, as a careful person would sight along the stick), pushes it on past the pieces already there,
   lets go and backs off.
3. The right arm lays the skewer on the serving plate.

The order the rule reads, its events and each phase's outcome go to ``<out>/demo.json``; the clip (the robot's head
camera beside a closer overview, the person as the textured human) to ``<out>/pierce_demo.mp4``.

    PYTHONPATH=. MUJOCO_GL=osmesa python scripts/run/fruit_skewer/robot_moves.py \
        [--order strawberry pineapple grape_red] [--out logs/cooke_fruit_skewer_v1/day1]

``--reach`` only prints which arm reaches each bowl, skewer and the plate (top-down or tilted, at the item and 10 cm
above) and writes ``<out>/reach.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from scripts.run.yam_pick_probe import PREFIX, Probe, _write_video, collision_points  # noqa: E402
from cooke.tasks.fruit_skewer.pierce import PierceRule  # noqa: E402

SCENARIO = ROOT / os.environ.get("FRUIT_SCENARIO", "configs/tasks/fruit-skewer/scene.yaml")
HOLDS = [(x, y, z) for z in (0.12, 0.16) for y in (0.12, 0.08, 0.16) for x in (0.86, 0.82, 0.90, 0.78)]
OVERVIEW = ((0.86, -0.02, 0.17), 0.5, 30.0, -18.0)
PARK = [(0.95, -0.22, 0.20), (0.92, -0.18, 0.15), (1.0, -0.25, 0.25)]
LINE_UP = 0.025
ON_DEPTH = 0.02
NEAR = 0.004
STEP = 0.01
JAW_CLEAR = 0.006
LINE_TOL = 0.0008


def apply_contact_overrides(model, scenario) -> list[dict]:
    """Apply the scenario's ``contact_overrides`` (a scene property, the same for the person and the robot).

    Each entry: ``geoms`` (regex on geom names) and any of ``friction`` (3 values), ``condim``, ``solref`` (2),
    ``solimp`` (5), ``margin`` (m), ``priority`` (the higher-priority geom of a contact supplies its friction and
    solver parameters, MuJoCo's rule). Values are set, not scaled, so applying twice changes nothing. Returns what was
    applied (geom counts) for provenance. A scenario without the key leaves the model unchanged."""
    import re

    import yaml

    try:
        spec = yaml.safe_load(Path(scenario).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return []
    applied = []
    for entry in spec.get("contact_overrides") or []:
        pattern = re.compile(entry["geoms"])
        ids = [g for g in range(model.ngeom) if pattern.fullmatch(model.geom(g).name or "")]
        for g in ids:
            if "friction" in entry:
                model.geom_friction[g] = entry["friction"]
            if "condim" in entry:
                model.geom_condim[g] = int(entry["condim"])
            if "solref" in entry:
                model.geom_solref[g] = entry["solref"]
            if "solimp" in entry:
                model.geom_solimp[g] = entry["solimp"]
            if "margin" in entry:
                model.geom_margin[g] = float(entry["margin"])
            if "priority" in entry:
                model.geom_priority[g] = int(entry["priority"])
        applied.append(dict(entry, matched_geoms=len(ids)))
    return applied


class SkewerProbe(Probe):
    """Probe plus the pierce rule each tick and a closer overview camera."""

    def __init__(self, scenario: Path, avatar: bool = True):
        super().__init__(scenario, avatar=avatar)
        self.contact_overrides = apply_contact_overrides(self.model, scenario)
        self.look = np.array([0.70, 0.0, 0.10])
        self.rule = None
        self.target = {}

    def reset(self):
        super().reset()
        if self.rule is None:
            self.rule = PierceRule.from_model(self.model, self.data)
        self.rule.reset()

    def tick(self):
        super().tick()
        if self.rule is not None:
            self.rule.update(self.dt)

    def still(self, lookat, distance, azimuth, elevation) -> np.ndarray:
        """One frame from a free camera (the textured person in view when it is)."""
        r, d = self.renderer, self.data
        if self.view is not None:
            d = self.view.sync(d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        r.update_scene(d, camera=cam, scene_option=self.scene_opt)
        return r.render().copy()

    def render(self) -> np.ndarray:
        r, d = self.renderer, self.data
        if self.view is not None:
            d = self.view.sync(d)
        r.update_scene(d, camera=self.model.camera("cam_head").id, scene_option=self.scene_opt)
        head = r.render().copy()
        cam = mujoco.MjvCamera()
        cam.lookat[:] = OVERVIEW[0]
        cam.distance, cam.azimuth, cam.elevation = OVERVIEW[1:]
        r.update_scene(d, camera=cam, scene_option=self.scene_opt)
        return np.concatenate([head, r.render()], axis=1)

    def go(self, side, xyz_world, yaw, pitch=0.0, roll=0.0, gripper=None, note="", also=None):
        """One move_eef for ``side`` (and, with ``also`` = {other side: (xyz, (yaw, pitch, roll))}, both arms
        together, as one two-arm call)."""
        from cooke.robot import eef_interface as ex
        from cooke.robot import model_robot_eef as me

        moves = {} if xyz_world is None else {side: (xyz_world, (yaw, pitch, roll))}
        moves.update(also or {})
        targets, jaws = {}, {}
        for arm, (xyz, (a_yaw, a_pitch, a_roll)) in moves.items():
            t = self.task_point(xyz)
            values = dict(x=t[0], y=t[1], z=t[2], pitch_deg=float(a_pitch), roll_deg=float(a_roll),
                          yaw_deg=float(a_yaw))  # fmt: skip
            targets[arm] = me.tcp_from_values(self.frame, self.robot, values)
        if gripper is not None:
            jaws[side] = float(gripper)
        motion, _, status = self.executor.plan(targets, jaws)
        if motion is None:
            self.calls.append(dict(note=note, refused=status))
            return False, status
        if motion.steps > int(np.ceil(ex.MAX_DURATION_S * ex.CONTROL_HZ)):
            self.calls.append(dict(note=note, refused="over the 10 s playout cap"))
            return False, "too_long"
        self.executor.start(motion, float(self.data.time))
        for arm, (xyz, _) in moves.items():
            self.target[arm] = np.asarray(xyz, float).copy()
        outcome = None
        for _ in range(int(20 / self.dt)):
            self.tick()
            if not self.executor.busy:
                outcome = self.executor.last_outcome
                break
        status = (outcome or {}).get(side, ("done", ""))
        self.calls.append(dict(note=note, outcome=list(status) if outcome else "jaw only"))
        return True, status

    def shift(self, side, delta_world, note="", gripper=None):
        """Move the tcp by ``delta_world`` keeping its measured orientation (as commanded)."""
        pos, _ = self.executor.measured_tcp(side)
        return self.go(side, pos + np.asarray(delta_world, float), *self.pose[side], gripper=gripper, note=note)

    def rot_for(self, yaw, pitch=0.0, roll=0.0) -> np.ndarray:
        from cooke.robot import model_robot_eef as me

        values = dict(x=0.0, y=0.0, z=0.0, pitch_deg=pitch, roll_deg=roll, yaw_deg=float(yaw))
        return me.tcp_from_values(self.frame, self.robot, values)[1]

    def plan_pose(self, side, vec_world, want_vec, point_world, want_points, sign_free=False, max_deg=4.0,
                  budget=30, also=()):  # fmt: skip
        """A tool pose that turns ``vec_world`` (a direction fixed in the hand now, e.g. a held stick) to within
        ``max_deg`` of ``want_vec`` and brings ``point_world`` (a point fixed in the hand) to the first of
        ``want_points`` the arm reaches: ((yaw, pitch, roll), tcp target), or None. The nearest to top-down and to the
        current yaw first; reachability by the executor's IK probe (no collision check; the move itself checks), also
        at the target shifted by each of ``also`` (world offsets, e.g. the push that follows)."""
        tcp, rot = self.executor.measured_tcp(side)
        local_vec = rot.T @ np.asarray(vec_world, float)
        local_point = rot.T @ (np.asarray(point_world, float) - tcp)
        current = self.pose.get(side, (0.0,))[0]
        cos_max = np.cos(np.radians(max_deg))
        found = []
        for pitch in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0):
            for roll in (0.0, 15.0, -15.0, 30.0, -30.0):
                for yaw in np.arange(-180.0, 180.0, 2.5):
                    r = self.rot_for(yaw, pitch, roll)
                    c = float((r @ local_vec) @ want_vec)
                    if (abs(c) if sign_free else c) < cos_max:
                        continue
                    turn = abs((yaw - current + 180.0) % 360.0 - 180.0)
                    found.append((abs(pitch) + abs(roll) + 0.3 * turn, (float(yaw), pitch, roll), r))
        found.sort(key=lambda f: f[0])
        reachable = self.executor.probe()
        for _, pose, r in found[:budget]:
            for want in want_points:
                target = np.asarray(want, float) - r @ local_point
                if reachable(side, target, r) and all(reachable(side, target + np.asarray(o), r) for o in also):
                    return pose, target
        return None


def root_body(m, label: str) -> int:
    return m.body(PREFIX + label).id


def geom_named(m, root: int, suffix: str) -> int:
    for g in range(m.ngeom):
        if int(m.body_rootid[m.geom_bodyid[g]]) == root and (m.geom(g).name or "").endswith(suffix):
            return g
    raise KeyError(suffix)


def top_centre(m, d, body: int) -> tuple[np.ndarray, float]:
    pts = collision_points(m, d, body)
    return np.r_[(pts[:, :2].max(0) + pts[:, :2].min(0)) / 2, pts[:, 2].max()], float(np.ptp(pts[:, 2]))


def horiz(v) -> np.ndarray:
    v = np.r_[np.asarray(v, float)[:2], 0.0]
    return v / max(np.linalg.norm(v), 1e-9)


ARMS = {"skewer": "right", "fruit": "left", "sign": 1.0}


def SK() -> str:  # noqa: N802
    return ARMS["skewer"]


def FR() -> str:  # noqa: N802
    return ARMS["fruit"]


FORCE_SKEWER_ARM: str | None = None


def set_arms(p: SkewerProbe, label: str) -> None:
    if FORCE_SKEWER_ARM in ("right", "left"):
        right = FORCE_SKEWER_ARM == "right"
        ARMS.update(skewer="right" if right else "left", fruit="left" if right else "right",
                    sign=1.0 if right else -1.0)  # fmt: skip
        return
    k = p.rule.skewers.index(skewer_of(p, root_body(p.model, label)))
    centre, _, _, _ = p.rule.stick_frame(k)
    handle = p.data.geom_xpos[p.rule.skewers[k].handle]
    right = float(handle[1]) > float(centre[1])
    ARMS.update(skewer="right" if right else "left", fruit="left" if right else "right", sign=1.0 if right else -1.0)


HOLDS_TO_PERSON = [(x, y, z) for z in (0.15, 0.12) for y in (-0.20, -0.16, -0.24) for x in (0.95, 0.92, 0.98)]


def holds():
    """Hold points for the skewer arm in use: v1's HOLDS (right arm, tip toward -y), or HOLDS_TO_PERSON (left arm)."""
    return list(HOLDS) if ARMS["sign"] > 0 else list(HOLDS_TO_PERSON)


def hold_dir() -> np.ndarray:
    """Where the held tip points: toward the fruit arm (v1, -y) or toward the person (v2, -x)."""
    return np.array([0.0, -1.0, 0.0]) if ARMS["sign"] > 0 else np.array([-1.0, 0.0, 0.0])


def reach(p: SkewerProbe, out: Path) -> dict:
    p.reset()
    m, d = p.model, p.data
    labels = [k for k in ("strawberry_1", "grape_green_1", "grape_red_1", "banana_1", "pineapple_1", "melon_1",
                          "kiwi_1", "cherry_tomato_1", "olive_green_1", "watermelon_1", "apple_1", "orange_1", "skewer_robot_1", "skewer_robot_2",
                          "skewer_robot_3", "plate", "saucer", "board_robot")]  # fmt: skip
    rows = {}
    for label in labels:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, PREFIX + label) < 0:
            continue
        top, _ = top_centre(m, d, root_body(m, label))
        row = {}
        for side in ("left", "right"):
            p.pitch, p.yaw = 0.0, 0.0
            at = p.reachable_pose(side, p.task_point(top))
            above = p.reachable_pose(side, p.task_point(top + [0, 0, 0.10]))
            row[side] = dict(at_pitch=None if at is None else at[0], above_pitch=None if above is None else above[0])
        rows[label] = row
        print(
            f"{label:16s} " + "  ".join(f"{s}: at {r['at_pitch']}, +10 cm {r['above_pitch']}" for s, r in row.items())
        )
    (out / "reach.json").write_text(json.dumps(rows, indent=1))
    import imageio.v2 as imageio

    imageio.imwrite(out / "layout_side.png", p.still(np.array([0.66, 0.0, 0.0]), 1.3, 180.0, -35.0))
    imageio.imwrite(out / "layout_top.png", p.still(np.array([0.66, 0.0, 0.0]), 1.4, 180.0, -80.0))
    return rows


def upright(p: SkewerProbe, label: str) -> bool:
    """v3: the skewer stands in a holder (its stick within 45 deg of vertical)."""
    k = p.rule.skewers.index(skewer_of(p, root_body(p.model, label)))
    return abs(float(p.rule.stick_frame(k)[1][2])) > 0.7


def tool_axes(p: SkewerProbe, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(approach, jaw) unit axes in the tcp frame: the direction the tool points (straight down at pitch 0) and the
    direction the fingers open and close along."""
    from cooke.robot import model_robot_eef as me

    arm = p.spec.arms[[a.side for a in p.spec.arms].index(side)]
    _, R0 = me.tcp_from_values(p.frame, p.robot, dict(x=0.0, y=0.0, z=0.0, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0))
    approach = R0.T @ np.array([0.0, 0.0, -1.0])
    site = p.model.site(arm.tcp_site).id
    jaw = p.data.site_xmat[site].reshape(3, 3).T @ p.data.xaxis[p.model.joint(arm.finger_joints[0]).id]
    jaw = jaw - (jaw @ approach) * approach
    return approach / np.linalg.norm(approach), jaw / np.linalg.norm(jaw)


def tool_rotation(p: SkewerProbe, side: str, approach_w, jaw_w) -> np.ndarray:
    """The tcp rotation (world) pointing the tool along ``approach_w`` with the jaw closing along ``jaw_w``."""
    a_l, j_l = tool_axes(p, side)
    a_w = np.asarray(approach_w, float) / np.linalg.norm(approach_w)
    j_w = np.asarray(jaw_w, float) - (np.asarray(jaw_w, float) @ a_w) * a_w
    j_w /= np.linalg.norm(j_w)
    L = np.stack([a_l, j_l, np.cross(a_l, j_l)], axis=1)
    Wm = np.stack([a_w, j_w, np.cross(a_w, j_w)], axis=1)
    return Wm @ L.T


HOLDER_LIFT = 0.12
HOLDER_HOVER = 0.06
HOLDER_TILTS = (75.0, 60.0, 45.0, 30.0, 15.0, 0.0)


JAW_NEIGHBOUR_CLEAR_M = 0.008


def seg_dist(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = np.clip((points - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(points - (a + t[:, None] * ab), axis=1).min())


def jaw_clearance(R, a_l, j_l, half_open: float, tcps, segs) -> float:
    """Least distance (m) from the open jaw's two fingers at each tcp in ``tcps`` (rotation ``R``) to the segments
    ``segs`` (the other skewers' paddles). The YAM finger as measured in the tcp frame (yam_left_tip_*): a pad 2.7 cm
    along the approach (-7..+20 mm), 1.8 cm across, 3.2 mm half thick, at the opening; behind it the finger body,
    6.6 cm along the approach (-65..+1 mm), 4 cm across, 1 cm half thick, centred 9.4 mm outside the pad."""
    if not segs:
        return 1.0
    third = np.cross(a_l, j_l)
    parts = []
    for a_lo, a_hi, across, out, thick in (
        (-0.0073, 0.020, 0.0088, 0.0, 0.0032),
        (-0.065, 0.0008, 0.020, 0.0094, 0.0102),
    ):
        pts = np.array([a * a_l + sgn * (half_open + 0.0032 + out) * j_l + t * third
                        for a in np.linspace(a_lo, a_hi, 8) for sgn in (-1.0, 1.0)
                        for t in np.linspace(-across, across, 5)])  # fmt: skip
        parts.append((pts, thick))
    best = 1.0
    for tcp in tcps:
        for local, thick in parts:
            pts = np.asarray(tcp) + local @ np.asarray(R).T
            for a, b in segs:
                best = min(best, seg_dist(pts, a, b) - thick - 0.0028)
    return best


def tip_xy(p: SkewerProbe, k: int) -> np.ndarray:
    centre, axis, tip_end, _ = p.rule.stick_frame(k)
    return (centre + axis * tip_end)[:2]


def upright_k(p: SkewerProbe, k: int) -> bool:
    return abs(float(p.rule.stick_frame(k)[1][2])) > 0.7


def neighbours_moved(p: SkewerProbe, before: dict, tilt_deg: float = 5.0, move_m: float = 0.01) -> str:
    """'' when every skewer in ``before`` ({name: (stick axis, body position)}) is still as it stood (its stick turned
    less than ``tilt_deg`` and its body moved less than ``move_m``), else which moved and how."""
    out = []
    for j, s in enumerate(p.rule.skewers):
        if s.name not in before:
            continue
        a0, x0 = before[s.name]
        turn = math.degrees(math.acos(float(np.clip(p.rule.stick_frame(j)[1] @ a0, -1.0, 1.0))))
        dx = float(np.linalg.norm(p.data.xpos[s.root] - x0))
        if turn > tilt_deg or dx > move_m:
            out.append(f"{s.name.removeprefix(PREFIX)} turned {turn:.0f} deg, moved {dx * 100:.1f} cm")
    return "; ".join(out)


def pick_skewer_upright(p: SkewerProbe, label: str) -> tuple[bool, str]:
    """v3: take a skewer standing in its holder, as a hand takes a pencil from a cup. The open jaw comes down onto the
    paddle's outer (upper) half from above, nearly along the stick (HOLDER_TILTS: the steepest approach the arm
    reaches; closing across the paddle's width or its thickness), closes, draws the skewer straight up along its own
    stick until the tip is clear of the rim, carries it out away from the cup, then turns it level at the hold point.
    Finger contact only: nothing is attached and no contact is filtered."""
    from scripts.run.fruit_skewer import robot_routine as rr

    m, d = p.model, p.data
    root = root_body(m, label)
    k = p.rule.skewers.index(skewer_of(p, root))
    handle = geom_named(m, root, "handle")
    if FORCE_SKEWER_ARM in ("right", "left"):
        side = FORCE_SKEWER_ARM
    else:
        side = "right" if float(d.xpos[root][1]) > 0 else "left"
    ARMS.update(skewer=side, fruit="left" if side == "right" else "right", sign=1.0 if side == "right" else -1.0)
    hpos = d.geom_xpos[handle].copy()
    hmat = d.geom_xmat[handle].reshape(3, 3)
    wy, wz = hmat[:, 1].copy(), hmat[:, 2].copy()
    others0 = {
        s.name: (p.rule.stick_frame(j)[1].copy(), d.xpos[s.root].copy())
        for j, s in enumerate(p.rule.skewers)
        if s.root != root and upright_k(p, j) and np.linalg.norm(tip_xy(p, j) - tip_xy(p, k)) < 0.10
    }  # fmt: skip  (the same holder only: the person
    axis = p.rule.stick_frame(k)[1]
    grasp = hpos - axis * 0.5 * m.geom_size[handle, 0]
    up = -axis
    p.look = grasp.copy()
    p.pose = {**getattr(p, "pose", {}), SK(): (0.0, 0.0, 0.0)}
    arm = p.spec.arms[[a.side for a in p.spec.arms].index(SK())]
    base_w = d.xpos[m.body(arm.base_body).id].copy()
    options = []
    for close, half in ((wy, m.geom_size[handle, 1]), (wz, m.geom_size[handle, 2])):
        other = np.cross(up, close)
        for sgn in (1.0, -1.0):
            level = sgn * other / np.linalg.norm(other)
            for rank, beta in enumerate(HOLDER_TILTS):
                b = np.radians(beta)
                appr = np.cos(b) * level + np.sin(b) * axis
                toward = float(appr[:2] @ (grasp[:2] - base_w[:2])) / max(np.linalg.norm(grasp[:2] - base_w[:2]), 1e-9)
                options.append((rank, -toward, appr, close, float(half), beta, "width" if close is wy else "thickness"))
    options.sort(key=lambda o: o[:2])
    probe = p.executor.probe()
    segs = []
    for j, s in enumerate(p.rule.skewers):
        if s.root != root and s.name in others0:
            h2 = s.handle
            a2 = p.rule.stick_frame(j)[1]
            c2 = d.geom_xpos[h2]
            segs.append((c2 - a2 * m.geom_size[h2, 0], c2 + a2 * (m.geom_size[h2, 0] + 0.04)))
    a_l, j_l = tool_axes(p, SK())
    feasible = []
    for rank, toward, appr, close, half, beta, across in options:
        R = tool_rotation(p, SK(), appr, close)
        pts = [grasp - appr * HOLDER_HOVER, grasp, grasp + up * HOLDER_LIFT, grasp + up * HOLDER_LIFT + [0, 0, 0.04]]
        if not all(probe(SK(), pt, R) for pt in pts):
            continue
        clear = jaw_clearance(
            R, a_l, j_l, half + JAW_CLEAR, [grasp - appr * f for f in (HOLDER_HOVER, 0.03, 0.0)], segs
        )
        feasible.append((clear, rank, toward, appr, close, half, beta, across, R))
        if clear >= JAW_NEIGHBOUR_CLEAR_M:
            break
    if not feasible:
        return False, "no grasp of the paddle reachable"
    good = [f for f in feasible if f[0] >= JAW_NEIGHBOUR_CLEAR_M]
    clear, _, _, appr, close, half, beta, across, R = good[0] if good else max(feasible, key=lambda f: f[0])
    p.calls.append(dict(note=f"skewer: grasp the paddle from {beta:.0f} deg below level, across its {across} "
                             f"({clear * 1000:.0f} mm from the other skewers)"))  # fmt: skip
    opening = jaw_value(p, SK(), half + JAW_CLEAR)
    ok, status = rr.go_pose(p, SK(), grasp - appr * HOLDER_HOVER + up * 0.02, R, gripper=opening,
                            note="skewer: open beside the paddle")  # fmt: skip
    if not ok:
        return False, f"beside the paddle refused ({status})"
    offset = np.zeros(3)
    for dist in (HOLDER_HOVER, 0.03, 0.015, 0.0):
        ok, status = rr.go_pose(
            p, SK(), grasp - appr * dist + offset, R, note=f"skewer: {dist * 100:.1f} cm from the paddle"
        )
        if not ok:
            return False, f"in around the paddle refused ({status})"
        if dist == 0.0:
            break
        for _ in range(3):
            p.wait(0.3)
            err = (grasp - appr * dist) - p.executor.measured_tcp(SK())[0]
            err -= (err @ appr) * appr
            if np.linalg.norm(err) < 0.0015:
                break
            offset = offset + err
            rr.go_pose(p, SK(), grasp - appr * dist + offset, R, note="skewer: centre on the paddle")
    p.go(SK(), None, 0, gripper=0.0, note="skewer: close")
    p.wait(0.3)
    z0 = float(d.geom_xpos[handle][2])
    for frac in (0.5, 1.0):
        rr.go_pose(p, SK(), grasp + up * HOLDER_LIFT * frac, R, note="skewer: draw it up out of the holder")
    if float(d.geom_xpos[handle][2]) - z0 < 0.07 or not p.finger_touches(SK(), root):
        return False, "skewer not held after drawing it up"
    others = [s.name for s in p.rule.skewers if s.root != root and p.finger_touches(SK(), s.root)]
    if others:
        return False, f"took more than one skewer ({', '.join(n.removeprefix(PREFIX) for n in others)})"
    moved = neighbours_moved(p, others0)
    if moved:
        return False, f"knocked the skewers left in the holder ({moved})"
    rr.go_pose(p, SK(), p.target[SK()] + [0, 0, 0.04], R, note="skewer: up, clear of the holder")
    stick_dir = p.rule.stick_frame(k)[1]
    plan = p.plan_pose(SK(), stick_dir, hold_dir(), d.geom_xpos[handle], holds())
    if plan is None:
        p.hold = p.target[SK()].copy()
        moved = neighbours_moved(p, others0)
        if moved:
            return False, f"knocked the skewers left in the holder ({moved})"
        return p.finger_touches(SK(), root), "held (drawn out of the holder; no listed hold point reachable)"
    p.pose[SK()], target = plan
    ok, status = p.go(SK(), target, *p.pose[SK()], note="skewer: turn it level at the hold")
    p.hold = target.copy()
    p.wait(0.5)
    p.look = d.geom_xpos[geom_named(m, root, "stick")].copy()
    if not ok:
        return False, f"hold pose refused ({status})"
    moved = neighbours_moved(p, others0)
    if moved:
        return False, f"knocked the skewers left in the holder ({moved})"
    return p.finger_touches(SK(), root), "held (taken from the holder)"


def pick_skewer(p: SkewerProbe, label: str) -> tuple[bool, str]:
    m, d = p.model, p.data
    if upright(p, label):
        return pick_skewer_upright(p, label)
    set_arms(p, label)
    root = root_body(m, label)
    handle = geom_named(m, root, "handle")
    hpos = d.geom_xpos[handle].copy()
    hy = d.geom_xmat[handle].reshape(3, 3)[:, 1].copy()
    k = p.rule.skewers.index(skewer_of(p, root))
    grasp = hpos - p.rule.stick_frame(k)[1] * 0.5 * m.geom_size[handle, 0]
    p.look = np.r_[hpos[:2], 0.05]
    yaw = p.best_yaw(SK(), horiz(hy), p.task_point(grasp))
    p.pose = {SK(): (yaw, 0.0, 0.0)}
    opening = jaw_value(p, SK(), float(m.geom_size[handle, 1]) + JAW_CLEAR)
    ok, status = p.go(SK(), grasp + [0, 0, 0.08], yaw, gripper=opening, note="skewer: open above the handle")
    if not ok:
        return False, f"above the handle refused ({status})"
    worktop = float(p.frame.world_point([0.0, 0.0, p.frame.table_z])[2])
    grasp[2] = max(grasp[2], worktop + 0.002 + pad_reach(p, SK()))
    ok, status = descend(p, SK(), grasp, "skewer")
    if not ok:
        return False, f"down refused ({status})"
    p.go(SK(), None, 0, gripper=0.0, note="skewer: close")
    z0 = float(d.geom_xpos[handle][2])
    p.shift(SK(), [0, 0, 0.10], note="skewer: lift")
    if float(d.geom_xpos[handle][2]) - z0 < 0.05 or not p.finger_touches(SK(), root):
        return False, "skewer not held after the lift"
    others = [s.name for s in p.rule.skewers if s.root != root and p.finger_touches(SK(), s.root)]
    if others:
        return False, f"took more than one skewer ({', '.join(n.removeprefix(PREFIX) for n in others)})"
    stick = geom_named(m, root, "stick")
    axis = p.rule.stick_frame(k)[1]
    plan = p.plan_pose(SK(), axis, hold_dir(), d.geom_xpos[handle], holds())
    if plan is None and ARMS["sign"] < 0:
        p.hold = p.target[SK()].copy()
        return p.finger_touches(SK(), root), "held (lifted; no listed hold point reachable)"
    if plan is None:
        return False, "no hold point reachable"
    p.pose[SK()], target = plan
    ok, status = p.go(SK(), target, *p.pose[SK()], note="skewer: hold level, tip toward the left arm")
    p.hold = target.copy()
    p.wait(0.5)
    p.look = d.geom_xpos[stick].copy()
    if not ok:
        return False, f"hold pose refused ({status})"
    return p.finger_touches(SK(), root), "held"


def skewer_of(p: SkewerProbe, root: int):
    return next(s for s in p.rule.skewers if s.root == root)


def pad_reach(p: SkewerProbe, side: str) -> float:
    """How far (m) the finger pads reach below the tcp now (the tool pointing down)."""
    m, d = p.model, p.data
    arm = p.spec.arms[[a.side for a in p.spec.arms].index(side)]
    tcp, _ = p.executor.measured_tcp(side)
    low = tcp[2]
    for body in arm.finger_bodies:
        for g in range(m.ngeom):
            if (
                m.geom_bodyid[g] == m.body(body).id
                and m.geom_contype[g]
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            ):
                corners = (
                    np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
                )
                low = min(low, float((d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
    return float(tcp[2] - low)


def piece_half_width(m, root: int) -> float:
    """Half the piece's width across its channel (the ring's outer face along local y)."""
    g = next(g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == root
             and (m.geom(g).name or "").endswith("ring_py"))  # fmt: skip
    return float(m.geom_pos[g][1] + m.geom_size[g][1])


def jaw_value(p: SkewerProbe, side: str, half_opening: float) -> float:
    """Gripper units (0 closed .. 1 open) that open each finger ``half_opening`` m from the jaw centre (the YAM finger
    joint reads minus the half opening)."""
    arm = p.spec.arms[[a.side for a in p.spec.arms].index(side)]
    return float(np.clip((-half_opening - arm.gripper_closed) / (arm.gripper_open - arm.gripper_closed), 0.0, 1.0))


def kind_of(label: str) -> str:
    return label.rsplit("_", 1)[0] if label.rsplit("_", 1)[-1].isdigit() else label


def resolve(p: SkewerProbe, label: str) -> str:
    """A piece label as given, or for a fruit kind its highest free piece (the easiest to take from the bowl)."""
    m, d = p.model, p.data
    if label in {pc.name.removeprefix(PREFIX) for pc in p.rule.pieces}:
        return label
    same = [pc.root for pc in p.rule.pieces if kind_of(pc.name.removeprefix(PREFIX)) == label and pc.pierced_by is None]
    same = [b for b in same if -0.5 < float(d.xpos[b][2]) < 0.10]
    if not same:
        raise ValueError(f"no {label} left in its bowl")
    return m.body(max(same, key=lambda b: float(d.xpos[b][2]))).name.removeprefix(PREFIX)


def sight(p: SkewerProbe, k: int, i: int, gap: float, label: str, trace: list) -> tuple[bool, str]:
    """Bring piece i's centre onto skewer k's line, its near face ``gap`` in front of the tip: correct the measured
    offset from the commanded point (the soft drives' sag under the load stays the same) until under LINE_TOL."""
    _m, d, rule = p.model, p.data, p.rule
    plug, half = rule.pieces[i].plug, rule.pieces[i].half_len
    for attempt in range(8):
        p.wait(0.5)
        centre, axis, tip_end, _ = rule.stick_frame(k)
        pc = d.geom_xpos[plug].copy()
        rel = pc - centre
        s_now = float(rel @ axis)
        lateral = rel - s_now * axis
        want_s = tip_end + half + gap
        trace.append(round(float(np.linalg.norm(lateral)) * 1000, 2))
        if np.linalg.norm(lateral) < LINE_TOL and abs(s_now - want_s) < 0.002:
            return True, "lined up"
        want = centre + axis * want_s
        ok, status = p.go(FR(), p.target[FR()] + (want - pc), *p.pose[FR()],
                          note=f"{label}: sight {gap * 1000:.0f} mm out ({attempt + 1})")  # fmt: skip
        if not ok:
            return False, f"line-up refused ({status})"
    return True, "lined up (tolerance not reached)"


def descend(p: SkewerProbe, side: str, grasp, note: str):
    """The last approach to a grasp point: the soft drives lag sideways by 1-2 cm on a fast 7 cm descent (measured),
    so stop 3 cm above, take out the measured sideways error (from the commanded point), then go the last 3 cm."""
    pose = p.pose[side]
    p.go(side, grasp + [0, 0, 0.03], *pose, note=f"{note}: 3 cm above")
    for _ in range(3):
        p.wait(0.3)
        err = np.asarray(grasp)[:2] - p.executor.measured_tcp(side)[0][:2]
        if np.linalg.norm(err) < 0.0015:
            break
        p.go(side, p.target[side] + np.r_[err, 0.0], *pose, note=f"{note}: centre above")
    return p.go(side, p.target[side] - [0, 0, 0.03], *pose, note=f"{note}: down")


def pick_piece(p: SkewerProbe, label: str) -> tuple[bool, str]:
    m, d = p.model, p.data
    root = root_body(m, label)
    plug = geom_named(m, root, "plug")
    top, height = top_centre(m, d, root)
    grasp = top - [0, 0, height / 2]
    across = horiz(d.geom_xmat[plug].reshape(3, 3)[:, 1])
    opening = jaw_value(p, FR(), piece_half_width(m, root) + JAW_CLEAR)
    p.look = top.copy()
    for pitch in (0.0, 30.0, -30.0, 45.0, 60.0):
        yaw = p.best_yaw(FR(), across, p.task_point(grasp), pitch)
        p.pose = {**getattr(p, "pose", {}), FR(): (yaw, pitch, 0.0)}
        ok, status = p.go(FR(), grasp + [0, 0, 0.08], yaw, pitch, gripper=opening, note=f"{label}: open above")
        if ok:
            break
    if not ok:
        return False, f"above refused ({status})"
    ok, status = descend(p, FR(), grasp, label)
    if not ok:
        return False, f"down refused ({status})"
    p.go(FR(), None, 0, gripper=0.0, note=f"{label}: close")
    z0 = float(d.xpos[root][2])
    p.grip_log = dict(tcp_above_piece_mm=round((float(p.executor.measured_tcp(FR())[0][2]) - z0) * 1000, 1),
                      touching=p.finger_touches(FR(), root))  # fmt: skip
    for lift in (0.10, 0.08, 0.06, 0.04):
        if p.shift(FR(), [0, 0, lift], note=f"{label}: lift {lift * 100:.0f} cm")[0]:
            break
    rose = float(d.xpos[root][2]) - z0
    if rose < 0.04 or not p.finger_touches(FR(), root):
        return False, f"not held (rose {rose * 1000:.0f} mm)"
    extra = [
        pc.name.removeprefix(PREFIX) for pc in p.rule.pieces if pc.root != root and p.finger_touches(FR(), pc.root)
    ]
    if extra:
        return False, f"took more than one piece ({', '.join(extra)})"
    return True, "held"


def push_on(p: SkewerProbe, label: str, k: int, log: dict) -> tuple[bool, str]:
    """Line piece ``label`` up in front of skewer k's tip, push it on until it is ON_DEPTH past the tip (shoving the
    pieces already on further down), let go and back off."""
    m, d, rule = p.model, p.data, p.rule
    root = root_body(m, label)
    i = next(j for j, pc in enumerate(rule.pieces) if pc.root == root)
    plug = rule.pieces[i].plug
    half = rule.pieces[i].half_len
    centre, axis, tip_end, _ = rule.stick_frame(k)
    chan = d.geom_xmat[plug].reshape(3, 3)[:, 0].copy()
    ahead = [centre + axis * (tip_end + half + LINE_UP + extra) for extra in (0.0, 0.02, 0.04)]
    push = -axis * (LINE_UP + 2 * half + ON_DEPTH + 0.01)
    plan = p.plan_pose(FR(), chan, axis, d.geom_xpos[plug], ahead, sign_free=True, max_deg=3.0, also=[push])
    if plan is None:
        return False, "no line-up pose reachable"
    p.pose[FR()], target = plan
    ok, status = p.go(FR(), target, *p.pose[FR()], note=f"{label}: turn and line up")
    if not ok:
        return False, f"line-up refused ({status})"
    trace = []
    for gap in (LINE_UP, NEAR):
        ok, why = sight(p, k, i, gap, label, trace)
        if not ok:
            return False, why
    centre, axis, tip_end, _ = rule.stick_frame(k)
    pc = d.geom_xpos[plug].copy()
    rel = pc - centre
    lateral = float(np.linalg.norm(rel - (rel @ axis) * axis))
    chan = d.geom_xmat[plug].reshape(3, 3)[:, 0]
    tilt = float(np.degrees(np.arccos(min(1.0, abs(float(chan @ axis))))))
    log.update(lined_up_mm=round(lateral * 1000, 2), tilt_deg=round(tilt, 1), line_up_trace_mm=trace)
    for step in range(4):
        p.go(FR(), p.target[FR()] - axis * STEP, *p.pose[FR()], note=f"{label}: onto the tip {step + 1}")
        if rule.pieces[i].pierced_by == k:
            break
    log.update(pierced=rule.pieces[i].pierced_by == k)
    if rule.pieces[i].pierced_by == k:
        for step in range(12):
            centre, axis, tip_end, _ = rule.stick_frame(k)
            left = float((d.geom_xpos[plug] - centre) @ axis) - (tip_end - half - ON_DEPTH)
            if left < 0.003:
                break
            a = min(left, 2 * STEP) / 2
            ok, status = p.go(FR(), p.target[FR()] - axis * a, *p.pose[FR()], note=f"{label}: push on {step + 1}",
                              also={SK(): (p.target[SK()] + axis * a, p.pose[SK()])})  # fmt: skip
            if not ok:
                ok, status = p.go(FR(), p.target[FR()] - axis * a, *p.pose[FR()],
                                  note=f"{label}: push on {step + 1} (fruit hand only)")  # fmt: skip
            if not ok:
                ok, status = p.go(SK(), p.target[SK()] + axis * a, *p.pose[SK()],
                                  note=f"{label}: push on {step + 1} (skewer hand only)")  # fmt: skip
            if not ok:
                log.update(push=f"stopped {left * 100:.1f} cm short ({status})")
                break
        centre, axis, tip_end, _ = rule.stick_frame(k)
        log.update(depth_mm=round((tip_end - float((d.geom_xpos[plug] - centre) @ axis) - half) * 1000, 1))
    p.go(FR(), None, 0, gripper=1.0, note=f"{label}: let go")
    for up in (0.06, 0.04, 0.025):
        if p.shift(FR(), [0, 0, up], note=f"{label}: back off {up * 100:.1f} cm")[0]:
            break
    p.go(SK(), p.hold, *p.pose[SK()], note="skewer: back to the hold point")
    p.wait(0.5)
    on = rule.pieces[i].pierced_by == k
    return on, "on the stick" if on else "not pierced"


PRESENT = [
    (x, y, z) for z in (0.15, 0.18) for y in (0.02, -0.02, 0.06) for x in (0.72, 0.75)
]


def push_on_by_skewer(p: SkewerProbe, label: str, k: int, log: dict) -> tuple[bool, str]:
    """v2's routine (the skewer arm moves, the fruit arm holds still), as a person may hold a piece up and push the
    skewer through it: the fruit arm lifts the piece to a presentation spot keeping its pick orientation (no turn);
    the skewer arm turns the stick onto the piece's measured channel, its tip LINE_UP in front of the piece, corrects
    by sighting (the measured offset), pushes the stick through in 1 cm steps until the pierce rule reports it and on
    until the piece is ON_DEPTH onto the stick; the fruit arm lets go and backs off. Finger contact only; the pierce
    rule decides, as for any partner."""
    m, d, rule = p.model, p.data, p.rule
    root = root_body(m, label)
    i = next(j for j, pc in enumerate(rule.pieces) if pc.root == root)
    plug, half = rule.pieces[i].plug, rule.pieces[i].half_len
    tried = []
    for spot in PRESENT:
        pc = d.geom_xpos[plug].copy()
        ok, status = p.go(FR(), p.target[FR()] + (np.asarray(spot) - pc), *p.pose[FR()], note=f"{label}: hold it up")
        if not ok:
            tried.append(f"{spot}: hold up refused")
            continue
        p.wait(0.5)
        pc, chan = d.geom_xpos[plug].copy(), d.geom_xmat[plug].reshape(3, 3)[:, 0].copy()
        toward = chan if chan[0] < 0 else -chan
        centre, axis, tip_end, _ = rule.stick_frame(k)
        tip = centre + axis * tip_end
        starts = [pc - toward * (half + LINE_UP + extra) for extra in (0.0, 0.02, 0.04)]
        plan = None
        for max_deg, budget in ((3.0, 120), (6.0, 160)):
            plan = p.plan_pose(SK(), axis, toward, tip, starts, max_deg=max_deg, budget=budget,
                               also=[toward * (LINE_UP + 2 * half + ON_DEPTH + 0.01)])  # fmt: skip
            if plan is not None:
                break
        if plan is None:
            tried.append(f"{spot}: no skewer pose")
            continue
        p.pose[SK()], target = plan
        ok, status = p.go(SK(), target, *p.pose[SK()], note=f"{label}: skewer lined up")
        if ok:
            break
        tried.append(f"{spot}: line-up refused ({status})")
        p.go(SK(), p.hold, *p.pose[SK()], note="skewer: back to the hold point")
    log.update(present_tries=tried)
    if not ok:
        return False, "no presentation spot worked: " + "; ".join(tried)[-300:]
    trace = []
    for gap in (LINE_UP, NEAR):
        for attempt in range(8):
            p.wait(0.5)
            centre, axis, tip_end, _ = rule.stick_frame(k)
            pc = d.geom_xpos[plug].copy()
            rel = pc - centre
            s_now = float(rel @ axis)
            lateral = rel - s_now * axis
            want_s = tip_end + half + gap
            trace.append(round(float(np.linalg.norm(lateral)) * 1000, 2))
            if np.linalg.norm(lateral) < LINE_TOL and abs(s_now - want_s) < 0.002:
                break
            ok, status = p.go(SK(), p.target[SK()] + lateral + axis * (s_now - want_s), *p.pose[SK()],
                              note=f"{label}: sight {gap * 1000:.0f} mm out ({attempt + 1})")  # fmt: skip
            if not ok:
                return False, f"sighting refused ({status})"
    centre, axis, tip_end, _ = rule.stick_frame(k)
    pc = d.geom_xpos[plug].copy()
    rel = pc - centre
    lateral = float(np.linalg.norm(rel - (rel @ axis) * axis))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(float(d.geom_xmat[plug].reshape(3, 3)[:, 0] @ axis))))))
    log.update(lined_up_mm=round(lateral * 1000, 2), tilt_deg=round(tilt, 1), line_up_trace_mm=trace,
               routine="skewer moves")  # fmt: skip
    for step in range(5):
        p.go(SK(), p.target[SK()] + axis * STEP, *p.pose[SK()], note=f"{label}: tip into it {step + 1}")
        if rule.pieces[i].pierced_by == k:
            break
    log.update(pierced=rule.pieces[i].pierced_by == k)
    if rule.pieces[i].pierced_by == k:
        for step in range(12):
            centre, axis, tip_end, _ = rule.stick_frame(k)
            left = float((d.geom_xpos[plug] - centre) @ axis) - (tip_end - half - ON_DEPTH)
            if left < 0.003:
                break
            a = min(left, 2 * STEP) / 2
            ok, status = p.go(SK(), p.target[SK()] + axis * a, *p.pose[SK()], note=f"{label}: through {step + 1}",
                              also={FR(): (p.target[FR()] - axis * a, p.pose[FR()])})  # fmt: skip
            if not ok:
                ok, status = p.go(SK(), p.target[SK()] + axis * 2 * a, *p.pose[SK()],
                                  note=f"{label}: through {step + 1} (skewer arm only)")  # fmt: skip
            if not ok:
                log.update(push=f"stopped {left * 100:.1f} cm short ({status})")
                break
        centre, axis, tip_end, _ = rule.stick_frame(k)
        log.update(depth_mm=round((tip_end - float((d.geom_xpos[plug] - centre) @ axis) - half) * 1000, 1))
    p.go(FR(), None, 0, gripper=1.0, note=f"{label}: let go")
    for up in (0.06, 0.04, 0.025):
        if p.shift(FR(), [0, 0, up], note=f"{label}: back off {up * 100:.1f} cm")[0]:
            break
    for spot in PARK:
        if p.go(FR(), np.asarray(spot) * [1, ARMS["sign"], 1], p.pose[FR()][0], note="fruit arm: step back")[0]:
            break
    p.go(SK(), p.hold, *p.pose[SK()], note="skewer: back to the hold point")
    p.wait(0.5)
    on = rule.pieces[i].pierced_by == k
    return on, "on the stick" if on else "not pierced"


def lay_on_plate(p: SkewerProbe, root: int) -> tuple[bool, str]:
    m, d = p.model, p.data
    plate = root_body(m, "plate")
    dest, _ = top_centre(m, d, plate)
    stick = geom_named(m, root, "stick")
    p.look = dest.copy()
    k = p.rule.skewers.index(skewer_of(p, root))
    axis = p.rule.stick_frame(k)[1]
    hold_z = float(p.executor.measured_tcp(SK())[0][2])
    spots = [np.r_[dest[0] + dx, dest[1] + dy, hold_z] for dx in (0.0, 0.03, 0.05) for dy in (0.0, 0.03, -0.03)]
    plan = p.plan_pose(SK(), axis, np.array([-1.0, 0.0, 0.0]), d.geom_xpos[stick], spots, max_deg=10.0)
    if plan is None:
        board = root_body(m, "board_robot")
        bdest, _ = top_centre(m, d, board)
        spots = [np.r_[bdest[0] + dx, 0.10 + dy, hold_z] for dx in (0.0, -0.03, 0.03) for dy in (0.0, 0.03)]
        plan = p.plan_pose(SK(), axis, np.array([-1.0, 0.0, 0.0]), d.geom_xpos[stick], spots, max_deg=10.0)
        if plan is None:
            return False, "no pose over the plate (or the robot's board) reachable"
        plate, dest = board, bdest
        p.laid_on = "board_robot (the plate is out of the skewer arm's reach)"
    p.pose[SK()], target = plan
    ok, status = p.go(SK(), target, *p.pose[SK()], note="skewer: carry over the plate")
    if not ok:
        return False, f"carry refused ({status})"
    lows = [float(collision_points(m, d, root)[:, 2].min())]
    lows += [float(collision_points(m, d, pc.root)[:, 2].min()) for pc in p.rule.pieces if pc.pierced_by is not None]
    low = min(lows)
    drop = low - (dest[2] + 0.008)
    for u in (1.0, 0.7, 0.4):
        if p.shift(SK(), [0, 0, -max(drop, 0.0) * u], note=f"skewer: lower {u:.0%}")[0]:
            break
    p.go(SK(), None, 0, gripper=1.0, note="skewer: let go")
    p.shift(SK(), [0, 0, 0.08], note="skewer: back off")
    for spot in PARK:
        if p.go(SK(), np.asarray(spot) * [1, -ARMS["sign"], 1], p.pose[SK()][0], note="skewer arm: step back")[0]:
            break
    p.wait(1.5)
    pts = collision_points(m, d, plate)
    lo, hi = pts.min(0), pts.max(0)
    c = d.geom_xpos[stick]
    on = bool(lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1] and c[2] < hi[2] + 0.03)
    where = getattr(p, "laid_on", "the plate")
    return on, f"on {where}" if on else f"missed {where} (stick centre {np.round(c, 3).tolist()})"


def demo(p: SkewerProbe, order: list[str], skewer: str, out: Path) -> dict:
    started = time.time()
    p.reset()
    m, d, rule = p.model, p.data, p.rule
    result = dict(order_asked=order, skewer=skewer, phases=[])
    ok, why = pick_skewer(p, skewer)
    result["phases"].append(dict(phase="pick and hold the skewer", ok=ok, why=why))
    if ok:
        k = rule.skewers.index(skewer_of(p, root_body(m, skewer)))
        for j, label in enumerate(order):
            label = resolve(p, label)
            log = dict(phase=f"piece {j + 1}: {label}")
            got, why = pick_piece(p, label)
            log.update(picked=got, why=why, grip=getattr(p, "grip_log", None))
            if got:
                routine = push_on_by_skewer if ARMS["skewer"] == "left" else push_on
                on, why = routine(p, label, k, log)
                log.update(ok=on, why=why)
            else:
                log.update(ok=False)
            result["phases"].append(log)
            print(f"  {log}", flush=True)
        for spot in PARK:
            if p.go(FR(), np.asarray(spot) * [1, ARMS["sign"], 1], p.pose[FR()][0], note="fruit arm: step back")[0]:
                break
        ok, why = lay_on_plate(p, root_body(m, skewer))
        result["phases"].append(dict(phase="lay the skewer on the plate", ok=ok, why=why))
    order_read = rule.order()
    name = next(s.name for s in rule.skewers if s.root == root_body(m, skewer))
    result.update(order_read=[n.removeprefix(PREFIX) for n in order_read[name]], events=rule.events,
                  calls=p.calls, sim_s=round(float(d.time), 1), wall_s=round(time.time() - started, 1),
                  warnings=int(d.warning.number.sum()) - p.warnings0)  # fmt: skip
    result["order_matches"] = [kind_of(n) for n in result["order_read"]] == [kind_of(n) for n in order]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(SCENARIO))
    ap.add_argument("--order", nargs="+", default=["strawberry", "pineapple", "grape_red"])
    ap.add_argument("--skewer", default="skewer_robot_1")
    ap.add_argument(
        "--skewer-arm",
        default=None,
        choices=["right", "left"],
        help="the arm that holds the skewer (default: the arm on the handle's side)",
    )
    ap.add_argument("--out", default=str(ROOT / "logs/cooke_fruit_skewer_v1/day1"))
    ap.add_argument("--reach", action="store_true")
    ap.add_argument("--no-avatar", dest="avatar", action="store_false")
    a = ap.parse_args()
    global FORCE_SKEWER_ARM
    FORCE_SKEWER_ARM = a.skewer_arm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = SkewerProbe(Path(a.scenario), avatar=a.avatar)
    if a.reach:
        reach(p, out)
        return
    result = demo(p, a.order, a.skewer, out)
    _write_video(p.frames, out / "pierce_demo.mp4")
    (out / "demo.json").write_text(json.dumps(result, indent=1, default=float))
    import imageio.v2 as imageio

    plate, _ = top_centre(p.model, p.data, root_body(p.model, "plate"))
    imageio.imwrite(out / "pierce_demo_plate.png", p.still(plate, 0.42, 20.0, -42.0))
    for ph in result["phases"]:
        print(ph.get("phase"), ph.get("ok"), ph.get("why"))
    print("order read:", result["order_read"], "matches:", result["order_matches"])
    print("wrote", out / "pierce_demo.mp4")


if __name__ == "__main__":
    main()
