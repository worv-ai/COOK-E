"""The scripted YAM skewering routine on a fruit-skewer layout (``FRUIT_SCENARIO``).

As the plate is on the left side of the dual YAM arm, the left arm holds the skewer while the right
hand performs the fine-grained manipulation to insert the fruits on it; after the fruits are inserted, the robot
puts the fruit skewer on the left plate. v2 stays as it is (the robot's skewers lie with their handles at
-y). The robot gets no physics help of any kind: the skewer and the pieces are held by finger contact only, every move
goes through the model path (model_robot_exec.EefExecutor: IK, the penetration guard), the pierce rule decides.

Four hand-picked holds hit missing IK or the two elbows touching, so the holds are SEARCHED (kinematics only,
no physics, on a scratch copy of the state):

- the left arm's hold: the skewer's tip in a clear zone between the arms, 10-25 cm above the trays, its direction
  (yaw) and its roll about the stick, given the measured grasp of the skewer in the left jaw (after the real pick);
- the right arm's approach: the held piece's channel along the stick (either sign), the jaw's roll about the channel,
  given the measured grasp of the piece in the right jaw;
- scored on the right arm's IK along the whole line-up and push path (every waypoint converges, a joint margin), the
  arm-to-arm clearance on every waypoint (MuJoCo geom distances between every left-arm and every right-arm collision
  geom, >= 3 cm), and the left arm's reach to the plate afterwards.

The best holds are written once (``<out>/holds.json``) and reused. Per piece the routine re-scores the top holds with
that piece's actual grasp and moves the skewer to the best one when the current hold does not serve it.

    PYTHONPATH=. MUJOCO_GL=osmesa python scripts/run/fruit_skewer/robot_routine.py --search
    PYTHONPATH=. MUJOCO_GL=osmesa python scripts/run/fruit_skewer/robot_routine.py --order pineapple watermelon banana \\
        [--run-name run_00] [--no-video]
    PYTHONPATH=. MUJOCO_GL=osmesa python scripts/run/fruit_skewer/robot_routine.py --runs 5   # reliability, one process each
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from scripts.run.fruit_skewer import robot_moves as demo  # noqa: E402

SCENARIO = ROOT / os.environ.get("FRUIT_SCENARIO", "configs/scenarios/cooke_fruit_skewer_v2.yaml")
OUT = ROOT / "logs" / SCENARIO.stem / "robot_routine"
SKEWER = "skewer_robot_1"
CLEAR_M = 0.03
PUSH_STEP_M = 0.005
JOINT_MARGIN = 0.08
TIP_X = (0.70, 0.75, 0.80)
TIP_Y = (-0.12, -0.06, 0.0, 0.06)
TIP_UP = (0.10, 0.15, 0.20, 0.25)
TIP_YAW = (90.0, 135.0, 180.0, 225.0, 45.0)
ROLLS = tuple(float(r) for r in range(0, 360, 45))
APPROACH_ROLLS = tuple(range(0, 360, 20))
PATH_GAPS = (0.035, 0.025, 0.006, 0.0, -0.01, -0.02, -0.035)
ORDERS = [
    ["pineapple", "watermelon", "banana"],
    ["grape_red", "orange", "pineapple"],
    ["watermelon", "strawberry", "grape_red"],
    ["banana", "apple", "pineapple"],
    ["orange", "grape_red", "strawberry"],
]


class Kin:
    """IK, FK and arm-to-arm clearance on a scratch MjData (nothing live is written)."""

    def __init__(self, p: demo.SkewerProbe):
        self.p, self.m = p, p.model
        self.ex = p.executor
        self.s = mujoco.MjData(self.m)
        self.jac = (np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)))
        tr = self.ex.tracker
        self.arm = {side: tr.arms[self.ex.index(side)] for side in ("left", "right")}
        self.geoms = {}
        for side in ("left", "right"):
            idx = self.ex.index(side)
            self.geoms[side] = [g for g in range(self.m.ngeom) if tr.body_arm[int(self.m.geom_bodyid[g])] == idx
                                and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]  # fmt: skip
        self.fromto = np.zeros(6)
        self.sync()

    def sync(self) -> None:
        self.s.qpos[:] = self.p.data.qpos
        mujoco.mj_kinematics(self.m, self.s)

    def fk(self, side, q):
        arm = self.arm[side]
        self.s.qpos[arm.qadr] = q
        mujoco.mj_kinematics(self.m, self.s)
        return self.s.site_xpos[arm.site].copy(), self.s.site_xmat[arm.site].reshape(3, 3).copy()

    def ik(self, side, pos, rot, seeds, iterations=60):
        """Joints reaching (pos, rot) from the first converging seed, or None (2 mm, 1 deg)."""
        arm = self.arm[side]
        for seed in seeds:
            q = self.ex._ik(self.s, arm, np.asarray(seed, float).copy(), pos, rot, iterations, self.jac)
            p, r = self.fk(side, q)
            err_r = float(np.degrees(np.linalg.norm(Rotation.from_matrix(rot @ r.T).as_rotvec())))
            if np.linalg.norm(p - pos) < 0.002 and err_r < 1.0:
                return q
        return None

    def margin(self, side, q) -> float:
        arm = self.arm[side]
        return float(np.min(np.minimum(q - arm.low, arm.high - q)))

    def clearance(self, q_left, q_right, cap=0.06) -> float:
        """The least distance between any left-arm and any right-arm collision geom (m, capped at ``cap``)."""
        self.s.qpos[self.arm["left"].qadr] = q_left
        self.s.qpos[self.arm["right"].qadr] = q_right
        mujoco.mj_kinematics(self.m, self.s)
        best = cap
        for a in self.geoms["left"]:
            for b in self.geoms["right"]:
                d = mujoco.mj_geomDistance(self.m, self.s, a, b, best, self.fromto)
                if d < best:
                    best = d
        return float(best)

    def seeds(self, side):
        arm = self.arm[side]
        rng = np.random.default_rng(3 if side == "left" else 5)
        return [self.p.data.qpos[arm.qadr].copy(), arm.home] + [
            np.clip(arm.home + rng.normal(0.0, 0.5, arm.home.shape), arm.low, arm.high) for _ in range(4)
        ]


def rot_about(axis, deg):
    return Rotation.from_rotvec(np.asarray(axis, float) * math.radians(deg)).as_matrix()


def skewer_grasp(p, k):
    """The held skewer in the left tcp frame: (tip point, stick axis, middle point) in tcp coordinates."""
    tcp, R = p.executor.measured_tcp("left")
    centre, axis, tip_end, back = p.rule.stick_frame(k)
    tip = centre + axis * tip_end
    mid = centre + axis * 0.5 * (tip_end + back)
    return dict(tip=R.T @ (tip - tcp), axis=R.T @ axis, mid=R.T @ (mid - tcp))


def piece_grasp(p, plug, half):
    """The held piece in the right tcp frame: (channel centre, channel axis) in tcp coordinates."""
    tcp, R = p.executor.measured_tcp("right")
    d = p.data
    return dict(c=R.T @ (d.geom_xpos[plug] - tcp), chan=R.T @ d.geom_xmat[plug].reshape(3, 3)[:, 0], half=float(half))


def hold_pose(sg, tip_w, yaw_deg, roll_deg):
    """The left tcp (pos, rot) that puts the held stick's tip at ``tip_w`` pointing along world yaw, rolled about the
    stick: the tcp frame's stick axis is turned onto the wanted direction, then rolled about it."""
    want = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0.0])
    R_align = Rotation.align_vectors([want], [sg["axis"]])[0].as_matrix()
    R = rot_about(want, roll_deg) @ R_align
    return tip_w - R @ sg["tip"], R, want


def approach_poses(pg, tip_w, axis_w, sign, roll_deg):
    """Right tcp poses along the line-up and push path: the piece's channel along ``sign * axis`` (the piece travels
    along -axis onto the stick), the jaw rolled about the channel, the piece's centre at each PATH_GAPS position."""
    chan_w = sign * axis_w
    R_align = Rotation.align_vectors([chan_w], [pg["chan"]])[0].as_matrix()
    R = rot_about(chan_w, roll_deg) @ R_align
    poses = []
    for gap in PATH_GAPS:
        c = tip_w + axis_w * (pg["half"] + gap)
        poses.append((c - R @ pg["c"], R))
    return poses


def score_right(kin, q_left, tip_w, axis_w, pg, rolls=APPROACH_ROLLS):
    """Best right-arm approach for a hold: (score, sign, roll, joint path, min clearance) or None. Every waypoint must
    converge (warm-started), keep JOINT_MARGIN and CLEAR_M; score = min clearance + 0.2 * min joint margin."""
    best = None
    for sign, roll in itertools.product((1.0, -1.0), rolls):
        poses = approach_poses(pg, tip_w, axis_w, sign, roll)
        seeds = kin.seeds("right")
        path, clear, marg = [], 1.0, 10.0
        for pos, rot in poses:
            q = kin.ik("right", pos, rot, seeds if not path else [path[-1]] + seeds[:2])
            if q is None:
                break
            marg = min(marg, kin.margin("right", q))
            if marg < JOINT_MARGIN:
                break
            clear = min(clear, kin.clearance(q_left, q))
            if clear < CLEAR_M:
                break
            path.append(q)
        if len(path) < len(poses):
            continue
        score = clear + 0.2 * marg
        if best is None or score > best[0]:
            best = (score, sign, roll, path, clear)
    return best


def plate_reach(kin, q_left, sg, plate_c, hold_z):
    """True when the left arm can bring the stick's middle over the plate (some yaw) at the hold height. v3: also
    rolled about the stick (ROLLS), as lay_on_plate tries: a skewer taken from the holder sits along the jaw, and
    the unrolled pose was out of reach for every hold."""
    for yaw in range(0, 360, 30):
        want = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        for roll in (0.0,):
            R = rot_about(want, roll) @ Rotation.align_vectors([want], [sg["axis"]])[0].as_matrix()
            pos = np.r_[plate_c[:2], hold_z] - R @ sg["mid"]
            if kin.ik("left", pos, R, [q_left] + kin.seeds("left")[:2]) is not None:
                return True
    return False


def search_holds(p, k, pg, top=8, log=print):
    """All holds (TIP_X x TIP_Y x TIP_UP x TIP_YAW x ROLLS) scored for the right arm with grasp ``pg``; the best."""
    kin = Kin(p)
    sg = skewer_grasp(p, k)
    sc_top = max(demo.top_centre(p.model, p.data, demo.root_body(p.model, f"bowl_{f}"))[0][2]
                 for f in ("pineapple", "melon", "banana", "kiwi"))  # fmt: skip
    plate_c, _ = demo.top_centre(p.model, p.data, demo.root_body(p.model, "plate"))
    found, tried, left_ok = [], 0, 0
    t0 = time.time()
    for x, y, up, yaw, roll in itertools.product(TIP_X, TIP_Y, TIP_UP, TIP_YAW, ROLLS):
        tried += 1
        tip = np.array([x, y, sc_top + up])
        pos, R, axis = hold_pose(sg, tip, yaw, roll)
        q_left = kin.ik("left", pos, R, kin.seeds("left"))
        if q_left is None or kin.margin("left", q_left) < JOINT_MARGIN:
            continue
        left_ok += 1
        best = score_right(kin, q_left, tip, axis, pg, rolls=APPROACH_ROLLS[::2])
        if best is None:
            continue
        found.append(dict(tip=tip.tolist(), yaw=yaw, roll=roll, up=up, q_left=q_left.tolist(), left_pos=pos.tolist(),
                          left_rot=R.tolist(), score=round(best[0], 4), clearance=round(best[4], 4),
                          sign=best[1], approach_roll=best[2]))  # fmt: skip
    found.sort(key=lambda c: -c["score"])
    for c in found[: 3 * top]:
        c["plate"] = plate_reach(kin, np.array(c["q_left"]), sg, plate_c, c["tip"][2])
    good = [c for c in found if c.get("plate")][:top]
    log(f"hold search: {tried} holds, {left_ok} the left arm reaches, {len(found)} the right arm serves with >= "
        f"{CLEAR_M * 100:.0f} cm clearance; best {len(good)} kept ({time.time() - t0:.0f} s)")  # fmt: skip
    return good, dict(tried=tried, left_ok=left_ok, right_ok=len(found))


def go_pose(p, side, pos, rot, gripper=None, note=""):
    """One move to a tcp pose (the model path: IK, the guard), played to the end; (ok, status)."""
    jaws = {} if gripper is None else {side: float(gripper)}
    motion, _, status = p.executor.plan({side: (np.asarray(pos, float), np.asarray(rot, float))}, jaws)
    if motion is None:
        p.calls.append(dict(note=note, refused=status))
        return False, status
    p.executor.start(motion, float(p.data.time))
    p.target[side] = np.asarray(pos, float).copy()
    p.rot_cmd = {**getattr(p, "rot_cmd", {}), side: np.asarray(rot, float).copy()}
    for _ in range(int(20 / p.dt)):
        p.tick()
        if not p.executor.busy:
            break
    out = (p.executor.last_outcome or {}).get(side, ("done", ""))
    p.calls.append(dict(note=note, outcome=list(out)))
    return True, out


def shift_pose(p, side, delta, note=""):
    pos, _ = p.executor.measured_tcp(side)
    return go_pose(p, side, p.target[side] + np.asarray(delta, float), p.rot_cmd[side], note=note)


def park_right(p):
    for spot in demo.PARK:
        if p.go("right", np.asarray(spot) * [1, -1, 1], p.pose["right"][0], note="right arm: step back")[0]:
            return True
    return False


def skewer_piece(p, k, label, holds, state, log):
    """Right arm: pick ``label``, choose the hold for this grasp (re-scored), move the skewer there if needed, line
    the piece up along the stick (closed loop on the measured poses), push it on (1 cm steps until the pierce rule
    reports it, then on to ON_DEPTH; the left arm draws the stick back half of each later step), let go, back off."""
    m, d, rule = p.model, p.data, p.rule
    root = demo.root_body(m, label)
    i = next(j for j, pc in enumerate(rule.pieces) if pc.root == root)
    plug, half = rule.pieces[i].plug, rule.pieces[i].half_len
    row = dict(piece=label)
    if state.get("hold") is not None and state.get("park") is not None:
        ok_park, _ = go_pose(p, "left", *state["park"], note="skewer: aside while the right arm picks")
        if ok_park:
            state["hold"] = None
    tries = []
    for attempt in range(3):
        ok, why = demo.pick_piece(p, label)
        tries.append(f"{label}: {why}")
        if ok:
            break
        p.go("right", None, 0, gripper=1.0, note=f"{label}: open")
        p.shift("right", [0, 0, 0.06], note=f"{label}: back off")
        kind = demo.kind_of(label)
        others = [pc for pc in rule.pieces if demo.kind_of(pc.name.removeprefix(demo.PREFIX)) == kind
                  and pc.pierced_by is None and pc.name.removeprefix(demo.PREFIX) not in
                  [t.split(":")[0] for t in tries]]  # fmt: skip
        if not others:
            break
        label = others[0].name.removeprefix(demo.PREFIX)
        root = demo.root_body(m, label)
        i = next(j for j, pc in enumerate(rule.pieces) if pc.root == root)
        plug, half = rule.pieces[i].plug, rule.pieces[i].half_len
    row.update(piece=label, picked=ok, pick=why, pick_tries=tries, grip=getattr(p, "grip_log", None))
    if not ok:
        park_right(p)
        return False, f"pick: {why}", row
    pg = piece_grasp(p, plug, half)
    kin = Kin(p)
    sg = skewer_grasp(p, k)
    order = sorted(range(len(holds)), key=lambda j: (j != state.get("hold"), -holds[j]["score"]))
    choice = None
    for j in order:
        h = holds[j]
        q_left = np.array(h["q_left"]) if j != state.get("hold") else d.qpos[kin.arm["left"].qadr].copy()
        pos, R, axis = hold_pose(sg, np.array(h["tip"]), h["yaw"], h["roll"])
        q_left = kin.ik("left", pos, R, [q_left] + kin.seeds("left")[:2])
        if q_left is None:
            continue
        best = score_right(kin, q_left, np.array(h["tip"]), axis, pg)
        if best is not None:
            choice = (j, best, pos, R, axis)
            break
    if choice is None:
        row.update(why="no hold serves this grasp")
        p.go("right", None, 0, gripper=1.0, note=f"{label}: put it back (no hold serves it)")
        park_right(p)
        return False, "no hold serves this grasp", row
    j, best, pos, R, axis = choice
    row.update(hold=j, approach_roll=best[2], sign=best[1], planned_clearance_m=round(best[4], 4))
    if j != state.get("hold"):
        p.shift("right", [0, 0, 0.04], note=f"{label}: lift while the skewer moves")
        ok, status = go_pose(p, "left", pos, R, note=f"skewer: to hold {j}")
        if not ok:
            go_pose(p, "left", pos + [0, 0, 0.06], R, note=f"skewer: to hold {j} (from above)")
            ok, status = go_pose(p, "left", pos, R, note=f"skewer: to hold {j}")
        if not ok and "collision" in str(status):
            p.shift("right", [0.0, 0.08, 0.04], note=f"{label}: out of the skewer's way")
            ok, status = go_pose(p, "left", pos, R, note=f"skewer: to hold {j}")
        if not ok:
            row.update(why=f"skewer move refused ({status})")
            return False, f"skewer move refused ({status})", row
        state["hold"] = j
        state["hold_pose"] = (pos, R)
    centre, axis, tip_end, _ = rule.stick_frame(k)
    tip = centre + axis * tip_end
    poses = approach_poses(pg, tip, axis, best[1], best[2])
    p_pre, R_pre = poses[0]
    ok, status = go_pose(p, "right", p_pre + [0, 0, 0.05], R_pre, note=f"{label}: above the line-up")
    if ok:
        ok, status = go_pose(p, "right", p_pre, R_pre, note=f"{label}: line up 3.5 cm out")
    if not ok:
        row.update(why=f"line-up refused ({status})")
        p.go("right", None, 0, gripper=1.0, note=f"{label}: let go")
        park_right(p)
        return False, f"line-up refused ({status})", row
    trace = []
    for gap in (0.025, demo.NEAR):
        for attempt in range(8):
            p.wait(0.4)
            centre, axis, tip_end, _ = rule.stick_frame(k)
            pc = d.geom_xpos[plug].copy()
            want = centre + axis * (tip_end + half + gap)
            rel = pc - centre
            lateral = rel - (rel @ axis) * axis
            trace.append(round(float(np.linalg.norm(lateral)) * 1000, 2))
            err = want - pc
            if np.linalg.norm(lateral) < demo.LINE_TOL and abs(float(err @ axis)) < 0.002:
                break
            ok, status = go_pose(p, "right", p.target["right"] + err, p.rot_cmd["right"],
                                 note=f"{label}: sight {gap * 1000:.0f} mm ({attempt + 1})")  # fmt: skip
            if not ok:
                break
    centre, axis, tip_end, _ = rule.stick_frame(k)
    rel = d.geom_xpos[plug] - centre
    lateral = float(np.linalg.norm(rel - (rel @ axis) * axis))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(float(d.geom_xmat[plug].reshape(3, 3)[:, 0] @ axis))))))
    row.update(lined_up_mm=round(lateral * 1000, 2), tilt_deg=round(tilt, 1), sight_trace_mm=trace)
    for step in range(10):
        centre, axis, tip_end, _ = rule.stick_frame(k)
        rel = d.geom_xpos[plug] - centre
        lateral = rel - (rel @ axis) * axis
        go_pose(p, "right", p.target["right"] - axis * PUSH_STEP_M - lateral, p.rot_cmd["right"],
                note=f"{label}: onto the tip")  # fmt: skip
        p.wait(0.15)
        if rule.pieces[i].pierced_by == k:
            break
    row.update(pierced=rule.pieces[i].pierced_by == k)
    if rule.pieces[i].pierced_by == k:
        for step in range(14):
            centre, axis, tip_end, _ = rule.stick_frame(k)
            rel = d.geom_xpos[plug] - centre
            left = float(rel @ axis) - (tip_end - half - demo.ON_DEPTH)
            if left < 0.003 or rule.pieces[i].pierced_by != k:
                break
            lateral = rel - (rel @ axis) * axis
            ok, status = go_pose(p, "right", p.target["right"] - axis * min(left, 0.01) - lateral, p.rot_cmd["right"],
                                 note=f"{label}: push on {step + 1}")  # fmt: skip
            p.wait(0.1)
            if not ok:
                row.update(push=f"stopped {left * 100:.1f} cm short ({status})")
                break
        centre, axis, tip_end, _ = rule.stick_frame(k)
        row.update(depth_mm=round((tip_end - float((d.geom_xpos[plug] - centre) @ axis) - half) * 1000, 1))
    opening = demo.jaw_value(p, "right", demo.piece_half_width(m, root) + demo.JAW_CLEAR)
    p.go("right", None, 0, gripper=opening, note=f"{label}: let go")
    for up in (0.06, 0.04, 0.025):
        if shift_pose(p, "right", [0, 0, up], note=f"{label}: back off")[0]:
            break
    park_right(p)
    p.wait(0.5)
    on = rule.pieces[i].pierced_by == k
    return on, ("on the stick" if on else "not pierced"), row


def run(order, out: Path, name: str, video: bool = True, holds_file: Path | None = None) -> dict:
    started = time.time()
    p = demo.SkewerProbe(SCENARIO, avatar=video)
    demo.FORCE_SKEWER_ARM = "left"
    p.reset()
    if not video:
        p.render = lambda: np.zeros((2, 2, 3), np.uint8)
    m, d, rule = p.model, p.data, p.rule
    result = dict(run=name, order_asked=order, skewer=SKEWER, phases=[])
    log_lines = []

    def log(s):
        log_lines.append(s)
        print(f"{name}: {s}", flush=True)

    ok, why = pick_and_lift(p)
    result["phases"].append(dict(phase="pick the skewer (left arm)", ok=ok, why=why))
    k = rule.skewers.index(demo.skewer_of(p, demo.root_body(m, SKEWER)))
    holds = None
    holds_file = holds_file or (out / "holds.json")
    if ok:
        if holds_file.exists():
            holds = json.loads(holds_file.read_text())["holds"]
            log(f"reusing {len(holds)} searched holds from {holds_file.name}")
        else:
            label = demo.resolve(p, "pineapple")
            got, _ = demo.pick_piece(p, label)
            if got:
                i = next(j for j, pc in enumerate(rule.pieces) if pc.root == demo.root_body(m, label))
                pg = piece_grasp(p, rule.pieces[i].plug, rule.pieces[i].half_len)
                holds, stats = search_holds(p, k, pg, log=log)
                holds_file.write_text(json.dumps(dict(holds=holds, stats=stats, grasp={kk: (v.tolist() if hasattr(
                    v, "tolist") else v) for kk, v in pg.items()}), indent=1))  # fmt: skip
                bowl, _ = demo.top_centre(m, d, demo.root_body(m, "bowl_pineapple"))
                p.go("right", bowl + [0, 0, 0.06] + (p.target["right"] - d.xpos[demo.root_body(m, label)]),
                     *p.pose["right"], note="probe piece back over its bowl")  # fmt: skip
                p.go("right", None, 0, gripper=1.0, note="probe piece: let go")
                park_right(p)
        if not holds:
            result["phases"].append(dict(phase="hold search", ok=False, why="no hold found"))
    if ok and holds and "holder" in why:
        parked = park_after_holder_pick(p, k)
        knock = getattr(p, "park_knock", "")
        result["phases"].append(dict(phase="turn it level at the side (left arm)", ok=parked is not None and not knock,
                                     why=("parked" if parked else "no side pose reachable")
                                     + (f"; knocked the skewers left in the holder ({knock})" if knock else "")))  # fmt: skip
    tcp, R_now = p.executor.measured_tcp("left")
    state = dict(hold=None, hold_pose=None, park=(p.target["left"].copy(), R_now))
    if holds:
        result["phases"].append(dict(phase="holds", ok=True, why=f"{len(holds)} searched holds", best=holds[0]))
        for j, fruit in enumerate(order):
            label = demo.resolve(p, fruit)
            on, why, row = skewer_piece(p, k, label, holds, state, log)
            row.update(phase=f"piece {j + 1}: {label}", ok=on, why=why)
            result["phases"].append(row)
            log(f"piece {j + 1} {label}: {why}")
        ok, why = lay_on_plate(p, k)
        result["phases"].append(dict(phase="lay the skewer on the plate (left arm)", ok=ok, why=why))
    name_full = rule.skewers[k].name
    result.update(order_read=[n.removeprefix(demo.PREFIX) for n in rule.order()[name_full]], events=rule.events,
                  calls=p.calls, sim_s=round(float(d.time), 1), wall_s=round(time.time() - started, 1),
                  warnings=int(d.warning.number.sum()) - p.warnings0, log=log_lines)  # fmt: skip
    kinds = [demo.kind_of(n) for n in result["order_read"]]
    result["pieces_on"] = len(kinds)
    result["in_order"] = kinds == order[: len(kinds)] and len(kinds) == len(order)
    plate = [ph for ph in result["phases"] if ph.get("phase", "").startswith("lay the skewer")]
    result["on_plate"] = bool(plate and plate[0]["ok"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(exist_ok=True)
    (out / "runs" / f"{name}.json").write_text(json.dumps(result, indent=1, default=float))
    if video:
        demo._write_video(p.frames, out / "runs" / f"{name}.mp4")
    log(f"done: {result['pieces_on']} on {kinds}, in order {result['in_order']}, on the plate {result['on_plate']}")
    return result


def lay_on_plate(p, k) -> tuple[bool, str]:
    """The left arm lays the skewer on the plate (the robot's left): the stick's middle over the plate at the hold
    height, any yaw the IK reaches (the most level one first), then straight down until its lowest point (stick or a
    piece) is 8 mm over the plate, open, back off, step aside."""
    m, d, rule = p.model, p.data, p.rule
    kin = Kin(p)
    sg = skewer_grasp(p, k)
    plate, _ = demo.top_centre(m, d, demo.root_body(m, "plate"))
    tcp, R_now = p.executor.measured_tcp("left")
    z = max(float(tcp[2]), plate[2] + 0.12)
    found = []
    for yaw in sorted(range(0, 360, 15), key=lambda y: abs(((y - 180) + 180) % 360 - 180)):
        want = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        for roll in ROLLS:
            R = rot_about(want, roll) @ Rotation.align_vectors([want], [sg["axis"]])[0].as_matrix()
            pos = np.r_[plate[:2], z] - R @ sg["mid"]
            q = kin.ik("left", pos, R, kin.seeds("left"))
            if q is not None and kin.ik("left", pos - [0, 0, 0.10], R, [q]) is not None:
                found.append((pos, R, yaw))
                break
        if len(found) >= 1:
            break
    if not found:
        return False, "no left-arm pose over the plate"
    status = None
    for pos, R, yaw in found:
        ok, status = go_pose(p, "left", pos, R, note="skewer: over the plate")
        if not ok:
            ok, status = go_pose(p, "left", pos + [0, 0, 0.05], R, note="skewer: over the plate (higher)")
        if ok:
            break
    if not ok:
        return False, f"carry refused ({status})"
    root = demo.root_body(m, SKEWER)
    lows = [float(demo.collision_points(m, d, root)[:, 2].min())]
    lows += [float(demo.collision_points(m, d, pc.root)[:, 2].min()) for pc in rule.pieces if pc.pierced_by == k]
    drop = min(lows) - (plate[2] + 0.008)
    for u in (1.0, 0.7, 0.4):
        if go_pose(p, "left", p.target["left"] - [0, 0, max(drop, 0.0) * u], R, note=f"skewer: lower {u:.0%}")[0]:
            break
    p.go("left", None, 0, gripper=1.0, note="skewer: let go")
    for up in (0.08, 0.05, 0.03):
        if shift_pose(p, "left", [0, 0, up], note="skewer: back off")[0]:
            break
    p.wait(1.5)
    pts = demo.collision_points(m, d, demo.root_body(m, "plate"))
    lo, hi = pts.min(0), pts.max(0)
    c, _, _, _ = rule.stick_frame(k)
    on = bool(lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1] and c[2] < hi[2] + 0.03)
    return on, (f"on the plate (laid at yaw {yaw} deg)" if on else f"missed the plate ({np.round(c, 3).tolist()})")


PARK_TIPS = [(x, y, z) for z in (0.15, 0.12, 0.18) for y in (-0.20, -0.24, -0.16) for x in (0.80, 0.84, 0.76)]
PARK_YAWS = (180.0, 200.0, 160.0, 220.0)


def park_after_holder_pick(p, k) -> tuple | None:
    """v3: a skewer drawn out of the holder hangs below the jaw (the jaw holds it along the stick). Turn it level at a
    side hold (the stick's tip toward the person, out over the robot's left, as v2's side hold after the flat pick)
    found by IK over PARK_TIPS x PARK_YAWS x ROLLS with this grasp. Returns the (pos, rot) it parks at, or None."""
    others0 = {
        s.name: (p.rule.stick_frame(j)[1].copy(), p.data.xpos[s.root].copy())
        for j, s in enumerate(p.rule.skewers)
        if j != k and demo.upright_k(p, j) and "robot" in s.name
    }  # fmt: skip  (the robot's own holder; the person's skewers are his to move)
    p.park_knock = ""
    tops = [float(demo.collision_points(p.model, p.data, s.root)[:, 2].max())
            for j, s in enumerate(p.rule.skewers) if s.name in others0]  # fmt: skip
    if tops:
        centre, axis, tip_end, _ = p.rule.stick_frame(k)
        rise = max(tops) + 0.03 - float((centre + axis * tip_end)[2])
        if rise > 0:
            for frac in (1.0, 0.6):
                if shift_pose(p, "left", [0.0, 0.0, rise * frac], note="skewer: up over the other skewers")[0]:
                    break
    kin = Kin(p)
    sg = skewer_grasp(p, k)
    q_now = p.data.qpos[kin.arm["left"].qadr].copy()
    worktop = float(p.frame.world_point([0.0, 0.0, p.frame.table_z])[2])
    for (x, y, z), yaw, roll in itertools.product(PARK_TIPS, PARK_YAWS, ROLLS):
        pos, R, _ = hold_pose(sg, np.array([x, y, worktop + z]), yaw, roll)
        q = kin.ik("left", pos, R, [q_now] + kin.seeds("left"))
        if q is None or kin.margin("left", q) < JOINT_MARGIN:
            continue
        ok, _ = go_pose(p, "left", pos, R, note="skewer: turn it level at the side")
        if not ok:
            ok, _ = go_pose(p, "left", pos + [0, 0, 0.05], R, note="skewer: turn it level at the side (higher)")
            if ok:
                ok, _ = go_pose(p, "left", pos, R, note="skewer: turn it level at the side")
        if ok:
            p.wait(0.5)
            p.park_knock = demo.neighbours_moved(p, others0)
            return pos, R
    return None


def present_handle(p, k, side, spots, want, note="robot: hold the skewer out", middle=False) -> tuple[bool, str]:
    """v3: the arm holding skewer k (taken from the holder: the jaw along the stick) brings the paddle's middle to the
    first of ``spots`` it reaches, the stick level along ``want`` (rolled about it as the IK allows; Kin, no physics),
    then moves there (the model path). demo's plan_pose only tilts the tool up to 45 deg, too little for this grasp."""
    kin = Kin(p)
    tcp, R_tcp = p.executor.measured_tcp(side)
    _, axis, _, _ = p.rule.stick_frame(k)
    handle = p.data.geom_xpos[p.rule.skewers[k].handle]
    if middle:
        handle = p.rule.stick_frame(k)[0]
    a_loc, h_loc = R_tcp.T @ axis, R_tcp.T @ (handle - tcp)
    q_now = p.data.qpos[kin.arm[side].qadr].copy()
    want = np.asarray(want, float) / np.linalg.norm(want)
    for spot in spots:
        for roll in ROLLS:
            R = rot_about(want, roll) @ Rotation.align_vectors([want], [a_loc])[0].as_matrix()
            pos = np.asarray(spot, float) - R @ h_loc
            q = kin.ik(side, pos, R, [q_now] + kin.seeds(side))
            if q is None or kin.margin(side, q) < JOINT_MARGIN:
                continue
            ok, status = go_pose(p, side, pos, R, note=note)
            if ok:
                return True, "held out"
    return False, "no pose holds it out there"


def pick_and_lift(p):
    """demo.pick_skewer (left arm, the handle's side; then demo's v2 hold)."""
    return demo.pick_skewer(p, SKEWER)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", nargs="+", default=ORDERS[0])
    ap.add_argument("--run-name", default="run_00")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-video", dest="video", action="store_false")
    ap.add_argument("--search", action="store_true", help="only (re)search the holds (deletes holds.json first)")
    ap.add_argument("--runs", type=int, default=0, help="reliability: this many runs of ORDERS, one process each")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.search:
        (out / "holds.json").unlink(missing_ok=True)
        run(a.order, out, "search", video=False)
        return
    if a.runs:
        jobs = [(f"run_{j:02d}", ORDERS[j % len(ORDERS)]) for j in range(a.runs)]
        running, queue = {}, list(jobs)
        while queue or running:
            while queue and len(running) < min(a.workers, 4):
                name, order = queue.pop(0)
                log = open(out / "runs" / f"{name}.log", "w") if (out / "runs").mkdir(exist_ok=True) is None else None
                cmd = ["timeout", "3000", sys.executable, str(Path(__file__).resolve()), "--order", *order,
                       "--run-name", name, "--out", str(out)] + ([] if a.video else ["--no-video"])  # fmt: skip
                running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
            time.sleep(5)
            for name, (proc, log) in list(running.items()):
                if proc.poll() is not None:
                    log.close()
                    del running[name]
        summarize(out)
        return
    run(a.order, out, a.run_name, video=a.video)


def summarize(out: Path) -> dict:
    rows = []
    for f in sorted((out / "runs").glob("run_*.json")):
        r = json.loads(f.read_text())
        rows.append(dict(run=r["run"], order=r["order_asked"], read=r["order_read"], pieces_on=r["pieces_on"],
                         in_order=r["in_order"], on_plate=r["on_plate"], sim_s=r["sim_s"],
                         why=[ph.get("why") for ph in r["phases"] if ph.get("phase", "").startswith("piece")]))  # fmt: skip
    total = sum(len(r["order"]) for r in rows)
    on = sum(r["pieces_on"] for r in rows)
    data = dict(runs=rows, pieces_on=on, pieces_asked=total, rate=round(on / max(total, 1), 3),
                in_order=sum(r["in_order"] for r in rows), on_plate=sum(r["on_plate"] for r in rows))  # fmt: skip
    (out / "runs.json").write_text(json.dumps(data, indent=1))
    print(json.dumps({k: v for k, v in data.items() if k != "runs"}))
    return data


if __name__ == "__main__":
    main()
