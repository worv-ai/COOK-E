"""Free headless check of the person's skewer skills (tasks/fruit_skewer/skills.py), cooke_fruit_skewer_v1.

One scene: the YAM probe's (fruit_skewer.robot_moves.SkewerProbe: the dual YAM on its real drives through the model path,
the pierce rule once per control tick) with the scripted GR1 person driven as by ``--gr1-control scripted`` (the body's
joint targets on the GR1's position drives, 10 ms ticks, the waist stiffened x8). World.tick steps both, so a
scripted robot partner (fruit_skewer.robot_moves's blocking YAM moves) and the person's skill run in the same physics.

    PYTHONPATH=. MUJOCO_GL=egl python scripts/run/fruit_skewer/skills_world.py [--skills A,B] [--trials 10]
"""

from __future__ import annotations

import argparse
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
import yaml  # noqa: E402

from scripts.run.fruit_skewer.robot_moves import SkewerProbe  # noqa: E402
from cooke.human.scripted_human import _subtree  # noqa: E402

SCENARIO = ROOT / os.environ.get("FRUIT_SCENARIO", "configs/tasks/fruit-skewer/scene.yaml")
FPS = 12
W, H = 640, 480
WAIST_STIFFNESS = 8.0
ARM_STIFFNESS = float(os.environ.get("FRUIT_ARM_STIFFNESS", "4.0"))
CONTACT_POLICY = os.environ.get("FRUIT_PERSON_CONTACT_POLICY") == "1"


def bind_contact_policy(policy, owner: str, human) -> None:
    """(Re)bind one person's executor to the world's ContactPolicy (a reset builds a new executor)."""
    policy.humans = [(o, h) for o, h in policy.humans if o != owner]
    policy._refresh_keys.pop(owner, None)
    policy.bind(owner, human)


class World(SkewerProbe):
    """SkewerProbe plus the scripted GR1 person (FruitSkills) stepped every tick; frames go to ``recorder``."""

    def __init__(self, avatar: bool = True):
        from cooke.human.gr1_mobile_base import stiffen_waist

        super().__init__(SCENARIO, avatar=avatar)
        import copy

        from cooke.tasks.fruit_skewer.skills import stiffen_arms

        self.model = copy.deepcopy(self.model)
        self.data = mujoco.MjData(self.model)
        stiffen_waist(self.model, WAIST_STIFFNESS)
        stiffen_arms(self.model, ARM_STIFFNESS)
        m = self.model
        self.gr1_act = []
        for u in range(m.nu):
            if m.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_JOINT:
                name = m.joint(int(m.actuator_trnid[u, 0])).name
                if not name.startswith("yam_"):
                    self.gr1_act.append((u, name))
        self.skills = None
        self.recorder = None
        self.watch = None
        self.specs = yaml.safe_load(SCENARIO.read_text())["objects"]
        self.contact_policy = None
        if CONTACT_POLICY:
            from cooke.human.contact_rules import ContactPolicy

            self.contact_policy = ContactPolicy(self.model)

    def bind_person(self, human, owner: str = "person") -> None:
        if self.contact_policy is not None:
            bind_contact_policy(self.contact_policy, owner, human)

    def reset(self, jitter_seed: int | None = None):
        """Home keyframe and a settle; ``jitter_seed``: the GR1 starts a little off its spot (+-2 cm, +-3 deg,
        seeded: the sandwich check's --jitter), so trials differ."""
        from cooke.tasks.fruit_skewer.skills import FruitSkills

        self.skills = None
        self.model.body_gravcomp[_subtree(self.model, self.model.body("base").id)] = 1.0
        super().reset()
        self.home_ctrl = self.model.key("home").ctrl.copy()
        self.jitter = None
        if jitter_seed is not None:
            rng = np.random.default_rng(1000 + int(jitter_seed))
            m, d = self.model, self.data
            self.jitter = {}
            for name, amp in (("gr1_mobile_x", 0.02), ("gr1_mobile_y", 0.02), ("gr1_mobile_yaw", math.radians(3.0))):
                delta = float(rng.uniform(-amp, amp))
                d.qpos[m.joint(name).qposadr[0]] += delta
                for u, jn in self.gr1_act:
                    if jn == name:
                        self.home_ctrl[u] += delta
                self.jitter[name] = round(delta, 4)
            mujoco.mj_forward(m, d)
            for _ in range(int(0.4 / self.dt)):
                self.tick()
        self.skills = FruitSkills(self.model, self.data, self.rule, specs=self.specs)
        self.bind_person(self.skills.human)
        hold = {}
        self.skills.human.update(hold)
        self.frames = []

    def tick(self):
        _m, d = self.model, self.data
        if self.skills is not None:
            hold = {}
            row = self.skills.update(hold, self.dt)
            if row is not None:
                self.last_row = row
            for u, name in self.gr1_act:
                d.ctrl[u] = hold.get(name, self.home_ctrl[u])
        targets = {}
        self.executor.update(targets, float(d.time))
        for joint, q in targets.items():
            for actuator in self.joint_actuators.get(joint, ()):
                d.ctrl[actuator] = q
        if self.contact_policy is not None:
            self.contact_policy.refresh()
        self.physics_guard().step(self.substeps)
        if self.fixtures is not None:
            self.fixtures.step(self.dt)
        if self.rule is not None:
            self.rule.update(self.dt)
        if self.watch is not None:
            self.watch(self)
        if self.recorder is not None:
            self.recorder(self)

    def run_skill(self, task: str, max_s: float = 90.0, max_wall_s: float = 1200.0, partner=None) -> dict:
        """Start ``task`` and tick until it reports (or the caps); returns its row. ``partner(world)`` (the scripted
        robot) is called every tick from this loop; it may make blocking robot moves (they tick the world)."""
        why = self.skills.start(task)
        if why is not None:
            return dict(task=task, ok=False, result=f"could not start: {why}", sim_s=0.0)
        self.last_row = None
        t0, wall0 = float(self.data.time), time.time()
        warnings0 = int(self.data.warning.number.sum())
        self.unstable = False
        while self.last_row is None and self.data.time - t0 < max_s and time.time() - wall0 < max_wall_s:
            self.tick()
            if partner is not None and self.last_row is None:
                partner(self)
            if int(self.data.warning.number.sum()) > warnings0 or self.data.time < t0:
                self.unstable = True
                self.skills.current = None
                return dict(
                    task=task,
                    ok=False,
                    result="physics went unstable (MuJoCo reset the simulation)",
                    sim_s=round(float(self.data.time) - t0, 1),
                    wall_s=round(time.time() - wall0, 1),
                )
        row = self.last_row or dict(task=task, ok=False, result=f"still running after {max_s:.0f} s "
                                                               f"({self.skills.phase()})")  # fmt: skip
        if self.last_row is None:
            self.skills.current = None
        row["sim_s"] = round(float(self.data.time) - t0, 1)
        row["wall_s"] = round(time.time() - wall0, 1)
        return row


OFFER_HANDLE_AT = (0.68, 0.10, 0.16)
OFFER_HOLDER_UP_M = 0.08


class RobotOffersSkewer:
    """The YAM's right arm picks one of its skewers by the handle's outer half (fruit_skewer.robot_moves's pick) and holds it
    out level in the hand-over area (setup); during the person's skill it opens its jaw once the person has held the
    skewer for 0.5 s and backs off."""

    def __init__(self, skewer: str):
        self.skewer, self.state, self.since = skewer, "offer", None

    def setup(self, w: World) -> tuple[bool, str]:
        from scripts.run.fruit_skewer import robot_moves as demo

        ok, why = demo.pick_skewer(w, self.skewer)
        if not ok:
            return False, f"robot pick: {why}"
        k = w.skills.scene.k_of(self.skewer)
        _, axis, _, _ = w.rule.stick_frame(k)
        handle = w.data.geom_xpos[w.rule.skewers[k].handle]
        z = w.skills.scene.worktop_z()
        arm, sign = demo.SK(), demo.ARMS["sign"]
        spots = [np.array([OFFER_HANDLE_AT[0] + dx, sign * OFFER_HANDLE_AT[1], z + OFFER_HANDLE_AT[2]])
                 for dx in (0, 0.02)]  # fmt: skip
        if "holder" in why:
            from scripts.run.fruit_skewer import robot_routine as rr

            from cooke.tasks.fruit_skewer import skills as fs
            from cooke.tasks.fruit_skewer import grasp_search

            spots = [s_ + np.array([0.0, 0.0, OFFER_HOLDER_UP_M]) for s_ in spots]
            ok, why = rr.present_handle(w, k, arm, spots, np.array([0.0, -sign, 0.0]))
            w.wait(1.0)
            if ok:
                c = w.skills.scene.centre(self.skewer)
                err = np.r_[fs.HANDOVER_XY - c[:2], z + 0.15 - c[2]]
                if np.linalg.norm(err) > 0.02:
                    rr.shift_pose(w, arm, err, note="robot: its middle over the hand-over spot")
                w.wait(1.0)
            return ok, why
        plan = w.plan_pose(arm, axis, np.array([0.0, -sign, 0.0]), handle, spots, max_deg=5.0, budget=20)
        if plan is None:
            return False, "robot cannot reach the hand-over spot"
        w.pose[arm], target = plan
        ok, status = w.go(arm, target, *w.pose[arm], note="robot: hold the skewer out")
        w.wait(1.2)
        return ok, "held out" if ok else f"hold out refused ({status})"

    def __call__(self, w: World) -> None:
        if self.state != "offer":
            return
        if self.skewer in w.skills.human.attached:
            self.since = self.since if self.since is not None else float(w.data.time)
            if w.data.time - self.since > 0.5:
                from scripts.run.fruit_skewer import robot_moves as demo

                self.state = "letting go"
                w.go(demo.SK(), None, 0, gripper=1.0, note="robot: let go")
                w.shift(demo.SK(), [0.06, 0.0, 0.03], note="robot: back off")
                self.state = "done"
        else:
            self.since = None


class RobotTakesSkewer:
    """The YAM's right arm takes a skewer the person holds out: once the skewer is held still in the hand-over area for
    0.8 s, the jaw comes down on the paddle's free outer half and closes; when the person has let go it lifts a little
    (fruit_skewer.robot_moves's moves; finger contact only)."""

    def __init__(self, skewer: str):
        self.skewer, self.state, self.since = skewer, "watch", None

    def __call__(self, w: World) -> None:
        from scripts.run.fruit_skewer import robot_moves as demo
        from cooke.tasks.fruit_skewer import skills as fs

        sc, h = w.skills.scene, w.skills.human
        if self.state == "watch":
            ready = self.skewer in h.attached and fs.in_handover_area(sc, self.skewer) and fs.still(sc, self.skewer)
            if not ready:
                self.since = None
                return
            self.since = self.since if self.since is not None else float(w.data.time)
            if w.data.time - self.since < 0.8:
                return
            self.state = "reaching"
            ok = False
            for arm, grasp, half_open, part, pose in self.choose(w):
                self.arm, self.part = arm, part
                opening = demo.jaw_value(w, arm, half_open + demo.JAW_CLEAR)
                w.pose = {**getattr(w, "pose", {}), arm: (pose[1], pose[0], pose[2])}
                ok, _ = w.go(
                    arm, grasp + [0, 0, 0.04], pose[1], pose[0], pose[2], gripper=opening, note="robot: open above"
                )
                if ok:
                    ok, _ = demo.descend(w, arm, grasp, f"robot: {part}")
                if ok:
                    w.go(arm, None, 0, gripper=0.0, note="robot: close")
                    break
                w.go(arm, None, 0, gripper=0.2, note="robot: jaw back")
            self.state = "holding" if ok else "gave up"
        elif self.state == "holding" and self.skewer not in h.attached:
            w.wait(0.3)
            w.shift(self.arm, [0.0, 0.0, 0.03], note="robot: lift a little")
            self.state = "done"

    def choose(self, w: World):
        """[(arm, grasp point, half jaw opening, part, (pitch, yaw))] of the free parts of the skewer an arm reaches
        (top-down or tilted, at the point and 4 cm above), in order: the paddle's outer half unless the person holds
        the paddle, then bare stick points beyond his hand, clear of pieces."""
        from scripts.run.fruit_skewer import robot_moves as demo
        from cooke.tasks.fruit_skewer import skills as fs

        sc, h = w.skills.scene, w.skills.human
        sw = w.rule.skewers[sc.k_of(self.skewer)]
        centre, axis, tip_end, back = sc.stick(self.skewer)
        _, _, half_h, _, _ = sc.handle(self.skewer)
        inner = back + 2 * half_h
        person_s = fs.stick_coord(sc, self.skewer, fs.measured_pinch(h, h.attached[self.skewer][0]))[0]
        spans = [(fs.stick_coord(sc, self.skewer, sc.plug_pose(p)[0])[0], sc.half_len(p)) for p in sc.on(self.skewer)]
        cands = []
        if person_s > inner + 0.02:
            cands.append((sc.handle_point(self.skewer, "outer"), float(w.model.geom_size[sw.handle, 1]), "handle"))
        for s_at in np.arange(max(person_s, inner) + 0.05, tip_end - 0.012, 0.015):
            if all(abs(s_at - c) > hl + 0.015 for c, hl in spans):
                cands.append((centre + axis * s_at, sw.radius, "stick"))
        thin = demo.horiz(np.cross([0.0, 0.0, 1.0], axis))
        out = []
        prefer = demo.SK() if demo.ARMS["sign"] < 0 else None
        for grasp, half_open, part in cands:
            for arm in sorted(("right", "left"), key=lambda a: (a != prefer, abs(grasp[1] - (0.3 if a == "right"
                                                                                           else -0.3)))):  # fmt: skip
                pose = self.common_pose(w, arm, grasp, thin, rolls=(0.0,) if prefer == "left" else None)
                if os.environ.get("FRUIT_DEBUG"):
                    print("CAND", part, arm, np.round(grasp, 3), pose)
                if pose is not None:
                    out.append((arm, grasp, half_open, part, pose))
        return out[:6]

    @staticmethod
    def common_pose(w: World, arm: str, grasp, thin, rolls=None):
        """(pitch, yaw) of one tool tilt the arm's IK reaches both at ``grasp`` and 4 cm above it, or None. ``rolls``
        (0,) keeps the jaw's closing axis level."""
        from scripts.run.yam_pick_probe import PITCHES
        from cooke.robot import model_robot_eef as me

        probe = w.executor.probe()
        for roll in rolls or (0.0, 15.0, -15.0, 30.0, -30.0):
            for pitch in PITCHES:
                yaw = w.best_yaw(arm, thin, w.task_point(grasp), pitch)
                ok = True
                for p in (grasp, np.asarray(grasp) + [0, 0, 0.04]):
                    t = w.task_point(p)
                    values = dict(x=t[0], y=t[1], z=t[2], pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw)
                    ok = ok and probe(arm, *me.tcp_from_values(w.frame, w.robot, values))
                if ok:
                    return pitch, yaw, roll
        return None


class RobotOffersPiece:
    """The YAM's left arm picks a piece of ``kind`` from its bowl (fruit_skewer.robot_moves's top-down pick, finger contact
    only) and holds it out at the hand-over spot, the tool tilted toward the robot so there is room above it for the
    person's fingers (setup); it opens once the person has held the piece for 0.5 s and backs off."""

    def __init__(self, kind: str):
        self.kind, self.state, self.since, self.piece = kind, "offer", None, None

    def setup(self, w: World) -> tuple[bool, str]:
        from scripts.run.fruit_skewer import robot_moves as demo
        from cooke.tasks.fruit_skewer import skills as fs

        self.piece = demo.resolve(w, self.kind)
        ok, why = demo.pick_piece(w, self.piece)
        if not ok:
            return False, f"robot pick: {why}"
        sc = w.skills.scene
        spot = np.r_[fs.HANDOVER_XY, sc.worktop_z() + fs.PIECE_HANDOVER_UP_M]
        yaw = w.pose["left"][0]
        for pitch in (45.0, 60.0, 30.0, 0.0):
            ok, status = w.go("left", spot + (w.target["left"] - sc.centre(self.piece)), yaw, pitch,
                              note="robot: hold the piece out")  # fmt: skip
            if ok:
                break
        w.wait(1.2)
        return ok, "held out" if ok else f"hold out refused ({status})"

    def __call__(self, w: World) -> None:
        if self.state != "offer":
            return
        if self.piece in w.skills.human.attached:
            self.since = self.since if self.since is not None else float(w.data.time)
            if w.data.time - self.since > 0.5:
                w.go("left", None, 0, gripper=1.0, note="robot: let go")
                w.shift("left", [0.06, 0.0, 0.03], note="robot: back off")
                self.state = "done"
        else:
            self.since = None


class RobotTakesPiece:
    """The YAM takes a piece the person holds out: once held still in the hand-over area for 0.8 s, a jaw closes
    across the two faces his pinch leaves free (tilted from the robot's side), then lifts a little after he lets go."""

    def __init__(self):
        self.state, self.since, self.piece, self.arm = "watch", None, None, None

    def __call__(self, w: World) -> None:
        from scripts.run.fruit_skewer import robot_moves as demo
        from cooke.tasks.fruit_skewer import skills as fs

        sc, h = w.skills.scene, w.skills.human
        if self.state == "watch":
            held = [p for p in h.attached if p in sc.pieces]
            if not held or not (fs.in_handover_area(sc, held[0]) and fs.still(sc, held[0])):
                self.since = None
                return
            self.since = self.since if self.since is not None else float(w.data.time)
            if w.data.time - self.since < 0.8:
                return
            self.piece = held[0]
            self.state = "reaching"
            side = h.attached[self.piece][0]
            opp = fs.actual_wrist(h, side) @ h.natural.index_pinches[side].at(h.natural.bowl_grasps[side][1])[1]
            thin = demo.horiz(np.cross([0.0, 0.0, 1.0], demo.horiz(opp)))
            lo, hi = sc.box(self.piece)
            grasp = 0.5 * (lo + hi) - [0.0, 0.0, 0.003]
            half_open = 0.5 * float(np.abs(thin[:2]) @ (hi - lo)[:2])
            ok = False
            for arm in sorted(("left", "right"), key=lambda a: abs(grasp[1] - (0.3 if a == "right" else -0.3))):
                pose = RobotTakesSkewer.common_pose(w, arm, grasp, thin)
                if pose is None:
                    continue
                self.arm = arm
                opening = demo.jaw_value(w, arm, half_open + demo.JAW_CLEAR)
                w.pose = {**getattr(w, "pose", {}), arm: (pose[1], pose[0], pose[2])}
                ok, _ = w.go(
                    arm, grasp + [0, 0, 0.04], pose[1], pose[0], pose[2], gripper=opening, note="robot: open above"
                )
                if ok:
                    ok, _ = demo.descend(w, arm, grasp, "robot: piece")
                if ok:
                    w.go(arm, None, 0, gripper=0.0, note="robot: close")
                    break
            self.state = "holding" if ok else "gave up"
        elif self.state == "holding" and self.piece not in h.attached:
            w.wait(0.3)
            w.shift(self.arm, [0.03, 0.0, 0.03], note="robot: lift a little")
            self.state = "done"


def _robot_row(w: World, task: str, fn) -> dict:
    """Run a scripted robot step ``fn(w, info) -> (ok, why)`` (blocking YAM moves, physics only, finger contact only)
    as a row like a person skill's, with the sandwich bystander rule (any other prop moved > 2 cm or tipped > 15 deg)."""
    from cooke.human import human_skills as sk

    sc = w.skills.scene
    t0, wall0 = float(w.data.time), time.time()
    warnings0 = int(w.data.warning.number.sum())
    info, track = {}, {}
    state = {}

    def watch(world):
        if "before" in state:
            sk.track_bystanders(sc, state["before"], track)

    def begin(item):
        state["before"] = sk.all_bystanders(sc, item)
        info["item"] = item

    info["begin"] = begin
    w.watch = watch
    try:
        ok, why = fn(w, info)
    except Exception as exc:  # noqa: BLE001 - a scripted step that crashes is a failed step, recorded
        ok, why = False, f"crashed: {type(exc).__name__}: {exc}"
    finally:
        w.watch = None
    info.pop("begin", None)
    if int(w.data.warning.number.sum()) > warnings0 or w.data.time < t0:
        ok, why = False, "physics went unstable (MuJoCo reset the simulation)"
        w.unstable = True
    hits = track.get("knocked", [])
    row = dict(task=task, ok=bool(ok and not hits), result=why + (f"; KNOCKED: {', '.join(hits)}" if hits else
               "; nothing else moved"), info=info, track={k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in track.items()}, sim_s=round(float(w.data.time) - t0, 1),
               wall_s=round(time.time() - wall0, 1), calls=w.calls[-40:])  # fmt: skip
    return row


def robot_put_on_saucer(kind: str):
    """The YAM's left (fruit) arm picks a piece of ``kind`` from its bowl (fruit_skewer.robot_moves's pick: straight down or
    tilted, the jaw across the channel), carries it over the saucer, lowers it to SAUCER_GAP_M above the floor (the
    3 cm stop and sideways correction of the demo's descent), opens and backs off."""

    def step(w: World, info: dict):
        from scripts.run.fruit_skewer import robot_moves as demo
        from cooke.tasks.fruit_skewer import skills as fs

        sc = w.skills.scene
        piece = demo.resolve(w, kind)
        info["begin"](piece)
        ok, why = demo.pick_piece(w, piece)
        if not ok:
            return False, f"robot pick: {why}"
        lo, hi = sc.box(piece)
        c = 0.5 * (lo + hi)
        want_c = sc.saucer_spot() + [0.0, 0.0, (c[2] - lo[2]) + fs.SAUCER_GAP_M]
        b = demo.root_body(w.model, piece)
        up_axis = w.data.xmat[b].reshape(3, 3)[:, 2].copy()
        plan = None
        for rise in (0.06, 0.045, 0.03):
            plan = w.plan_pose("left", up_axis, np.array([0.0, 0.0, 1.0]), c, [want_c + [0, 0, rise]], max_deg=35.0,
                               budget=80, also=[[0.0, 0.0, -rise]])  # fmt: skip
            if plan is not None:
                break
        if plan is None:
            return False, "no tool pose carries it over the saucer (IK probe)"
        w.pose["left"], target = plan
        ok, status = w.go("left", target, *w.pose["left"], note="robot: over the saucer")
        if not ok:
            return False, f"carry over the saucer refused ({status})"
        info["carry_pose"] = [round(float(v), 1) for v in w.pose["left"]]
        tcp_off = w.target["left"] - sc.centre(piece)
        lo, hi = sc.box(piece)
        want_c = sc.saucer_spot() + [0.0, 0.0, (sc.centre(piece)[2] - lo[2]) + fs.SAUCER_GAP_M]
        goal = want_c + tcp_off
        goal[2] = max(goal[2], sc.saucer_spot()[2] + 0.003 + demo.pad_reach(w, "left"))
        ok, status = demo.descend(w, "left", goal, "robot: onto the saucer")
        if not ok:
            return False, f"lowering refused ({status})"
        opening = demo.jaw_value(w, "left", demo.piece_half_width(w.model, demo.root_body(w.model, piece)) +
                                 demo.JAW_CLEAR)  # fmt: skip
        w.go("left", None, 0, gripper=opening, note="robot: let go")
        w.wait(0.3)
        for up in (0.06, 0.04, 0.025):
            if w.shift("left", [0, 0, up], note="robot: back off")[0]:
                break
        w.wait(1.0)
        info.update(piece=piece, off_mm=round(float(np.linalg.norm(sc.centre(piece)[:2] - sc.saucer_spot()[:2])) *
                                              1000, 1))  # fmt: skip
        for _ in range(4):
            if fs.still(sc, piece):
                break
            w.wait(0.5)
        flags = dict(on_saucer=sc.on_saucer(piece), jaw_touch=sc.finger_touch(piece), still=fs.still(sc, piece),
                     low_mm=round((float(sc.box(piece)[0][2]) - sc.saucer_spot()[2]) * 1000, 1))  # fmt: skip
        info.update(flags)
        on = flags["on_saucer"] and not flags["jaw_touch"] and flags["still"]
        return on, (f"{kind} on the saucer ({info['off_mm']:.0f} mm from its middle)" if on else
                    f"{kind} NOT on the saucer ({flags})")  # fmt: skip

    return step


def robot_pick_from_saucer(w: World, label: str) -> tuple[bool, str]:
    """fruit_skewer.robot_moves.pick_piece for a piece on the saucer: the same top-down (or tilted) approach, the jaw across
    the channel, but the finger tips stop 3 mm above the saucer's floor (the demo's pick goes down to the piece's
    middle; on the flat saucer the tips then hit its floor and flipped it)."""
    from scripts.run.fruit_skewer import robot_moves as demo

    m, d = w.model, w.data
    sc = w.skills.scene
    root = demo.root_body(m, label)
    plug = demo.geom_named(m, root, "plug")
    top, height = demo.top_centre(m, d, root)
    grasp = top - [0, 0, height / 2]
    across = demo.horiz(d.geom_xmat[plug].reshape(3, 3)[:, 1])
    opening = demo.jaw_value(w, "left", demo.piece_half_width(m, root) + demo.JAW_CLEAR)
    ok, status = False, ""
    for pitch in (0.0, 30.0, -30.0, 45.0):
        yaw = w.best_yaw("left", across, w.task_point(grasp), pitch)
        w.pose = {**getattr(w, "pose", {}), "left": (yaw, pitch, 0.0)}
        ok, status = w.go("left", grasp + [0, 0, 0.08], yaw, pitch, gripper=opening, note=f"{label}: open above")
        if ok:
            break
    if not ok:
        return False, f"above refused ({status})"
    reach = demo.pad_reach(w, "left")
    centre_z = float(grasp[2])
    grasp[2] = max(grasp[2], sc.saucer_spot()[2] + 0.003 + reach)
    w.grip_log = dict(pad_reach_mm=round(reach * 1000, 1), raised_mm=round((grasp[2] - centre_z) * 1000, 1))
    ok, status = demo.descend(w, "left", grasp, label)
    if not ok:
        return False, f"down refused ({status})"
    w.go("left", None, 0, gripper=0.0, note=f"{label}: close")
    z0 = float(d.xpos[root][2])
    w.grip_log.update(tcp_above_piece_mm=round((float(w.executor.measured_tcp("left")[0][2]) - z0) * 1000, 1),
                      touching=w.finger_touches("left", root))  # fmt: skip
    for lift in (0.10, 0.08, 0.06, 0.04):
        if w.shift("left", [0, 0, lift], note=f"{label}: lift {lift * 100:.0f} cm")[0]:
            break
    rose = float(d.xpos[root][2]) - z0
    if rose < 0.04 or not w.finger_touches("left", root):
        return False, f"not held (rose {rose * 1000:.0f} mm)"
    return True, "held"


def robot_take_from_saucer(w: World, info: dict):
    """The YAM's left arm takes the piece lying on the saucer (fruit_skewer.robot_moves's pick) and lifts it."""
    from scripts.run.fruit_skewer import robot_moves as demo  # noqa: F401

    sc = w.skills.scene
    on = sc.saucer_pieces()
    if not on:
        return False, "could not start: no piece on the saucer"
    piece = on[0]
    info["begin"](piece)
    ok, why = robot_pick_from_saucer(w, piece)
    w.wait(1.0)
    held = ok and sc.finger_touch(piece) and sc.centre(piece)[2] - sc.saucer_spot()[2] > 0.03
    info.update(piece=piece, grip=getattr(w, "grip_log", None))
    return held, (f"{sc.pieces[piece]} taken from the saucer and held up" if held else f"not taken: {why}")


def person_reach(out: Path) -> dict:
    """The person's IK reach (no motion): for one piece of every bowl, each person skewer's handle, the plate's middle and
    the hand-over spot, the least trunk lean (deg) at which each hand's thumb/index pinch reaches it (yaws -60..60,
    the solver's scratch probe), from where he stands; None = no pose within 4 mm. The skills cap the lean at 26 deg
    (bowls) and 15 deg (work in front of him). Writes ``<out>/person_reach.json``."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.tasks.fruit_skewer import grasp_search

    w = World(avatar=False)
    w.reset()
    sc, h = w.skills.scene, w.skills.human
    for _ in range(3):
        w.tick()
    targets = {}
    for kind in fs.KINDS:
        n = f"{kind}_1"
        if sc.body(n) >= 0:
            lo, hi = sc.box(n)
            targets[n] = np.r_[(lo[:2] + hi[:2]) / 2, hi[2] + fs.PAD_ABOVE_M]
    for n in fs.PERSON_SKEWERS:
        if sc.body(n) >= 0:
            targets[n] = sc.handle_point(n, "inner") + [0.0, 0.0, 0.006]
    lo, hi = sc.box(fs.PLATE)
    targets["plate (+6 cm)"] = np.r_[(lo[:2] + hi[:2]) / 2, hi[2] + 0.06]
    targets["hand-over spot"] = np.r_[fs.HANDOVER_XY, sc.worktop_z() + fs.HANDOVER_UP_M]
    rows = {}
    for name, p in targets.items():
        row = {}
        for side in "lr":
            h.natural.prepare_bowl_hand(side)
            pinch = h.natural.index_pinches[side]
            best = None
            for yaw in (-60, -45, -30, -15, 0, 15, 30, 45, 60):
                R = fs.pinch_rotation(pinch, 0.5, fs.yaw_rotation(yaw) @ [1.0, 0.0, 0.0])
                miss, lean = grasp_search.ik_probe(h, side, p, R, 0.5)
                if miss < 0.004 and (best is None or abs(lean) < abs(best[1])):
                    best = (yaw, round(lean, 1))
            row["left" if side == "l" else "right"] = None if best is None else dict(yaw=best[0], lean_deg=best[1])
        rows[name] = dict(at=[round(float(x), 3) for x in p], **row)
        print(f"{name:18s} left {row['left']}  right {row['right']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "person_reach.json").write_text(json.dumps(dict(scenario=str(SCENARIO), rows=rows), indent=1))
    return rows


def caption(frame: np.ndarray, lines, colour=(255, 255, 255)) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, img.width, 24 * len(lines) + 6], fill=(0, 0, 0))
    for k, line in enumerate(lines):
        draw.text((8, 4 + 24 * k), line[:150], fill=colour if k == 0 else (210, 220, 230), font=font)
    return np.asarray(img)


class Recorder:
    """Frames at FPS of two views through the avatar render model (the textured human): a close view of
    the person's hands from the robot's side and the person's eye view, captioned; written to an mp4 by ffmpeg."""

    def __init__(self, world: World, path: Path, title: str, playback_speed: float = 2.0):
        self.w, self.path, self.title = world, Path(path), title
        if playback_speed <= 0:
            raise ValueError("playback_speed must be positive")
        self.playback_speed = float(playback_speed)
        self.next = float(world.data.time)
        self.status = ""
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W}x{H}", "-r",
             str(FPS * self.playback_speed), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(self.path)],
            stdin=subprocess.PIPE,
        )  # fmt: skip
        self.renderer = mujoco.Renderer(world.view.model if world.view else world.model, H, W)
        self.stills: dict[str, np.ndarray] = {}
        self.cam = (1.05, 205.0, -28.0)
        self.look = None

    def views(self):
        from cooke.human.scripted_human import human_eye_pose

        w = self.w
        d = w.view.sync(w.data) if w.view is not None else w.data
        r = self.renderer
        human = w.skills.human
        hands = [w.data.xpos[human.hand_body[s]] for s in "lr"]
        look = 0.5 * (hands[0] + hands[1])
        look = 0.6 * look + 0.4 * np.array([0.40, -0.05, 0.08])
        if self.look is not None:
            look = self.look
        named = os.environ.get("FRUIT_REC_CAMERA")
        if named:
            r.update_scene(d, camera=named, scene_option=w.scene_opt)
        else:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = look
            cam.distance, cam.azimuth, cam.elevation = self.cam
            r.update_scene(d, cam, w.scene_opt)
        left = r.render().copy()
        eye = human_eye_pose(w.model, w.data).get("cam_human")
        right = np.zeros_like(left)
        if eye is not None:
            e, fwd, _, _ = eye
            hc = mujoco.MjvCamera()
            hc.lookat[:] = e + fwd * 0.5
            hc.distance = 0.5
            hc.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
            hc.elevation = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
            r.update_scene(d, hc, w.scene_opt)
            right = r.render().copy()
        return np.concatenate([left, right], axis=1)

    def __call__(self, w: World) -> None:
        if w.data.time < self.next:
            return
        self.next += 1.0 / FPS
        frame = self.views()
        phase = w.skills.phase()
        self.stills.setdefault(phase, frame)
        title = f"Playback {self.playback_speed:g}x | " + self.title.replace("normal speed", "simulation time")
        self.pipe.stdin.write(caption(frame, [title, f"t={w.data.time:5.1f}s  {self.status or phase}"]).tobytes())

    def close(self) -> None:
        self.pipe.stdin.close()
        self.pipe.wait()
        self.renderer.close()
        self.path.with_suffix(".playback.json").write_text(json.dumps(dict(
            playback_speed=self.playback_speed, capture_fps=FPS,
            encoded_fps=FPS * self.playback_speed, clock="original simulation seconds"), indent=2) + "\n")


EPISODE_WALL_S = float(os.environ.get("FRUIT_CHECK_WALL_S", "1800"))
EPISODE_HARD_S = EPISODE_WALL_S + 600.0
FRUIT_PAIRS = [("strawberry", "pineapple"), ("grape_green", "banana"), ("melon", "grape_red"), ("kiwi", "strawberry"),
               ("apple", "melon"), ("pineapple", "grape_green"), ("grape_red", "kiwi"), ("strawberry", "watermelon"),
               ("cherry_tomato", "banana"), ("orange", "pineapple")]  # fmt: skip
FAR_FRUITS = ("orange", "apple")
HAND_FRUITS = ["melon", "banana", "pineapple", "grape_green", "strawberry", "grape_red", "melon", "banana",
               "pineapple", "strawberry"]  # fmt: skip
SAUCER_FRUITS = ["strawberry", "banana", "pineapple", "melon", "grape_green", "grape_red", "strawberry", "melon",
                 "banana", "pineapple"]  # fmt: skip
ROBOT_SAUCER_FRUITS = ["strawberry", "banana", "grape_green", "pineapple", "melon"]


V4_FRUITS = ("strawberry", "grape_green", "grape_red", "banana", "pineapple", "melon")
V4_BOWLS = (*V4_FRUITS, "kiwi", "olive_green")


def episode_steps(kind: str, e: int) -> list[tuple]:
    """[(task, partner factory or None, setup-only partner or None)] of episode ``e`` of ``kind``."""
    if kind == "v4reach":
        k = 1 + e % 6
        f1, f2 = V4_FRUITS[(2 * e) % 6], V4_FRUITS[(2 * e + 1) % 6]
        return [(f"PickSkewer_{k}", None, None), (f"SkewerPiece_{f1}_{k}", None, None),
                (f"SkewerPiece_{f2}_{k}", None, None), (f"ServeSkewer_{k}", None, None)]  # fmt: skip
    if kind == "v4serve4":
        sticks = [x for x in os.environ.get("FRUIT_V4_TEST_SKEWERS", "1,2,3,4").split(",") if x][:4]
        pairs = [("melon", "grape_green"), ("strawberry", "grape_red"), ("grape_green", "melon"),
                 ("grape_red", "strawberry")]
        steps = []
        for k, (f1, f2) in zip(sticks, pairs):
            steps += [(f"PickSkewer_{k}", None, None), (f"SkewerPiece_{f1}_{k}", None, None),
                      (f"SkewerPiece_{f2}_{k}", None, None), (f"ServeSkewer_{k}", None, None)]
        return steps
    if kind == "v4bowls":
        sticks = [x for x in os.environ.get("FRUIT_V4_TEST_SKEWERS", "1").split(",") if x]
        k = sticks[e % len(sticks)]
        f = V4_BOWLS[e % len(V4_BOWLS)]
        more = 2 if f in ("kiwi", "olive_green") else 3
        return [(f"PickSkewer_{k}", None, None), (f"SkewerPiece_{f}_{k}", None, None), (f"TakeOffTop_{k}", None, None),
                *[(f"SkewerPiece_{f}_{k}", None, None)] * more, (f"ServeSkewer_{k}", None, None)]  # fmt: skip
    k = 1 + e % 3
    if kind == "core":
        f1, f2 = FRUIT_PAIRS[e % len(FRUIT_PAIRS)]
        return [(f"PickSkewer_{k}", None, None), (f"SkewerPiece_{f1}_{k}", None, None),
                (f"SkewerPiece_{f2}_{k}", None, None), (f"TakeOffTop_{k}", None, None),
                (f"ServeSkewer_{k}", None, None)]  # fmt: skip
    if kind == "near":
        f = ("strawberry", "banana", "pineapple")[e % 3]
        return [(f"PickSkewer_{k}", None, None), (f"SkewerPiece_{f}_{k}", None, None)]
    if kind == "skewer_give":
        return [(f"PickSkewer_{k}", None, None),
                (f"HandSkewerToRobot_skewer_person_{k}", lambda: RobotTakesSkewer(f"skewer_person_{k}"), None)]  # fmt: skip
    if kind == "skewer_take":
        sw = f"skewer_robot_{k}"
        return [("TakeSkewerFromRobot", lambda: RobotOffersSkewer(sw), "setup")]
    if kind == "skewer_handoff":
        sw = f"skewer_robot_{k}"
        return [("TakeSkewerFromRobot", lambda: RobotOffersSkewer(sw), "setup"),
                (f"HandSkewerToRobot_{sw}", lambda: RobotTakesSkewer(sw), None)]  # fmt: skip
    if kind == "steps":
        f = FAR_FRUITS[e % 2]
        near = [] if e % 4 < 2 else [(f"SkewerPiece_{('strawberry', 'banana', 'pineapple')[e % 3]}_{k}", None, None)]
        return [(f"PickSkewer_{k}", None, None), *near, (f"SkewerPiece_{f}_{k}", None, None),
                (f"ServeSkewer_{k}", None, None)]  # fmt: skip
    if kind == "saucer":
        f = SAUCER_FRUITS[e % len(SAUCER_FRUITS)]
        return [(f"PutPieceOnSaucer_{f}", None, None), (f"PickSkewer_{k}", None, None),
                (f"TakePieceFromSaucer_{k}", None, None), (f"ServeSkewer_{k}", None, None)]  # fmt: skip
    if kind == "robot_saucer":
        f = ROBOT_SAUCER_FRUITS[e % len(ROBOT_SAUCER_FRUITS)]
        return [(f"RobotPutOnSaucer_{f}", robot_put_on_saucer(f), "robot"),
                ("RobotTakeFromSaucer", robot_take_from_saucer, "robot")]  # fmt: skip
    if kind == "piece_handoff":
        f1 = HAND_FRUITS[e % len(HAND_FRUITS)]
        f2 = HAND_FRUITS[(e + 3) % len(HAND_FRUITS)]
        return [(f"HandPieceToRobot_{f1}", lambda: RobotTakesPiece(), None),
                ("TakePieceFromRobot", lambda: RobotOffersPiece(f2), "setup")]  # fmt: skip
    raise ValueError(kind)


def run_episode(kind: str, e: int, out: str, video: bool, *, first_piece_only: bool = False) -> dict:
    if first_piece_only and kind != "v4bowls":
        raise ValueError("first-piece-only is supported only for v4bowls")
    out = Path(out)
    started = time.time()
    w = World(avatar=video)
    w.reset(jitter_seed=e + {"core": 0, "skewer_handoff": 100, "piece_handoff": 200, "saucer": 300,
                             "robot_saucer": 400, "steps": 500, "skewer_give": 600,
                             "skewer_take": 700, "near": 800, "v4reach": 900, "v4bowls": 1000,
                             "v4serve4": 1100}[kind])  # fmt: skip
    name = f"{kind}_{e:02d}"
    rec = None
    t_video0 = float(w.data.time)
    if video:
        rec = Recorder(w, out / f"{name}.mp4", f"{name}")
        if kind not in ("core", "saucer"):
            rec.cam = (1.25, 120.0, -25.0)
        if kind == "robot_saucer":
            rec.cam = (0.9, 200.0, -38.0)
            rec.look = np.array([0.74, -0.08, 0.04])
        w.recorder = rec
    rows = []
    steps = episode_steps(kind, e)
    if first_piece_only:
        steps = steps[:2]
    for task, factory, mode in steps:
        if getattr(w, "unstable", False) or time.time() - started > EPISODE_WALL_S:
            why = "physics went unstable earlier" if getattr(w, "unstable", False) else "episode wall-time cap"
            rows.append(dict(task=task, ok=False, result=f"could not start: {why}", episode=name))
            continue
        if mode == "robot":
            t0 = float(w.data.time)
            if rec:
                rec.status = f"robot (scripted, physics only): {task}"
            row = _robot_row(w, task, factory)
            if rec:
                rec.status = ""
            row.update(episode=name, video=f"{name}.mp4" if video else "", video_t0=round(t0 - t_video0, 2),
                       video_t1=round(float(w.data.time) - t_video0, 2), jitter=w.jitter)  # fmt: skip
            rows.append(row)
            print(name, task, "OK" if row["ok"] else "FAIL", row["result"][:150], flush=True)
            for _ in range(int(0.6 / w.dt)):
                w.tick()
            continue
        partner = factory() if factory else None
        setup = None
        if mode == "setup":
            if rec:
                rec.status = f"robot partner gets ready for {task}"
            setup = partner.setup(w)
            if rec:
                rec.status = ""
        t0 = float(w.data.time)
        row = w.run_skill(task, partner=partner)
        row.update(episode=name, video=f"{name}.mp4" if video else "", video_t0=round(t0 - t_video0, 2),
                   video_t1=round(float(w.data.time) - t_video0, 2), partner_setup=setup,
                   partner_state=getattr(partner, "state", None), partner_arm=getattr(partner, "arm", None),
                   partner_part=getattr(partner, "part", None), jitter=w.jitter)  # fmt: skip
        rows.append(row)
        print(name, task, "OK" if row["ok"] else "FAIL", row["result"][:150], flush=True)
        for _ in range(int(0.6 / w.dt)):
            w.tick()
    if rec is not None:
        rec.close()
    result = dict(episode=name, kind=kind, rows=rows, wall_s=round(time.time() - started, 1),
                  warnings=int(w.data.warning.number.sum()))  # fmt: skip
    if first_piece_only:
        result["scope"] = "first skewer pickup and first fruit pickup/thread attempt only"
    (out / f"{name}.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def skill_of(task: str) -> str:
    return task.partition("_")[0]


def summarize(out: Path, results: list[dict]) -> dict:
    per = {}
    for res in results:
        for row in res["rows"]:
            sk_name = skill_of(row["task"])
            d = per.setdefault(sk_name, dict(attempts=0, passes=0, not_started=0, rows=[]))
            if row["result"].startswith("could not start"):
                d["not_started"] += 1
            else:
                d["attempts"] += 1
                d["passes"] += int(row["ok"])
            d["rows"].append(row)
    return per


SKILL_ORDER = ["PickSkewer", "SkewerPiece", "TakeOffTop", "ServeSkewer", "TakeSkewerFromRobot", "HandSkewerToRobot",
               "HandPieceToRobot", "TakePieceFromRobot", "PutPieceOnSaucer", "TakePieceFromSaucer", "RobotPutOnSaucer",
               "RobotTakeFromSaucer"]  # fmt: skip
MONTAGE_TITLE = f"{Path(SCENARIO).stem}, free headless check"


def title_card(lines, seconds=2.5):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (2 * W, H), (24, 28, 36))
    draw = ImageDraw.Draw(img)
    try:
        big, small = ImageFont.truetype("DejaVuSans-Bold.ttf", 38), ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        big = small = ImageFont.load_default()
    y = H // 2 - 30 * len(lines)
    for k, line in enumerate(lines):
        font = big if k == 0 else small
        wdt = draw.textlength(line, font=font)
        draw.text(((2 * W - wdt) / 2, y), line, fill=(255, 255, 255) if k == 0 else (200, 210, 220), font=font)
        y += 58 if k == 0 else 34
    return [np.asarray(img)] * int(seconds * FPS * 2)


def clip_frames(video: Path, t0: float, t1: float, label: list, colour):
    """Caption every frame in the simulation-time interval, for a 2x montage."""
    sidecar = video.with_suffix(".playback.json")
    speed = json.loads(sidecar.read_text())["playback_speed"] if sidecar.exists() else 1.
    pipe = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", f"{t0 / speed:.3f}", "-i", str(video),
                             "-t", f"{(t1 - t0) / speed:.3f}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE)
    frame_bytes = 2 * W * H * 3
    try:
        while raw := pipe.stdout.read(frame_bytes):
            if len(raw) != frame_bytes:
                raise RuntimeError("incomplete decoded video frame")
            frame = np.frombuffer(raw, np.uint8).reshape(H, 2 * W, 3).copy()
            yield caption(frame, ["Playback 2x | " + label[0], *label[1:]], colour)
        if pipe.wait():
            raise RuntimeError("fruit clip decoding failed")
    finally:
        pipe.stdout.close()
        if pipe.poll() is None:
            pipe.terminate()
            pipe.wait()


def montage(videos: Path, path: Path, per: dict) -> Path:
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{2 * W}x{H}", "-r", str(FPS * 2), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                             "-crf", "24", str(path)], stdin=subprocess.PIPE)  # fmt: skip
    total = sum(d["passes"] for d in per.values()), sum(d["attempts"] for d in per.values())
    for f in title_card(["Fruit skewers: the person's skills (GR1 human proxy)", MONTAGE_TITLE,
                         f"{total[0]}/{total[1]} skill runs passed; scripted YAM partner for hand-offs",
                         "left: close view   right: the person's eyes"], 4.0):  # fmt: skip
        pipe.stdin.write(f.tobytes())
    for sk_name in SKILL_ORDER:
        d = per.get(sk_name)
        if not d:
            continue
        rows = [r for r in d["rows"] if r.get("video")]
        good = next((r for r in rows if r["ok"]), None)
        bad = next((r for r in rows if not r["ok"] and not r["result"].startswith("could not start")), None)
        for f in title_card(
            [
                sk_name,
                f"passed {d['passes']}/{d['attempts']}"
                + (f" ({d['not_started']} not started: an earlier step failed)" if d["not_started"] else ""),
            ]
        ):
            pipe.stdin.write(f.tobytes())
        for r, tag, colour in ((good, "SUCCESS", (120, 255, 120)), (bad, "FAILURE", (255, 120, 120))):
            if r is None:
                continue
            label = [f"{tag}  {r['task']}  ({r['episode']})", r["result"][:140]]
            for f in clip_frames(videos / r["video"], r["video_t0"], r["video_t1"] + 0.5, label, colour):
                pipe.stdin.write(np.ascontiguousarray(f).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("fruit montage encoding failed")
    path.with_suffix(".playback.json").write_text(json.dumps(dict(
        playback_speed=2, capture_fps=FPS, encoded_fps=FPS * 2,
        clock="source simulation seconds; title cards use playback seconds"), indent=2) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skills", default=None, help="one quick chain (comma list) instead of the check")
    parser.add_argument("--video", default=None)
    parser.add_argument("--stills", default=None, help="folder for one still per phase (with --skills)")
    parser.add_argument("--episodes", type=int, default=10, help="episodes per kind (check)")
    parser.add_argument("--kinds", default="core,skewer_handoff,piece_handoff")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--montage-name", default="all_person_skills_labelled.mp4")
    parser.add_argument("--out", default=str(ROOT / "logs/cooke_fruit_skewer_v1/day2"))
    parser.add_argument("--no-video", dest="video_check", action="store_false")
    parser.add_argument("--montage-only", action="store_true")
    parser.add_argument("--only", default="", help="episode names to run, e.g. core_03,piece_handoff_00")
    parser.add_argument("--first-piece-only", action="store_true",
                        help="v4bowls only: record the first skewer pickup and first fruit pickup/thread attempt")
    parser.add_argument("--run-episode", default=None, help="(internal) run one episode KIND:E into --out and exit")
    parser.add_argument("--person-reach", action="store_true", help="only probe the person's reach and write person_reach.json")
    args = parser.parse_args()
    if args.person_reach:
        person_reach(Path(args.out))
        return
    if args.skills:
        w = World(avatar=bool(args.video))
        w.reset()
        rec = None
        if args.video:
            rec = Recorder(w, Path(args.video), args.skills)
            w.recorder = rec
        for task in args.skills.split(","):
            row = w.run_skill(task)
            print(json.dumps(row, default=float))
        if rec is not None:
            for _ in range(int(1.0 / w.dt)):
                w.tick()
            rec.close()
            if args.stills:
                import imageio.v2 as imageio

                folder = Path(args.stills)
                folder.mkdir(parents=True, exist_ok=True)
                for k, (phase, frame) in enumerate(rec.stills.items()):
                    imageio.imwrite(folder / f"{k:02d}.png", caption(frame, [phase]))
        return
    if args.run_episode:
        kind, e = args.run_episode.split(":")
        run_episode(kind, int(e), args.out, args.video_check, first_piece_only=args.first_piece_only)
        return
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4 (at most 4 sims in parallel)")
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    jobs = [(kind, e) for kind in args.kinds.split(",") for e in range(args.episodes)]
    if args.only:
        jobs = [(n.rsplit("_", 1)[0], int(n.rsplit("_", 1)[1])) for n in args.only.split(",")]
    if args.first_piece_only and any(kind != "v4bowls" for kind, _ in jobs):
        parser.error("--first-piece-only requires only v4bowls episodes")
    results = []

    todo = []
    for kind, e in jobs:
        done = out / "episodes" / f"{kind}_{e:02d}.json"
        if done.exists():
            results.append(json.loads(done.read_text()))
        else:
            todo.append((kind, e))
    if not args.montage_only and todo:
        running, queue = {}, list(todo)
        while queue or running:
            while queue and len(running) < args.workers:
                kind, e = queue.pop(0)
                log = open(out / "episodes" / f"{kind}_{e:02d}.log", "w")
                cmd = [
                    "timeout",
                    str(int(EPISODE_HARD_S)),
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--run-episode",
                    f"{kind}:{e}",
                    "--out",
                    str(out / "episodes"),
                ]
                if not args.video_check:
                    cmd.append("--no-video")
                if args.first_piece_only:
                    cmd.append("--first-piece-only")
                running[(kind, e)] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
            time.sleep(5)
            for key, (proc, log) in list(running.items()):
                if proc.poll() is None:
                    continue
                log.close()
                del running[key]
                kind, e = key
                done = out / "episodes" / f"{kind}_{e:02d}.json"
                if done.exists():
                    res = json.loads(done.read_text())
                else:
                    why = (
                        "timed out (episode killed)" if proc.returncode == 124 else f"crashed (exit {proc.returncode})"
                    )
                    failed_steps = episode_steps(kind, e)
                    if args.first_piece_only:
                        failed_steps = failed_steps[:2]
                    res = dict(episode=f"{kind}_{e:02d}", kind=kind,
                               rows=[dict(task=t, ok=False, result=why, episode=f"{kind}_{e:02d}")
                                     for t, _, _ in failed_steps])  # fmt: skip
                    done.write_text(json.dumps(res, indent=1))
                results.append(res)
                for row in res["rows"]:
                    print(res["episode"], row["task"], "OK" if row["ok"] else "FAIL", row["result"][:150], flush=True)
    per = summarize(out, results)
    (out / "summary.json").write_text(json.dumps(dict(per={k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                                                           for k, v in per.items()},
                                                      episodes=sorted(results, key=lambda r: r["episode"])),
                                                 indent=1, default=float))  # fmt: skip
    for sk_name in SKILL_ORDER:
        if sk_name in per:
            d = per[sk_name]
            print(f"{sk_name:22s} {d['passes']}/{d['attempts']}  (not started {d['not_started']})")
    if args.video_check:
        print("montage", montage(out / "episodes", out / args.montage_name, per))


if __name__ == "__main__":
    main()
