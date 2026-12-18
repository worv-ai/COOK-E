"""Sandwich-style attach for the fruit-skewer person (opt-in ``FRUIT_PERSON_ATTACH=1``).

The person is the partner proxy, not the evaluated agent. Like the sandwich person (human_skills: closing the hand takes the
nearest item within 4.5 cm and holds it by a kinematic weld), his threading does not depend on fine contact physics:

- grasp: the stand-in's weld, unchanged (fruit_skewer.skills already holds a pinched piece or a skewer that way);
- threading: he carries the piece to just past the tip of the skewer he holds (in front of his chest, wherever he
  stands). Once the piece's channel centre is within ``CAPTURE_M`` of the stick's line just past the tip, the piece is
  CAPTURED: it turns onto the stick line beyond the tip (``ALIGN_S``), then follows his pushing hand along the stick
  and stops at its slot (fruit_skewer.skills.slot_centre). The pierce rule marks it pierced when it goes on, so the
  scene's order and every check read it as usual. A threaded piece stays welded to its stick (it no longer slides);
- serving: a loaded stick let go of rests where it was laid: it is lowered onto what is under it and held there (a
  stick whose pieces are kinematic would otherwise sink into the plate). A robot touch releases that rest.

Gross failures still count (fruit_skewer.skills' bystander/knock check, the checker's robot and deep-contact rules).
Nothing here touches the robot: no robot item is welded, guided or rested.

Install with :func:`install` on a fruit_skewer.skills.FruitSkills (done in FruitSkills when the flag is on).
"""

from __future__ import annotations

import math
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ATTACH = os.environ.get("FRUIT_PERSON_ATTACH", "0") == "1"
CAPTURE_M = float(os.environ.get("FRUIT_PERSON_ATTACH_CAPTURE_M", "0.01"))
LINE_UP_OUT_M = 0.012
ON_LINE_OUT_M = 0.004
ALIGN_S = 0.5
PUSH_STEP_M = 0.025
CAPTURE_TRIES = 5
LINEUP_STICK = os.environ.get("FRUIT_PERSON_LINEUP_STICK") == "1"
LINEUP_STUCK_M = 0.001
LINEUP_STICK_MAX_M = 0.03
TRAVEL_ABOVE_M = 0.07
TAKEOFF_FOLLOW_M = 0.08
FREE_HAND_UP = os.environ.get("FRUIT_PERSON_ATTACH_FREE_HAND_UP", "0") == "1"
THREADED_CONTACTS = os.environ.get("FRUIT_PERSON_ATTACH_THREADED_CONTACTS", "0") == "1"
TAKEOFF = os.environ.get("FRUIT_PERSON_ATTACH_TAKEOFF", "0") == "1"
BOARD_PIECES = os.environ.get("FRUIT_PERSON_BOARD_PIECES") == "1"
ROBOT_BOARD_PIECES = os.environ.get("FRUIT_PERSON_ROBOT_BOARD_PIECES") == "1"
ROBOT_BOARD = "board_robot"
ROBOT_BOARD_REACH_M = float(os.environ.get("FRUIT_PERSON_ROBOT_BOARD_REACH_M", "0.06"))
TAKEOFF_DRAWS = 12
FOREARM_UP_M = 0.12
FOREARM_FORWARD_M = float(os.environ.get("FRUIT_PERSON_ATTACH_FOREARM_FORWARD_M", "0.12"))
WELDED_BITS = (0, 0)
RELEASED_BITS = (48, 0)
ROBOT_EXTRA_BIT = 16
RESTING_BITS = (8, 1)
DRAW_PHASE = "draw it up out of the holder"


def _root_pose(model, data, body):
    return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()


def _quat(R):
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


class StickWelds:
    """Pieces on (or going onto) the person's sticks, and his laid-down loaded sticks at rest. Updated every control tick
    after the hand carry (``FruitHuman._carry``)."""

    def __init__(self, skills):
        self.skills = skills
        self.scene = skills.scene
        self.h = skills.human
        self.model, self.data = skills.model, skills.data
        self.entries: dict[str, dict] = {}
        self.rest: dict[str, tuple] = {}
        self.draw: dict | None = None
        self.events: list[dict] = []

    def _plug(self, piece):
        g = self.scene.rule.pieces[self.scene.piece_index(piece)].plug
        return g, self.data.geom_xpos[g].copy(), self.data.geom_xmat[g].reshape(3, 3).copy()

    def _stick_in_skewer(self, skewer):
        """(centre, axis, tip_end, back) of the stick in the skewer root body's frame."""
        centre, axis, tip_end, back = self.scene.stick(skewer)
        ps, Rs = _root_pose(self.model, self.data, self.scene.body(skewer))
        return Rs.T @ (centre - ps), Rs.T @ axis, tip_end, back

    def _stick_pose(self, skewer):
        """The skewer's pose from its free joint (what this tick sets), not xpos (the last physics step's): a laid
        stick pushed within a step by his forearm is put back by the rest, and its pieces must follow the rest pose
        (they were placed on the pushed pose for a tick and the rule freed two of them, dev solo serve 3)."""
        adr, _ = self.h.free[skewer]
        q = self.data.qpos[adr + 3 : adr + 7]
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        return self.data.qpos[adr : adr + 3].copy(), R

    def _set_piece(self, piece, skewer, c_s, R_s, plug_in_root):
        """Place ``piece`` with its plug at (c_s, R_s) in the skewer frame, moving with the skewer."""
        m, d = self.model, self.data
        sb = self.scene.body(skewer)
        ps, Rs = self._stick_pose(skewer)
        R_plug = Rs @ R_s
        c = ps + Rs @ c_s
        rel_p, rel_R = plug_in_root
        R_root = R_plug @ rel_R.T
        p_root = c - R_root @ rel_p
        adr, dof = self.h.free[piece]
        d.qpos[adr : adr + 3] = p_root
        d.qpos[adr + 3 : adr + 7] = _quat(R_root)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sb, vel, 0)
        w, v = vel[:3], vel[3:]
        d.qvel[dof : dof + 3] = v + np.cross(w, p_root - ps)
        d.qvel[dof + 3 : dof + 6] = R_root.T @ w
        for b in self._subtree(piece):
            d.xfrc_applied[b, :] = 0.0
            d.xfrc_applied[b, 2] = float(m.body_mass[b]) * -float(m.opt.gravity[2])

    def _mark(self, name, on: bool, bits=WELDED_BITS):
        """``bits`` on ``name``'s collision geoms (not a plug: the pierce rule owns it), or the scene's default (1, 1)
        back. Enforced every tick: the hand's own contact bookkeeping (scripted_human: the item's bits while the hand
        is near, restored a second after it lets go) would otherwise put (1, 1) back on a welded piece or laid stick."""
        m = self.model
        plugs = {p.plug for p in self.scene.rule.pieces}
        want = bits if on else (1, 1)
        for g in self.scene.geoms(name):
            if g not in plugs and (m.geom_contype[g], m.geom_conaffinity[g]) != want:
                m.geom_contype[g], m.geom_conaffinity[g] = want
        if not on:
            for b in self._subtree(name):
                self.data.xfrc_applied[b, :] = 0.0

    def _subtree(self, name):
        root = self.scene.body(name)
        return [b for b in range(self.model.nbody) if int(self.model.body_rootid[b]) == root]

    def lined_up(self, piece, skewer) -> tuple[bool, float, float]:
        """(capturable, lateral m, beyond-tip m) of the carried piece relative to the stick's tip line."""
        centre, axis, tip_end, _ = self.scene.stick(skewer)
        _, c, _ = self._plug(piece)
        rel = c - centre
        s = float(rel @ axis)
        lateral = float(np.linalg.norm(rel - s * axis))
        beyond = s - tip_end
        half = self.scene.half_len(piece)
        return (lateral <= CAPTURE_M and -0.01 <= beyond <= half + 0.05), lateral, beyond

    def capture(self, piece, skewer, side):
        """Take the piece from the hand onto the stick line beyond the tip (it turns there over ALIGN_S)."""
        h, scene = self.h, self.scene
        _, lateral, beyond = self.lined_up(piece, skewer)
        g, c, R = self._plug(piece)
        pb = scene.body(piece)
        p_root, R_root = _root_pose(self.model, self.data, pb)
        plug_in_root = (R_root.T @ (c - p_root), R_root.T @ R)
        ps, Rs = _root_pose(self.model, self.data, scene.body(skewer))
        centre_s, axis_s, tip_end, _ = self._stick_in_skewer(skewer)
        axis = Rs @ axis_s
        x = R[:, 0] if float(R[:, 0] @ axis) >= 0 else -R[:, 0]
        turn = Rotation.align_vectors([axis], [x])[0].as_matrix()
        R_end = turn @ R
        s_line = tip_end + scene.half_len(piece) + ON_LINE_OUT_M
        start = (Rs.T @ (c - ps), Rs.T @ R)
        end = (centre_s + s_line * axis_s, Rs.T @ R_end)
        h._detach(piece)
        self._mark(piece, True)
        self.entries[piece] = dict(skewer=skewer, side=side, mode="align", t0=float(self.data.time), start=start,
                                   end=end, plug_in_root=plug_in_root, s_line=s_line, axis_s=axis_s,
                                   centre_s=centre_s, R_on=end[1])  # fmt: skip
        self.events.append(dict(t=round(float(self.data.time), 3), event="captured", piece=piece, skewer=skewer,
                                lateral_mm=round(lateral * 1000, 1), beyond_tip_mm=round(beyond * 1000, 1)))

    def start_push(self, piece, slot_s):
        e = self.entries[piece]
        rule = self.scene.rule
        i = self.scene.piece_index(piece)
        p = rule.pieces[i]
        rule._set_plug(i, False)
        p.pierced_by = self.scene.k_of(e["skewer"])
        p.pierced_at = float(self.data.time)
        rule.events.append(dict(t=round(float(self.data.time), 3), event="pierced", piece=p.name,
                                skewer=rule.skewers[p.pierced_by].name, attach=True))  # fmt: skip
        from cooke.tasks.fruit_skewer import skills as fs

        e.update(mode="slide", slot_s=float(slot_s), pinch0=fs.measured_pinch(self.h, e["side"]).copy())

    def _keep_pierced(self, piece, skewer):
        """A welded piece stays pierced: if a tick's physics took it off its stick, the rule freed it and turned its
        plug back on; the weld puts it back now, so the rule's record goes back too (else the plug sits in the stick)."""
        rule = self.scene.rule
        i = self.scene.piece_index(piece)
        p, k = rule.pieces[i], self.scene.k_of(skewer)
        if p.pierced_by != k:
            rule._set_plug(i, False)
            p.pierced_by, p.pierced_at = k, float(self.data.time)
            self.events.append(dict(t=round(float(self.data.time), 3), event="kept on", piece=piece, skewer=skewer))

    def finish_push(self, piece):
        e = self.entries[piece]
        e.update(mode="fixed", s=e["slot_s"])
        self.events.append(dict(t=round(float(self.data.time), 3), event="seated", piece=piece, skewer=e["skewer"]))

    def release(self, piece):
        """His hand has let go of the seated piece (THREADED_CONTACTS: its contacts come back from the next tick).
        Records its least exact distance to its own stick and to the pieces already on that stick (a negative value
        would be an initial overlap that the solver would push on)."""
        e = self.entries.get(piece)
        if e is None:
            return None
        e["released"] = True
        m, d = self.model, self.data
        plugs = {p.plug for p in self.scene.rule.pieces}
        mine = [g for g in self.scene.geoms(piece) if g not in plugs]
        others = [g for g in self.scene.geoms(e["skewer"])]
        others += [g for p, o in self.entries.items() if p != piece and o["skewer"] == e["skewer"]
                   for g in self.scene.geoms(p) if g not in plugs]
        fromto = np.zeros(6)
        gap = min((mujoco.mj_geomDistance(m, d, a, b, 0.05, fromto) for a in mine for b in others), default=0.05)
        ev = dict(t=round(float(d.time), 3), event="released", piece=piece, skewer=e["skewer"],
                  own_stick_and_neighbours_gap_mm=round(float(gap) * 1000, 2))
        self.events.append(ev)
        return ev

    def start_takeoff(self, piece, side):
        """His closed hand is at the seated top piece: from now it follows the hand outward along the stick."""
        from cooke.tasks.fruit_skewer import skills as fs

        e = self.entries[piece]
        e.update(mode="slide_out", side=side, s0=self._s_now(e), pinch0=fs.measured_pinch(self.h, side).copy(),
                 released=False)  # fmt: skip
        self.events.append(dict(t=round(float(self.data.time), 3), event="take off", piece=piece, skewer=e["skewer"]))

    def finish_takeoff(self, piece, side) -> bool:
        """Past the tip: the rule frees it, the weld lets go of it and his hand holds it (the stand-in's weld)."""
        e = self.entries.get(piece)
        if e is None:
            return False
        centre, axis, tip_end, _ = self.scene.stick(e["skewer"])
        _, c, _ = self._plug(piece)
        if float((c - centre) @ axis) - self.scene.half_len(piece) < tip_end - 0.002:
            return False
        from cooke.human.scripted_human import InteractionBlocked

        try:
            self.h.validate_attach(side, piece)
        except InteractionBlocked as exc:
            self.stop_takeoff(piece, str(exc))
            return False
        rule = self.scene.rule
        i = self.scene.piece_index(piece)
        p = rule.pieces[i]
        k = p.pierced_by
        p.pierced_by, p.pierced_at = None, None
        rule._set_plug(i, True)
        if k is not None:
            rule.events.append(dict(t=round(float(self.data.time), 3), event="freed", piece=p.name,
                                    skewer=rule.skewers[k].name, attach=True))  # fmt: skip
        del self.entries[piece]
        self._mark(piece, False)
        self.h._attach(side, piece)
        self.h.body.held[side] = piece
        self.h.body.engaged[side] = self.h.frame.point(self.h.measured_pinch(side))
        self.events.append(dict(t=round(float(self.data.time), 3), event="taken off", piece=piece, skewer=e["skewer"]))
        return True

    def stop_takeoff(self, piece, why) -> None:
        """A take-off that did not end: the piece stays where it now is on the stick. It followed the hand after a
        failed TakeOffTop until a later one found it 64 cm out along the stick line (an Argon run, seed 9)."""
        e = self.entries.get(piece)
        if e is None or e["mode"] != "slide_out":
            return
        e.update(mode="fixed", s=self._s_now(e))
        self.events.append(dict(t=round(float(self.data.time), 3), event="take off stopped", piece=piece,
                                skewer=e["skewer"], why=why))  # fmt: skip

    def _hand_off_piece(self, piece, e) -> bool:
        """The sliding hand is no longer at the piece (moved on after a failed skill)."""
        from cooke.tasks.fruit_skewer import skills as fs

        gap = float(np.linalg.norm(fs.measured_pinch(self.h, e["side"]) - self._plug(piece)[1]))
        return not np.isfinite(gap) or gap > TAKEOFF_FOLLOW_M

    def _s_now(self, e):
        if e["mode"] == "fixed":
            return e["s"]
        from cooke.tasks.fruit_skewer import skills as fs

        ps, Rs = _root_pose(self.model, self.data, self.scene.body(e["skewer"]))
        axis = Rs @ e["axis_s"]
        if e["mode"] == "slide_out":
            moved = float((fs.measured_pinch(self.h, e["side"]) - e["pinch0"]) @ axis)
            return max(e["s0"], e["s0"] + moved)
        moved = float((fs.measured_pinch(self.h, e["side"]) - e["pinch0"]) @ axis)
        return float(np.clip(e["s_line"] + moved, e["slot_s"], e["s_line"]))

    def apply(self):
        m, d = self.model, self.data
        self._guide_draw()
        self._rest_sticks()
        for piece, e in list(self.entries.items()):
            if piece in self.h.attached:
                del self.entries[piece]
                self._mark(piece, False)
                continue
            if e["mode"] == "align":
                a = float(np.clip((float(d.time) - e["t0"]) / ALIGN_S, 0.0, 1.0))
                a = a * a * (3 - 2 * a)
                c = (1 - a) * e["start"][0] + a * e["end"][0]
                rots = Rotation.from_matrix(np.stack([e["start"][1], e["end"][1]]))
                R_s = Slerp([0.0, 1.0], rots)([a]).as_matrix()[0]
                self._set_piece(piece, e["skewer"], c, R_s, e["plug_in_root"])
            else:
                if e["mode"] == "slide_out" and self._hand_off_piece(piece, e):
                    self.stop_takeoff(piece, "the hand left the piece")
                released = THREADED_CONTACTS and e.get("released")
                self._mark(piece, True, RELEASED_BITS if released else WELDED_BITS)
                self._keep_pierced(piece, e["skewer"])
                c = e["centre_s"] + self._s_now(e) * e["axis_s"]
                self._set_piece(piece, e["skewer"], c, e["R_on"], e["plug_in_root"])

    def _guide_draw(self):
        """While he draws a skewer up out of the shared holder, it slides along its own line (the holder's hole
        guides it, as a pencil out of a cup): the weld's small sideways tracking errors swept the stick through its
        neighbours (v4m: skewers 1, 2, 5, 7 knocked from a 5 cm-forward stance). At the end of the draw the weld
        takes the stick where it is (no jump)."""
        h, d = self.h, self.data
        drawing = DRAW_PHASE in (getattr(h, "phase_name", "") or "")
        held = [n for n, v in h.attached.items() if n in self.scene.skewers]
        if self.draw is not None and (not drawing or self.draw["skewer"] not in h.attached):
            name, side = self.draw["skewer"], self.draw["side"]
            self.draw = None
            if name in h.attached:
                p, R = h._hand_pose(side)
                b = h.body_id[name]
                h.attached[name] = (side, R.T @ (d.xpos[b] - p), R.T @ d.xmat[b].reshape(3, 3))
            return
        if not drawing or not held:
            return
        name = held[0]
        adr, dof = h.free[name]
        if self.draw is None:
            _, axis, _, _ = self.scene.stick(name)
            self.draw = dict(skewer=name, side=h.attached[name][0], pos0=d.qpos[adr : adr + 3].copy(),
                             quat0=d.qpos[adr + 3 : adr + 7].copy(), up=-axis)  # fmt: skip
        g = self.draw
        s = max(0.0, float((d.qpos[adr : adr + 3] - g["pos0"]) @ g["up"]))
        v = float(d.qvel[dof : dof + 3] @ g["up"])
        d.qpos[adr : adr + 3] = g["pos0"] + g["up"] * s
        d.qpos[adr + 3 : adr + 7] = g["quat0"]
        d.qvel[dof : dof + 3] = g["up"] * v
        d.qvel[dof + 3 : dof + 6] = 0.0

    def _assembly_geoms(self, skewer):
        names = [skewer, *[p for p, e in self.entries.items() if e["skewer"] == skewer]]
        return [g for n in names for g in self.scene.geoms(n)]

    def _drop_to_support(self, skewer) -> float:
        """How far the laid stick (with its pieces) is above what is under it: the least exact distance from its
        collision geoms to any other geom below their centres (mj_geomDistance; geom AABB corners hang below round
        pieces and started rays inside the plate, which sank a laid stick into it and knocked the plate)."""
        m, d = self.model, self.data
        own = self._assembly_geoms(skewer)
        own_set = set(own)
        hand = {g for s in "lr" for g in np.asarray(self.h.hand_geoms[s], int).tolist()}
        lo = min(float(d.geom_xpos[g][2]) for g in own)
        centre = np.mean([d.geom_xpos[g] for g in own], axis=0)
        fromto = np.zeros(6)
        best = 0.05
        for g2 in range(m.ngeom):
            if g2 in own_set or g2 in hand or not (m.geom_contype[g2] or m.geom_conaffinity[g2]):
                continue
            if float(d.geom_xpos[g2][2]) - m.geom_rbound[g2] > lo or np.linalg.norm(
                    d.geom_xpos[g2][:2] - centre[:2]) - m.geom_rbound[g2] > 0.35:
                continue
            for g1 in own:
                dist = mujoco.mj_geomDistance(m, d, g1, g2, best, fromto)
                if dist < best and fromto[5] <= fromto[2] + 1e-6:
                    best = dist
        return max(0.0, best - 0.0005)

    def _rest_sticks(self):
        m, d = self.model, self.data
        loaded = {e["skewer"] for e in self.entries.values() if e["mode"] == "fixed"}
        from cooke.tasks.fruit_skewer.state import handoffs_offered

        touched = (self.scene.robot_touched() if self.scene.robot_touched is not None
                   and handoffs_offered(self.scene) else set())
        for skewer in list(self.rest):
            if skewer not in loaded or skewer in self.h.attached or skewer in touched:
                del self.rest[skewer]
                self._mark(skewer, False)
        for skewer in loaded:
            if skewer in self.h.attached or skewer in touched:
                continue
            adr, dof = self.h.free[skewer]
            if skewer not in self.rest:
                drop = self._drop_to_support(skewer)
                pos = d.qpos[adr : adr + 3].copy() - np.array([0.0, 0.0, drop])
                self.rest[skewer] = (pos, d.qpos[adr + 3 : adr + 7].copy())
                self._mark(skewer, True, RESTING_BITS)
                self.events.append(dict(t=round(float(d.time), 3), event="rests", skewer=skewer,
                                        lowered_mm=round(drop * 1000, 1)))  # fmt: skip
            pos, quat = self.rest[skewer]
            self._mark(skewer, True, RESTING_BITS)
            d.qpos[adr : adr + 3] = pos
            d.qpos[adr + 3 : adr + 7] = quat
            d.qvel[dof : dof + 6] = 0.0
            for b in self._subtree(skewer):
                d.xfrc_applied[b, :] = 0.0
                d.xfrc_applied[b, 2] = float(m.body_mass[b]) * -float(m.opt.gravity[2])

    def report(self) -> dict:
        return dict(attach=True, capture_m=CAPTURE_M, events=list(self.events[-200:]),
                    on_sticks={p: e["skewer"] for p, e in self.entries.items()})


def forearm_up_phase(scene, side: str, name: str, forward: float | None = None) -> dict:
    """A free hand low at his side (hanging, or resting on the worktop) first comes forward and up, bending the
    elbow. From hanging, the rise toward a bowl went through his own thigh (3.3 mm, serving b); from resting low by the
    table edge, top_pick's palm approach stepped him 13 cm back, undoing his stance (serving a, skewer 1)."""
    from cooke.tasks.fruit_skewer import skills as fs

    def up(hh):
        here = fs.measured_pinch(hh, side)
        if here[2] > scene.worktop_z() + FOREARM_UP_M - 0.02:
            return None
        R = hh.data.xmat[hh.model.body("base").id].reshape(3, 3)
        ahead = FOREARM_FORWARD_M if forward is None else forward
        return np.r_[(here + R[:, 0] * ahead)[:2], scene.worktop_z() + FOREARM_UP_M]

    return dict(kind="steps", name=name, steps=[fs.goto(up, lambda _: side)])



def robot_boxes(scene, item, radius: float = 0.30):
    """World AABBs of the robot's collision geoms near ``item`` (its parked grippers stand over the trays)."""
    from cooke.kitchen.props import geom_points

    m, d = scene.model, scene.data
    c = scene.centre(item)
    lows, highs = [], []
    for g in range(m.ngeom):
        name = (m.geom(g).name or "") + " " + (m.body(int(m.geom_bodyid[g])).name or "")
        if "yam_" not in name or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > radius:
            continue
        p = geom_points(m, d, [g])
        lows.append(p.min(0))
        highs.append(p.max(0))
    return np.asarray(lows).reshape(-1, 3), np.asarray(highs).reshape(-1, 3)


def pinch_geometry(scene, piece):
    """choose_pinch's geometry for ``piece``: its points and its neighbours' boxes, the robot's included."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.kitchen.props import geom_points

    lows, highs = fs.neighbour_boxes(scene, piece)
    rl, rh = robot_boxes(scene, piece)
    return dict(points=geom_points(scene.model, scene.data, scene.geoms(piece)),
                boxes=(np.concatenate([lows, rl]), np.concatenate([highs, rh])))
def plan_skewer_piece(scene, h, kind: str, skewer: str):
    """SkewerPiece with the attach: pinch a ``kind`` piece from its bowl (the stand-in's weld), carry it to just past
    the tip of the stick he holds (in front of his chest where he stands), let it be captured, push it along the stick
    to its slot, let go, and bring the hand back beside him."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.human import human_skills as sk

    welds: StickWelds = h.stick_welds
    held = fs.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}" + (f" (you hold {held[0]})" if held else ""))
    side = fs.other(held[1])
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    reserved = getattr(scene, "partner_reserved", set())
    candidates = [n for n in scene.bowl_pieces(kind) if n not in reserved]
    from_board = []
    if BOARD_PIECES:
        from_board = [n for n, k in scene.pieces.items()
                      if k == kind and n not in candidates and n not in h.attached and scene.pierced_by(n) is None
                      and scene.inside_xy(n, fs.BOARD) and scene.box(n)[0][2] < scene.top(fs.BOARD) + 0.02]
        candidates = from_board or candidates
    from cooke.tasks.fruit_skewer import person_recovery as rec

    loose = rec.loose_pieces(scene, h, kind, exclude=[*candidates, *reserved]) if rec.ENABLED else []
    candidates = list(candidates) + loose
    from_robot_board = []
    if ROBOT_BOARD_PIECES and not candidates:
        touched = scene.robot_touched()
        from_robot_board = [n for n, k in scene.pieces.items()
                            if k == kind and n not in h.attached and n not in touched and n not in reserved
                            and scene.pierced_by(n) is None and scene.body(ROBOT_BOARD) >= 0
                            and scene.inside_xy(n, ROBOT_BOARD)
                            and scene.box(n)[0][2] < scene.top(ROBOT_BOARD) + 0.03
                            and float(scene.centre(n)[0]) <= float(scene.box(ROBOT_BOARD)[0][0]) + ROBOT_BOARD_REACH_M]
        candidates = from_robot_board
    if not candidates:
        raise sk.SkillError(f"no {kind} left in its bowl" + (" or on your board" if BOARD_PIECES else "")
                            + (" or lying loose in reach" if rec.ENABLED else "")
                            + (" or on the robot's board within your reach" if ROBOT_BOARD_PIECES else ""))  # fmt: skip
    base = scene.data.xpos[scene.model.body("base").id]
    shoulder = base + scene.data.xmat[scene.model.body("base").id].reshape(3, 3) @ np.array(
        [0.0, -0.17 if side == "r" else 0.17, 0.0])

    ranked = []
    for piece in candidates:
        _, _, _, clearance, yaw = fs.choose_pinch(scene, h, side, piece, fs.PAD_ABOVE_M,
                                                  _geometry=pinch_geometry(scene, piece))
        dist = float(np.linalg.norm(scene.centre(piece)[:2] - shoulder[:2]))
        ranked.append((-(min(clearance, 0.004) * 10.0) + dist, piece, clearance, yaw))
    ranked.sort()
    _, piece, clearance, yaw = ranked[0]
    if piece in loose:
        rec.note_try(h, piece)
    before = scene.on(skewer)
    source = ("board" if piece in from_board else ("recovery:" + rec.surface(scene, piece)) if piece in loose
              else "robot_board" if piece in from_robot_board else "bowl")  # fmt: skip
    info = dict(item=piece, kind=kind, skewer=skewer, hand=side, before=before, moving=[skewer, *before],
                source=source, board_candidates=from_board, attach=True, pick_clearance_mm=round(clearance * 1000, 2), pick_yaw_deg=yaw)  # fmt: skip
    state = {}

    def clear_of(hh):
        return [skewer, *scene.on(skewer)]

    pick = fs.top_pick(scene, piece, side, info, pad_above=fs.PAD_ABOVE_M, clear_of=clear_of, name="pinch",
                       yaws=(yaw,))

    pick.insert(1, forearm_up_phase(scene, side, "pinch: forearm up from your side"))
    pick[0] = dict(pick[0], walk=True)
    pick = fs.walk_phases(pick)

    def line_point(out_m):
        centre, axis, tip_end, _ = scene.stick(skewer)
        return centre + axis * (tip_end + scene.half_len(piece) + out_m)

    def hand_for(piece_goal):
        _, c, _ = welds._plug(piece)
        return np.asarray(piece_goal) + (fs.measured_pinch(h, side) - c)

    def over_tip(hh):
        return hand_for(line_point(LINE_UP_OUT_M) + np.array([0.0, 0.0, TRAVEL_ABOVE_M]))

    def in_low(hh):
        """First halfway toward him at the pickup height: the idle YAM's open jaws stand ~19 cm over the outer
        bowls, so a rise straight from the bowl toward the stick met a jaw pad (v4m kiwi and banana bowls)."""
        here = fs.measured_pinch(hh, side)
        goal = over_tip(hh)
        return np.r_[(here[:2] + goal[:2]) / 2, here[2]]

    def to_tip(hh):
        return hand_for(line_point(LINE_UP_OUT_M))

    def correct(hh):
        """The last commanded hand point moved by the piece's measured miss (the solver's bias near the tip repeats:
        re-aiming at the same point left a strawberry 1.0 cm off the line three times, dev solo)."""
        _, c, _ = welds._plug(piece)
        err = line_point(LINE_UP_OUT_M) - c
        n = float(np.linalg.norm(err))
        if n > 0.03:
            err *= 0.03 / n
        return hh.frame.world_point(hh.body.pinch(side)) + err

    def stick_to_piece(hh):
        """The skewer hand moved by the piece's miss, reversed (the tip goes to the piece), at most LINEUP_STICK_MAX_M."""
        _, c, _ = welds._plug(piece)
        err = c - line_point(LINE_UP_OUT_M)
        n = float(np.linalg.norm(err))
        if n > LINEUP_STICK_MAX_M:
            err *= LINEUP_STICK_MAX_M / n
        return hh.frame.world_point(hh.body.pinch(held[1])) + err

    def try_capture(hh):
        ok, lateral, beyond = welds.lined_up(piece, skewer)
        info.setdefault("line_up_tries", []).append(dict(lateral_mm=round(lateral * 1000, 1),
                                                         beyond_tip_mm=round(beyond * 1000, 1)))
        if ok:
            welds.capture(piece, skewer, side)
            info["captured"] = True
            return
        state["tries"] = state.get("tries", 0) + 1
        if state["tries"] > CAPTURE_TRIES:
            raise sk.SkillError(f"could not bring the {kind} to the tip (off the stick line by {lateral * 100:.1f} cm)")
        tries = info["line_up_tries"]
        stuck = len(tries) >= 2 and abs(tries[-2]["lateral_mm"] - tries[-1]["lateral_mm"]) < LINEUP_STUCK_M * 1000
        if LINEUP_STICK and stuck:
            info["line_up_moved_stick"] = info.get("line_up_moved_stick", 0) + 1
            hh.queue[:0] = [dict(kind="steps", name="bring the stick to the piece",
                                 steps=[fs.goto(stick_to_piece, lambda _: held[1])]),
                            fs.settle(held[1], tol=0.004, timeout=0.8),
                            dict(kind="call", fn=try_capture, name="onto the tip")]  # fmt: skip
            return
        hh.queue[:0] = [dict(kind="steps", name="line it up with the tip", steps=[fs.goto(correct, lambda _: side)]),
                        fs.settle(side, tol=0.004, timeout=0.8),
                        dict(kind="call", fn=try_capture, name="onto the tip")]  # fmt: skip

    def begin_push(hh):
        grip = fs.measured_pinch(hh, held[1])
        slot = fs.slot_centre(scene, skewer, piece, grip=grip)
        welds.start_push(piece, slot)
        e = welds.entries[piece]
        centre, axis, _, _ = scene.stick(skewer)
        dist = max(0.0, e["s_line"] - slot)
        n = max(1, int(math.ceil(dist / PUSH_STEP_M)))
        start = fs.measured_pinch(hh, side).copy()
        info.update(slot_axial_m=round(slot, 4), push_m=round(dist, 4))
        hh.queue[:0] = [dict(kind="steps", name="push it along the stick",
                             steps=[fs.goto(lambda _, k=k: start - axis * dist * k / n, lambda _: side)
                                    for k in range(1, n + 1)]),
                        fs.settle(side, tol=0.006, timeout=0.8),
                        dict(kind="call", fn=lambda _: welds.finish_push(piece), name="seated")]  # fmt: skip

    def let_go(hh):
        hh.released.append(piece)
        hh.pending_restore[(side, piece)] = float(hh.data.time) + 1.0

    phases = [
        *pick,
        dict(kind="steps", name="carry it over the tip", steps=[fs.goto(in_low, lambda _: side),
                                                                fs.goto(over_tip, lambda _: side)]),
        fs.settle(side, tol=0.01, timeout=1.0),
        dict(kind="steps", name="bring it to the tip", steps=[fs.goto(to_tip, lambda _: side),
                                                              fs.goto(to_tip, lambda _: side)]),
        fs.settle(side, tol=0.004, timeout=0.8),
        dict(kind="call", fn=try_capture, name="onto the tip"),
        fs.wait(ALIGN_S + 0.1, "it turns onto the stick"),
        dict(kind="call", fn=begin_push, name="push"),
        dict(kind="steps", name="let go", steps=[sk.grip(lambda _: side, 1.0)]),
        dict(kind="call", fn=let_go),
        dict(kind="steps", name="hand up off it", steps=[sk.up(lambda _: side, 0.05)]),
        dict(kind="call", fn=lambda _: info.update(released=welds.release(piece)), name="clear of it"),
        *fs.withdraw_steps(scene, side),
    ]
    return phases, info


def plan_take_off_top(scene, h, skewer: str):
    """TakeOffTop with the attach (TAKEOFF): the free hand comes over the top piece of the stick he holds, closes on
    it, draws it outward along the stick past the tip (the weld keeps it on the stick line until then), and puts it
    down on his board. The physics plan's high top-down pinch over the held stick was out of reach after attach
    threading (12.6 cm short; "no natural pinch"), and the Qwen person repeated it hundreds of times (v4n runs)."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.tasks.fruit_skewer import grasp_search
    from cooke.human import human_skills as sk

    welds: StickWelds = h.stick_welds
    held = fs.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}" + (f" (you hold {held[0]})" if held else ""))
    on = scene.on(skewer)
    if not on:
        raise sk.SkillError(f"{skewer} has nothing on it")
    side = fs.other(held[1])
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    piece = on[-1]
    if piece not in welds.entries:
        raise sk.SkillError(f"{scene.pieces[piece]} is not seated on {skewer}")
    info = dict(item=piece, kind=scene.pieces[piece], skewer=skewer, hand=side, before=on, moving=[skewer, *on],
                attach=True)  # fmt: skip

    state = {}

    def centre(_=None):
        return welds._plug(piece)[1]

    def prepare(hh):
        """A top pinch across the stick (fruit_skewer.skills.pinch_on_stick's yaws), the nearest-reached one when
        none is strictly natural: the attach holds it, so the pads need not pass the strict check."""
        from cooke.kitchen.props import geom_points

        hh.allowed = {"__none__"}
        hh.force_side, hh.hold_stance, hh.straight_reach = side, True, True
        hh.natural.prepare_bowl_hand(side)
        pinch = hh.natural.index_pinches[side]
        _, axis, _, _ = scene.stick(skewer)
        across = fs.wrap180(fs.yaw_of(axis) + 90.0)
        pts = geom_points(scene.model, scene.data, scene.geoms(piece))
        point = centre() + np.array([0.0, 0.0, 0.004])
        best = None
        for yaw in np.arange(fs.PUSH_YAW_RANGE[0], fs.PUSH_YAW_RANGE[1] + 0.1, 7.5):
            f = fs.yaw_rotation(yaw) @ [1.0, 0.0, 0.0]
            closure = pinch.closure_for(float(np.ptp(pts @ f)) + 0.003)
            R = fs.pinch_rotation(pinch, closure, f)
            miss, lean = grasp_search.ik_probe(hh, side, point, R, closure)
            key = (not fs.natural_pose(miss, lean, fs.NEAR_LEAN_RANGE), miss, abs(fs.wrap180(yaw - across)))
            if best is None or key < best[0]:
                best = (key, R, closure, float(yaw), miss)
        _, R, closure, yaw, miss = best
        fs.set_grasp(hh, side, R, closure)
        info.update(grasp_yaw_deg=yaw, grasp_probe_miss_mm=round(float(miss) * 1000, 1))

    def over(hh):
        return centre() + np.array([0.0, 0.0, 0.04])

    def at(hh):
        return centre() + np.array([0.0, 0.0, 0.004])

    def slide_out(hh):
        e = welds.entries.get(piece)
        if e is None:
            return None
        c0, axis, tip_end, _ = scene.stick(skewer)
        left = tip_end + scene.half_len(piece) + 0.015 - float((centre() - c0) @ axis)
        if left <= 0.0:
            return None
        return fs.measured_pinch(hh, side) + axis * min(left, PUSH_STEP_M)

    def left_m():
        c0, axis, tip_end, _ = scene.stick(skewer)
        return tip_end + scene.half_len(piece) + 0.015 - float((centre() - c0) @ axis)

    def draw_more(hh):
        """Another draw outward while it is still on (the arm's reach shortens the commanded moves near full
        extension); at most TAKEOFF_DRAWS."""
        state["draws"] = state.get("draws", 0) + 1
        info["left_mm"] = round(left_m() * 1000, 1)
        if left_m() <= 0.0 or state["draws"] > TAKEOFF_DRAWS:
            return
        hh.queue[:0] = [dict(kind="steps", name="draw it off the tip", steps=[fs.goto(slide_out, lambda _: side)]),
                        fs.settle(side, tol=0.006, timeout=0.6),
                        dict(kind="call", fn=draw_more, name="off yet")]  # fmt: skip

    def taken(hh):
        if not welds.finish_takeoff(piece, side):
            welds.stop_takeoff(piece, "did not come off the tip")
            raise sk.SkillError(f"the {info['kind']} did not come off the tip ({left_m() * 100:.1f} cm still on)")
        hh.allowed = {piece}

    phases = [
        forearm_up_phase(scene, side, "take off: forearm up from your side"),
        dict(kind="call", fn=prepare),
        dict(kind="steps", name="above the top piece", steps=[fs.goto(over, lambda _: side, gripper=1.0)]),
        fs.settle(side, tol=0.01, timeout=1.0),
        dict(kind="steps", name="onto it", steps=[fs.goto(at, lambda _: side), fs.goto(at, lambda _: side)]),
        fs.settle(side, tol=0.005, timeout=0.8),
        dict(kind="steps", name="close on it", steps=[sk.grip(lambda _: side, 0.0)]),
        dict(kind="call", fn=lambda _: welds.start_takeoff(piece, side), name="take hold"),
        dict(kind="call", fn=draw_more, name="draw it off the tip"),
        dict(kind="call", fn=taken, name="off the tip"),
        dict(kind="steps", name="lift it clear", steps=[sk.up(lambda _: side, 0.04)]),
        *fs.lower_and_release(scene, piece, side, lambda hh, s={}: s.setdefault("p", fs.board_spot(scene, skewer)),
                              0.006, lambda hh: [piece], "onto your board"),  # fmt: skip
        *fs.withdraw_steps(scene, side),
    ]
    return phases, info


def plan(task: str, scene, h):
    """The attach skills (None: the task keeps fruit_skewer.skills' own plan)."""
    from cooke.tasks.fruit_skewer import skills as fs

    kind, _, arg = task.partition("_")
    if kind == "TakeOffTop" and TAKEOFF:
        return plan_take_off_top(scene, h, fs.stick_of(scene, arg))
    if kind == "SkewerPiece":
        fruit, _, k = arg.rpartition("_")
        return plan_skewer_piece(scene, h, fruit, fs.stick_of(scene, k))
    if kind == "ServeSkewer":
        return plan_serve_from_home(scene, h, fs.stick_of(scene, arg))
    if kind == "PickSkewer":
        return plan_pick_skewer(scene, h, fs.stick_of(scene, arg))
    return None


def plan_pick_skewer(scene, h, skewer: str):
    """fruit_skewer.skills' PickSkewer with one more waypoint: from the low rise beside him the hand goes halfway to
    the holder's hover first. Taken from his spot, the one long rising reach to the hover swung the hand down through
    the left tray (v4m serving b, skewer 1: hand 5 cm below the worktop, the left bowls knocked); a hand raised
    straight up first left the hover unreachable for the solver."""
    from cooke.tasks.fruit_skewer import skills as fs

    phases, info = fs.plan_pick_skewer(scene, h, skewer)
    side = info.get("hand", fs.SKEWER_HAND)
    k = next((i for i, ph in enumerate(phases) if ph.get("name", "").endswith("raise toward it")), None)
    if k is not None:
        def halfway(hh):
            """Halfway (in a straight line) from the risen hand to the hover over the paddle (HOLDER_HOVER_M)."""
            here = fs.measured_pinch(hh, side)
            c, _, _, _, _ = scene.handle(skewer)
            hover = np.r_[c[:2], scene.top(skewer) + fs.HOLDER_HOVER_M]
            return (here + hover) / 2

        phases.insert(k + 1, dict(kind="steps", name="the handle: halfway over to the holder",
                                  steps=[fs.goto(halfway, lambda _: side)]))
        info["halfway_waypoint"] = True
        prep = next(i for i, ph in enumerate(phases) if ph["kind"] == "call" and ph["fn"].__name__ == "prepare")
        phases.insert(prep, forearm_up_phase(scene, side, "the handle: forearm up from your side"))
    if FREE_HAND_UP:
        phases.insert(0, forearm_up_phase(scene, fs.other(side), "the other hand up beside you", forward=0.0))
    return phases, info


def plan_serve_from_home(scene, h, skewer: str):
    """ServeSkewer from his spot: threading where he picked leaves him standing at the last bowl, and the serve's
    side step and turn are planned from his spot (from beside the right tray his left hand went down through the
    holder's handles). He steps home with the loaded stick first, then fruit_skewer.skills' serve is planned there."""
    from cooke.tasks.fruit_skewer import skills as fs
    from cooke.human import human_skills as sk

    held = fs.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}")
    side = held[1]
    on = scene.on(skewer)
    info = dict(item=skewer, skewer=skewer, hand=side, before=on, moving=[skewer, *on], attach=True)

    def serve_here(hh):
        phases, planned = fs.plan_serve(scene, hh, skewer)
        info.update({k: v for k, v in planned.items() if k not in info})
        hh.queue[:0] = phases

    home = np.asarray(h.natural.home, float)
    away = float(np.linalg.norm(np.asarray(h.natural.stance(), float)[:2] - home[:2]))
    info["stepped_home_m"] = round(away, 3)
    steps = [] if away < 0.03 else [
        *fs.forced_stance_phases(scene, lambda hh: np.asarray(hh.natural.home, float).copy(), side,
                                 "step back to your spot with the skewer"),
        fs.settle(side, timeout=1.0)]
    return [*steps, dict(kind="call", fn=serve_here, name="plan the serve")], info


def install(skills) -> StickWelds:
    """Attach mode on one FruitSkills: the stick welds run after every hand carry."""
    h = skills.human
    welds = StickWelds(skills)
    h.stick_welds = welds
    if os.environ.get("FRUIT_SCORE_ATTACHED") == "1":
        skills.scene.stick_welds = welds
    carry = h._carry

    def carry_and_weld():
        carry()
        welds.apply()

    h._carry = carry_and_weld
    if THREADED_CONTACTS:
        m = skills.model
        for g in range(m.ngeom):
            name = (m.geom(g).name or "") + " " + (m.body(int(m.geom_bodyid[g])).name or "")
            if "yam_" in name and (m.geom_contype[g], m.geom_conaffinity[g]) == (1, 1):
                m.geom_contype[g] = m.geom_conaffinity[g] = 1 | ROBOT_EXTRA_BIT
    return welds
