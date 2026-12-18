from __future__ import annotations

import math
import os
import mujoco
import numpy as np
from . import rules as cr

from cooke.tasks.cleanup.motion_settings import (
    GRIP_HZ, GRIP_ROT_HZ, GRIP_ZETA, GRIP_Z_HZ, HOME_GRIP_TOL, LEVEL_DEBUG, LIFT_OFF_M, PRESS_M,
    REAL_CARRY_VELOCITY, REAL_COMPLIANT, REAL_PAN_HOLD, REAL_PAN_REST_PIN, REAL_RELEASE_M,
    REAL_STROKE_ONLY, REST_PIN_MASS_X, REST_PIN_V, REST_PIN_W, REST_PIN_Z, SAME_GRIP_CLEAR_M, SNAP_DEG,
    SNAP_M, TABLE_Z, TOUCH_M, WEIGHT_FULL_M, WEIGHT_NONE_M,
)
from cooke.tasks.cleanup import support_geometry
from cooke.tasks.cleanup.support_geometry import level_in_hand, pan_geo, spec_of, to_local, tool_frames


def same_grip_tools(scene) -> frozenset:
    """task.yaml ``same_grip``: the tools the person always holds as when taken from their home (v13: the shared brush
    and towel; other tasks and v11/v12: none)."""
    return frozenset(spec_of(scene).get("same_grip") or ())


def at_home(scene, h, tool: str) -> bool:
    """The tool lies within HOME_GRIP_TOL of its home pose (position of its root body, and turn)."""
    f, d = tool_frames(scene, h, tool), scene.data
    R = d.xmat[f["root"]].reshape(3, 3)
    turn = math.degrees(math.acos(float(np.clip((np.trace(f["R0"].T @ R) - 1) / 2, -1.0, 1.0))))
    return float(np.linalg.norm(d.xpos[f["root"]] - f["p0"])) <= HOME_GRIP_TOL[0] and turn <= HOME_GRIP_TOL[1]


def computed_home_turn(scene, h, tool: str, side: str) -> np.ndarray:
    """rel_R (the attached body in ``side``'s hand body) as a top pinch at the tool's home grab point would turn it:
    the tool at home_R, the hand as natural_human.top_frame turns it toward that point from his home stance. For a hand
    that has not taken it from home yet (home grips: the real one is used once there is one). Its turn matches the real
    home pick's to 3.4 deg (the left hand, far_left); its position does not (4.9 cm: the pinch closes off
    the grab point), so only the turn is used, about where the hand holds it."""
    from cooke.human import natural_human as nh

    f = tool_frames(scene, h, tool)
    grab = f["p0"] + f["R0"] @ f["grab"]
    T = h.natural.home_T
    g = h.frame.point(grab)
    shoulder = T[:3, 3] + T[:3, 1] * (nh.SHOULDER_X if side == "l" else -nh.SHOULDER_X)
    flat = np.r_[(g - shoulder)[:2], 0.0]
    way = T[:3, 0].copy() if np.linalg.norm(flat) < 0.08 else flat / np.linalg.norm(flat)
    tilt = nh.finger_tilt_deg(float(np.linalg.norm(flat[:2])), float(shoulder[2] + nh.SHOULDER_Z - g[2]))
    W = h.frame.world_rotation(nh.top_frame(side, way, tilt))
    return W.T @ (f["R0"] @ f["Rb"])


def target_grip(scene, h, tool: str, side: str, rel_p, rel_R) -> tuple[np.ndarray, np.ndarray]:
    """The home grip of ``tool`` for ``side``'s hand: the grasp that hand made when it first took it from home
    (home_grips, the real one), else the computed turn (computed_home_turn) about the grab point where the hand holds
    it now (``rel_p``, ``rel_R``: the grasp as made)."""
    grip = pinned_grip(scene, tool, side)
    if grip is None:
        grip = h.__dict__.setdefault("home_grips", {}).get((tool, side))
    if grip is not None:
        return grip
    f = tool_frames(scene, h, tool)
    turn = computed_home_turn(scene, h, tool, side)
    Rb_T = f["Rb"].T
    held = rel_p + rel_R @ (Rb_T @ (f["grab"] - f["pb"]))
    return held - turn @ (Rb_T @ (f["grab"] - f["pb"])), turn


def pinned_grip(scene, tool: str, side: str):
    """task.yaml ``same_grip_poses[<actor>][<tool>][<side>]`` (``p``: rel_p, ``R``: rel_R row by row): the grip that
    hand made taking the tool from its home, recorded from the real pick (calibration run), so a hand that
    has not taken it from home in this episode holds it so too; None when not given. Actor: the scene's
    ``actor_label`` (the pair's person / partner), else the person."""
    poses = spec_of(scene).get("same_grip_poses") or {}
    one = ((poses.get(getattr(scene, "actor_label", None) or "person") or {}).get(tool) or {}).get(side)
    if not one:
        return None
    return np.asarray(one["p"], float).reshape(3), np.asarray(one["R"], float).reshape(3, 3)


def home_closure(scene, h, tool: str, side: str, fallback: float) -> float:
    """How far ``side``'s hand closes on ``tool`` taken from home: task.yaml same_grip_poses ``c``, else as recorded at
    its pick from home in this episode (on_grasp), else ``fallback``."""
    poses = spec_of(scene).get("same_grip_poses") or {}
    one = ((poses.get(getattr(scene, "actor_label", None) or "person") or {}).get(tool) or {}).get(side) or {}
    if one.get("c") is not None:
        return float(one["c"])
    return float(h.__dict__.get("home_closures", {}).get((tool, side), fallback))


def settle_grip(scene, h, tool: str, force: bool = False) -> None:
    """The held ``tool`` (pending since its grasp) set to its home grip (target_grip) in the hand: attach-style, as
    every grasp of the person's (the person's grasp need not be physical; the robot and the crumbs stay
    full physics). Unless ``force``, only once the tool so held would clear the worktop (SAME_GRIP_CLEAR_M): at the
    close it lies on it, and turned there it would dig into the worktop or the crumbs beside it."""
    pending = getattr(h, "same_grip_pending", None)
    if not pending or tool not in pending:
        return
    held = h.attached.get(tool)
    if held is None or h.natural is None:
        pending.discard(tool)
        return
    side, old_p, old_R = held
    rel_p, rel_R = target_grip(scene, h, tool, side, old_p, old_R)
    p, R = h._hand_pose(side)
    if not force:
        f = tool_frames(scene, h, tool)
        R_root = R @ rel_R @ f["Rb"].T
        p_root = p + R @ rel_p - R_root @ f["pb"]
        low = float(np.min((p_root + scene.engine.records[tool]["corners"] @ R_root.T)[:, 2]))
        if low < TABLE_Z + SAME_GRIP_CLEAR_M:
            return
    h.attached[tool] = (side, np.asarray(rel_p, float).copy(), np.asarray(rel_R, float).copy())
    pending.discard(tool)
    turn = math.degrees(math.acos(float(np.clip((np.trace(old_R.T @ rel_R) - 1) / 2, -1.0, 1.0))))
    how = ("pinned" if pinned_grip(scene, tool, side) is not None
           else "home" if (tool, side) in h.home_grips else "computed")  # fmt: skip
    grip_trace(scene, h, tool, side, how, turn, float(np.linalg.norm(old_p - rel_p)), force)


def grip_trace(scene, h, tool, side, how, turn_deg, shift_m, force=False, **extra) -> None:
    nat = h.natural
    info = dict(tool=tool, hand=side, how=how, turn_deg=round(turn_deg, 2), shift_cm=round(shift_m * 100, 2),
                forced=bool(force), grip_kind=nat.kind.get(side) if nat is not None else None,
                carried=nat is not None and side in nat.carried_grasps,
                wrist_set=(getattr(h, "wrist_rotation", {}) or {}).get(side) is not None,
                extra_set=(getattr(h, "extra_rot", {}) or {}).get(side) is not None, **extra)  # fmt: skip
    h._emit("same_grip", **info)
    if os.environ.get("CLEANUP_SAME_GRIP_TRACE"):
        print(f"[same_grip] t={float(scene.data.time):.2f} {info}", flush=True)


def on_grasp(scene, h, tool: str) -> None:
    """Right after the hand closed on a same_grip tool: taken from home, the grasp is that hand's home grip (kept, and
    recorded the first time); taken anywhere else (or passed from the other hand), set to the home grip
    (settle_grip)."""
    held = h.attached.get(tool)
    if held is None or h.natural is None:
        return
    side, rel_p, rel_R = held
    grips = h.__dict__.setdefault("home_grips", {})
    if at_home(scene, h, tool):
        h.__dict__.setdefault("home_closures", {}).setdefault((tool, side), float(h.body.closure[side]))
        if (tool, side) not in grips:
            grips[(tool, side)] = (np.asarray(rel_p, float).copy(), np.asarray(rel_R, float).copy())
            turn = math.degrees(math.acos(float(np.clip(
                (np.trace(computed_home_turn(scene, h, tool, side).T @ rel_R) - 1) / 2, -1.0, 1.0))))  # fmt: skip
            pin = pinned_grip(scene, tool, side)
            off = (-1.0, -1.0) if pin is None else (
                math.degrees(math.acos(float(np.clip((np.trace(pin[1].T @ rel_R) - 1) / 2, -1.0, 1.0)))),
                float(np.linalg.norm(pin[0] - rel_p)) * 100)  # fmt: skip
            grip_trace(scene, h, tool, side, "recorded at home (turn: computed vs real)", turn, 0.0,
                       actor=getattr(scene, "actor_label", None) or "person",
                       vs_pinned=[round(off[0], 2), round(off[1], 2)],
                       p=[round(float(x), 6) for x in rel_p], R=[round(float(x), 6) for x in np.ravel(rel_R)])
        h.same_grip_pending.discard(tool)
        return
    h.same_grip_pending.add(tool)


def settle_grip_phase(scene, tool: str) -> dict:
    """A call phase: the held tool's home grip now, if its snap is still pending (before strokes or a wipe)."""
    return dict(kind="call", fn=lambda h: settle_grip(scene, h, tool, force=True))


def real_sweep_on(scene) -> bool:
    from cooke.kitchen.effects.cleanup import real_sweep

    return real_sweep(spec_of(scene))


def install_real_sweep(scene, human) -> None:
    """With the real-contact switch: the sweeping tools carried with the hand's velocity, and the pins of a held
    dustpan applied after each carry (pin_pan)."""
    if not real_sweep_on(scene) or getattr(human, "pins", None) is not None:
        return
    human.pins = {}
    if REAL_CARRY_VELOCITY:
        brooms = {pair["broom"] for pair in (spec_of(scene).get("sweep_sets") or [{"broom": "hand_brush"}])}
        human.carry_velocity = set(getattr(human, "carry_velocity", ()) or ()) | brooms
    carry0 = human._carry
    compliant = set()
    if REAL_COMPLIANT:
        compliant = {pair["broom"] for pair in (spec_of(scene).get("sweep_sets") or [{"broom": "hand_brush"}])}

    def carry():
        held = {lb: (human.data.qpos[human.free[lb][0] : human.free[lb][0] + 7].copy(),
                     human.data.qvel[human.free[lb][1] : human.free[lb][1] + 6].copy())
                for lb in compliant if lb in human.attached and lb in human.free}  # fmt: skip
        for lb in compliant:
            if lb not in held:
                release_grip(human, lb)
        carry0()
        for lb, (q0, v0) in held.items():
            adr = human.free[lb][0]
            low = _lowest(human, lb)
            over = low + float(human.data.qpos[adr + 2] - q0[2]) - TABLE_Z
            carried = float(np.clip((over - WEIGHT_NONE_M) / (WEIGHT_FULL_M - WEIGHT_NONE_M), 0.0, 1.0))
            st = human.__dict__.setdefault("_on_table", {}).setdefault(lb, dict(on=False, yaw=None))
            stroking = (not REAL_STROKE_ONLY) or lb in human.__dict__.get("_stroking", ())
            if not stroking:
                carried = 1.0
                st["on"] = False
            if stroking and not st["on"] and low - TABLE_Z <= TOUCH_M and over < WEIGHT_FULL_M:
                st["on"], st["yaw"] = True, commanded_yaw(human, lb)
            elif st["on"] and over > LIFT_OFF_M:
                st["on"] = False
            if st["on"]:
                carried = 0.0
                share = 1.0
            else:
                share = max(1.0 - carried, float(np.clip(1.0 - (low - TABLE_Z - 0.01) / REAL_RELEASE_M, 0.0, 1.0)))
                if share <= 0.0:
                    st["yaw"] = None
            flat_on_table(scene, human, lb, share, yaw=st["yaw"])
            human.__dict__.setdefault("_carry_dbg", {})[lb] = dict(low=round(float(low - TABLE_Z), 4),
                                                                   over=round(float(over), 4), carried=round(carried, 3),
                                                                   share=round(float(share), 3), on=bool(st["on"]))  # fmt: skip
            if carried < 1.0 and _over_pan(scene, human, lb):
                carried = 1.0
            if carried < 1.0:
                over_set = _lowest_at(human, lb, human.data.qpos[adr : adr + 7]) - TABLE_Z
                human.data.qpos[adr + 2] -= (1.0 - carried) * (over_set + PRESS_M)
            compliant_grip(human, lb, q0, v0, carried)
        if REAL_PAN_REST_PIN:
            rest_pin(scene, human)
        for label, q in human.pins.items():
            adr, dof = human.free[label]
            human.data.qpos[adr : adr + 7] = q
            human.data.qvel[dof : dof + 6] = 0.0

    human._carry = carry
    if REAL_PAN_REST_PIN:
        people = _PIN_HUMANS.setdefault(id(human.data), [])
        if human not in people:
            people.append(human)


def own_pans(scene, human) -> list[str]:
    """The dustpan(s) this person sweeps into (his kit's), kept once found."""
    got = human.__dict__.get("_own_pans")
    if got is None:
        try:
            got = [support_geometry.kit_of(scene)["pan"]]
        except Exception:  # noqa: BLE001 (no kit: nothing to pin)
            got = []
        got = [p for p in got if p in getattr(human, "free", {})]
        human._own_pans = got
    return got


def rest_pin(scene, human) -> None:
    """The person's dustpan is held still wherever it rests on the worktop, free only while a hand of his
    carries it (to empty it or take it home): unpinned it was shoved by his hand and towel in the wipes, carried home
    with the stones in it, and once flung 57-62 cm (solo s2 / s3 / s7 / s9 / s11). Pinned again once at rest
    (REST_PIN_V, REST_PIN_W) with its underside near the worktop (REST_PIN_Z) after it is let go."""
    pins = human.pins
    for pan in own_pans(scene, human):
        if pan in human.attached:
            pins.pop(pan, None)
            continue
        if pan in pins:
            continue
        adr, dof = human.free[pan]
        v = human.data.qvel[dof : dof + 6]
        lo, _ = scene.box(pan)
        if (float(np.linalg.norm(v[:3])) < REST_PIN_V and float(np.linalg.norm(v[3:])) < REST_PIN_W
                and np.isfinite(lo).all() and float(lo[2]) - TABLE_Z < REST_PIN_Z):  # fmt: skip
            pins[pan] = human.data.qpos[adr : adr + 7].copy()
    for pan in own_pans(scene, human):
        _pan_heavy(human, pan, pan in pins)


def _pan_heavy(h, pan: str, on: bool) -> None:
    """A pinned pan made REST_PIN_MASS_X times heavier (mass and inertia of its bodies), so that within one
    control tick nothing shoves it before the pin puts it back; its own mass again while carried."""
    m = h.model
    saved = h.__dict__.setdefault("_pan_mass", {})
    if on and pan not in saved:
        root = int(h.model.jnt_bodyid[h.model.jnt_qposadr.tolist().index(h.free[pan][0])])
        bodies = [b for b in range(m.nbody) if b == root or _under(m, b, root)]
        saved[pan] = [(b, float(m.body_mass[b]), m.body_inertia[b].copy()) for b in bodies]
        for b, mass, inertia in saved[pan]:
            m.body_mass[b] = mass * REST_PIN_MASS_X
            m.body_inertia[b] = inertia * REST_PIN_MASS_X
    elif not on and pan in saved:
        for b, mass, inertia in saved.pop(pan):
            m.body_mass[b] = mass
            m.body_inertia[b] = inertia


def _grip_body(h, label: str) -> int:
    """The body of ``label`` that carries its free joint."""
    adr, _ = h.free[label]
    j = int(np.flatnonzero(h.model.jnt_qposadr == adr)[0])
    return int(h.model.jnt_bodyid[j])


def _mass_body(h, label: str) -> int:
    """The body of ``label``'s rigid subtree that carries its mass (the grip's wrench goes there: the free joint's own
    body of the iron brush is a massless frame, and a wrench at its "centre of mass" turned nothing, real3)."""
    m = h.model
    root = _grip_body(h, label)
    tree = [b for b in range(m.nbody) if b == root or _under(m, b, root)]
    return max(tree, key=lambda b: float(m.body_mass[b]))


def _under(m, b: int, root: int) -> bool:
    while b:
        if b == root:
            return True
        b = int(m.body_parentid[b])
    return False


_PIN_HUMANS: dict = {}
_GRIPS: dict = {}


def carried_point(scene, h, item: str, local) -> np.ndarray:
    """(real sweep) local_point of ``item`` as the hand carries it (the attachment's pose on the hand), not as it lies."""
    from cooke.kitchen.effects.cleanup import _inner

    m, d = scene.model, scene.data
    side, rel_p, rel_R = h.attached[item]
    p, R = h._hand_pose(side)
    root, inner = _grip_body(h, item), _inner(m, item)
    Rroot = d.xmat[root].reshape(3, 3)
    off = Rroot.T @ (d.xpos[inner] - d.xpos[root])
    R_in = Rroot.T @ d.xmat[inner].reshape(3, 3)
    R_set = R @ np.asarray(rel_R, float)
    return p + R @ np.asarray(rel_p, float) + R_set @ (off + R_in @ np.asarray(local, float))


def compliant_grip(h, label: str, q0, v0, carried: float = 1.0) -> None:
    """(real sweep) ``label`` back where physics left it (``q0``, ``v0``); the pose and velocity the carry just wrote
    become the set point of a spring-damper wrench at its massive body, recomputed at every physics step
    (_grip_control, MuJoCo's control callback), its weight carried by ``carried``; set at the set point instead when
    farther than SNAP_M / SNAP_DEG."""
    m, d = h.model, h.data
    adr, dof = h.free[label]
    qs, vs = d.qpos[adr : adr + 7].copy(), d.qvel[dof : dof + 6].copy()
    err = np.zeros(3)
    mujoco.mju_subQuat(err, qs[3:], q0[3:])
    key = (id(d), label)
    if float(np.linalg.norm(qs[:3] - q0[:3])) > SNAP_M or math.degrees(float(np.linalg.norm(err))) > SNAP_DEG:
        release_grip(h, label)
        return
    d.qpos[adr : adr + 7], d.qvel[dof : dof + 6] = q0, v0
    mujoco.mj_kinematics(m, d)
    _GRIPS[key] = dict(owner=id(h), m=m, d=d, adr=adr, dof=dof, root=_grip_body(h, label), b=_mass_body(h, label), qs=qs, vs=vs,
                       t=float(d.time), carried=float(carried), tick=float(m.opt.timestep) * 1.5 + 0.011)  # fmt: skip
    if mujoco.get_mjcb_control() is not _grip_control:
        mujoco.set_mjcb_control(_grip_control)


def release_grip(h, label: str) -> None:
    """(real sweep) no grip wrench of ``h``'s on ``label`` (let go, or carried as before). Another person's grip on it
    stays (in the pair the partner's carry, which never held the brush, released the person's grip every tick: real9
    pair, far_left's strokes moved nothing)."""
    g = _GRIPS.get((id(h.data), label))
    if g is None or g.get("owner") != id(h):
        return
    _GRIPS.pop((id(h.data), label), None)
    h.data.xfrc_applied[g["b"]] = 0.0


def _grip_control(m, d) -> None:
    """MuJoCo's control callback (every physics step): each live grip's spring-damper wrench toward its set point,
    the set position carried on with the set velocity since the control tick that wrote it; and each pinned dustpan
    (rest_pin, pin_pan) held where it was pinned."""
    for hp in _PIN_HUMANS.get(id(d), ()):
        if hp.data is not d:
            continue
        for label, q in hp.pins.items():
            adr, dof = hp.free[label]
            d.qpos[adr : adr + 7] = q
            d.qvel[dof : dof + 6] = 0.0
    for key, g in list(_GRIPS.items()):
        if g["d"] is not d or g["m"].nbody != m.nbody:
            continue
        if float(d.time) - g["t"] > g["tick"]:
            _GRIPS.pop(key, None)
            d.xfrc_applied[g["b"]] = 0.0
            continue
        adr, dof, root, b = g["adr"], g["dof"], g["root"], g["b"]
        qs, vs = g["qs"], g["vs"]
        dt = float(d.time) - g["t"]
        q, v = d.qpos[adr : adr + 7], d.qvel[dof : dof + 6]
        err = np.zeros(3)
        mujoco.mju_subQuat(err, qs[3:], q[3:])
        mass = float(m.body_subtreemass[root])
        w = 2.0 * math.pi * GRIP_HZ
        R = d.xmat[root].reshape(3, 3)
        Rs = np.zeros(9)
        mujoco.mju_quat2Mat(Rs, qs[3:])
        Rs = Rs.reshape(3, 3)
        at = d.xipos[b]
        arm = R.T @ (at - d.xpos[root])
        at_set = qs[:3] + vs[:3] * dt + Rs @ arm
        v_at = v[:3] + R @ np.cross(v[3:], arm)
        v_set = vs[:3] + Rs @ np.cross(vs[3:], arm)
        up = -g["carried"] * mass * np.asarray(m.opt.gravity, float)
        force = mass * (w * w * (at_set - at) + 2.0 * GRIP_ZETA * w * (v_set - v_at)) + up
        wz = 2.0 * math.pi * (GRIP_Z_HZ + g["carried"] * (GRIP_HZ - GRIP_Z_HZ))
        force[2] = mass * (wz * wz * (at_set[2] - at[2]) + 2.0 * GRIP_ZETA * wz * (v_set[2] - v_at[2])) + up[2]
        lever = d.subtree_com[root] - at
        inertia = max(float(np.max(m.body_inertia[b])) + mass * float(lever @ lever), mass * 0.1**2 / 12.0)
        wr = 2.0 * math.pi * GRIP_ROT_HZ
        torque = R @ (inertia * (wr * wr * err + 2.0 * GRIP_ZETA * wr * (vs[3:] - v[3:]))) + np.cross(lever, up)
        d.xfrc_applied[b, :3] = force
        d.xfrc_applied[b, 3:] = torque


def _over_pan(scene, h, label: str, margin: float = 0.005) -> bool:
    """Is any corner of ``label``'s collision boxes over a dustpan's scoop (its floor's outline in the pan's frame, from
    ``margin`` in front of its open edge)?"""
    m, d = h.model, h.data
    _lowest(h, label)
    corners = []
    for g in h._box_geoms[label]:
        R, sz = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz_ in (-1, 1):
                    corners.append(d.geom_xpos[g] + R @ (sz * np.array([sx, sy, sz_])))
    corners = np.array(corners)
    for pan in cr.pans(spec_of(scene)):
        if pan not in scene.items:
            continue
        x0, x1, y0, y1, _, _ = pan_geo(scene, pan)["scoop"]
        q = np.array([to_local(scene, pan, c) for c in corners])
        if ((q[:, 0] >= x0 - margin) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1)).any():
            return True
    return False


def _lowest_at(h, label: str, qpos7) -> float:
    """The lowest corner (world z) of ``label``'s collision boxes with its grip body at the free-joint pose ``qpos7``
    (the geometry relative to that body taken as it lies now)."""
    m, d = h.model, h.data
    _lowest(h, label)
    root = _grip_body(h, label)
    Rr, pr = d.xmat[root].reshape(3, 3), d.xpos[root]
    Rq = np.zeros(9)
    mujoco.mju_quat2Mat(Rq, np.asarray(qpos7[3:7], float))
    Rq = Rq.reshape(3, 3)
    low = 1e9
    for g in h._box_geoms[label]:
        R, sz = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        c_loc, R_loc = Rr.T @ (d.geom_xpos[g] - pr), Rr.T @ R
        Rw = Rq @ R_loc
        low = min(low, float(qpos7[2] + (Rq @ c_loc)[2] - np.abs(Rw[2, :]) @ sz))
    return low


def _lowest(h, label: str) -> float:
    """The lowest corner (world z) of ``label``'s collision boxes as it lies now."""
    m, d = h.model, h.data
    cache = h.__dict__.setdefault("_box_geoms", {})
    if label not in cache:
        root = _grip_body(h, label)
        cache[label] = [g for g in range(m.ngeom) if (m.geom_bodyid[g] == root or _under(m, int(m.geom_bodyid[g]), root))
                        and (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]  # fmt: skip
    low = 1e9
    for g in cache[label]:
        R, s = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        low = min(low, float(d.geom_xpos[g][2] - np.abs(R[2, :]) @ s))
    return low


def commanded_yaw(h, label: str) -> float:
    """The turn about the vertical the hand is commanded to give the held ``label`` (turn_broom's extra_rot), rad."""
    E = (getattr(h, "extra_rot", {}) or {}).get(h.held_side(label))
    return math.atan2(float(E[1, 0]), float(E[0, 0])) if E is not None else 0.0


def flat_root_R(scene, h, label: str, yaw: float) -> np.ndarray:
    """(real sweep) the world orientation of ``label``'s grip body lying flat as at its home, turned by ``yaw``."""
    d = h.data
    root = _grip_body(h, label)
    inner = int(scene.engine.records[label]["body"])
    R_rel = d.xmat[inner].reshape(3, 3).T @ d.xmat[root].reshape(3, 3)
    if _faces_back(scene, h):
        yaw = yaw + math.pi
    c, s_ = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ np.asarray(scene.engine.home_R[label], float) @ R_rel


def _faces_back(scene, h) -> bool:
    """Does this person face the other way across the table (his kit's ``flip``: the pair's partner)? Kept once found."""
    got = h.__dict__.get("_faces_back")
    if got is None:
        try:
            got = bool(support_geometry.kit_of(scene).get("flip"))
        except Exception:  # noqa: BLE001
            got = False
        h._faces_back = got
    return got


def pinch_in_root(h, label: str) -> np.ndarray:
    """(real sweep) the hand's pinch point in ``label``'s grip-body frame as the hand carries it (fixed while held:
    kept per grasp, computed at its first use)."""
    att = h.attached[label]
    cache = h.__dict__.setdefault("_pinch_in_root", {})
    hit = cache.get(label)
    if hit is not None and hit[0] is att:
        return hit[1]
    g = _pinch_in_root(h, label)
    cache[label] = (att, g)
    return g


def _pinch_in_root(h, label: str) -> np.ndarray:
    side, rel_p, rel_R = h.attached[label]
    p, R = h._hand_pose(side)
    R_set = R @ np.asarray(rel_R, float)
    return R_set.T @ (h.measured_pinch(side) - (p + R @ np.asarray(rel_p, float)))


def flat_tip_offset(scene, h, label: str, local) -> np.ndarray:
    """Real sweep: ``local`` (a point in the record body's frame) relative to the hand's pinch with
    ``label`` lying flat, turned by the hand's commanded turn: a fixed offset for a stroke, whatever the wrist does."""
    from cooke.kitchen.effects.cleanup import _inner

    m, d = scene.model, scene.data
    root, inner = _grip_body(h, label), _inner(m, label)
    Rroot = d.xmat[root].reshape(3, 3)
    off = Rroot.T @ (d.xpos[inner] - d.xpos[root])
    R_in = Rroot.T @ d.xmat[inner].reshape(3, 3)
    lever = off + R_in @ np.asarray(local, float)
    return flat_root_R(scene, h, label, commanded_yaw(h, label)) @ (lever - pinch_in_root(h, label))


def flat_on_table(scene, h, label: str, share: float, yaw: float | None = None) -> None:
    """(real sweep) on the worktop the brush lies flat on its bristles and turned as the stroke asks: the grip's set
    orientation goes, by ``share`` (0 in the air, 1 with the tips within WEIGHT_NONE_M of the worktop), from the hand's
    to its home orientation (lying flat at its home, as it is taken) turned about the vertical by the hand's commanded
    turn (turn_broom's extra_rot). Held as the soft wrist solve left it, the block was tilted 35-54 deg and turned 45-60
    deg instead of 90 for the broad-side pulls (posture2, real4: the plough did not care), so it came down on the stones
    on one corner and rode over them. A loose grip lets a flat brush settle on the table so; the grasp of a shared
    tool may be non-physical (as the level-held towel)."""
    if share <= 0.0:
        return
    m, d = h.model, h.data
    adr, dof = h.free[label]
    root = _grip_body(h, label)
    inner = int(scene.engine.records[label]["body"])
    R_rel = d.xmat[inner].reshape(3, 3).T @ d.xmat[root].reshape(3, 3)
    if yaw is None:
        yaw = commanded_yaw(h, label)
    R_int = flat_root_R(scene, h, label, yaw)
    q_int = np.zeros(4)
    mujoco.mju_mat2Quat(q_int, R_int.ravel())
    q_hand = d.qpos[adr + 3 : adr + 7].copy()
    if float(q_int @ q_hand) < 0.0:
        q_int = -q_int
    dq = np.zeros(3)
    mujoco.mju_subQuat(dq, q_int, q_hand)
    q = q_hand.copy()
    mujoco.mju_quatIntegrate(q, dq, float(share))
    lever = pinch_in_root(h, label)
    Rh, Rn = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(Rh, q_hand)
    mujoco.mju_quat2Mat(Rn, q)
    tip_world = d.qpos[adr : adr + 3] + Rh.reshape(3, 3) @ lever
    d.qpos[adr : adr + 3] = tip_world - Rn.reshape(3, 3) @ lever
    d.qpos[adr + 3 : adr + 7] = q
    d.qvel[dof + 3 : dof + 6] *= 1.0 - float(share)


def pin_pan(scene, h, pan: str, on: bool) -> None:
    """(real sweep, REAL_PAN_HOLD) hold ``pan`` still where it lies now (on) or let it be (off)."""
    pins = getattr(h, "pins", None)
    if pins is None or not REAL_PAN_HOLD or pan not in getattr(h, "free", {}):
        return
    if on:
        adr, _ = h.free[pan]
        pins[pan] = h.data.qpos[adr : adr + 7].copy()
    else:
        pins.pop(pan, None)


def install_same_grip(scene, human) -> None:
    """(v13, task.yaml ``same_grip``) every grasp of one of those tools by this person (picked anywhere, passed between
    his hands, taken from the robot or the floor) ends in the tool's home grip (settle_grip), on the first control tick
    it clears the worktop so held, or at the latest right before he sweeps or wipes with it (settle_grip_phase)."""
    tools = same_grip_tools(scene)
    if not tools or getattr(human, "same_grip_pending", None) is not None:
        return
    human.same_grip_pending = set()
    bind0, carry0 = human._bind_attachment, human._carry

    def bind(side, label, *, manage_contacts=True):
        bind0(side, label, manage_contacts=manage_contacts)
        if label in tools:
            on_grasp(scene, human, label)

    def carry():
        for tool in list(human.same_grip_pending):
            settle_grip(scene, human, tool)
        for tool in list(getattr(human, "level_hold", ())):
            level_in_hand(scene, human, tool)
        carry0()
        if LEVEL_DEBUG and getattr(human, "level_hold", None) is not None:
            t = float(scene.data.time)
            if int(t * 10) % 5 == 0 and human.__dict__.get("_lvl_t") != round(t, 1):
                human.__dict__["_lvl_t"] = round(t, 1)
                for tool in same_grip_tools(scene):
                    side = human.held_side(tool)
                    if side is None or tool not in human.attached:
                        continue
                    rec = scene.engine.records[tool]
                    k = int(np.argmin(np.asarray(rec["hi"]) - np.asarray(rec["lo"])))
                    root = rec["body"]
                    Rw = scene.data.xmat[root].reshape(3, 3)
                    fr = human.free.get(tool)
                    print(f"[level] t={t:.1f} {tool} hand={side} hold={sorted(human.level_hold)} k={k} "
                          f"root_axis_z={Rw[2, k]:.3f} free_body={fr} root={root} "
                          f"body_id={getattr(human, 'body_id', {}).get(tool)}", flush=True)

    human._bind_attachment, human._carry = bind, carry
