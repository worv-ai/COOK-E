"""Keep B's view of the fruit pair world (fruit_skewer.pair_scene: model ``b``, the world turned 180 degrees about x = P_X,
A's and B's names swapped) in step with the real MjData, and carry B's own writes back.

Both models have identical joint, dof, body and geom indices, so a state maps by index: hinge/slide joints are the
same numbers in both (the whole world is turned, so are their axes); a free joint's position and the linear part of
its velocity are turned by the half turn; its angular velocity is in the body frame (unchanged).
B's writes (his held items' free joints from the carry, xfrc_applied, model fields such as masses and contact bits) are
found by comparing with the state handed to him and turned back.
"""

from __future__ import annotations

import mujoco
import numpy as np

from scripts.run.fruit_skewer.pair_scene import P_X

MODEL_FIELDS = ("body_mass", "body_inertia", "body_gravcomp", "geom_contype", "geom_conaffinity")
ROT = np.diag([-1.0, -1.0, 1.0])
QZ = np.array([0.0, 0.0, 0.0, 1.0])


def _turn_pos(p):
    return np.array([2 * P_X - p[0], -p[1], p[2]])


def _unturn_pos(p):
    return np.array([2 * P_X - p[0], -p[1], p[2]])


def _turn_quat(q):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, QZ, np.asarray(q, float))
    return out


def _unturn_quat(q):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.array([0.0, 0.0, 0.0, -1.0]), np.asarray(q, float))
    return out


class Mirror:
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.db = mujoco.MjData(b)
        self.free = [(int(a.jnt_qposadr[j]), int(a.jnt_dofadr[j])) for j in range(a.njnt)
                     if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]  # fmt: skip
        self.handed = None
        self.mobile = []
        for prefix in ("", "other__"):
            ids = [a.joint(prefix + n).id for n in ("gr1_mobile_x", "gr1_mobile_y", "gr1_mobile_yaw")]
            self.mobile.append(tuple((int(a.jnt_qposadr[j]), int(a.jnt_dofadr[j])) for j in ids))

    @staticmethod
    def base_to_view(x, y, yaw):
        return 2 * P_X - x, -y, yaw - np.pi

    @staticmethod
    def base_to_real(x, y, yaw):
        return 2 * P_X - x, -y, yaw + np.pi

    def pull(self, d) -> None:
        """Real -> B's view (call before B's update)."""
        a, b, db = self.a, self.b, self.db
        db.time = d.time
        db.qpos[:] = d.qpos
        db.qvel[:] = d.qvel
        for qa, va in self.free:
            db.qpos[qa: qa + 3] = _turn_pos(d.qpos[qa: qa + 3])
            db.qpos[qa + 3: qa + 7] = _turn_quat(d.qpos[qa + 3: qa + 7])
            db.qvel[va: va + 3] = ROT @ d.qvel[va: va + 3]
        for (qx, vx), (qy, vy), (qw, vw) in self.mobile:
            db.qpos[qx], db.qpos[qy], db.qpos[qw] = self.base_to_view(d.qpos[qx], d.qpos[qy], d.qpos[qw])
            db.qvel[vx], db.qvel[vy] = -d.qvel[vx], -d.qvel[vy]
        db.ctrl[:] = d.ctrl
        if a.na:
            db.act[:] = d.act
        if a.neq:
            db.eq_active[:] = d.eq_active
        db.xfrc_applied[:] = d.xfrc_applied
        db.xfrc_applied[:, :3] = d.xfrc_applied[:, :3] @ ROT.T
        db.xfrc_applied[:, 3:] = d.xfrc_applied[:, 3:] @ ROT.T
        for name in MODEL_FIELDS:
            getattr(b, name)[:] = getattr(a, name)
        mujoco.mj_forward(b, db)
        self.handed = dict(qpos=db.qpos.copy(), qvel=db.qvel.copy(), xfrc=db.xfrc_applied.copy(),
                           model={n: getattr(b, n).copy() for n in MODEL_FIELDS})  # fmt: skip

    def push(self, d) -> list:
        """B's writes -> real (call after B's update); returns the free joints he moved."""
        a, b, db, h = self.a, self.b, self.db, self.handed
        moved = []
        for qa, va in self.free:
            if not (np.array_equal(db.qpos[qa: qa + 7], h["qpos"][qa: qa + 7])
                    and np.array_equal(db.qvel[va: va + 6], h["qvel"][va: va + 6])):  # fmt: skip
                d.qpos[qa: qa + 3] = _unturn_pos(db.qpos[qa: qa + 3])
                d.qpos[qa + 3: qa + 7] = _unturn_quat(db.qpos[qa + 3: qa + 7])
                d.qvel[va: va + 3] = ROT @ db.qvel[va: va + 3]
                d.qvel[va + 3: va + 6] = db.qvel[va + 3: va + 6]
                moved.append(qa)
        rows = np.flatnonzero(np.any(db.xfrc_applied != h["xfrc"], axis=1))
        for r in rows:
            d.xfrc_applied[r, :3] = ROT @ db.xfrc_applied[r, :3]
            d.xfrc_applied[r, 3:] = ROT @ db.xfrc_applied[r, 3:]
        for name in MODEL_FIELDS:
            now, before = getattr(b, name), h["model"][name]
            diff = np.flatnonzero((now != before).reshape(len(now), -1).any(axis=1)) if now.ndim > 1 else \
                np.flatnonzero(now != before)  # fmt: skip
            if len(diff):
                getattr(a, name)[diff] = now[diff]
        return moved
