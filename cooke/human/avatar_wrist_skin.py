"""Presentation-only dual-quaternion correction for the forearm/palm skin blend.

MuJoCo's native skinning remains responsible for the rest of the avatar. Metadata
lives in custom numerics so MJB caches retain canonical wrist vertices/weights,
including when a cache is saved after rendering. No dynamics fields are changed.
"""

from __future__ import annotations

import mujoco
import numpy as np

_SUFFIX = "_wrist_dq_v1"


def quat_mul(a, b):
    """Hamilton product, wxyz, with NumPy broadcasting."""
    a, b = np.broadcast_arrays(a, b)
    return np.concatenate(
        (
            a[..., :1] * b[..., :1] - np.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True),
            a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:]),
        ),
        axis=-1,
    )


def quat_conj(q):
    return np.asarray(q) * np.array([1.0, -1.0, -1.0, -1.0])


def rotate(q, v):
    return v + 2 * np.cross(q[..., 1:], np.cross(q[..., 1:], v) + q[..., :1] * v)


def blend_identity_rigid(points, rotation, translation, weights):
    """Blend identity and a rigid transform using normalized dual quaternions.

    rotation is a continuous, bind-aligned unit quaternion (not independently
    canonicalized each frame). This retains the joint's rotation direction across
    pi. A genuine singular 2*pi quaternion blend is rejected rather than hidden.
    """
    q = np.asarray(rotation, dtype=float)
    q = q / np.linalg.norm(q)
    dual = 0.5 * quat_mul(np.r_[0.0, translation], q)
    real = weights[:, None] * q
    real[:, 0] += 1 - weights
    dual = weights[:, None] * dual
    norm = np.linalg.norm(real, axis=1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Singular wrist dual-quaternion blend; unsupported full-turn pose")
    real /= norm
    dual /= norm
    shift = 2 * quat_mul(dual, quat_conj(real))[:, 1:]
    return rotate(real, points) + shift


def add_wrist_metadata(spec, skin_name, vertices, bodies, vertid, vertweight):
    """Persist only vertices with exactly the forearm/palm two-bone influences."""
    weights = np.zeros((len(vertices), len(bodies)))
    for b, (ids, values) in enumerate(zip(vertid, vertweight)):
        weights[np.asarray(ids, dtype=int), b] = values
    rows = []
    for side in ("l", "r"):
        arm = f"{side}_lower_arm_pitch"
        hand = f"{side}h_palm" if f"{side}h_palm" in bodies else f"{side}_hand_pitch"
        if arm not in bodies or hand not in bodies:
            continue
        a, b = bodies.index(arm), bodies.index(hand)
        selected = np.flatnonzero((weights[:, a] > 0) & (weights[:, b] > 0) & (np.count_nonzero(weights, axis=1) == 2))
        for v in selected:
            total = weights[v, a] + weights[v, b]
            rows.append([v, a, b, weights[v, b] / total, *vertices[v]])
    if rows:
        spec.add_numeric(name=skin_name + _SUFFIX, data=np.asarray(rows).ravel().tolist())


class WristSkinCorrection:
    """Update only a render model's wrist skin. Call after its mj_kinematics.

    Each corrected vertex is temporarily carried by the forearm skin bone, with
    its rest-coordinate position updated to produce the desired DQ world point.
    This avoids inverting an LBS matrix that becomes singular at 180 degrees.
    """

    def __init__(self, model):
        self.model = model
        self.groups = []
        neutral = None
        for skin in range(model.nskin):
            name = model.skin(skin).name or ""
            numeric = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name + _SUFFIX)
            if numeric < 0:
                continue
            records = model.numeric_data[
                model.numeric_adr[numeric] : model.numeric_adr[numeric] + model.numeric_size[numeric]
            ].reshape(-1, 7)
            if neutral is None:
                neutral = mujoco.MjData(model)
                neutral.qpos[:] = model.qpos0
                for j in range(model.njnt):
                    if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                        neutral.qpos[model.jnt_qposadr[j]] = 0
                mujoco.mj_kinematics(model, neutral)
            for pair in np.unique(records[:, 1:3].astype(int), axis=0):
                subset = records[np.all(records[:, 1:3] == pair, axis=1)]
                ids = subset[:, 0].astype(int)
                a, b = model.skin_boneadr[skin] + pair
                aid, bid = model.skin_bonebodyid[[a, b]]
                qa, qb = model.skin_bonebindquat[[a, b]].copy()
                pa, pb = model.skin_bonebindpos[[a, b]].copy()
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, qa)
                ra = rotation.reshape(3, 3).copy()
                mujoco.mju_quat2Mat(rotation, qb)
                rb = rotation.reshape(3, 3).copy()
                slots = []
                for bone in (a, b):
                    start, count = model.skin_bonevertadr[bone], model.skin_bonevertnum[bone]
                    lookup = {
                        int(v): int(start + k) for k, v in enumerate(model.skin_bonevertid[start : start + count])
                    }
                    slots.append(np.array([lookup[int(v)] for v in ids]))
                rest = subset[:, 4:7].copy()
                q0 = quat_mul(quat_mul(quat_conj(neutral.xquat[aid]), neutral.xquat[bid]), quat_mul(quat_conj(qb), qa))
                self.groups.append(
                    dict(
                        ids=ids + model.skin_vertadr[skin],
                        a=aid,
                        b=bid,
                        qa=qa,
                        qb=qb,
                        pa=pa,
                        pb=pb,
                        ra=ra,
                        rb=rb,
                        sign=1.0 if q0[0] >= 0 else -1.0,
                        weights=subset[:, 3].copy(),
                        rest=rest,
                        local=(rest - pa) @ ra,
                        slots=slots,
                    )
                )

    def restore(self):
        """Restore canonical LBS for explicit control renders, even after an MJB reload."""
        for g in self.groups:
            self.model.skin_vert[g["ids"]] = g["rest"]
            self.model.skin_bonevertweight[g["slots"][0]] = 1 - g["weights"]
            self.model.skin_bonevertweight[g["slots"][1]] = g["weights"]

    def update(self, data):
        for g in self.groups:
            a, b = g["a"], g["b"]
            ra, rb = data.xmat[a].reshape(3, 3), data.xmat[b].reshape(3, 3)
            q = (
                quat_mul(quat_mul(quat_conj(data.xquat[a]), data.xquat[b]), quat_mul(quat_conj(g["qb"]), g["qa"]))
                * g["sign"]
            )
            t = ra.T @ (rb @ g["rb"].T @ (g["pa"] - g["pb"]) + data.xpos[b] - data.xpos[a])
            local = blend_identity_rigid(g["local"], q, t, g["weights"])
            self.model.skin_vert[g["ids"]] = local @ g["ra"].T + g["pa"]
            self.model.skin_bonevertweight[g["slots"][0]] = 1.0
            self.model.skin_bonevertweight[g["slots"][1]] = 0.0
