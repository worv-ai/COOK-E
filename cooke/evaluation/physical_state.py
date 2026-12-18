"""Contact evidence from one MuJoCo state. Call after forward dynamics.

No step, pose correction or success flag is injected. Evidence is local to a
caller's model/data; never cache it across ticks or candidate workers.
"""

from dataclasses import dataclass
import mujoco
import numpy as np
from .native_distance import native_geom_distance


@dataclass(frozen=True)
class SupportContact:
    geom_a: int
    geom_b: int
    body_a: int
    body_b: int
    gap: float
    normal_z: float
    force_z: float


def read_contacts(model, data, bodies, *, support_geoms=None):
    roots = model.body_rootid[model.geom_bodyid]
    gaps = {}
    result = []
    force = np.zeros(6)
    contacts = data.contact[: data.ncon]
    first, second = roots[contacts.geom1], roots[contacts.geom2]
    selected = (first != second) & np.isin(first, tuple(bodies)) & np.isin(second, tuple(bodies))
    if support_geoms is not None:
        selected &= np.isin(contacts.geom1, tuple(support_geoms)) | np.isin(contacts.geom2, tuple(support_geoms))
    for index in np.flatnonzero(selected):
        contact = contacts[index]
        ga, gb = int(contact.geom1), int(contact.geom2)
        a, b = int(first[index]), int(second[index])
        pair = tuple(sorted((ga, gb)))
        if pair not in gaps:
            gaps[pair] = native_geom_distance(model, data, *pair)
        mujoco.mj_contactForce(model, data, index, force)
        world_force = contact.frame.reshape(3, 3).T @ force[:3]
        result.append(SupportContact(ga, gb, a, b, gaps[pair], float(contact.frame[2]), float(world_force[2])))
    return result


def body_speed(model, data, body):
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
    return float(np.linalg.norm(velocity[3:])), float(np.linalg.norm(velocity[:3]))
