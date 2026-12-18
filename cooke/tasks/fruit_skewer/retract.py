"""The fruit person's validated empty-hand retract, frozen from the execution audit.

a later shared change altered ``ScriptedPickPlaceHuman._retract_frames`` for every human: empty hands now only
withdraw to the table's clearance boundary and keep the stance (no relax to rest, no step back home), and it removed
``NaturalMotion.retract_frames``. On the fruit person (v5b, seed 7) that left a hand hovering by the shared
skewer holder after each skill: person alone fell from 1.00 exact (19/21 skills) to 0.75 (13/26), two people from 14/24 to
3/24 skills, skewer_8 knocked in nearly every skill. The fruit person keeps the earlier behaviour by default, on its own
class only: FruitAdapter sets it as the shared human's ``retract_motion`` hook.
The code below is the earlier code, unchanged except that it takes the driver / NaturalMotion as an argument.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from cooke.human.human_planner import EDGE_CLEARANCE, _off_table, hand_path, reach_duration
from cooke.human.human_retarget import ARM, WAIST


def retract_frames(human) -> list:
    """The earlier ScriptedPickPlaceHuman._retract_frames: each engaged hand withdraws off the table to beside the body
    along RoboDojo's hand path (minimum jerk), then the waist, arms, head and fingers relax to human_retarget.REST in
    joint space (minimum jerk), each over a person's reach time x slowdown."""
    from cooke.human import scripted_human as sh

    body, frames = human.body, []
    pace = 0.5 if getattr(human, "live_pace", False) else 1.0
    saved = body.ik.d.qpos.copy()
    for name in body.names:
        if name in WAIST or name in sh.HEAD or name[2:] in ARM:
            body.ik.d.qpos[body.ik._qadr(name)] = body.ik.rest[body.ik._qadr(name)]
    for side in ("l", "r"):
        body.ik.set_fingers(side, 0.0)
    mujoco.mj_kinematics(body.ik.m, body.ik.d)
    closure = dict(body.closure)
    body.closure = {"l": 0.0, "r": 0.0}
    rest, rest_pinch = body.joints(), {s: body.pinch(s) for s in ("l", "r")}
    body.closure = closure
    body.ik.d.qpos[:] = saved
    mujoco.mj_kinematics(body.ik.m, body.ik.d)
    for side in ("r", "l"):
        if body.engaged[side] is None:
            continue
        rest_off = _off_table(rest_pinch[side], body.table)
        withdraw = np.array([rest_off[0], max(rest_off[1], body.table[1] + EDGE_CLEARANCE), body.table[0] + 0.10])
        for a, b in ((body.pinch(side), withdraw), (withdraw, rest_off)):
            n = max(2, int(math.ceil(pace * reach_duration(float(np.linalg.norm(b - a))) * human.slowdown / sh.IK_DT)))
            for point in hand_path(a, b, n + 1, body.table)[1:]:
                body.solve({side: point})
                frames.append(body.joints())
        body.engaged[side] = None
    q0 = body.joints()
    n = max(2, int(math.ceil(pace * reach_duration(0.2) * human.slowdown / sh.IK_DT)))
    for k in range(1, n + 1):
        s = k / n
        s = 10 * s**3 - 15 * s**4 + 6 * s**5
        frames.append(q0 + (rest - q0) * s)
    body.ik.d.qpos[body.qadr] = rest
    body.closure = {"l": 0.0, "r": 0.0}
    mujoco.mj_kinematics(body.ik.m, body.ik.d)
    if human.natural is not None:
        return natural_retract_frames(human.natural, frames)
    return frames


def natural_retract_frames(nat, frames: list) -> list:
    """The earlier NaturalMotion.retract_frames (with the fruit walk speed): the relax-to-rest frames with a step back
    to the home stance under them (the hands are going to the body, so the base moves with them). The pending stances
    go through the _set_pending, so his played-path check applies."""
    from cooke.human.natural_human import min_jerk, step_frames

    start = nat.stance()
    home = nat.home
    dist = float(np.linalg.norm(home[:2] - start[:2]))
    if (dist < 0.01 and abs(home[2] - start[2]) < 0.02) or not nat.near_home(start):
        nat._set_pending([start] * len(frames), None, frames)
        return frames
    nb = step_frames(dist, float(home[2] - start[2]), nat.d.slowdown, nat.sh.IK_DT, getattr(nat, "walk_speed", None))
    frames = list(frames)
    while len(frames) < nb:
        frames.append(frames[-1].copy())
    s_curve = min_jerk(nb + 1)[1:]
    lag = len(frames) - nb
    stances = [start + (home - start) * (s_curve[min(max(k - lag, 0), nb - 1)] if k >= lag else 0.0)
               for k in range(len(frames))]  # fmt: skip
    nat.set_stance(home)
    mujoco.mj_kinematics(nat.body.ik.m, nat.body.ik.d)
    try:
        nat._set_pending(stances, dict(start=start.tolist(), to=home.tolist(), frames=nb, back=True), frames)
    except ValueError as exc:
        return _relax_in_place(nat, start, frames, str(exc))
    return frames


def _relax_in_place(nat, start, frames: list, why: str) -> list:
    """The retract's relaxing frames with the stance kept at ``start``; [] (hold the measured pose) if refused too."""
    nat.set_stance(start)
    mujoco.mj_kinematics(nat.body.ik.m, nat.body.ik.d)
    try:
        nat._set_pending([start] * len(frames), None, frames)
        nat.d._emit("retract_in_place", reason=why)
        return frames
    except ValueError as exc:
        nat.pending = None
        sync = getattr(nat.d, "sync_pose", None)
        if sync is not None:
            try:
                sync()
            except (AttributeError, ValueError, RuntimeError, KeyError):
                pass
        nat.d._emit("retract_held", reason=f"{why}; in place: {exc}")
        return []
