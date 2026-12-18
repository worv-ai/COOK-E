from __future__ import annotations

import math
import numpy as np
from . import rules as cr
from cooke.human.human_skills import SkillError, holder, to_point, up

from cooke.tasks.cleanup.motion_settings import (
    CARRY_MIN, FLOOR_PICK, FLOOR_UNDER_M, FLOOR_WALK_M, FLOOR_Z, RELEASE_GAP, SPOT_STEP_M, TABLE_Z,
)
from cooke.tasks.cleanup import tool_plans
from cooke.tasks.cleanup.support_geometry import (
    base_point, cls_of, dest_of, pinch_world, place_for, place_point, set_down_spot, spec_of,
    surface_below,
)
from cooke.tasks.cleanup import placement_plans
from cooke.tasks.cleanup.placement_plans import plan_put_away, precise


def on_floor(scene, item: str) -> bool:
    """Whether ``item`` lies on the floor (fallen off the worktop: its middle under FLOOR_Z)."""
    c = scene.centre(item)
    return bool(np.isfinite(c).all() and c[2] < FLOOR_Z)


def floor_pickable(scene, human, item: str) -> str | None:
    """None when this person can pick ``item`` up from the floor where it lies (FLOOR_PICK, a model with the supported
    pelvis drives, within FLOOR_WALK_M of his base: beyond FLOOR_REACH_M he walks to it first), else why not."""
    from cooke.human.floor_motion import floor_capable

    if not FLOOR_PICK:
        return f"out of reach: the {item} is on the floor"
    if not floor_capable(human):
        return f"out of reach: the {item} is on the floor (no supported crouch for this body)"
    b = scene.model.body("base").id
    off = float(np.linalg.norm(scene.centre(item)[:2] - scene.data.xpos[b][:2]))
    if off > FLOOR_WALK_M:
        return f"out of reach: the {item} is on the floor {off:.2f} m from you"
    nat = getattr(human, "natural", None)
    if nat is not None and human.frame is not None:
        c = human.frame.point(scene.centre(item))
        top = float(human.frame.point(np.r_[scene.centre(item)[:2], scene.top(item)])[2])
        for f_lo, f_hi in nat.fixtures:
            if (
                f_lo[2] > top + 0.10
                and (f_lo[:2] < c[:2] + FLOOR_UNDER_M).all()
                and (f_hi[:2] > c[:2] - FLOOR_UNDER_M).all()
            ):
                return f"out of reach: the {item} is on the floor under the worktop"
    return None


def floor_plan(task: str, scene, human, arg: str | None = None) -> tuple[list[dict], dict]:
    """``task`` whose own object lies on the floor near him (floor_pickable): picked up by the supported floor motion
    (floor_motion.floor_pick_phases, the task's bindings receiving its chosen posture), stepped back to his place
    (natural_human's home stance: his own steps stay off farther out, near_home) and lifted over the worktop's edge,
    then into the bin straight away (a leftover, a bread slice), back home (a tool), or set down on the worktop in
    front of him (set_down_spot) and the task planned afresh from there (its own pick and place)."""
    from cooke.human.floor_motion import floor_pick_phases

    kind, _, item = task.partition("_")
    why = floor_pickable(scene, human, item)
    if why is not None:
        raise SkillError(why)
    spec = spec_of(scene)
    tool = item in spec["tools"]
    if tool:
        info = dict(item=item, grasp=item, tool=item, dest="home")
    else:
        group = dest_of(scene, item)
        info = dict(item=item, dest=group, place=place_for(scene, group))
    info["from_floor"] = True
    phases = floor_pick_phases(scene, human, item, info)

    def back(h):
        from cooke.human import natural_human as nh

        home = np.asarray(h.natural.home, float)
        if float(np.linalg.norm(h.natural.stance()[:2] - home[:2])) < nh.MIN_CHANGE:
            return
        ahead = h.frame.world_point(np.r_[home[:2] + 0.30 * np.array([math.cos(home[2]), math.sin(home[2])]), 0.0])
        h.queue.insert(0, dict(kind="stance", point=lambda _h: ahead, side=holder(item), max_step=SPOT_STEP_M))

    def toward_him(h):
        side = h.holding(item)
        p = base_point(scene, 0.12, 0.20 if side == "l" else -0.20)
        here = pinch_world(h, side)
        if float(np.linalg.norm(here[:2] - p[:2])) < 0.03:
            return None
        return to_point(lambda hh: np.r_[p[:2], here[2]], holder(item))(h)

    def over_worktop(h):
        need = TABLE_Z + CARRY_MIN - float(scene.box(item)[0][2])
        if need <= 0.005:
            return None
        return up(holder(item), need)(h)

    phases += [dict(kind="call", fn=back),
               dict(kind="steps", name=f"the {item} up to the worktop", steps=[toward_him, over_worktop])]  # fmt: skip
    if tool:
        return phases + tool_plans.home_steps(scene, item), info
    if kind == "PutAway" and cls_of(scene, item) == "sauce_bottle":
        return phases + plan_put_away(scene, human, item, held=True)[0], info
    if kind == "PickUp" or info["place"] in cr.bins(spec):
        dest = info["place"]
        return phases + placement_plans.place_steps(scene, item, place_point(scene, dest), lambda: scene.top(dest),
                                    f"into the {dest}"), info  # fmt: skip
    spot = {}

    def choose(h):
        spot["xy"], spot["z"] = set_down_spot(scene, item)
        if spot["z"] is None:
            spot["z"] = surface_below(scene, item, spot["xy"])

    def then(h):
        if on_floor(scene, item):
            raise SkillError(f"the {item} fell back to the floor")
        from cooke.tasks.cleanup.skills import plan

        h.queue[0:0] = plan(task, scene, h, arg)[0]

    phases += [dict(kind="call", fn=precise), dict(kind="call", fn=choose)]
    phases += placement_plans.place_steps(scene, item, lambda: spot["xy"], lambda: spot["z"], f"put the {item} on the worktop",
                          over_m=RELEASE_GAP)  # fmt: skip
    phases += [dict(kind="hold", name="let it settle", until=lambda h: False, timeout=0.5),
               dict(kind="call", fn=then)]  # fmt: skip
    return phases, info


def stand_up_phases(human, item: str | None = None) -> list[dict]:
    """Back up from the supported crouch a stopped floor pick left him in (none when he stands): with ``item`` in his
    hand through the recorded approach (floor_motion.floor_upright_phases), else straight up over his planted feet
    and facing the worktop again (floor_motion's own replanning branch). Without it every later reach started from
    the crouch."""
    from cooke.human import floor_motion as fm

    nat = getattr(human, "natural", None)
    if nat is None or not fm.floor_capable(human):
        return []
    if abs(nat.stance()[3] - nat.home[3]) <= 0.005 and abs(nat.pelvis_pitch()) <= math.radians(3):
        return []
    if item is not None:
        try:
            return fm.floor_upright_phases(human, item)
        except SkillError:
            pass
    origin = dict(nat.support_origin or {})
    yaw = float(origin.get("yaw", nat.home[2]))

    def face(h):
        goal = h.natural.stance()
        goal[2] = yaw
        return goal

    def restore(h):
        h.hold_stance = False
        h.motion_lean_deg = origin.get("lean", h.motion_lean_deg)
        h.motion_wrist_free = origin.get("wrist", h.motion_wrist_free)

    return [
        dict(kind="posture", name="stand up", height=lambda h: h.natural.home[3], pitch_deg=0.0, lean_deg=69.0,
             wrist_free=True),
        fm._walk_phase("face the worktop again", face),
        dict(kind="call", fn=restore),
    ]  # fmt: skip
