from __future__ import annotations

import math
from typing import Callable
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cooke.human.human_skills import HumanMotionController

from cooke.human import skill_geometry
from cooke.human.skill_geometry import (
    CARRY_CLEAR_M, HOVER_OVER_BOTTLES_M, PREFIX, SkillScene, bottle_bystanders, rotation_about,
)

TILT_STEPS = 6


class SkillError(ValueError):
    """The skill cannot start in the current scene (a precondition is missing); nothing moved."""


class TaskSuperseded(SkillError):
    """The live task contract no longer needs this transfer; retain the grasp."""


def to_point(
    point_world: Callable[[HumanMotionController], np.ndarray],
    side: Callable[[HumanMotionController], str],
    gripper=None,
):
    """A step: the ``side`` hand's pinch point to a world point (both evaluated when the step is taken)."""

    def step(h: HumanMotionController):
        s = side(h)
        p = h.frame.point(np.asarray(point_world(h), float))
        axes = dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))
        if gripper is not None:
            axes["gripper"] = float(gripper)
        return {s: axes}

    return step


def up(side: Callable[[HumanMotionController], str], dz: float):
    """A step: straight up (world z) from where the hand is."""
    return to_point(lambda h: h.frame.world_point(h.body.pinch(side(h))) + np.array([0.0, 0.0, dz]), side)


def grip(side: Callable[[HumanMotionController], str], value: float):
    return lambda h: {side(h): dict(gripper=float(value))}


def holder(item: str) -> Callable[[HumanMotionController], str]:
    return lambda h: h.holding(item)


def tilt_steps(item: str, axis_world, total_deg: float, where=None, enough=None) -> list:
    """Rotate the measured wrist about a world axis, preserving the actual grasp.

    Fixed turns use one continuous pose trajectory. Feedback-controlled turns
    retain checkpoints so ``enough`` can stop them before the final angle.
    """
    steps = []
    state = {}
    count = TILT_STEPS if enough is not None else 1
    for k in range(1, count + 1):

        def step(h, k=k):
            side = h.holding(item)
            if enough is not None and enough(h):
                return None
            if "axis" not in state:
                axis = axis_world(h) if callable(axis_world) else axis_world
                state["axis"] = np.asarray(axis, float)
                state["wrist"] = h._hand_pose(side)[1].copy()
                state["from"] = h.frame.world_point(h.body.pinch(side))
            target_wrist = rotation_about(state["axis"], math.radians(total_deg) * k / count) @ state["wrist"]
            h.wrist_rotation[side] = h.frame.rotation(target_wrist)
            target = (
                state["from"] if where is None else state["from"] + (np.asarray(where(h)) - state["from"]) * k / count
            )
            p = h.frame.point(np.asarray(target, float))
            return {side: dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))}

        steps.append(step)
    return steps


def sauce_spout(scene, item):
    """Use the same physical nozzle site as the pouring rule."""
    site = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_SITE, PREFIX + item + "_spout")
    if site < 0:
        raise SkillError(f"no physical spout site for {item}")
    return scene.data.site_xpos[site].copy()


def bottle_axis_steps(item: str, axis_world, enough=None) -> list:
    """Rotate the measured held bottle axis toward a world direction.

    The attachment may start sideways. Rotate its actual wrist frame rather than
    assuming that the natural grasp frame holds an upright bottle. Keep the
    resulting wrist orientation through the subsequent nozzle alignment.
    """
    turn = {}

    def step(h, k):
        side = h.holding(item)
        if not turn:
            wrist = h._hand_pose(side)[1]
            actual_axis = (wrist @ h.attached[item][2])[:, 2]
            goal_axis = np.asarray(axis_world(h) if callable(axis_world) else axis_world, float)
            rotation = Rotation.align_vectors([goal_axis], [actual_axis])[0]
            turn.update(wrist=wrist, rotation=rotation.as_rotvec(), point=h.body.pinch(side).copy())
            h.wrist_rotation[side] = h.frame.rotation(wrist)
        if enough is not None and enough(h):
            return None
        target = Rotation.from_rotvec(turn["rotation"] * k / TILT_STEPS).as_matrix() @ turn["wrist"]
        h.wrist_rotation[side] = h.frame.rotation(target)
        p = turn["point"]
        return {side: dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))}

    return [lambda h, k=k: step(h, k) for k in range(1, TILT_STEPS + 1)]


def pick_steps(item: str, grab: Callable[[], np.ndarray], name: str) -> list[dict]:
    """A classified grasp at a world grab point by fixed steps (the stand-in's 2 cm arrival test loops on a knife handle or a
    slice in a slot that the hand reaches only within 3 cm): over it, down, close, check it is held."""
    side = {}

    def pick_side(h):
        if "s" not in side:
            side["s"] = getattr(h, "force_side", None) or (
                h.natural.side_for(item, h.objects_h()) if h.natural is not None else "r"
            )
        if h.natural is not None:
            h.natural.classify(side["s"], item)
        return side["s"]

    def held(h):
        if item not in h.attached:
            raise SkillError(f"the hand closed but did not hold {item}")

    def down(h):
        hand = pick_side(h)
        h.precise_motion = True
        return to_point(lambda h: grab(), lambda h: hand)(h)

    def retry_pick(hand):
        side["s"] = hand
        return list(steps)

    steps = [to_point(lambda h: grab() + [0.0, 0.0, 0.08], pick_side, gripper=1.0),
             down, grip(pick_side, 0.0)]  # fmt: skip
    return [
        dict(kind="steps", name=name, item=item, retry_pick=retry_pick, steps=list(steps)),
        dict(kind="call", fn=held),
    ]  # fmt: skip


def untilt(item: str):
    def step(h):
        side = h.holding(item)
        h.extra_rot[side] = None
        p = h.body.pinch(side)
        return {side: dict(x=float(p[0]), y=float(p[1]), z=float(p[2]) + 0.01)}

    return step


def over_the_bottles(scene: SkillScene, item: str):
    """A call phase: the hand going for ``item`` travels above the bottles standing within 25 cm of it (+5 cm) and
    comes straight down onto it (natural_human reads ``hover_floor``, H z); cleared once the item is held."""

    def call(h):
        c = scene.centre(item)
        near = [n for n in bottle_bystanders(scene) if float(np.linalg.norm(scene.centre(n)[:2] - c[:2])) < 0.25]
        tops = [scene.box(n)[1][2] for n in near]
        h.hover_floor = None if not tops else float(h.frame.point(np.r_[c[:2], max(tops) + HOVER_OVER_BOTTLES_M])[2])
        if h.force_side is None and h.natural is not None and near:
            side = clear_hand(h, c, [scene.centre(n) for n in near])
            if side is not None:
                h.force_side = side

    return dict(kind="call", fn=call)


def clear_hand(h, item_world, bottles_world) -> str | None:
    """The hand for a rack slice with a bottle standing within BOTTLE_NEAR_M of it: the right one, else None (the
    usual hand). The rack's end slice has the ketchup 8 cm in front of it; the left hand's open fingers tipped it over
    in every trial, the right hand, which comes in along the bottle row, in none."""
    c = np.asarray(item_world, float)
    near = [b for b in bottles_world if float(np.linalg.norm(np.asarray(b, float)[:2] - c[:2])) < BOTTLE_NEAR_M]
    return "r" if near else None


BOTTLE_NEAR_M = 0.10


def lift_clear(scene: SkillScene, item: str, at_least: float = 0.14):
    """A step: the hand holding ``item`` straight up at least ``at_least`` m and until the item's lowest point is
    CARRY_CLEAR_M above the bottles standing within 25 cm (carried out of the rack straight to the robot, the slice
    swept the ketchup over beside the rack)."""

    def target(h):
        here = h.frame.world_point(h.body.pinch(h.holding(item)))
        c = scene.centre(item)
        tops = [scene.box(n)[1][2] for n in bottle_bystanders(scene)
                if float(np.linalg.norm(scene.centre(n)[:2] - c[:2])) < 0.25]  # fmt: skip
        need = (max(tops) + CARRY_CLEAR_M - scene.box(item)[0][2]) if tops else 0.0
        return here + np.array([0.0, 0.0, max(at_least, need)])

    return to_point(target, holder(item))


def clear_hover(h) -> None:
    h.hover_floor = None


def away_from_bottles(scene: SkillScene, slices: list[str]) -> str:
    """Of the rack's slices, the one farthest from the bottle row (the hand reaching for the end slice clipped the
    ketchup standing next to it)."""
    bottles = [scene.centre(n)[:2] for n in bottle_bystanders(scene)]
    if not bottles:
        return min(slices, key=lambda n: float(np.linalg.norm(scene.centre(n)[:2])))
    return max(slices, key=lambda n: min(float(np.linalg.norm(scene.centre(n)[:2] - b)) for b in bottles))


def source_supported(scene: SkillScene, human, item: str) -> bool:
    """Admit source geometry for which this actor has a pickup motion."""
    if scene.centre(item)[2] >= scene.top(scene.plate) - 0.1:
        return True
    from cooke.human.floor_motion import source_supported as floor_source_supported

    return scene.items[item]["kind"] in ("bread", "cheese", "filling") and floor_source_supported(scene, human, item)


def pick_from(scene: SkillScene, names: list[str], human) -> str | None:
    """Prefer exposed food, reusing loose plate/board pieces before fresh bowl pieces."""
    from cooke.human.human_recovery import overlying_items

    free = []
    obstacles = set(skill_geometry.all_bystanders(scene, None)) if len(names) > 1 else set()
    state = scene.engine.state
    assembled = set(state.get("sandwich", {}).get("stack", []))
    breads = [b for b in scene.breads() if not skill_geometry.standing(scene, b) and not scene.inside_xy(b, scene.plate)]
    for n in names:
        if n in assembled or n in getattr(scene, "reserved_items", set()):
            continue
        if not scene.in_play(n):
            continue
        if any(n in skill_geometry.stack(scene, b) for b in breads):
            continue
        if not source_supported(scene, human, n):
            continue
        if state.get("holders", {}).get(n) or scene.finger_touch(n):
            continue
        on_plate = scene.inside_xy(n, scene.plate)
        if on_plate:
            _, hi = scene.box(n)
            centre = scene.centre(n)
            covered = False
            for other in scene.items:
                if other == n or not scene.in_play(other):
                    continue
                a, b = scene.box(other)
                if (
                    np.all(centre[:2] > a[:2] + 0.005)
                    and np.all(centre[:2] < b[:2] - 0.005)
                    and a[2] >= centre[2] - 0.003
                    and b[2] > hi[2]
                ):
                    covered = True
                    break
            if covered:
                continue
        prepared = state.get("where", {}).get(n, "").startswith("board:")
        exposed = not overlying_items(scene, n, obstacles)
        free.append((exposed, on_plate or prepared, scene.centre(n)[2], n))
    return max(free)[-1] if free else None
