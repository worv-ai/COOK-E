from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
from typing import Callable
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.tasks.state_rules import skill_contract, task_documents

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cooke.human.human_skills import HumanMotionController

from cooke.human import skill_geometry
from cooke.human.skill_geometry import (
    BOTTLE_APPROACH_M, SkillScene, _lever_handle, blade_geoms, far_slot, knife_parts, lever,
    lever_side_goal, rack_side_goal, robot_offers, rotation_about, stack_top, tilt_deg, top_plate_item,
)
from cooke.human import skill_phases
from cooke.human.skill_phases import (
    SkillError, TILT_STEPS, TaskSuperseded, bottle_axis_steps, clear_hover, holder, sauce_spout,
    source_supported, untilt, up,
)

ON_BREAD_DROP = 0.035

TOAST_GRIP_ABOVE_M = 0.03

SQUEEZE_DEG = 150.0
SQUEEZE_HOLD_S = 1.5
TILT_ENOUGH = 112.0
POUR_AXIS, POUR_SIGN = "along", -1.0
SAW_STROKES = 24
SAW_M = 0.035
SAW_STEP_M = 0.006
TOAST_SHOULDER_IN_M = 0.06

BOWL_APPROACH_LIFT_M = 0.12


def catalogue(scene: SkillScene) -> dict[str, str]:
    """task id -> what it does (the text the person's prompt lists). Only tasks whose props exist in the scene."""
    tasks = []
    canape_catalogue = None
    for family in task_documents()[1]["atomics"]:
        contract = skill_contract(family)
        rule = contract.catalogue
        if rule is None:
            continue
        if contract.motion not in MOTION_BUILDERS or "dedicated" not in contract.backends:
            raise ValueError(f"invalid skill binding for {family}")
        if set(contract.backends) - {"dedicated", "pnp"}:
            raise ValueError(f"unknown backend for {family}: {contract.backends}")
        if rule.get("toaster") and not skill_geometry.toaster_slots(scene):
            continue
        if rule.get("present_kind") and not any(it["kind"] == rule["present_kind"] for it in scene.items.values()):
            continue
        source = rule["source"]
        if source == "canape":
            from cooke.tasks.canape import skills as canape_skills

            if not canape_skills.active(scene):
                continue
            if canape_catalogue is None:
                canape_catalogue = canape_skills.catalogue(scene)
            variants = [variant for variant in rule["variants"] if f"{family}_{variant}" in canape_catalogue]
        elif source == "singleton":
            variants = [None]
        elif source == "items":
            variants = [n for n, it in scene.items.items() if it["kind"] in rule["kinds"]]
        elif source in ("breads", "ingredient"):
            variants = []
            for variant in rule["variants"]:
                names = scene.breads(variant) if source == "breads" else scene.of(variant)
                if names and (not rule.get("kind") or any(scene.items[n]["kind"] == rule["kind"] for n in names)):
                    variants.append(variant)
        else:
            raise ValueError(f"unknown catalogue source for {family}: {source}")
        for variant in variants:
            index = rule.get("variants", variants).index(variant)
            task = family if variant is None else f"{family}_{variant}"
            tasks.append(((rule["order"], index, rule.get("slot", 0)), task))
    return {
        task: (canape_catalogue or {}).get(task, skill_contract(task).description)
        for _, task in sorted(tasks, key=lambda row: row[0])
    }


def canape_scene(scene) -> bool:
    return getattr(getattr(scene, "engine", None), "canape_cfg", None) is not None


def plan_details(scene, info, task=None, phases=(), *, snapshot=None):
    """Describe the bound motion and its deferred prerequisites to the policy."""
    item = info.get("item")
    contract = skill_contract(task) if task else None
    return dict(
        contract_version=contract.version if contract else None,
        completion=contract.completion if contract else None,
        automatic_recovery=bool(contract and supports_recovery(task)),
        item=item,
        heater=info.get("heater"),
        source=(snapshot.observed if snapshot is not None else scene.engine.state).get("where", {}).get(item),
        destination=scene.toaster if info.get("slot") is not None else info.get("on"),
        role=info.get("role"),
        waits_for=info.get("wait_for", []),
        placement_evaluation=(
            asdict(scene.engine.phase_evaluation(task, info, "place", snapshot=snapshot))
            if contract and "place" in contract.phases
            else None
        ),
        phases=[
            dict(name=p["name"], activity=p.get("activity", "wait" if p.get("kind") == "hold" else "work"))
            for p in phases
            if p.get("name")
        ],
        toaster_slot=(list(map(float, info["slot"]["centre"])) if info.get("slot") is not None else None),
    )


def pickle_placement_targets(scene: SkillScene, bottom: str, item: str) -> np.ndarray:
    """Two symmetric positions along the bread's long face axis, not world Y.

    Use the piece's largest local dimension conservatively for spacing. This
    specifies targets, not a guarantee that release physics will preserve them.
    """
    from cooke.kitchen.props import geom_points

    def local_shape(name):
        body = scene.body(name)
        R = scene.data.xmat[body].reshape(3, 3)
        points = (geom_points(scene.model, scene.data, scene.geoms(name)) - scene.data.xpos[body]) @ R
        return points, R

    bread, R = local_shape(bottom)
    piece, _ = local_shape(item)
    widths = np.ptp(bread, axis=0)
    face = [i for i in range(3) if i != int(np.argmin(widths))]
    axis = max(face, key=lambda i: widths[i])
    cross = next(i for i in face if i != axis)
    radius = float(np.ptp(piece, axis=0).max()) / 2
    offset = radius + 0.0015
    if offset + radius > widths[axis] / 2 - 0.002 or radius > widths[cross] / 2 - 0.002:
        raise SkillError("two pickle pieces do not fit side by side inside the bread footprint")
    centre = scene.data.xpos[scene.body(bottom)] + R @ ((bread.min(0) + bread.max(0)) / 2)
    return np.array([(centre - offset * R[:, axis])[:2], (centre + offset * R[:, axis])[:2]])


def slice_hover(scene, h, item, target_xy, base_z):
    """Pinch target with clearance for turning the carried slice."""
    from cooke.kitchen.props import geom_points

    points = geom_points(scene.model, scene.data, scene.geoms(item))
    pinch = h.measured_pinch(h.holding(item))
    radius = float(np.linalg.norm(points - pinch, axis=1).max())
    return np.r_[target_xy, base_z + radius + 0.04]


SLICE_RELEASE_GAP_M = 0.03
TOP_SLICE_RELEASE_GAP_M = 0.0175


def _lay_slice(
    scene: SkillScene,
    item: str,
    target_xy,
    base_z: Callable[[], float],
    *,
    level_before_carry=False,
    gap: float = SLICE_RELEASE_GAP_M,
) -> list[dict]:
    """A held-upright slice over ``target_xy``, tipped toward lying flat while it goes down, let go ``gap`` above
    its support (the carry and tip clearances stay at 3 cm)."""
    turn = {}

    def measure(h, phase):
        side = h.holding(item)
        actual = h._hand_pose(side)[1]
        carried = actual @ h.attached[item][2]
        normal = carried[:, turn["thin"]]
        target = h.frame.world_rotation(h.wrist_rotation[side])
        h._emit(
            "slice_rotation",
            item=item,
            phase=phase,
            side=side,
            axis_world=turn["axis"].tolist(),
            total_deg=float(np.degrees(turn["angle"])),
            actual_wrist=actual.tolist(),
            target_wrist=target.tolist(),
            item_normal=normal.tolist(),
            plane_tilt_deg=float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0)))),
            wrist_error_deg=float(np.degrees(Rotation.from_matrix(target @ actual.T).magnitude())),
            pinch=h.measured_pinch(side).tolist(),
            item_centre=scene.centre(item).tolist(),
            placement_target=np.asarray(target_xy()).tolist(),
        )

    def sweep(h):
        from cooke.kitchen.props import geom_points

        points = geom_points(scene.model, scene.data, scene.geoms(item))
        pinch = h.measured_pinch(h.holding(item))
        return float(np.linalg.norm(points - pinch, axis=1).max())

    def over(h):
        return slice_hover(scene, h, item, target_xy(), base_z())

    def low(h):
        return np.array([target_xy()[0], target_xy()[1], base_z() + 0.03 + sweep(h)])

    def centred(h):
        measure(h, "centre")
        side = h.holding(item)
        pinch = h.measured_pinch(side)
        c = scene.centre(item)
        t = target_xy()
        error = np.r_[np.asarray(t)[:2] - c[:2], base_z() + gap - scene.box(item)[0][2]]
        command = pinch + error
        previous = turn.get("centre_command")
        if previous is not None:
            command += previous - h.frame.world_point(h.body.pinch(side))
        turn["centre_command"] = command.copy()
        return command

    def tip(h, k):
        from cooke.human import natural_human as nh
        from cooke.human.adaptive_placement import plane_correction, plane_turn
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        if not turn:
            wrist = h._hand_pose(side)[1].copy()
            carried = wrist @ h.attached[item][2]
            body = scene.body(item)
            points = geom_points(scene.model, scene.data, scene.geoms(item))
            local = (points - scene.data.xpos[body]) @ scene.data.xmat[body].reshape(3, 3)
            size = np.ptp(local, axis=0)
            T = h.body.T
            shoulder = h.frame.world_point(T[:3, 3] + T[:3, 1] * (nh.SHOULDER_X if side == "l" else -nh.SHOULDER_X))
            if level_before_carry:
                axis, angle = plane_correction(carried, size)
            else:
                point = h.frame.point(low(h))
                preferred = h.frame.world_rotation(
                    nh.top_frame(side, h.natural.reach_dir(side, point), h.natural.finger_tilt(side, point))
                )
                choices = [plane_turn(carried, size, scene.centre(item) - shoulder, away=b) for b in (False, True)]
                wrist_point = h._hand_pose(side)[0]
                hand_points = geom_points(scene.model, scene.data, h.hand_geoms[side])

                def placement_score(choice):
                    rotation = rotation_about(*choice)
                    hand_low = ((hand_points - wrist_point) @ rotation.T)[:, 2].min()
                    payload_low = ((points - wrist_point) @ rotation.T)[:, 2].min()
                    support_gap = gap + hand_low - payload_low
                    return (
                        max(0.0, -float(support_gap)),
                        Rotation.from_matrix(rotation @ wrist @ preferred.T).magnitude(),
                        abs(choice[1]),
                    )

                axis, angle = min(
                    choices,
                    key=placement_score,
                )
            turn.update(
                wrist=wrist,
                axis=axis,
                angle=angle,
                thin=int(np.argmin(size)),
                start=h.frame.world_point(h.body.pinch(side)),
                payload=(points - h._hand_pose(side)[0]) @ wrist,
            )
        target = rotation_about(turn["axis"], turn["angle"] * k / TILT_STEPS) @ turn["wrist"]
        h.wrist_rotation[side] = h.frame.rotation(target)
        measure(h, f"tip {k}/{TILT_STEPS}")
        if level_before_carry:
            point = turn["start"]
        else:
            payload = turn["payload"] @ target.T
            lo, hi = payload.min(0), payload.max(0)
            wrist_point = np.r_[np.asarray(target_xy())[:2] - (lo[:2] + hi[:2]) / 2, base_z() + gap - lo[2]]
            point = wrist_point + target @ h.body.grasp_offset(side)
        p = h.frame.point(point)
        command = dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))
        if not level_before_carry and k == TILT_STEPS:
            command.update(flat_poses(h, target))
        return {side: command}

    def flat_poses(h, target):
        """Equivalent horizontal placements, resolved by the ordinary planner."""
        side = h.holding(item)
        poses = []
        for index in (0, 1, 7, 2, 6, 3, 5, 4):
            orientation = Rotation.from_rotvec([0.0, 0.0, index * math.pi / 4]).as_matrix() @ target
            payload = turn["payload"] @ orientation.T
            lo, hi = payload.min(0), payload.max(0)
            wrist_point = np.r_[np.asarray(target_xy())[:2] - (lo[:2] + hi[:2]) / 2, base_z() + gap - lo[2]]
            xyz = h.frame.point(wrist_point + orientation @ h.body.grasp_offset(side))
            poses.append(dict(zip(("x", "y", "z"), map(float, xyz)), rotation=h.frame.rotation(orientation).tolist()))
        return dict(
            poses=poses,
            payload_clearance=dict(
                vertices=turn["payload"].tolist(),
                floor=float(h.frame.point([0.0, 0.0, base_z() + gap])[2]),
            ),
        )

    def centre_step(h):
        command = skill_phases.to_point(centred, holder(item))(h)
        side = h.holding(item)
        command[side]["payload_clearance"] = dict(
            vertices=turn["payload"].tolist(),
            floor=float(h.frame.point([0.0, 0.0, base_z() + gap])[2]),
        )
        return command

    def release(h):
        def check():
            miss = float(np.linalg.norm(scene.centre(item)[:2] - np.asarray(target_xy())[:2]))
            if not np.isfinite(miss) or miss > 0.015:
                return f"the bread did not reach the placement centre ({miss * 100:.1f} cm away)"
            height_error = abs(scene.box(item)[0][2] - base_z() - gap)
            if not np.isfinite(height_error) or height_error > 0.015:
                return f"the bread did not reach the release height ({height_error * 100:.1f} cm away)"
            return None

        h.release_checks[item] = check
        reason = check()
        if reason:
            raise SkillError(reason)
        measure(h, "release")
        return skill_phases.grip(holder(item), 1.0)(h)

    def over_step(h):
        from cooke.kitchen.props import geom_points

        command = skill_phases.to_point(over, holder(item))(h)
        side = h.holding(item)
        if level_before_carry:
            command[side].update(flat_poses(h, h._hand_pose(side)[1]))
            return command
        wrist, rotation = h._hand_pose(side)
        command[side]["payload_clearance"] = dict(
            vertices=((geom_points(scene.model, scene.data, scene.geoms(item)) - wrist) @ rotation).tolist(),
            floor=float(h.frame.point([0.0, 0.0, base_z() + 0.03])[2]),
        )
        return command

    def clear_support(h):
        from cooke.human.bowl_skill_motion import carry_clearance

        goal = carry_clearance(scene, h, item, np.r_[target_xy(), base_z()], minimum=base_z() + 0.03)
        return skill_phases.to_point(lambda driver: goal, holder(item))(h)

    clearance = dict(
        kind="steps",
        name="raise the bread above support",
        steps=[clear_support],
        until=lambda h: scene.box(item)[0][2] >= base_z() + 0.03,
    )
    over_phase = dict(kind="steps", name="above the destination", steps=[over_step])
    turn_phase = dict(kind="steps", name="tip the slice down", steps=[lambda h: tip(h, TILT_STEPS)])
    approach = [clearance, over_phase, turn_phase]
    if level_before_carry:

        def level(h):
            normal = (h._hand_pose(h.holding(item))[1] @ h.attached[item][2])[:, turn["thin"]]
            return abs(normal[2]) >= math.cos(math.radians(5))

        turn_phase.update(name="level the bread before carrying", until=level)
        approach = [dict(kind="call", fn=lambda h: tip(h, 0)), turn_phase, clearance, over_phase]
    return approach + [
        dict(kind="steps", name="centre it over the spot", steps=[centre_step]),
        dict(
            kind="steps",
            name="refine the placement centre",
            steps=[centre_step for _ in range(5)],
            until=lambda h: (
                np.linalg.norm(scene.centre(item)[:2] - np.asarray(target_xy())[:2]) <= 0.01
                and abs(scene.box(item)[0][2] - base_z() - gap) <= 0.01
            ),
        ),
        dict(kind="steps", name="let go", steps=[release, up(lambda h: h.last_released_side, 0.10)]),
    ]


def take_off_pick(scene: SkillScene, human, item: str, info: dict) -> list[dict]:
    """Remove the exposed piece through the ordinary measured pick pipeline."""
    from cooke.human.bowl_skill_motion import bowl_pick

    def exposed(h):
        if item != top_plate_item(scene):
            raise SkillError(f"{item} is no longer the top item on the serving plate")

    return bowl_pick(scene, human, item, info, before_grasp=exposed)


def supports_recovery(task):
    """The task contract declares the recovery available to its motion."""
    return skill_contract(task).recovery is not None


def recover_phases(scene, human, task, info, phases, retake, held, *, handover=None):
    """Connect the task's normal/regrasp/held continuations to the shared budget."""
    from cooke.human.human_recovery import SkillRecovery

    if not supports_recovery(task):
        return phases
    return SkillRecovery(scene, human, task, info, retake, held, handover=handover).wrap(phases)


def recover_bread_phases(scene, human, task, item, info, take, target, base, gap=SLICE_RELEASE_GAP_M):
    """Re-observe a fallen/shifted bread; retain the measured slice placement."""
    from cooke.human.bowl_skill_motion import bowl_pick
    from cooke.human.human_recovery import SkillRecovery

    def placement():
        return _lay_slice(scene, item, target, base, level_before_carry=True, gap=gap)

    def retry():
        return bowl_pick(scene, human, item, info) + placement()

    recovery = SkillRecovery(scene, human, task, info, retry, placement)
    level_first = not skill_geometry.in_rack(scene, item)
    if not skill_geometry.standing(scene, item):
        take = bowl_pick(scene, human, item, info)
        level_first = True
        recovery.log("pick_fallen_bread", item=item, position=scene.centre(item).tolist())
    return recovery.wrap(take + _lay_slice(scene, item, target, base, level_before_carry=level_first, gap=gap))


def _plan_remove(task, scene, human, arg=None):
    variant = task.partition("_")[2]
    item = variant
    if item != top_plate_item(scene):
        raise SkillError(f"{item} is not the top item on the serving plate")
    from cooke.human.bowl_skill_motion import bowl_place

    info = dict(item=item, on=scene.board, recovery=True)
    if getattr(human, "board_spot", False):
        from cooke.human.human_recovery import SkillRecovery

        spot = SkillRecovery(scene, human, task, dict(info), lambda: []).free_board_spot(human)
        if spot is not None:
            info["board_spot_xy"] = [float(v) for v in spot]
    phases = take_off_pick(scene, human, item, info)

    def drop():
        xy = info.get("board_spot_xy", scene.centre(scene.board)[:2])
        return np.r_[xy, scene.top(scene.board) + ON_BREAD_DROP]

    def placement():
        out = bowl_place(scene, item, drop)
        for phase in out:
            if phase["kind"] == "stance":
                from cooke.human import human_skills

                phase["max_step"] = human_skills.SKILL_MAX_STEP
        return out

    def retake():
        return take_off_pick(scene, human, item, info) + placement()

    return recover_phases(scene, human, task, info, phases + placement(), retake, placement), info


def _plan_bread(task, scene, human, arg=None):
    kind, _, variant = task.partition("_")
    d = scene.data
    recover_bread = supports_recovery(task)
    state = scene.engine.state
    profile = getattr(scene, "schedule_profile", scene.engine.profile)
    slices = [
        n
        for n in scene.breads(variant)
        if not state.get("where", {}).get(n, "").startswith("toaster:")
        and (skill_geometry.in_rack(scene, n) or (scene.in_play(n) and source_supported(scene, human, n)))
        and n not in state.get("sandwich", {}).get("stack", [])
        and not state.get("holders", {}).get(n)
        and not scene.finger_touch(n)
        and n not in getattr(scene, "reserved_items", set())
        and (arg is None or n == arg)
    ]
    from cooke.tasks.state_rules import TOAST_NAMES

    level = 0 if kind == "ToastBread" else TOAST_NAMES.index(profile.get("toast", "none"))
    slices = [n for n in slices if state.get("toast_levels", {}).get(n) == level]
    if not slices:
        raise SkillError(f"no free {variant} bread at toast level {TOAST_NAMES[level]} on a reachable work surface")
    worktop = [n for n in slices if skill_geometry.in_rack(scene, n) or scene.centre(n)[2] >= scene.top(scene.plate) - 0.1]
    item = skill_phases.away_from_bottles(scene, worktop or slices)
    grab = lambda n=item: np.r_[scene.centre(n)[:2], scene.top(n) - 0.012]  # noqa: E731  the top edge
    human.grab_points[item] = grab
    take = [skill_phases.over_the_bottles(scene, item),
            dict(kind="standin", item=item, until="attached", name="take a slice from the rack"),
            dict(kind="call", fn=clear_hover),
            dict(kind="steps", name="lift it out", steps=[skill_phases.lift_clear(scene, item)])]  # fmt: skip
    rack = skill_geometry.in_rack(scene, item)
    info = dict(item=item, source=state.get("where", {}).get(item), pickup="rack" if rack else "surface")
    if not rack:
        from cooke.human.bowl_skill_motion import bowl_pick

        take = bowl_pick(scene, human, item, info)
    if kind == "ToastBread":
        slot = skill_geometry.free_slot(scene)
        if slot is None:
            raise SkillError(
                "both slots of your half of the toaster are taken"
                if skill_geometry.person_half(scene)
                else "both toaster slots are taken"
            )
        scene.last_slot_xy = np.asarray(slot["centre"][:2], float).copy()
        top = scene.top(scene.toaster)

        def hang(h):
            return float(h.measured_pinch(h.holding(item))[2] - scene.box(item)[0][2])

        def bottom_xy():
            from cooke.kitchen.props import geom_points

            p = geom_points(scene.model, d, scene.geoms(item))
            return (p[:, :2].min(0) + p[:, :2].max(0)) / 2

        foot = max(slot.get("floor", -1.0) + 0.02, top - 0.06)
        size = float(np.max(scene.box(item)[1] - scene.box(item)[0]))

        def over_slot(h):
            return np.r_[slot["centre"][:2], top + max(hang(h), size) + 0.03]

        def loading_hand(h):
            from cooke.human.natural_human import choose_side

            h.force_side = choose_side(h.natural.lateral(h.frame.point(slot["centre"])))

        def rack_pinch(h):
            nat = h.natural
            side = h.force_side
            nat.classify(side, item)
            rotation, _ = nat.grasp_frame(side, h.frame.point(grab()))
            nat.prepare_bowl_hand(side)
            closure = nat.index_pinches[side].closure_for(nat.width[side] + 0.003)
            nat.bowl_grasps[side] = (rotation, closure)
            h.body.closure[side] = max(0.0, closure - 0.08)

        def slide_over(h):
            from cooke.human import natural_human as nh

            hand = h.holding(item)
            direction = 1.0 if hand == "l" else -1.0
            need = h.natural.lateral(h.frame.point(slot["centre"])) - direction * (nh.SHOULDER_X + TOAST_SHOULDER_IN_M)
            lateral_to = need

            home = np.asarray(h.natural.home, float)
            left = np.array([-math.sin(home[2]), math.cos(home[2])])
            current = h.natural.stance()
            clear = np.r_[home[:2] + float((current[:2] - home[:2]) @ left) * left, home[2], current[3]]
            steps = []
            if np.linalg.norm(clear[:2] - current[:2]) > 0.03:

                def leave_rack(hh):
                    delta = np.r_[clear[:2] - hh.natural.stance()[:2], 0.0]
                    point = hh.frame.world_point(hh.body.pinch(hand) + delta)
                    hh.stance_goal = clear
                    return skill_phases.to_point(lambda _: point, lambda _: hand)(hh)

                steps.append(leave_rack)

            def carry_step(hh):
                hh.stance_goal = np.r_[home[:2] + lateral_to * left, home[2], hh.natural.stance()[3]]
                return skill_phases.to_point(over_slot, lambda _: hand)(hh)

            steps.append(carry_step)
            h.queue.insert(0, dict(kind="steps", name="carry to the toaster", steps=steps))
            h.hold_stance = False

        insertion = {}

        def target_pose(h, wrist, floor):
            side = h.holding(item)
            payload = insertion["payload"] @ wrist.T
            lo, hi = payload.min(0), payload.max(0)
            origin = np.r_[slot["centre"][:2] - (lo[:2] + hi[:2]) / 2, floor - lo[2]]
            return origin + wrist @ h.body.grasp_offset(side)

        def target_step(h, wrist, floor):
            side = h.holding(item)
            h.wrist_rotation[side] = h.frame.rotation(wrist)
            h.straight_reach, h.precise_motion = True, True
            xyz = h.frame.point(target_pose(h, wrist, floor))
            return {
                side: dict(
                    zip(("x", "y", "z"), map(float, xyz)), accuracy=dict(position_m=0.002, rotation_rad=math.radians(1))
                )
            }

        def turn(h):
            from cooke.kitchen.props import geom_points

            side = h.holding(item)
            origin, wrist = h._hand_pose(side)
            body = scene.body(item)
            carried = wrist @ h.attached[item][2]
            points = geom_points(scene.model, d, scene.geoms(item))
            local = (points - d.xpos[body]) @ d.xmat[body].reshape(3, 3)
            thin = int(np.argmin(np.ptp(local, axis=0)))
            upright = max((k for k in range(3) if k != thin), key=lambda k: abs(carried[2, k]))
            up = np.array([0.0, 0.0, 1.0 if carried[2, upright] >= 0 else -1.0])
            normal = np.r_[-slot["axis"][1], slot["axis"][0], 0.0]
            insertion.clear()
            insertion["payload"] = (points - origin) @ wrist
            candidates = [
                Rotation.align_vectors([sign * normal, up], [carried[:, thin], carried[:, upright]])[0].as_matrix()
                @ wrist
                for sign in (1.0, -1.0)
            ]
            candidates.sort(key=lambda r: Rotation.from_matrix(r @ wrist.T).magnitude())
            for rotation in candidates:
                if h.preview_reach(lambda hh: target_step(hh, rotation, foot)):
                    insertion.update(wrist=rotation, rotation=rotation @ h.attached[item][2])
                    h.queue.insert(
                        0,
                        dict(
                            kind="steps",
                            name="turn the slice along the slot",
                            steps=[lambda hh: target_step(hh, insertion["wrist"], top + 0.03)],
                        ),
                    )
                    return
            raise SkillError("no reachable upright insertion pose for the held slice")

        def slot_turn(h):
            current = d.xmat[scene.body(item)].reshape(3, 3)
            return Rotation.from_matrix(insertion["rotation"] @ current.T).as_rotvec()

        def slot_error(h):
            lo, _ = scene.box(item)
            return np.r_[slot["centre"][:2] - bottom_xy(), foot - lo[2]]

        def aligned(h):
            return np.linalg.norm(slot_error(h)) <= 0.003 and np.linalg.norm(slot_turn(h)) <= math.radians(2)

        def insert(h):
            wrist = insertion["wrist"]
            h._emit("slot_alignment", item=item, error_m=slot_error(h).tolist(), turn_rad=slot_turn(h).tolist())
            return target_step(h, wrist, foot)

        def release(h):
            if not aligned(h):
                raise SkillError("the held slice did not align with the toaster slot")
            return skill_phases.grip(holder(item), 1.0)(h)

        load = [
            dict(kind="call", fn=slide_over),
            dict(kind="steps", name="over the slot", steps=[skill_phases.to_point(over_slot, holder(item))]),
            dict(kind="call", fn=turn),
            dict(kind="steps", name="down into the slot", steps=[insert]),
            dict(kind="steps", name="align the slice in the slot", steps=[insert for _ in range(5)], until=aligned),
            dict(kind="hold", name="wait for slot alignment", until=aligned, timeout=0.6, required=True),
            dict(kind="steps", name="let go", steps=[release, up(lambda h: h.last_released_side, 0.10)]),
        ]  # fmt: skip
        info["slot"] = slot
        phases = [dict(kind="call", fn=loading_hand)] + (
                  [dict(kind="stance", point=lambda h: grab(), side=lambda h: h.force_side, max_step=0.30),
                   dict(kind="call", fn=rack_pinch)] if rack else []) + take + deepcopy(load)  # fmt: skip
        if rack and getattr(human, "rack_side_stance", False) and far_slot(scene, slot):
            phases[1]["goal"] = lambda h: rack_side_goal(
                h.natural.home, h.natural.stance(), h.natural.lateral(h.frame.point(grab())), h.force_side
            )

        def retry_pick():
            from cooke.human.bowl_skill_motion import bowl_pick

            human.hold_stance = False
            loading_hand(human)
            human.grab_points[item] = grab
            pickup = (
                skill_phases.pick_steps(item, grab, "retake the bound slice")
                if skill_geometry.standing(scene, item)
                else bowl_pick(scene, human, item, info)
            )
            return pickup + load_held()

        def load_held():
            human.hold_stance = False

            def clearance(h):
                p = h.frame.world_point(h.body.pinch(h.holding(item)))
                return np.r_[p[:2], max(p[2], over_slot(h)[2])]

            return [
                dict(kind="steps", name="raise before slot alignment", steps=[skill_phases.to_point(clearance, holder(item))])
            ] + deepcopy(load)

        return recover_phases(scene, human, task, info, phases, retry_pick, load_held), info
    if kind == "PlaceBottomBread":
        if skill_geometry.bottom_bread(scene) is not None:
            raise SkillError("the serving plate already has a bottom slice")
        target = lambda: scene.centre(scene.plate)[:2]  # noqa: E731
        base = lambda: scene.top(scene.plate)  # noqa: E731  collision support already excludes the visual rim
        info.update(on=scene.plate, role="bottom")
        if recover_bread:
            return recover_bread_phases(scene, human, task, item, info, take, target, base), info
        return take + _lay_slice(scene, item, target, base, level_before_carry=not rack), info
    bottom = skill_geometry.bottom_bread(scene)
    if bottom is None:
        raise SkillError("there is no bottom slice to close")
    if scene.engine.assembly()["closed"]:
        raise SkillError("the sandwich is already closed")
    target = lambda: scene.centre(bottom)[:2]  # noqa: E731
    base = lambda: stack_top(scene, bottom)  # noqa: E731
    info.update(on=bottom, role="top")
    if recover_bread:
        return recover_bread_phases(scene, human, task, item, info, take, target, base, gap=TOP_SLICE_RELEASE_GAP_M), info
    return take + _lay_slice(scene, item, target, base, level_before_carry=not rack, gap=TOP_SLICE_RELEASE_GAP_M), info


def _admit_placement(task, scene, info):
    """Acquire the destination only after the live phase contract admits it."""
    info.setdefault("placement_wait_since", float(scene.data.time))
    info["placing"] = False
    info["stage"] = "wait_for_place"
    status = scene.engine.phase_status(task, info, "place")
    info["phase_status"] = status
    info["phase_evaluation"] = status["evaluation"]
    if status["status"] != "ready":
        info["stage"] = "wait_for_place" if status["resumable"] else "replan_required"
        info["placement_wait_reason"] = status["reason"]
        if status["status"] == "obsolete":
            info["superseded"] = status["reason"]
            raise TaskSuperseded(status["reason"])
        return False
    for peer in getattr(scene, "schedule_peers", []):
        current = peer.current
        if current is None:
            continue
        other = current.get("recipe_info", current["info"])
        same = other.get("on") == info.get("on") or (other.get("defer_destination") and other.get("on") is None)
        if not same:
            continue
        occupied = not other.get("defer_destination") or other.get("placing")
        earlier = (other.get("placement_wait_since", math.inf), str(other.get("item"))) < (
            info["placement_wait_since"],
            str(info.get("item")),
        )
        ready_waiter = (
            earlier
            and other.get("item") in peer.human.attached
            and scene.engine.phase_status(
                current["task"],
                {**other, "on": info.get("on")} if other.get("on") is None else other,
                "place",
            )["status"]
            == "ready"
        )
        if occupied or ready_waiter:
            info["placement_wait_reason"] = f"another actor has placement priority on {info.get('on')}"
            return False
    info["placing"] = True
    info["stage"] = "place"
    info.pop("placement_wait_reason", None)
    return True


def _plan_take_toast(task, scene, human, arg=None):
    half = skill_geometry.person_half(scene)
    shared = bool(getattr(scene, "schedule_peers", []))
    inside = [
        n
        for n in scene.breads()
        if skill_geometry.in_toaster(scene, n, None if shared else half)
        and n not in getattr(scene, "reserved_items", set())
        and (arg is None or n == arg)
    ]
    if not inside:
        raise SkillError("no slice in your half of the toaster" if half else "no slice in the toaster")
    profile = getattr(scene, "schedule_profile", None)
    if profile is not None:
        from cooke.tasks.state_rules import TOAST_NAMES

        level = TOAST_NAMES.index(profile.get("toast", "none"))
        levels = scene.engine.state.get("toast_levels", {})
        inside = [n for n in inside if levels.get(n) == level]
        if not inside:
            raise SkillError("no slice at the requested toast level")
    if shared:
        ready = [
            n
            for n in inside
            if not skill_geometry.toasting(scene, skill_geometry.half_of(scene, scene.centre(n)))
            and not skill_geometry.toaster_popping(scene, skill_geometry.half_of(scene, scene.centre(n)))
        ]
        if not ready:
            raise SkillError("the occupied toaster halves are still heating or rising")
        inside = sorted(ready, key=lambda n: skill_geometry.half_of(scene, scene.centre(n)) != half)
        half = skill_geometry.half_of(scene, scene.centre(inside[0]))
    if skill_geometry.toasting(scene, half):
        raise SkillError("your half of the toaster is still toasting" if half else "the toaster is still toasting")
    if skill_geometry.toaster_popping(scene, half):
        raise SkillError("the toaster carriage is still rising; wait until the return stroke finishes")
    item = inside[0]
    housing = scene.top(scene.toaster)

    def toast_grab(n=item):
        return np.r_[scene.centre(n)[:2], max(scene.top(n) - 0.012, housing + TOAST_GRIP_ABOVE_M)]

    human.grab_points[item] = toast_grab
    bottom = skill_geometry.bottom_bread(scene)
    if bottom is None:

        def target():
            return scene.centre(scene.plate)[:2]

        base = lambda: scene.top(scene.plate)  # noqa: E731
    else:
        target, base = (lambda: scene.centre(bottom)[:2]), (lambda: stack_top(scene, bottom))
    prepare_ahead = shared or bool(getattr(scene, "robot_partner_present", False))
    role = "top" if bottom else "bottom"
    info = dict(
        item=item,
        on=bottom or scene.plate,
        half=half,
        role=role,
        prepare_ahead=prepare_ahead,
        defer_destination=True,
        wait_for=[("contents_complete",)] if role == "top" and prepare_ahead else [],
    )

    def admit_toast(h):
        nonlocal bottom
        if role == "top":
            bottom = skill_geometry.bottom_bread(scene)
        info["on"] = bottom if role == "top" else scene.plate
        return _admit_placement(task, scene, info)

    gate = dict(
        kind="hold",
        name="wait for placement prerequisites",
        activity="wait",
        wait_reason="placement_admission",
        until=admit_toast,
        timeout=math.inf,
    )

    def place():
        return [
            dict(kind="steps", name="lift it out", steps=[up(holder(item), 0.16)]),
            dict(gate),
        ] + _lay_slice(
            scene, item, target, base, gap=TOP_SLICE_RELEASE_GAP_M if role == "top" else SLICE_RELEASE_GAP_M
        )

    def retake():
        from cooke.human.bowl_skill_motion import bowl_pick

        if skill_geometry.in_toaster(scene, item):
            human.grab_points[item] = toast_grab
            take = skill_phases.pick_steps(item, toast_grab, "take the toast")
        elif skill_geometry.standing(scene, item):
            grab = lambda: np.r_[scene.centre(item)[:2], scene.top(item) - 0.012]
            human.grab_points[item] = grab
            take = skill_phases.pick_steps(item, grab, "retake the bound slice")
        else:
            take = bowl_pick(scene, human, item, info)
        return take + place()

    phases = skill_phases.pick_steps(item, toast_grab, "take the toast") + place()
    return recover_phases(scene, human, task, info, phases, retake, place), info


LEVER_RETRY_DEEPER_M = 0.015
LEVER_FACE_TOL_M = 0.02


def _lever_hand(scene: SkillScene, human, handle) -> str:
    """The hand that presses the lever without its arm passing through the toaster (on the Sandwich
    toaster at the person's right, the right arm went through the housing). Sideways offsets are in the person's frame
    (left > 0), so the opposite-facing second person in the shared kitchen gets his own sides. A lever on the housing's
    side is pressed by the hand on that side (the arm stays outside the housing). A lever on the end face toward the
    person is pressed by the hand nearer his midline: the inside hand for a toaster on his right is the left one."""
    from cooke.kitchen.props import geom_points

    m, d = scene.model, scene.data
    root = scene.body(scene.toaster)
    levers = {int(m.jnt_bodyid[k]) for k in range(m.njnt) if m.body_rootid[m.jnt_bodyid[k]] == root}
    housing = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and m.geom_bodyid[g] not in levers
               and (m.geom_contype[g] or m.geom_conaffinity[g])]  # fmt: skip
    hp = geom_points(m, d, housing)
    centre = (hp.min(0) + hp.max(0)) / 2
    lever_y = human.natural.lateral(human.frame.point(handle))
    housing_y = human.natural.lateral(human.frame.point(centre))
    if abs(lever_y - housing_y) < LEVER_FACE_TOL_M:
        return "l" if housing_y < 0 else "r"
    return "l" if lever_y > housing_y else "r"


def _plan_press_lever(task, scene, human, arg=None):
    j, handle = lever(scene)
    if j is None:
        raise SkillError("no toaster lever")
    half = skill_geometry.person_half(scene)
    if skill_geometry.toasting(scene, half):
        raise SkillError("your half of the toaster is already toasting" if half else "the toaster is already toasting")
    if not any(skill_geometry.in_toaster(scene, n, half) for n in scene.breads()):
        raise SkillError("no bread in your half of the toaster" if half else "no bread in the toaster")
    travel = float(scene.model.jnt_range[j][1] - scene.model.jnt_range[j][0])
    side = _lever_hand(scene, human, handle)
    pick = lambda h: side  # noqa: E731
    contact = dict(joints=[scene.model.joint(j).name], hands=[side])
    phases = [
        dict(kind="steps", name="over the lever", steps=[skill_phases.to_point(lambda h: handle + [0, 0, 0.07], pick, gripper=1.0)]),
        dict(kind="steps", name="onto the lever", contact_targets=contact, steps=[skill_phases.to_point(lambda h: handle + [0, 0, 0.005], pick)]),
        dict(kind="steps", name="press it down", contact_targets=contact, steps=[skill_phases.to_point(lambda h: handle - [0, 0, travel + 0.004], pick)]),
        dict(kind="hold", name="hold it down", activity="active_work", until=lambda h: skill_geometry.toasting(scene, half), timeout=1.0),
        dict(kind="steps", name="let go", contact_targets=contact, steps=[skill_phases.to_point(lambda h: handle + [0, 0, 0.10], pick)]),
    ]  # fmt: skip
    info = dict(
        joint=j, handle=handle, half=half, contact_targets=dict(joints=[scene.model.joint(j).name], hands=[side])
    )
    template = deepcopy(phases)
    retries = [0]

    def retry_press():
        nonlocal handle
        handle = _lever_handle(scene, j)
        info["handle"] = handle
        if skill_geometry.toasting(scene, half):
            return deepcopy(template[-1:])
        retries[0] += 1
        out = deepcopy(template)
        press = next(p for p in out if p["name"] == "press it down")
        deeper = travel + 0.004 + LEVER_RETRY_DEEPER_M * retries[0]
        press["steps"] = [skill_phases.to_point(lambda h: handle - [0, 0, deeper], pick)]
        return out

    if getattr(human, "lever_stance", False):
        phases.insert(0, dict(kind="stance", point=lambda h: handle, side=pick, event="lever_stance", goal_only=True,
                              goal=lambda h: lever_side_goal(h.natural.home, h.natural.stance(), h.frame.point(handle))))  # fmt: skip
    return recover_phases(scene, human, task, info, phases, retry_press, retry_press), info


def _plan_ingredient(task, scene, human, arg=None):
    variant = task.partition("_")[2]
    bottom = skill_geometry.bottom_bread(scene)
    prepare_ahead = bool(getattr(scene, "schedule_peers", [])) or bool(getattr(scene, "robot_partner_present", False))
    if bottom is None and not prepare_ahead:
        raise SkillError("lay the bottom slice on the serving plate first")
    if bottom is not None and scene.engine.assembly()["closed"]:
        raise SkillError("the sandwich is already closed")
    names = [n for n in scene.of(variant) if scene.items[n]["kind"] in ("cheese", "filling")]
    item = skill_phases.pick_from(scene, [n for n in names if arg is None or n == arg], human)
    if item is None:
        cut = names and all(scene.items[n].get("cut_of") for n in names)
        if cut and not any(scene.in_play(n) for n in names):
            raise SkillError(f"cut the {variant} on your board first (no {variant} slice yet)")
        raise SkillError(f"no {variant} slice left" if cut else f"no {variant} left in its bowl")

    def drop():
        xy = scene.centre(bottom)[:2]
        if "pickle_slot" in info:
            xy = pickle_placement_targets(scene, bottom, item)[info["pickle_slot"]]
        return np.r_[xy, stack_top(scene, bottom) + ON_BREAD_DROP]

    from cooke.human.bowl_skill_motion import bowl_pick, bowl_place

    info = dict(
        item=item,
        on=bottom,
        stage="pick",
        defer_destination=True,
        prepare_ahead=prepare_ahead,
        wait_for=[("assembly_open",)] if prepare_ahead else [],
    )

    def enter_placement(h):
        nonlocal bottom
        info["placing"] = False
        info["stage"] = "wait_for_place"
        bottom = skill_geometry.bottom_bread(scene)
        info["on"] = bottom
        if not _admit_placement(task, scene, info):
            return False
        if (
            variant == "pickle"
            and getattr(scene, "schedule_profile", scene.engine.profile).get("fillings", {}).get("pickle") == 2
        ):
            targets = pickle_placement_targets(scene, bottom, item)
            sw = scene.engine.state.get("sandwich", {})
            placed = [
                n for n in sw.get("stack", []) if n != item and scene.items.get(n, {}).get("ingredient") == "pickle"
            ]
            slot = (
                int(np.argmax([min(np.linalg.norm(t - scene.centre(n)[:2]) for n in placed) for t in targets]))
                if placed
                else 0
            )
            info["pickle_slot"] = slot
            info["placement_target_xy"] = targets[slot].tolist()
        info["placing"] = True
        info["stage"] = "place"
        info.pop("placement_wait_reason", None)
        return True

    gate = dict(
        kind="hold",
        name="wait for placement prerequisites",
        activity="wait",
        wait_reason="placement_admission",
        until=enter_placement,
        timeout=math.inf,
    )

    lowered = getattr(human, "lowered_placement", False)

    def place_held():
        """The placement of the held piece. For the H+R model person (HumanMotionController.lowered_placement) it is
        lowered level onto the measured top of the stack before the release, ported from the Sandwich task's
        change "lower food onto measured supports" (the ingredient part: a live support height and a
        horizontal object orientation for bowl_place). Dropped from above the stack, the tomato on the two pickles did
        not settle in the free probes (taken off and placed again, or the top slice not recognised)."""
        if not lowered:
            return [dict(gate)] + bowl_place(scene, item, drop)
        from cooke.human.adaptive_placement import plane_correction
        from cooke.kitchen.props import geom_points

        def begin_place(h):
            h.holding(item)
            body = scene.body(item)
            actual = scene.data.xmat[body].reshape(3, 3)
            points = geom_points(scene.model, scene.data, scene.geoms(item))
            local = (points - scene.data.xpos[body]) @ actual
            axis, angle = plane_correction(actual, np.ptp(local, axis=0))
            orientation = rotation_about(axis, angle) @ actual
            h.queue[:0] = bowl_place(
                scene, item, drop, support_z=lambda: stack_top(scene, bottom), orientation=orientation
            )

        return [dict(gate), dict(kind="call", name="lower onto the measured stack", fn=begin_place)]

    def transfer_phases():
        return bowl_pick(scene, human, item, info) + place_held()

    phases = transfer_phases()
    if supports_recovery(task):
        from cooke.human.human_recovery import SkillRecovery

        recovery = SkillRecovery(scene, human, task, info, transfer_phases, place_held)
        phases = recovery.wrap(phases)
    return phases, info


def _plan_sauce(task, scene, human, arg=None):
    variant = task.partition("_")[2]
    bottles = scene.of(variant)
    if not bottles:
        raise SkillError(f"no {variant} bottle")
    bottom = skill_geometry.bottom_bread(scene)
    if bottom is None:
        raise SkillError("lay the bottom slice on the serving plate first")
    if scene.engine.assembly()["closed"]:
        raise SkillError("the sandwich is already closed")
    item = arg or bottles[0]
    if item not in bottles:
        raise SkillError(f"{item} is not an available {variant} bottle")
    home = scene.centre(item).copy()
    home_z = float(scene.box(item)[0][2])

    def grip_above_base(h):
        return float(h.frame.world_point(h.body.pinch(h.holding(item)))[2] - scene.box(item)[0][2])

    def toward_plate(h):
        v = scene.centre(bottom)[:2] - h.frame.world_point(h.body.T[:3, 3])[:2]
        return v / max(np.linalg.norm(v), 1e-9)

    def over_bread(h):
        from cooke.kitchen.props import geom_points

        c = scene.centre(bottom)
        pinch = h.frame.world_point(h.body.pinch(h.holding(item)))
        points = geom_points(scene.model, scene.data, scene.geoms(item))
        radius = float(np.max(np.linalg.norm(points - pinch, axis=1)))
        up_ = scene.top(item) - pinch[2]
        back = toward_plate(h) * min(0.6 * up_, 0.08)
        return np.array([c[0] - back[0], c[1] - back[1], stack_top(scene, bottom) + radius + 0.03])

    def pour_axis(h):
        t = toward_plate(h)
        if POUR_AXIS == "along":
            return np.array([t[0], t[1], 0.0]) * (1.0 if h.holding(item) == "r" else -1.0) * POUR_SIGN
        return np.array([-t[1], t[0], 0.0]) * POUR_SIGN

    pour_target = {}

    def spout_over(h, along=0.0):
        lo, hi = scene.box(item)
        spout = sauce_spout(scene, item)
        pinch = h.frame.world_point(h.body.pinch(h.holding(item)))
        b = scene.centre(bottom)
        t = toward_plate(h)
        goal = np.array([b[0] + along * t[0], b[1] + along * t[1]])
        surfaces = scene.engine.assembly().get("stack", [bottom])
        target_geoms = {g for name in surfaces for g in scene.geoms(name)}
        bread_lo, bread_hi = scene.box(bottom)
        origin_z = stack_top(scene, bottom) + 0.005
        hit = np.empty(1, dtype=np.int32)
        exposed, covered = [], []
        for x in np.linspace(bread_lo[0] + 0.015, bread_hi[0] - 0.015, 7):
            for y in np.linspace(bread_lo[1] + 0.015, bread_hi[1] - 0.015, 7):
                distance = mujoco.mj_ray(
                    scene.model,
                    scene.data,
                    np.array([x, y, origin_z]),
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    0,
                    scene.body(item),
                    hit,
                )
                if distance >= 0 and int(hit[0]) in target_geoms:
                    exposed.append(np.array([x, y]))
                else:
                    covered.append(np.array([x, y]))
        if exposed:

            def clearance(xy):
                edge = float(min(*(xy - bread_lo[:2]), *(bread_hi[:2] - xy)))
                obstacle = min((float(np.linalg.norm(xy - p)) for p in covered), default=edge)
                return min(edge, obstacle)

            best = max(clearance(xy) for xy in exposed)
            interior = [xy for xy in exposed if clearance(xy) >= min(0.012, 0.75 * best)]
            goal = min(interior, key=lambda xy: float(np.linalg.norm(xy - goal)))
        surface = stack_top(scene, bottom)
        z = pinch[2] + max(surface + 0.05 - spout[2], surface + 0.02 - lo[2])
        command = np.array([pinch[0] + goal[0] - spout[0], pinch[1] + goal[1] - spout[1], z])
        if "command" in pour_target:
            command[:2] = pour_target["command"][:2] + goal - spout[:2]
        pour_target["command"] = command.copy()
        h._emit("sauce_target", item=item, substrate=bottom, target=goal.tolist(), spout=spout.tolist())
        return command

    def back_home(h):
        p = h.frame.world_point(h.body.pinch(h.holding(item)))
        c = scene.centre(item)
        return p + np.array([home[0] - c[0], home[1] - c[1], home_z + 0.003 - scene.box(item)[0][2]])

    def restore_grasp(h):
        h.wrist_rotation[h.holding(item)] = None
        return untilt(item)(h)

    half_x = 0.5 * float(scene.box(item)[1][0] - scene.box(item)[0][0])
    path = skill_geometry.carry_path(scene, item, bottom, half_x)

    def at_carry(xy):
        return lambda h: np.array([xy[0], xy[1], path["bottom_z"] + grip_above_base(h)])

    def lift_out(h):
        p = h.frame.world_point(h.body.pinch(h.holding(item)))
        return np.array([p[0], p[1], path["bottom_z"] + grip_above_base(h)])

    out_steps = [skill_phases.to_point(at_carry(xy), holder(item)) for xy in path["out"]]
    back_steps = [skill_phases.to_point(at_carry(xy), holder(item)) for xy in path["back"]]
    side = {}

    def reach_side(h):
        if "s" not in side:
            side["s"] = h.natural.side_for(item, h.objects_h()) if h.natural is not None else "r"
            h.force_side = side["s"]
            if h.natural is not None:
                h.natural.going_for(side["s"], item)
        return side["s"]

    def in_front(h):
        c = scene.centre(item).copy()
        forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0]
        c[:2] -= BOTTLE_APPROACH_M * forward[:2] / np.linalg.norm(forward[:2])
        return c

    def sauce_complete(h):
        return scene.engine.task_evaluation(task, info).satisfied is True

    prepared = getattr(human, "sauce_approach", False)

    def approach(point, hand, *, reach=None):
        """Plan a standing approach only when the current stance cannot reach (ported from the Sandwich task's
        change "prepare reachable standing poses before sauce pickup"): the current stance is kept when
        its reach works; otherwise he leaves the close worktop stance (straight back to the home depth) before the
        step toward the live source/destination, and that step is required: a blocked gait is reported instead of
        silently skipped. Before, started at the toaster's side the job stepped toward the worktop,
        every sideways step was refused there and it failed "take the ketchup bottle: right hand pose unreachable
        (the body ends 20 cm from the target)" (4 runs; a free probe)."""
        if not prepared:
            return []

        def clear_edge(h):
            h.hold_stance = False
            current, home = h.natural.stance(), h.natural.home
            forward = np.array([math.cos(home[2]), math.sin(home[2])])
            inset = float((current[:2] - home[:2]) @ forward)
            if inset <= 0.03:
                return None
            goal = current.copy()
            goal[:2] -= inset * forward
            delta = np.r_[goal[:2] - current[:2], 0.0]
            h.stance_goal = goal
            return {s: dict(zip(("x", "y", "z"), map(float, h.body.pinch(s) + delta))) for s in "lr"}

        def prepare_approach(h):
            side = hand(h)
            precise = h.precise_motion

            def stationary(driver):
                driver.hold_stance = True
                driver.precise_motion = precise

            if h.preview_reach(skill_phases.to_point(reach or point, lambda _: side), prepare=stationary):
                return
            h.queue[:0] = [
                dict(kind="steps", name="leave the worktop edge", steps=[clear_edge]),
                dict(kind="stance", point=point, side=hand, max_step=0.35, required=True),
            ]

        return [dict(kind="call", name="prepare sauce approach", fn=prepare_approach)]

    def release_destination(h):
        info.update(placing=False, stage="bottle_settling")

    def park_bottle(h):
        """After a successful pour, use the nearest free, reachable board spot."""
        if not sauce_complete(h):
            return
        from cooke.human.human_recovery import SkillRecovery
        from cooke.human.bowl_skill_motion import bowl_place, carry_target

        recovery = SkillRecovery(scene, h, task, info, lambda: [])
        options = []
        supports = {b["name"] for b in scene.engine.containers.get("board", [])} | {scene.board}
        for support in supports:
            if any(
                peer.current and peer.current.get("recipe_info", peer.current["info"]).get("on") == support
                for peer in getattr(scene, "schedule_peers", ())
            ):
                continue
            xy = recovery.parking(item, support=support)
            if xy is not None:
                options.append((float(np.linalg.norm(xy - scene.centre(item)[:2])), support, xy))
        for _, support, xy in sorted(options, key=lambda row: (row[0], row[1])):

            def drop():
                height = scene.centre(item)[2] - scene.box(item)[0][2]
                return np.r_[xy, scene.top(support) + height]

            move = skill_phases.to_point(lambda h: carry_target(scene, h, item, drop()), holder(item))
            if not h.preview_reach(move):
                continue
            placement = dict(item=item, on=support, placement_xy=xy.tolist())
            phases = bowl_place(scene, item, drop, support_z=lambda: scene.top(support))
            phases.append(dict(kind="call", fn=release_destination))
            phases.append(
                dict(
                    kind="hold",
                    name="settle sauce bottle",
                    activity="wait",
                    timeout=3.0,
                    required=True,
                    until=lambda h: scene.engine.task_evaluation("PutDownHeld", placement).satisfied is True,
                )
            )
            h._emit("sauce_parking", **placement)
            info["bottle_destination"] = placement
            end = next(i for i, ph in enumerate(h.queue) if ph.get("name") == "put it back")
            h.queue[: end + 1] = phases
            return
        h._emit("sauce_parking_unavailable", item=item, fallback="original bottle location")

    def tip_steps():
        return bottle_axis_steps(
            item,
            lambda h: rotation_about(pour_axis(h), math.radians(SQUEEZE_DEG)) @ np.array([0.0, 0.0, 1.0]),
            enough=lambda h: tilt_deg(scene, item) >= TILT_ENOUGH,
        )

    phases = approach(lambda h: scene.centre(item), reach_side) + [
        dict(kind="steps", name=f"reach for the {variant} bottle", steps=[skill_phases.to_point(in_front, reach_side, gripper=1.0)]),
        dict(kind="standin", item=item, until="attached", name=f"take the {variant} bottle"),
        dict(kind="steps", name="lift it out of the row", steps=[skill_phases.to_point(lift_out, holder(item))]),
        dict(kind="steps", name="around the bread rack", steps=out_steps),
        dict(kind="hold", name="wait for placement prerequisites", activity="wait",
             wait_reason="placement_admission", until=lambda h: _admit_placement(task, scene, info), timeout=math.inf),
        dict(kind="steps", name="over the bread", steps=[skill_phases.to_point(over_bread, holder(item))]),
        dict(kind="steps", name="tip to squeeze", steps=tip_steps()),
        dict(kind="steps", name="spout over the bread", until=sauce_complete, steps=[skill_phases.to_point(spout_over, holder(item)),
             skill_phases.to_point(lambda h: spout_over(h, 0.025), holder(item)), skill_phases.to_point(lambda h: spout_over(h, -0.025), holder(item))]),
        dict(kind="hold", name="squeeze", activity="active_work",
             until=sauce_complete,
             timeout=SQUEEZE_HOLD_S, required=True,
             timeout_error="sauce application did not reach the task goal"),
        dict(kind="steps", name="raise before returning", steps=[skill_phases.to_point(lift_out, holder(item))]),
        dict(kind="steps", name="restore carrying grasp", steps=[restore_grasp]),
        *([] if prepared else [dict(kind="call", name="park sauce bottle nearby", fn=park_bottle)]),
        dict(kind="steps", name="back around the rack", steps=back_steps),
    ]  # fmt: skip
    if prepared:
        from cooke.human.bowl_skill_motion import bowl_place

        def home_drop():
            return np.r_[home[:2], home_z + scene.centre(item)[2] - scene.box(item)[0][2]]

        phases.extend(approach(lambda h: home, holder(item), reach=back_home))
        phases.extend(bowl_place(scene, item, home_drop, support_z=lambda: home_z))
        phases.append(dict(kind="call", fn=release_destination))
    else:
        phases.append(dict(kind="steps", name="put it back", steps=[
            skill_phases.to_point(back_home, holder(item)), skill_phases.to_point(back_home, holder(item)), skill_phases.to_point(back_home, holder(item)),
            skill_phases.grip(holder(item), 1.0), up(lambda h: h.last_released_side, 0.08)]))

    if prepared:
        pour_index = next(i for i, ph in enumerate(phases) if ph.get("name") == "over the bread")
        phases[pour_index:pour_index] = approach(lambda h: scene.centre(bottom), holder(item), reach=over_bread)
    if variant == "mayonnaise":
        if not prepared:
            phases.insert(0, dict(kind="stance", point=lambda h: scene.centre(item), side=reach_side, max_step=0.35))
            pour_index = next(i for i, ph in enumerate(phases) if ph.get("name") == "over the bread")
            phases.insert(
                pour_index, dict(kind="stance", point=lambda h: scene.centre(bottom), side=holder(item), max_step=0.35)
            )
        return_index = next(i for i, ph in enumerate(phases) if ph.get("name") == "back around the rack")
        phases.insert(
            return_index,
            dict(kind="steps", name="raise bottle before stepping back", steps=[skill_phases.to_point(lift_out, holder(item))]),
        )
        phases.insert(return_index + 1, dict(kind="stance", point=lambda h: home, side=holder(item), max_step=0.35))

    def recover_bottle(h):
        side = h.holding(item)
        h.wrist_rotation[side] = h.frame.rotation(h._hand_pose(side)[1])
        h.extra_rot[side] = None
        index = next(i for i, ph in enumerate(template) if ph.get("name") == "raise before returning")
        return deepcopy(template[index:])

    for ph in phases:
        if ph.get("name") in ("tip to squeeze", "spout over the bread"):
            ph["on_failure"] = recover_bottle
    template = deepcopy(phases)
    info = dict(item=item, on=bottom, home=home, bystanders=skill_geometry.bystanders(scene, item, bottom), defer_destination=True)
    if supports_recovery(task):
        from cooke.human.human_recovery import SkillRecovery

        def regrasp_phases():
            side.clear()
            pour_target.clear()
            human.force_side = None
            human.natural.side_last = {}
            human.natural.side_done = {}
            human.grab_points[item] = lambda: scene.centre(item)
            take = approach(lambda h: scene.centre(item), reach_side) + skill_phases.pick_steps(
                item, human.grab_points[item], f"retake the {variant} bottle"
            )
            carry = next(i for i, ph in enumerate(template) if ph.get("name") == "lift it out of the row")
            continuation = deepcopy(template[carry:])
            next(ph for ph in continuation if ph.get("name") == "tip to squeeze")["steps"] = tip_steps()
            return take + continuation

        def held_phases():
            if getattr(human, "phase_name", "") == "squeeze" and not sauce_complete(human):
                pour_target.clear()
                start = next(i for i, ph in enumerate(template) if ph.get("name") == "tip to squeeze")
                continuation = deepcopy(template[start:])
                continuation[0]["steps"] = tip_steps()
                return continuation
            human.recovery_error = human.blocked_reason
            return recover_bottle(human)

        recovery = SkillRecovery(scene, human, task, info, regrasp_phases, held_phases)
        phases = recovery.wrap(phases)
    return phases, info


def _plan_tomato_to_board(task, scene, human, arg=None):
    whole = [
        n
        for n, it in scene.items.items()
        if it["kind"] == "whole"
        and scene.in_play(n)
        and not scene.inside_xy(n, scene.board)
        and (arg is None or n == arg)
    ]
    if not whole:
        raise SkillError("no whole tomato off the cutting board")
    item = whole[0]

    def drop():
        c = scene.centre(scene.board)
        return np.r_[c[:2], scene.top(scene.board) + 0.06]

    from cooke.human.bowl_skill_motion import bowl_place

    info = dict(item=item, on=scene.board)
    phases = [dict(kind="standin", item=item, drop=drop, name="tomato onto the board")]

    def place():
        return bowl_place(scene, item, drop, support_z=lambda: scene.top(scene.board))

    def retake():
        human.grab_points[item] = lambda: scene.centre(item)
        return skill_phases.pick_steps(item, human.grab_points[item], "retake the tomato") + place()

    return recover_phases(scene, human, task, info, phases, retake, place), info


def _plan_cut_tomato(task, scene, human, arg=None):
    whole = [
        n
        for n, it in scene.items.items()
        if it["kind"] == "whole" and scene.in_play(n) and scene.inside_xy(n, scene.board) and (arg is None or n == arg)
    ]
    if not whole:
        raise SkillError("put the tomato on your cutting board first")
    holders = scene.engine.state.get("holders", {})
    knives = [
        n
        for n, it in scene.items.items()
        if it["kind"] == "tool"
        and it["ingredient"].startswith("knife")
        and n not in getattr(scene, "reserved_items", ())
        and (not holders.get(n) or n in human.attached or holders[n][0] == getattr(scene, "actor_label", "person"))
    ]
    if not knives:
        raise SkillError("no knife")
    tomato = whole[0]
    knife = min(knives, key=lambda n: np.linalg.norm(scene.centre(n)[:2] - scene.centre(scene.board)[:2]))
    home = scene.centre(knife).copy()
    handle0, _, _ = knife_parts(scene, knife)
    offset = {}
    grab = lambda: np.r_[knife_parts(scene, knife)[0][:2], scene.top(knife) + 0.012]
    human.grab_points[knife] = grab

    def measure(h):
        side = h.holding(knife)
        pinch = h.frame.world_point(h.body.pinch(side))
        _, _, axis = knife_parts(scene, knife)
        from cooke.kitchen.props import geom_points

        pts = geom_points(scene.model, scene.data, blade_geoms(scene, knife))
        low = pts[np.argmin(pts[:, 2])]
        offset.update(blade=low - pinch, axis=axis)

    def over_tomato(h):
        c = scene.centre(tomato)
        return np.r_[c[:2], scene.top(tomato) + 0.04] - offset["blade"]

    strokes = []
    depth = {"z": None}
    for k in range(SAW_STROKES):

        def stroke(h, k=k):
            board_top = scene.top(scene.board)
            if depth["z"] is None:
                depth["z"], depth["c"] = scene.top(tomato), scene.centre(tomato)
            if scene.in_play(tomato):
                depth["c"] = scene.centre(tomato)
            c = depth["c"]
            depth["z"] = max(board_top + 0.004, depth["z"] - SAW_STEP_M)
            sign = 1.0 if k % 2 == 0 else -1.0
            p = np.r_[c[:2], depth["z"]] + sign * SAW_M * offset["axis"] - offset["blade"]
            return skill_phases.to_point(lambda _h: p, holder(knife))(h)

        strokes.append(stroke)
    work = [
        dict(kind="steps", name="lift the knife", steps=[up(holder(knife), 0.08)]),
        dict(kind="call", fn=measure),
        dict(kind="steps", name="over the tomato", steps=[skill_phases.to_point(over_tomato, holder(knife))]),
        dict(kind="steps", name="saw", steps=strokes),
        dict(kind="steps", name="knife up", steps=[up(holder(knife), 0.08)]),
        dict(kind="steps", name="knife back", steps=[
            skill_phases.to_point(lambda h: np.r_[home[:2], home[2] + 0.02] + (h.frame.world_point(h.body.pinch(h.holding(knife)))
                     - knife_parts(scene, knife)[0]) * [0, 0, 1], holder(knife)),
            skill_phases.grip(holder(knife), 1.0), up(lambda h: h.last_released_side, 0.08)]),
    ]  # fmt: skip
    info = dict(item=tomato, knife=knife)

    def resume_cut():
        offset.clear()
        depth.clear()
        depth["z"] = None
        if scene.engine.task_evaluation(task, info).satisfied is True:
            return deepcopy(work[-2:])
        if not scene.in_play(tomato) or not scene.inside_xy(tomato, scene.board):
            raise SkillError("the bound tomato is no longer on the cutting board")
        return deepcopy(work)

    def retake():
        human.grab_points[knife] = grab
        return skill_phases.pick_steps(knife, grab, "retake the knife") + resume_cut()

    phases = skill_phases.pick_steps(knife, grab, "take the knife") + deepcopy(work)
    return recover_phases(scene, human, task, info, phases, retake, resume_cut), info


def _plan_serve(task, scene, human, arg=None):
    bottom = skill_geometry.bottom_bread(scene, scene.board)
    if bottom is None:
        raise SkillError("no sandwich on your cutting board (it is already on the serving plate or not made)")
    assembly = scene.engine.assembly(scene.board)
    layers = assembly["stack"]
    if not assembly["closed"]:
        raise SkillError("the sandwich is not closed yet")
    if skill_geometry.bottom_bread(scene) is not None:
        raise SkillError("the serving plate is not empty")
    handle = layers[-1]
    human.group[handle] = [n for n in layers if n != handle]
    lift = scene.centre(handle)[2] - scene.box(bottom)[0][2]

    def drop():
        c = scene.centre(scene.plate)
        shift = scene.centre(handle)[:2] - scene.centre(bottom)[:2]
        return np.r_[c[:2] + shift, scene.top(scene.plate) + lift + 0.02]

    info = dict(item=bottom, on=scene.plate, grasp=handle)

    def carry():
        held = set(layers).intersection(human.attached)
        supported = held if held else set(scene.engine.supported_items(bottom, grasp=handle))
        if not set(layers).issubset(supported):
            raise SkillError("the bound sandwich has separated; rebuild it before serving")
        return [dict(kind="standin", item=handle, drop=drop, name="carry the sandwich")]

    def retake():
        human.group[handle] = [n for n in layers if n != handle]
        rest = carry()
        return skill_phases.pick_steps(handle, lambda: scene.centre(handle), "retake the sandwich") + rest

    phases = [dict(kind="standin", item=handle, drop=drop, name="carry the sandwich")]
    return recover_phases(scene, human, task, info, phases, retake, carry), info


def _plan_take_from_robot(task, scene, human, arg=None):
    body = scene.data.xpos[scene.model.body("base").id]
    held = [
        n
        for n in scene.items
        if scene.items[n]["kind"] not in ("tool", "support") and robot_offers(scene, n) and (arg is None or n == arg)
    ]
    if not held:
        raise SkillError("the robot holds nothing out")
    item = min(held, key=lambda n: np.linalg.norm(scene.centre(n)[:2] - body[:2]))
    bottom = skill_geometry.bottom_bread(scene)

    def drop():
        if bottom is not None:
            return np.r_[scene.centre(bottom)[:2], stack_top(scene, bottom) + ON_BREAD_DROP]
        return np.r_[scene.centre(scene.plate)[:2], scene.top(scene.plate) + 0.04]

    released = dict(kind="hold", name="wait for the robot to let go", activity="wait",
                    wait_reason="waiting_for_robot_release", until=lambda h: not scene.finger_touch(item),
                    timeout=8.0, required=True, timeout_error="robot release timeout: the item is still held")  # fmt: skip
    def guarded(step):
        def call(h):
            if scene.finger_touch(item) and not robot_offers(scene, item):
                raise SkillError("the robot is no longer holding the item out")
            return step(h)

        return call

    def place():
        return [deepcopy(released), dict(kind="standin", item=item, drop=drop, name="put it on the sandwich")]

    def take():
        phases = skill_phases.pick_steps(item, lambda: scene.centre(item) + [0.0, 0.0, 0.005], f"take the {item} from the robot")
        phases[0]["steps"] = [guarded(step) for step in phases[0]["steps"]]
        return phases + place()

    info = dict(item=item, on=bottom or scene.plate)
    return (
        recover_phases(scene, human, task, info, take(), take, place, handover=lambda: robot_offers(scene, item)),
        info,
    )


def _plan_canape(task, scene, human, arg=None):
    from cooke.tasks.canape import skills as canape_skills

    if not canape_skills.active(scene):
        raise SkillError("canape motion requires an active canape scene")
    return canape_skills.plan(task, scene, human, arg)


MOTION_BUILDERS = {
    "canape": _plan_canape,
    "remove": _plan_remove,
    "bread": _plan_bread,
    "take_toast": _plan_take_toast,
    "press_lever": _plan_press_lever,
    "ingredient": _plan_ingredient,
    "sauce": _plan_sauce,
    "tomato_to_board": _plan_tomato_to_board,
    "cut_tomato": _plan_cut_tomato,
    "serve": _plan_serve,
    "take_from_robot": _plan_take_from_robot,
}


def plan(task: str, scene: SkillScene, human: HumanMotionController, arg: str | None = None):
    """Bind the declared motion to the current scene; do not choose another task."""
    contract = skill_contract(task)
    builder = MOTION_BUILDERS.get(contract.motion)
    if builder is None:
        raise SkillError(f"no registered motion for {task}: {contract.motion}")
    phases, info = builder(task, scene, human, arg)
    if task.partition("_")[0] in ("ToastBread", "TakeToastOut", "PressToasterLever"):
        info["heater"] = skill_geometry.heater_key(scene, info)
    if arg is not None and arg not in (info.get("item"), info.get("grasp")):
        raise SkillError(f"{task} cannot bind the selected object {arg}")
    return phases, info


class SandwichAdapter:
    """What a task gives the shared executor; every task supplies these (docs/runbooks/adding-a-task.md).

    The executor owns running a skill: its phases, timing, recovery accounting and results. An adapter owns what is
    particular to a task: its scene, its skill list and how each skill moves. Sandwich's are this module's functions.
    """

    def build_scene(self, model, data, engine, fixtures):
        return SkillScene.from_engine(model, data, engine, fixtures=fixtures)

    def configure_human(self, human):
        """Apply this task's approved exceptions to the shared human. Sandwich has none."""

    def catalogue(self, scene):
        return catalogue(scene)

    def plan(self, *request):
        return plan(*request)

    def details(self, scene, info, task, phases, **kwargs):
        return plan_details(scene, info, task, phases, **kwargs)
