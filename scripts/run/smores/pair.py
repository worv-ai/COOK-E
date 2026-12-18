"""Two Human name views of the H+H preparation worktop and shared world.

Integrated H+H (on the ingredient-mat run source): the Robot rig is
replaced by a second authored Human (actor 1, side "robot") who stands at the Robot's side and uses the Robot-side
supplies, mat and rack. Both people run the same task-authored State Engine policy (no model calls). The scene
layout (mats, heater, crackers, N) comes from the experiment exactly as for Solo/H+R; only the Robot mount area
beyond the preparation edge is removed.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


@contextmanager
def scene_options(**values):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update({key: str(value) for key, value in values.items()})
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build(scene, resolved, timestep):
    """Reuse shared Human cloning and the pair-only mount-area crop.

    The H+H runner uses the following settings:
    remove only Robot mount X1.02..1.32, retaining the +10cm prep surface and
    every task object pose. Solo and H+R never enter this transformation.
    """
    from scripts.run.two_human.pair_scene import build as clone
    from cooke.kitchen.props import geom_points
    from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

    original = mujoco.MjModel.from_xml_path(str(scene))
    source = mujoco.MjData(original)
    mujoco.mj_resetDataKeyframe(original, source, original.key("home").id)
    mujoco.mj_forward(original, source)
    tops = [g for g in range(original.ngeom)
            if "preparation_counter_island_top" in (original.geom(g).name or "")
            and (original.geom_contype[g] or original.geom_conaffinity[g])]
    points = geom_points(original, source, tops)
    low, high = points.min(0), points.max(0)
    tree = ET.parse(scene)
    for body in tree.getroot().find("worldbody/body[@name='base']").iter("body"):
        body.set("gravcomp", "1")
    source_scene = Path(scene).with_name("pair-source.xml")
    tree.write(source_scene)
    preparation_edge = float(low[0] + resolved["continuous_worktop"]["preparation_depth_m"])
    task_geoms = [g for g in range(original.ngeom)
                  if (original.body(int(original.geom_bodyid[g])).name or "").startswith(("prop_", "mat_"))]
    task_far_x = float(geom_points(original, source, task_geoms).max(0)[0]) if task_geoms else float("-inf")
    if task_far_x > preparation_edge:
        raise ValueError(f"task object extends to x={task_far_x:.4f} beyond the H+H preparation edge "
                         f"{preparation_edge:.4f}")
    with scene_options(PAIR_TABLE_EDGE=preparation_edge, PAIR_PHYSICS_DT=timestep,
                       PAIR_PLATE_FLOOR=0, PAIR_SECOND_ADVANCE_M=0):
        a, b, data = clone(source_scene, Path(scene).parent, people=2)
    first_x = float(data.qpos[a.joint("gr1_mobile_x").qposadr[0]])
    second_x = preparation_edge + (float(low[0]) - first_x)
    data.qpos[a.joint("other__gr1_mobile_x").qposadr[0]] = second_x
    data.ctrl[:] = calc_mujoco_ctrl_from_qpos(a, data.qpos)
    mujoco.mj_forward(a, data)
    checks = 0
    property_checks = 0
    cropped = json.loads((Path(scene).parent / "stance.json").read_text())["modified_table_geoms"]
    allowed = {(name, field) for name in cropped for field in ("geom_pos", "geom_size")}
    changes = []
    for g in range(original.ngeom):
        name = original.geom(g).name or ""
        if not (name.startswith("prop_") or "preparation_counter" in name):
            continue
        target = a.geom(name).id
        for field in ("geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
                      "geom_friction", "geom_solref", "geom_solimp"):
            if not np.array_equal(getattr(original, field)[g], getattr(a, field)[target]):
                if (name, field) not in allowed:
                    raise ValueError("Pair changed native task geometry: " + name + "/" + field)
                changes.append(dict(geom=name, field=field, before=getattr(original, field)[g].tolist(),
                                    after=getattr(a, field)[target].tolist()))
            checks += 1
        if (name not in cropped
                and not np.allclose(source.geom_xpos[g], data.geom_xpos[target], atol=1e-12, rtol=0)):
            raise ValueError("Pair moved native task geometry: " + name)
    for body in range(original.nbody):
        name = original.body(body).name or ""
        if name.startswith("prop_"):
            target = a.body(name).id
            for field in ("body_mass", "body_inertia", "body_gravcomp"):
                if not np.array_equal(getattr(original, field)[body], getattr(a, field)[target]):
                    raise ValueError("Pair changed task material physics: " + name + "/" + field)
                property_checks += 1
    points = geom_points(a, data, [a.geom(original.geom(g).name).id for g in tops])
    actual_low, actual_high = points.min(0), points.max(0)
    if not np.isclose(actual_high[0], preparation_edge, atol=1e-10):
        raise ValueError("Pair crop did not end at the approved preparation edge")
    resolved["pair_scene_adjustment"] = dict(
        decision="two_person_mount_removal",
        removed_world_x_m=[preparation_edge, float(high[0])],
        original_full_station_depth_m=resolved["continuous_worktop"]["full_station_depth_m"],
        actual_pair_depth_m=float(actual_high[0]-actual_low[0]), task_object_displacement_m=0.)
    resolved["continuous_worktop"] = dict(resolved["continuous_worktop"],
                                          full_station_depth_m=float(actual_high[0]-actual_low[0]))
    receipt = dict(table_low_xyz_m=actual_low.tolist(), table_high_xyz_m=actual_high.tolist(),
                   source_table_high_xyz_m=high.tolist(), approved_adjustment=resolved["pair_scene_adjustment"],
                   preparation_edge_x_m=preparation_edge, first_base_x_m=first_x,
                   second_base_x_m=second_x, first_edge_clearance_m=float(low[0])-first_x,
                   second_edge_clearance_m=second_x-preparation_edge,
                   second_yaw_rad=float(np.pi), native_geometry_field_checks=checks,
                   task_body_property_checks=property_checks,
                   cropped_geoms=cropped, allowed_geometry_changes=changes,
                   food_heater_board_shift_m=0., robot_rig_replaced=True, task_object_far_x_m=task_far_x,
                   compiled_human_gravity_compensation_bodies=int(np.count_nonzero(a.body_gravcomp)),
                   common_peer_avoidance=False)
    (Path(scene).parent / "pair-layout.json").write_text(json.dumps(receipt, indent=2))
    (Path(scene).parent / "pair-resolved.json").write_text(json.dumps(resolved, indent=2))
    return a, b, data, Path(scene).with_name("pair_a.xml")


def command(context, actor):
    """Common feasibility with the task-authored deadline/allocation policy."""
    c = context
    plans = {}
    peers = [(peer["model"], peer["executor"], peer["hold"]) for peer in c.actors]
    for peer in c.actors:
        offers = {}
        if not peer["executor"].running():
            for task, why in peer["agent"].candidates(peers=peers).items():
                if not why:
                    executor = peer["executor"]
                    _, offers[task] = executor.adapter.plan(task, executor.scene, executor.human)
        plans[str(peer["id"])] = offers
    state = c.rules.snapshot().observed
    recipe, _ = c.rules.recipe_view({}, state, c.rules.items, plans)
    aid = str(actor["id"])
    eligible = [tid for tid, atomic in recipe.tasks.items()
                if str(atomic.params["actor"]) == aid
                and c.rules.start_evaluation(atomic.skill, atomic.params).satisfied is True]
    chosen = c.rules.select(recipe, aid, eligible, state)
    if chosen is None:
        return None
    atomic = recipe.task(chosen)
    from scripts.run.smores.pair_admission import retrieved_peer_conflict
    conflict = retrieved_peer_conflict(c, actor, atomic.skill, atomic.params, plans)
    previous = getattr(c, "pair_retrieval_yields", {})
    c.pair_retrieval_yields = previous
    if conflict is not None:
        if previous.get(aid) != conflict:
            c.runtime.events.append(dict(kind="pair_retrieved_peer_yield", t=float(c.data.time), **conflict))
        previous[aid] = conflict
        return None
    if previous.pop(aid, None) is not None:
        c.runtime.events.append(dict(kind="pair_retrieved_peer_next_admission", t=float(c.data.time),
                                     actor=aid, task=atomic.skill, item=atomic.params["item"]))
    return dict(type="start_task", task_id=atomic.skill, binding=atomic.params["item"])


def avatar_view(context):
    """Same two-avatar overlay as the shared pair runner, indexed by real bodies."""
    from cooke.human.avatar_video import AvatarView, VIDEO_AVATAR
    from cooke.human.gr1_human_avatar import Gr1HumanAvatar

    avatar, partner = [Gr1HumanAvatar(model, assets=VIDEO_AVATAR, hands="human", texture_size=512)
                       for model in context.models]
    avatar.parts.update(partner.parts)
    avatar._robot_body_ids = set(avatar.hidden_body_ids) | set(partner.hidden_body_ids)
    render = avatar.render_model(context.scene, texture_size=512)
    return AvatarView(context.model, render)
