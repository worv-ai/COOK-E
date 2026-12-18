"""Measured robot interface, independent of experiment-specific policy instructions."""

import json

import mujoco
import numpy as np

from . import model_robot_eef as me
from cooke.runtime.episode_cameras import calibrations


def rounded(value):
    return np.asarray(value, dtype=float).round(6).tolist()


def transform(rotation, position):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, position
    return result


def geometry(control):
    """Static embodiment facts from the same model used by the executor; no task objects."""
    model, data, frame = control.model, control.data, control.frame
    arms = {}
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    for arm in control.executor.tracker.arms:
        spec = arm.spec
        flange = model.body(spec.flange_body).id
        flange_rotation = data.xmat[flange].reshape(3, 3)
        tcp_rotation = data.site_xmat[arm.site].reshape(3, 3)
        poses = {}
        for opening in (0.0, 0.5, 1.0):
            for joint in spec.finger_joints:
                scratch.joint(joint).qpos[0] = me.gripper_metres(spec, opening)
            mujoco.mj_kinematics(model, scratch)
            rotation = scratch.site_xmat[arm.site].reshape(3, 3) @ me.TOOL_FIX[control.robot]
            origin = scratch.site_xpos[arm.site]
            shapes = []
            for body_name in spec.finger_bodies:
                body = model.body(body_name).id
                for g in range(int(model.body_geomadr[body]), int(model.body_geomadr[body] + model.body_geomnum[body])):
                    if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                        continue
                    center, half_size = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
                    r = scratch.geom_xmat[g].reshape(3, 3)
                    shapes.append(
                        dict(
                            center=rounded(rotation.T @ (scratch.geom_xpos[g] + r @ center - origin)),
                            axes=rounded(rotation.T @ r),
                            half_size=rounded(half_size),
                        )
                    )
            poses[str(opening)] = shapes
        arms[spec.side] = dict(
            base_pose=rounded(control.mounts[spec.side]),
            joint_names=list(spec.arm_joints),
            joint_limits_rad=rounded(np.column_stack((arm.low, arm.high))),
            flange_to_tcp=rounded(
                transform(
                    flange_rotation.T @ tcp_rotation @ me.TOOL_FIX[control.robot],
                    flange_rotation.T @ (data.site_xpos[arm.site] - data.xpos[flange]),
                )
            ),
            finger_bounds_in_tcp=poses,
        )
    return dict(robot=control.spec.label, table_z_m=frame.table_z, arms=arms, command_bounds=control.limits)


def camera_state(control, now):
    """Calibration at exactly the state snapshotted for the images, in command coordinates."""
    if not hasattr(control.render, "poses"):
        return dict(sim_time_s=now, cameras={}, calibration_status="unavailable from renderer")
    poses = control.render.poses(control.model, control.data)
    result = {}
    from .model_robot import IMAGE_SIZE

    for name, value in calibrations(poses, *IMAGE_SIZE, names=control.cameras).items():
        matrix = np.asarray(value["T_world_camera"])
        matrix[:3, 3] = control.frame.point(matrix[:3, 3])
        matrix[:3, :3] = control.frame.rotation(matrix[:3, :3])
        result[name] = dict(size_px=list(IMAGE_SIZE), K=rounded(value["K"]), T_command_camera=rounded(matrix))
    return dict(sim_time_s=round(float(now), 6), cameras=result)


def instructions(control):
    """Runtime-owned contract. Profile files select policy text, never replace this block."""
    timing = {
        "free": "",
        "charged": "",
        "fixed": f"The response is applied with fixed latency {control.timing[1]} seconds.",
    }[control.timing[0]]
    cadence = (
        f"Periodic decisions occur every {control.replan_s:g} simulation seconds, including during motion."
        if control.replan_s > 0
        else "Decisions are requested after the previous motion finishes."
    )
    return (
        "ROBOT INTERFACE (generated from the active simulator and executor)\n"
        "Use one act tool call per turn. Positions are absolute TCP positions in metres in the command frame: "
        "+x is the robot's right, +y is forward, +z is up. Reported TCP positions and camera transforms use that same frame. "
        "The TCP is the point between the jaws; the executor already converts it to the flange frame. "
        "The flange_to_tcp matrix below is calibration, not an offset to add to commands. "
        "Orientation follows the tool schema: zero angles point down; pitch +90 points along +y. "
        "Gripper 0 is closed and 1 is open. The finger bounds describe collision shapes in TCP coordinates "
        "at openings 0, 0.5 and 1 (metres; axes are matrix columns). They are geometry bounds, not measured object sizes.\n"
        "A new motion command replaces the current motion. Set all seven fields of an idle arm to null. "
        "All-null targets continue the accepted motion; to stop, command the measured pose. "
        "A combined arm/jaw command moves the arm first, then the jaws. A rejected plan moves neither arm. "
        "IK failure refers to this full position-and-orientation request and search; collision refers to the tested path. "
        "Use the reported errors to revise the pose or intermediate path.\n"
        f"Planner: {control.executor.planner_name}. {timing + ' ' if timing else ''}{cadence} "
        f"The episode permits {control.max_calls} robot calls. "
        + "\nEach image has K in pixels and T_command_camera at its capture time. Camera coordinates are "
        "+x image-right, +y image-down, +z forward. For a command-frame point p, "
        "p_camera = inverse(T_command_camera) @ [p,1]; pixel [u,v,1] is proportional to K @ p_camera[:3]. "
        "A pixel defines a ray; depth requires geometric or multiview reasoning. Wrist transforms change as the arms move.\n"
        + (
            "The say field delivers speech immediately to the person; their messages appear in observations.\n"
            if control.talk
            else ""
        )
        + json.dumps(control.interface_geometry, separators=(",", ":"))
    )
