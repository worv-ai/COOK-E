"""Isolated cuRobo 2 planner worker; inputs/outputs are JSON files, no simulator dependency."""

import argparse
import json
from pathlib import Path
import sys


def plan(request: dict) -> dict:
    sys.path.insert(0, request["source"])
    import torch
    import curobo
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.types import JointState, GoalToolPose
    from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria

    if not torch.cuda.is_available():
        raise RuntimeError("cuRobo needs a CUDA-compatible PyTorch environment; set --curobo-python")
    config = MotionPlannerCfg.create(robot="franka.yml", scene_model=request["scene"], interpolation_dt=0.02)
    planner = MotionPlanner(config)
    trajectories = {}
    q = torch.tensor([request["q"]], device="cuda", dtype=torch.float32)
    for name, pose in request["goals"].items():
        if name == "grasp":
            planner.scene_collision_checker.enable_obstacle("handover_object", enable=False)
        current = JointState.from_position(q, joint_names=planner.joint_names)
        if name in ("grasp", "lift"):
            criteria = ToolPoseCriteria.linear_motion(
                axis="z", non_terminal_scale=1.0, project_distance_to_goal=name == "grasp"
            )
        elif name == "present":
            criteria = ToolPoseCriteria(non_terminal_pose_axes_weight_factor=[0, 0, 0, 1, 1, 1])
        else:
            criteria = ToolPoseCriteria()
        planner.update_tool_pose_criteria({k: criteria for k in planner.tool_frames})
        if name == "present":
            dx, dy, dz = request["object_size"]
            radius = ((dx / 2) ** 2 + (dy / 2) ** 2 + (dz / 8) ** 2) ** 0.5
            spheres = torch.tensor(
                [[request["object_hand_offset"][0] + dz * t, 0, 0.10, radius] for t in (-0.375, -0.125, 0.125, 0.375)],
                device="cuda",
                dtype=torch.float32,
            )
            planner.attachment_manager.update(spheres, current)
        goal = GoalToolPose(
            tool_frames=planner.tool_frames,
            position=torch.tensor(pose[:3], device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1, 3),
            quaternion=torch.tensor(pose[3:], device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1, 4),
        )
        result = planner.plan_pose(goal, current, max_attempts=5)
        if result is None or not result.success.any():
            raise RuntimeError(f"cuRobo could not find a collision-free {name} trajectory")
        trajectory = result.get_interpolated_plan().reorder(planner.joint_names).position.reshape(-1, 7)
        trajectories[name] = trajectory.cpu().tolist()
        q = trajectory[-1:].clone()
        print(f"Planned {name}: {len(trajectory)} waypoints", flush=True)
    return dict(trajectories=trajectories, dt=0.02, joint_names=planner.joint_names, source=curobo.__file__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    try:
        response = plan(json.loads(args.request.read_text()))
    except Exception as exc:
        import traceback

        traceback.print_exc()
        response = {"error": str(exc)}
    args.response.write_text(json.dumps(response))


if __name__ == "__main__":
    main()
