"""One robot start pose for every task ("unify them following the Sandwich's initial robot default
pose"): the evaluation scenes set no arm joints of their own, so the rig starts at ``robot_spec(robot).home()``
(kitchen_robots ``arm_home``, fingers open), and a compiled scene whose keyframe holds other joints (Canape) is put
there by ``kitchen_dual_arm.set_start_pose`` when the human-robot scene is built (two_human/pair_scene.build)."""

from pathlib import Path

import mujoco
import numpy as np
import yaml

from cooke.robot.kitchen_dual_arm import set_start_pose
from cooke.robot.kitchen_robots import DUAL_ARM_ROBOTS, robot_spec

ROOT = Path(__file__).resolve().parents[1]


def evaluation_scenes() -> dict[str, Path]:
    def spec(name):
        return yaml.safe_load((ROOT / f"configs/tasks/{name}/task.yaml").read_text())

    canape_recipe = yaml.safe_load((ROOT / spec("canape")["task"]["recipe"]).read_text())
    return {
        "sandwich": ROOT / spec("sandwich")["task"]["scene"],
        "fruit-skewer": ROOT / spec("fruit-skewer")["task"]["scene"],
        "canape": ROOT / canape_recipe["layout"],
        "cleanup": ROOT / spec("cleanup")["task"]["scene"],
    }


def test_the_shared_start_pose_is_the_sandwich_start():
    home = robot_spec("yam").home()
    for side in ("left", "right"):
        arm = [home[f"yam_{side}_joint{k}"] for k in range(1, 7)]
        assert arm == [0.0, 0.15, 0.15, 0.0, 0.0, 0.0]
        assert home[f"yam_{side}_joint7"] == home[f"yam_{side}_joint8"] == -0.04695


def test_no_evaluation_scene_sets_its_own_arm_start_joints():
    for task, scene in evaluation_scenes().items():
        robots = (yaml.safe_load(scene.read_text()) or {}).get("robots") or {}
        own = sorted(set(robots) & set(DUAL_ARM_ROBOTS))
        assert not own, f"{task}: {scene.name} sets robots.{own[0]} start joints; every task starts at the shared pose"


def _model(joints) -> mujoco.MjModel:
    body = "".join(
        f'<body name="b_{name}"><joint name="{name}" type="hinge" axis="0 0 1"/>'
        '<geom type="sphere" size="0.01" mass="0.01"/></body>'
        for name in joints
    )
    return mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{body}</worldbody></mujoco>")


def test_set_start_pose_writes_the_shared_pose_and_nothing_else():
    home = robot_spec("yam").home()
    model = _model(["other", *home])
    qpos = np.full(model.nq, 0.7)
    written = set_start_pose(model, qpos)
    assert written == home
    for name, value in home.items():
        assert qpos[model.joint(name).qposadr[0]] == value
    assert qpos[model.joint("other").qposadr[0]] == 0.7


def test_set_start_pose_leaves_a_scene_without_the_rig():
    model = _model(["other", "yam_left_joint1"])
    qpos = np.full(model.nq, 0.7)
    assert set_start_pose(model, qpos) == {}
    assert np.all(qpos == 0.7)
