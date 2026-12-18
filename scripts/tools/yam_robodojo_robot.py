"""Register the I2RT YAM arm with RoboDojo's robot manager at runtime (no RoboDojo file is edited).

RoboDojo looks robots up in two module-level registries of env/robot_manager/robot_manager.py and imports
``env.robot_manager.robot_config.<name>`` for the Isaac articulation config. ``register()`` adds ``yam`` to both
registries (robot class: RoboDojo's generic X5 class, which reads Assets/Robots/yam/robot_config.yml) and puts this
module's ``get_robot_config`` into ``sys.modules`` under that import name. Call it after Isaac's AppLauncher started.

Drive gains, effort and velocity limits are the ARX X5's (env/robot_manager/robot_config/x5.py) so both arms are
driven the same way; self-collision is off in PhysX (the YAM's link convex hulls overlap at the folded home pose),
cuRobo still checks self-collision when planning.
"""

import sys
import types

START_Q = [0.0, 0.15, 0.15, 0.0, 0.0, 0.0]
FINGER_OPEN = -0.04695


def get_robot_config():
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg
    import isaaclab.sim as sim_utils

    from env.global_configs import ROBOTS_PATH

    joint_pos = {f"joint{i + 1}": v for i, v in enumerate(START_Q)}
    joint_pos.update(joint7=FINGER_OPEN, joint8=FINGER_OPEN)
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ROBOTS_PATH}/yam/yam.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=joint_pos, pos=(0.25, -0.25, 0.0), rot=(0.707, 0, 0, 0.707)
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                effort_limit_sim=100.0,
                velocity_limit_sim=5.0,
                stiffness=4400.0,
                damping=40.0,
                armature=0.01,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["joint7", "joint8"], effort_limit_sim=100.0, stiffness=2300, damping=100
            ),
        },
    )


def register():
    import env.robot_manager.robot_manager as rm

    rm.ROBOT_CLASS_REGISTRY.setdefault("yam", {"module": "x5", "classes": ("X5",)})
    rm.ROBOT_CONFIG_REGISTRY.setdefault("yam", "yam")
    mod = types.ModuleType("env.robot_manager.robot_config.yam")
    mod.get_robot_config = get_robot_config
    sys.modules["env.robot_manager.robot_config.yam"] = mod
