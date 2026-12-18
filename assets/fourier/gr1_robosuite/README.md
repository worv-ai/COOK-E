# Fourier GR1 (robosuite model)

Source: https://github.com/ARISE-Initiative/robosuite, `robosuite/models/assets/robots/gr1/` (commit 5ce6643,
2026-07-11), **MIT license** (see `LICENSE` in this folder).

| file | role |
|---|---|
| `meshes/` | unchanged STL meshes |
| `gr1_fixed_base.xml` | **generated** from robosuite's `robot.xml`: freejoint removed, pelvis at z=1.0, position actuators, joint damping. Loaded by Placo for IK. |
| `scene_gr1.xml` | **generated**: floor, light, `<include>` of the robot, `left_target`/`right_target` mocap bodies, `home` keyframe. Loaded by MuJoCo. |

The tool that generated the two files is not part of this release. Because the scene includes the very same file
Placo loads, joint and body names are identical in both models. End-effector bodies: `left_eef`, `right_eef`.
