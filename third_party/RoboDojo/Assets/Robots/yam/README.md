# I2RT YAM for RoboDojo (built, not upstream)

Built by `scripts/tools/yam_build_assets.py` (repo root) from I2RT's official model `third_party/i2rt/i2rt/robot_models/arm/yam/v1/yam.urdf` (MIT, I2RT Robotics; commit in `third_party/VENDORED.json`): the standard YAM arm with the linear_4310 gripper. `yam.usd` is made from `yam_robodojo.urdf` with the Isaac Lab URDF importer during asset preparation. This release supplies the resulting USD.

Changes against the official URDF are listed in the URDF header and in the builder's docstring: added collisions (link meshes, finger pad boxes), the `yam_ee` link (x = approach, y = finger travel), the D405 `camera` link (pose from I2RT's yam_station_linear_4310_d405), effort/velocity placeholders replaced. Joint position limits are I2RT's. `build_report.json`: finger boxes, TCP, start pose, sphere-fit quality.
