# third_party

Upstream code and models this benchmark uses, committed here at the commits in [`VENDORED.json`](VENDORED.json). Each
folder keeps its own licence file. `NOTICE` in the repository root lists every third-party part.

| Folder | Upstream | Licence | Used for |
|---|---|---|---|
| `robocasa/` | [robocasa/robocasa](https://github.com/robocasa/robocasa) | code MIT; assets (`robocasa/models/assets/`) CC BY 4.0 | the kitchen fixture compiler and the kitchen fixtures every task scene uses (run in `.venv-kitchen`, see `scripts/tools/setup_kitchen.sh`) |
| `RoboDojo/env/`, `RoboDojo/env_cfg/`, `RoboDojo/Assets/Material/` | [RoboDojo-Benchmark/RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) | **RoboDojo Non-Commercial Research License** (non-commercial research, education and evaluation only) | the camera template and robot configuration code, and one table texture |
| `RoboDojo/Assets/Robots/yam/` | built from [i2rt-robotics/i2rt](https://github.com/i2rt-robotics/i2rt) `yam/v1` (commit in `VENDORED.json`) | MIT (I2RT Robotics; `LICENSE.i2rt` in that folder) | the robot: two I2RT YAM arms with the linear_4310 gripper |

`scripts/tools/setup_kitchen.sh` installs the kitchen compiler environment (`requirements/kitchen.txt`, which also fetches
robosuite) and, only for the optional Panda robot, a sparse copy of MuJoCo Menagerie.

**Non-commercial parts.** The RoboDojo code and texture above and the models from the RoboDojo dataset
(`assets/robodojo_objects/`: the bread shelf; `assets/custom_objects/bread/` and `assets/custom_objects/toaster/`: bread
and toasters adapted for COOK-E, each meta.json `adapted_from` names its dataset item) are under RoboDojo's own
non-commercial research licence, not under this repository's MIT licence.
