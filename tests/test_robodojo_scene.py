"""The scene-only scenario type (kitchen/scene_only.py) and RoboDojo's collab_pick_place_x5_mid layout 1 in it.

A RoboDojo collab scene file (not shipped) reproduced a RoboDojo Isaac scene on layout068 (RoboDojo's
table): the objects were RoboDojo's own assets at the poses RoboDojo's layout sampling gives, the
dual-arm rig at RoboDojo's base line and the GR1 at RoboDojo's human stance. Kitchen-free tests check the file, the frame
mapping and the validation; the kitchen tests (skipped without the kitchen compiler, the RoboDojo assets or the arm
sources) build the scene, settle it and drive the layout editor over it.
"""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENE_YAML = ROOT / "configs/kitchens/base_scenes/scene.yaml"
LAYOUT068 = ROOT / "configs/kitchens/table.yaml"
GR1_SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"
RD_ASSETS = ROOT / "third_party/RoboDojo/Assets"
RD_LAYOUT = RD_ASSETS / "Eval_Layout/RoboDojo/arx_x5/0/collab_pick_place_x5_mid_1.json"
PREFIX = "prop_"
LABELS = dict(yogurt="item0", can="item1", peach="item2", tomato="robot_item0", egg="robot_item1", basket="basket1")
TABLE_TOP = 0.95


def _to_world(x_rd: float, y_rd: float) -> np.ndarray:
    """RoboDojo world xy -> GR1/world xy (layout068: the human pelvis (0, 0.70) facing -y is the GR1 at the origin)."""
    return np.array([0.70 - y_rd, x_rd])


def _have_mujoco() -> bool:
    return importlib.util.find_spec("mujoco") is not None


def _have_robodojo_assets() -> bool:
    return (RD_ASSETS / "Object/RoboDojo/Rigid/ov_peach/00000/metadata.json").is_file() and (
        RD_ASSETS / "Object/RoboDojo/Geometry/basket/00005/metadata.json"
    ).is_file()


class SceneFileTests(unittest.TestCase):
    """The scene-only scenario files, their validation and the frame mapping (no MuJoCo scene)."""

    def tearDown(self):
        from cooke.kitchen.scene_layout import use_layout

        use_layout("scene", None)

    def test_layout068_is_robodojo_table_and_rig(self):
        from cooke.kitchen.hri_kitchen import _to_world as kitchen_to_world
        from cooke.kitchen.hri_kitchen import default_robot_pose

        layout = yaml.safe_load(LAYOUT068.read_text())
        metadata = layout.pop("hri")
        (table,) = layout["island"]["worktops"]
        self.assertEqual(table["size"], [1.4, 1.1, 0.95])
        self.assertEqual(table["hollow"], [True, True])
        pose = default_robot_pose(metadata)
        np.testing.assert_allclose(pose[:2], [0.0, 0.70], atol=1e-9)
        np.testing.assert_allclose(kitchen_to_world(pose, table["pos"][:2]), _to_world(0.0, -0.05), atol=1e-9)
        rig = metadata["robot_rig_pose"]
        np.testing.assert_allclose(kitchen_to_world(pose, rig[:2]), [1.15, 0.0], atol=1e-9)
        self.assertEqual(rig[2], TABLE_TOP)
        self.assertFalse(metadata["robot_rig_stand"])
        texture = ROOT / metadata["counter_tops"]["preparation_counter_island"]["texture"]
        self.assertIn("material_0122", str(texture))


if __name__ == "__main__":
    unittest.main()
