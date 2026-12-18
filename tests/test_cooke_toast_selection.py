"""TakeToastOut must select and report a slice at the requested toast level."""

import unittest
from unittest import mock
from types import SimpleNamespace
import numpy as np
from cooke.human import human_skills as sk
from cooke.human import skill_geometry


class ToastSelectionTests(unittest.TestCase):
    def test_take_toast_out_selects_cooked_slice_not_first_slice(self):
        scene = SimpleNamespace(
            data=None,
            plate="plate",
            toaster="toaster",
            top=lambda n: 1.0,
            breads=lambda: ["plain", "light", "dark"],
            required_toast_level=lambda: 1,
            toast_level=lambda n: {"plain": 0, "light": 1, "dark": 3}[n],
        )
        human = SimpleNamespace(grab_points={})
        with (
            mock.patch.object(skill_geometry, "person_half", return_value="a"),
            mock.patch.object(skill_geometry, "in_toaster", return_value=True),
            mock.patch.object(skill_geometry, "toasting", return_value=False),
            mock.patch.object(skill_geometry, "bottom_bread", return_value=None),
        ):
            _, info = sk.plan("TakeToastOut", scene, human)
            self.assertEqual(info["item"], "light")
            scene.breads = lambda: ["plain", "dark"]
            with self.assertRaisesRegex(sk.SkillError, "requested toast level"):
                sk.plan("TakeToastOut", scene, human)

    def test_take_toast_out_plain_on_plate_is_not_success(self):
        scene = SimpleNamespace(
            inside_xy=lambda *a, **kw: True,
            settled_on=lambda *a: True,
            box=lambda n: (np.array([0, 0, 0.01 if n == "slice" else 0]), np.array([0.1, 0.1, 0.02])),
            required_toast_level=lambda: 1,
            toast_level=lambda n: 0,
        )
        human = SimpleNamespace(attached={})
        with mock.patch.object(skill_geometry, "standing", return_value=False):
            self.assertFalse(sk.check("TakeToastOut", scene, dict(item="slice", on="plate"), human, {})[0])
            scene.toast_level = lambda n: 1
            self.assertTrue(sk.check("TakeToastOut", scene, dict(item="slice", on="plate"), human, {})[0])

    def test_scene_reads_live_engine_toast_state(self):
        engine = SimpleNamespace(
            items=[dict(name="slice", kind="bread", ingredient="bread")],
            profile={"toast": "light"},
            _toast_level=mock.Mock(return_value=1),
        )
        scene = sk.SkillScene.from_engine(None, None, engine)
        self.assertEqual(scene.toast_level("slice"), 1)
        engine._toast_level.assert_called_once_with(0)
        self.assertEqual(scene.required_toast_level(), 1)
        engine.profile = {"toast": "none"}
        self.assertIsNone(scene.required_toast_level())
        with self.assertRaisesRegex(sk.SkillError, "toast state unavailable"):
            sk.SkillScene(None, None, {}).toast_level("slice")


if __name__ == "__main__":
    unittest.main()
