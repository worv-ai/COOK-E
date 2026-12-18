import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human.adaptive_placement import segment_hits_box, plane_correction
from cooke.human.human_skills import stack_top
from unittest.mock import patch


class AdaptivePlacementTest(unittest.TestCase):
    def test_swept_route(self):
        self.assertTrue(segment_hits_box([0, 0], [1, 1], [0.4, 0.4], [0.6, 0.6]))
        self.assertFalse(segment_hits_box([0, 0], [1, 0], [0.4, 0.4], [0.6, 0.6]))
        self.assertTrue(segment_hits_box([0.5, 0.5], [0.5, 0.5], [0.4, 0.4], [0.6, 0.6]))
        self.assertFalse(segment_hits_box([0, 0], [0, 0], [0.4, 0.4], [0.6, 0.6]))

    def test_flatten_uses_actual_orientation(self):
        for deg in [0, 35, 85, 130, 180]:
            R = Rotation.from_euler("x", deg, degrees=True).as_matrix()
            axis, angle = plane_correction(R, [0.12, 0.11, 0.02])
            corrected = Rotation.from_rotvec(axis * angle).as_matrix() @ R
            self.assertAlmostEqual(abs(corrected[2, 2]), 1.0, places=7)

    def test_held_bread_is_not_its_own_support(self):
        heights = {"base": 0.02, "cheese": 0.03, "held_top": 0.25, "bottle": 0.3}
        scene = SimpleNamespace(
            engine=SimpleNamespace(
                state={"holders": {"held_top": ["person", "r"]}},
                supported_items=lambda bread: ["base", "cheese", "held_top"],
            ),
            items={"cheese": {"kind": "cheese"}, "held_top": {"kind": "bread"}, "bottle": {"kind": "sauce"}},
            top=lambda n: heights[n],
        )
        self.assertEqual(stack_top(scene, "base"), 0.03)

    def test_a_reach_profile_carries_the_piece_as_picked(self):
        from unittest.mock import Mock
        from cooke.human.bowl_skill_motion import bowl_place

        rotation = Rotation.from_euler("x", 60, degrees=True).as_matrix()
        centre = np.array([0.0, 0.0, 0.1])
        vertices = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.02, 0.02) for z in (-0.003, 0.003)])
        scene = SimpleNamespace(
            model=None,
            data=SimpleNamespace(xmat=np.array([rotation.ravel()]), xpos=np.array([centre])),
            body=lambda item: 0,
            geoms=lambda item: [0],
            centre=lambda item: centre,
        )
        for profile, levelled in ((None, True), (SimpleNamespace(), False)):
            h = SimpleNamespace(
                holding=Mock(return_value="l"),
                _hand_pose=lambda side: (np.zeros(3), np.eye(3)),
                measured_pinch=lambda side: centre + [0, 0, 0.05],
                attached={"piece": ("l", np.zeros(3), rotation)},
                frame=SimpleNamespace(rotation=lambda r: r, point=lambda p: p),
                wrist_rotation={"l": None},
                release_checks={},
                reach_profile=profile,
            )
            phases = {p["name"]: p for p in bowl_place(scene, "piece", lambda: centre) if "name" in p}
            with patch(
                "cooke.kitchen.props.geom_points",
                return_value=vertices @ rotation.T + centre,
            ):
                phases["carry above the destination"]["steps"][0](h)
            self.assertEqual(h.wrist_rotation["l"] is not None, levelled)

    def test_bowl_release_reads_live_pose_after_planned_open(self):
        from unittest.mock import Mock
        from cooke.human.bowl_skill_motion import bowl_place
        from cooke.human.human_skills import SkillError

        rotation = Rotation.from_euler("x", 60, degrees=True).as_matrix()
        centre = np.array([0.0, 0.0, 0.1])
        vertices = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.02, 0.02) for z in (-0.003, 0.003)])
        scene = SimpleNamespace(
            model=None,
            data=SimpleNamespace(xmat=np.array([rotation.ravel()]), xpos=np.array([centre])),
            body=lambda item: 0,
            geoms=lambda item: [0],
            centre=lambda item: centre,
        )
        h = SimpleNamespace(
            holding=Mock(return_value="l"),
            _hand_pose=lambda side: (np.zeros(3), np.eye(3)),
            measured_pinch=lambda side: centre + [0, 0, 0.05],
            attached={"piece": ("l", np.zeros(3), rotation)},
            frame=SimpleNamespace(rotation=lambda r: r, point=lambda p: p),
            wrist_rotation={"l": None},
            release_checks={},
        )
        phases = {p["name"]: p for p in bowl_place(scene, "piece", lambda: centre) if "name" in p}
        with patch(
            "cooke.kitchen.props.geom_points",
            return_value=vertices @ rotation.T + centre,
        ):
            phases["carry above the destination"]["steps"][0](h)
        self.assertAlmostEqual(abs((h.wrist_rotation["l"] @ rotation)[2, 2]), 1.0)
        with self.assertRaisesRegex(SkillError, "placement plane"):
            phases["release the piece"]["steps"][0](h)
        scene.data.xmat[0] = np.eye(3).ravel()
        phases["release the piece"]["steps"][0](h)
        h.holding.side_effect = AssertionError("planned hand is already empty")
        self.assertIsNone(h.release_checks["piece"]())
