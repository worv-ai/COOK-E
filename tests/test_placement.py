"""A held slice must clear its support while rotating, then descend before release."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human import human_skills as sk
from cooke.human import skill_geometry
from cooke.human.adaptive_placement import placement_target, plane_turn


class PlacementTest(unittest.TestCase):
    def test_measured_placement_converges_with_servo_lag_and_ik_bias(self):
        actual = np.zeros(3)
        solved = actual.copy()
        previous = None
        goal = np.array([0.1, -0.2, 0.3])
        bias = np.array([0.002, -0.003, 0.006])
        for _ in range(20):
            command = placement_target(actual, solved, goal - actual, previous)
            self.assertLessEqual(float(np.max(np.abs(command - goal))), 0.006 + 1e-12)
            solved = command - bias
            actual += 0.5 * (solved - actual)
            previous = command
        np.testing.assert_allclose(actual, goal, atol=1e-6)

    def test_carried_stack_uses_loaded_food_support_not_a_bounding_box(self):
        import mujoco
        from cooke.tasks.state_base import StateBase

        kinds = dict(bottom="bread", cheese="cheese", top="bread", knife="tool", hovering="filling")
        bodies = "".join(
            f'<body name="{name}" pos="{1 if name == "hovering" else 0} 0 {0.005 + 0.01 * i}">'
            f'<freejoint/><geom type="box" size=".04 .04 .005" mass=".05"/></body>'
            for i, name in enumerate(kinds)
        )
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep=".002"/><worldbody><geom type="plane" size="2 2 .1"/>'
            + bodies
            + "</worldbody></mujoco>"
        )
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=500)
        floating = model.body("hovering").id
        adr = model.jnt_qposadr[model.body_jntadr[floating]]
        data.qpos[adr : adr + 3] = [0, 0, 0.10]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        engine = object.__new__(StateBase)
        engine.model, engine.data = model, data
        engine.items = [
            dict(
                name=name,
                kind=kind,
                body=model.body(name).id,
                lo=np.array([-0.04, -0.04, -0.005]),
                hi=np.array([0.04, 0.04, 0.005]),
            )
            for name, kind in kinds.items()
        ]
        engine.item_bodies = np.array([it["body"] for it in engine.items])
        engine.item_centres = np.zeros((len(kinds), 3))
        owners = [None] * len(kinds)
        engine._holders = lambda: (owners, None)
        self.assertEqual(engine.supported_items("bottom"), ["bottom", "cheese", "top"])
        owners[1] = ("partner", "left")
        self.assertEqual(engine.supported_items("bottom"), ["bottom"])
        owners[1], owners[2] = None, ("person", "right")
        self.assertEqual(engine.supported_items("bottom"), ["bottom", "cheese"])
        self.assertEqual(engine.supported_items("bottom", grasp="top"), ["bottom", "cheese", "top"])

    @patch.object(skill_geometry, "all_bystanders", return_value={})
    def test_pick_reuses_loose_plate_food_without_taking_assembled_or_owned_food(self, _bystanders):
        boxes = {
            "loose": ([0, 0, 0.01], [0.04, 0.04, 0.015]),
            "used": ([0.1, 0, 0.04], [0.14, 0.04, 0.045]),
            "fresh": ([0.4, 0, 0.10], [0.44, 0.04, 0.105]),
            "cover": ([0, 0, 0.016], [0.04, 0.04, 0.02]),
        }
        active = {"loose", "used", "fresh"}
        scene = SimpleNamespace(
            engine=SimpleNamespace(state=dict(sandwich=dict(stack=["used"]), holders={}, where={})),
            items={n: {} for n in boxes},
            plate="plate",
            breads=lambda: ["bottom"],
            reserved_items=set(),
            in_play=lambda n: n in active,
            inside_xy=lambda n, _: n in ("loose", "used", "bottom"),
            top=lambda _: 0,
            finger_touch=lambda _: False,
            box=lambda n: tuple(np.array(v) for v in boxes[n]),
        )
        scene.centre = lambda n: sum(scene.box(n)) / 2
        names = ["loose", "used", "fresh"]
        with patch.object(skill_geometry, "standing", return_value=False), patch.object(skill_geometry, "stack", return_value=names[:2]):
            self.assertEqual(sk.pick_from(scene, names, SimpleNamespace()), "loose")
        scene.breads = lambda: []
        scene.reserved_items.add("loose")
        self.assertEqual(sk.pick_from(scene, names, SimpleNamespace()), "fresh")
        scene.reserved_items.clear()
        scene.engine.state["holders"]["loose"] = ["robot", "left"]
        self.assertEqual(sk.pick_from(scene, names, SimpleNamespace()), "fresh")
        scene.engine.state["holders"].clear()
        active.add("cover")
        self.assertEqual(sk.pick_from(scene, names, SimpleNamespace()), "fresh")

    def test_pick_prefers_exposed_food_over_a_higher_piece_under_a_bowl(self):
        boxes = {
            "covered": ([0, 0, 0.015], [0.04, 0.04, 0.025]),
            "exposed": ([0.2, 0, 0.005], [0.24, 0.04, 0.015]),
            "bowl": ([0, 0, 0.023], [0.05, 0.05, 0.08]),
        }
        scene = SimpleNamespace(
            engine=SimpleNamespace(state=dict(sandwich=dict(stack=[]), holders={}, where={})),
            items={n: {} for n in ("covered", "exposed")},
            plate="plate",
            breads=lambda: [],
            in_play=lambda n: True,
            inside_xy=lambda n, _: False,
            finger_touch=lambda n: False,
            box=lambda n: tuple(np.array(v) for v in boxes[n]),
            top=lambda n: 0 if n == "plate" else boxes[n][1][2],
        )
        scene.centre = lambda n: sum(scene.box(n)) / 2
        with patch.object(skill_geometry, "all_bystanders", return_value={"bowl": None}):
            self.assertEqual(sk.pick_from(scene, ["covered", "exposed"], SimpleNamespace()), "exposed")
            self.assertEqual(sk.pick_from(scene, ["covered"], SimpleNamespace()), "covered")
            scene.engine.state["holders"]["exposed"] = ["robot", "left"]
            self.assertEqual(sk.pick_from(scene, ["covered", "exposed"], SimpleNamespace()), "covered")

    def test_diagonal_slice_turns_its_plane_not_its_thin_axis(self):
        rotation = Rotation.from_euler("z", -45, degrees=True).as_matrix()
        local_size = np.array([0.12, 0.008, 0.10])
        for away in (False, True):
            axis, angle = plane_turn(rotation, local_size, [0.5, 0.2, 0], away=away)
            self.assertAlmostEqual(float(axis @ rotation[:, 1]), 0.0)
            turned = Rotation.from_rotvec(axis * angle).as_matrix() @ rotation
            self.assertAlmostEqual(abs(turned[2, 1]), 1.0)
            outward = float(np.cross(axis, [0, 0, -1])[:2] @ [0.5, 0.2])
            self.assertEqual(outward >= 0, away)

    def test_wrist_target_survives_changed_centre_grasp_frame(self):
        h = object.__new__(sk.HumanMotionController)
        baseline = [np.eye(3)]
        offset = np.array([0.01, 0.02, 0.03])
        h.body = SimpleNamespace(grasp_frame=lambda side, point: (baseline[0], offset))
        h.queue = [{}]
        h.extra_rot = dict(l=np.eye(3), r=None)
        wanted = Rotation.from_euler("xy", [40, 20], degrees=True).as_matrix()
        h.wrist_rotation = dict(l=wanted, r=None)
        with patch.object(sk.sh.ScriptedPickPlaceHuman, "_start"):
            h._start(0)
        for angle in (0, 45, -70):
            baseline[0] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            actual, actual_offset = h.body.grasp_frame("l", np.ones(3))
            np.testing.assert_allclose(actual, wanted)
            np.testing.assert_array_equal(actual_offset, offset)

    def test_rotation_sweep_then_measured_descent(self):
        relative = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.008, 0.008) for z in (-0.12, -0.02)])
        pinch = np.array([0.3, -0.1, 0.24])
        wrist = [np.eye(3)]
        attachment = Rotation.from_euler("z", -45, degrees=True).as_matrix()
        frame_rotation = Rotation.from_euler("z", 180, degrees=True).as_matrix()
        data = SimpleNamespace(xpos=np.array([pinch]), xmat=np.array([attachment.reshape(-1)]))

        def points():
            return relative @ data.xmat[0].reshape(3, 3).T + pinch

        scene = SimpleNamespace(
            model=None,
            data=data,
            body=lambda _: 0,
            geoms=lambda _: [0],
            box=lambda _: (points().min(0), points().max(0)),
            centre=lambda _: points().mean(0),
        )
        human = SimpleNamespace(
            holding=lambda _: "l",
            measured_pinch=lambda _: pinch.copy(),
            _hand_pose=lambda _: (pinch.copy(), wrist[0]),
            attached=dict(bread=("l", np.zeros(3), attachment)),
            natural=SimpleNamespace(
                reach_dir=lambda side, point: np.array([1.0, 0.0, 0.0]), finger_tilt=lambda side, point: 25.0
            ),
            wrist_rotation=dict(l=None, r=None),
            hand_geoms={"l": [1]},
            body=SimpleNamespace(
                T=np.eye(4), pinch=lambda _: frame_rotation @ pinch, grasp_offset=lambda _: np.zeros(3)
            ),
            frame=SimpleNamespace(
                point=lambda p: frame_rotation @ p,
                world_point=lambda p: frame_rotation.T @ p,
                rotation=lambda R: frame_rotation @ R,
                world_rotation=lambda R: frame_rotation.T @ R,
            ),
            _emit=Mock(),
        )
        with patch(
            "cooke.kitchen.props.geom_points", side_effect=lambda *a: points()
        ):
            phases = sk._lay_slice(scene, "bread", lambda: np.zeros(2), lambda: 0.0)
            over = phases[1]["steps"][0](human)["l"]["z"]
            self.assertEqual(len(phases[2]["steps"]), 1)
            for step in phases[2]["steps"]:
                low = step(human)["l"]["z"]
                wrist[0] = human.frame.world_rotation(human.wrist_rotation["l"])
                data.xmat[0] = (wrist[0] @ attachment).reshape(-1)
            self.assertGreater(over, low)
            self.assertAlmostEqual(abs(data.xmat[0].reshape(3, 3)[2, 1]), 1.0)
            final = phases[2]["steps"][-1](human)["l"]
            for pose in final["poses"]:
                orientation = human.frame.world_rotation(np.array(pose["rotation"]))
                location = human.frame.world_point(np.array([pose[k] for k in ("x", "y", "z")]))
                placed = relative @ attachment.T @ orientation.T + location
                self.assertAlmostEqual(placed[:, 2].min(), 0.03)
                np.testing.assert_allclose((placed.min(0)[:2] + placed.max(0)[:2]) / 2, [0.0, 0.0], atol=1e-12)
            before_centre = human.wrist_rotation["l"].copy()
            centre = phases[3]["steps"][0](human)["l"]
            self.assertAlmostEqual(centre["z"] + (points() - pinch)[:, 2].min(), 0.03)
            self.assertLessEqual(centre["z"], low + 1e-12)
            requested = np.array([centre[k] for k in ("x", "y", "z")])
            fit_error = np.array([0.01, 0.0, 0.0])
            human.body.pinch = lambda _: requested - fit_error
            pinch[:] += [0.025, -0.035, 0.04]
            corrected = phases[4]["steps"][0](human)["l"]
            corrected = np.array([corrected[k] for k in ("x", "y", "z")])
            np.testing.assert_allclose(corrected, requested + fit_error)
            human.body.pinch = lambda _: corrected - fit_error
            pinch[:] += [-0.015, 0.02, -0.03]
            repeated = phases[4]["steps"][0](human)["l"]
            np.testing.assert_allclose([repeated[k] for k in ("x", "y", "z")], corrected)
            np.testing.assert_allclose(human.wrist_rotation["l"], before_centre)
            self.assertEqual(
                [p["name"] for p in phases],
                [
                    "raise the bread above support",
                    "above the destination",
                    "tip the slice down",
                    "centre it over the spot",
                    "refine the placement centre",
                    "let go",
                ],
            )

    def test_recovered_flat_bread_keeps_its_plane_before_carry(self):
        rotation = Rotation.from_euler("xy", [2, 1], degrees=True).as_matrix()
        points = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.004, 0.004)])
        scene = SimpleNamespace(
            model=None,
            data=SimpleNamespace(xpos=np.zeros((1, 3)), xmat=np.array([rotation.ravel()])),
            body=lambda _: 0,
            geoms=lambda _: [0],
            centre=lambda _: np.zeros(3),
        )
        human = SimpleNamespace(
            holding=lambda _: "l",
            _hand_pose=lambda _: (np.zeros(3), rotation),
            measured_pinch=lambda _: np.zeros(3),
            attached={"bread": ("l", np.zeros(3), np.eye(3))},
            wrist_rotation={"l": None},
            body=SimpleNamespace(
                T=np.eye(4), pinch=lambda _: np.array([0.4, 0.1, 0.3]), grasp_offset=lambda _: np.zeros(3)
            ),
            frame=SimpleNamespace(
                point=lambda p: p, world_point=lambda p: p, rotation=lambda r: r, world_rotation=lambda r: r
            ),
            _emit=Mock(),
        )
        with patch(
            "cooke.kitchen.props.geom_points", return_value=points @ rotation.T
        ):
            phases = sk._lay_slice(scene, "bread", lambda: np.zeros(2), lambda: 0.0, level_before_carry=True)
            phases[0]["fn"](human)
            self.assertTrue(phases[1]["until"](human))
            np.testing.assert_allclose(human.wrist_rotation["l"], rotation)
            self.assertEqual(phases[2]["name"], "raise the bread above support")
            self.assertEqual(phases[3]["name"], "above the destination")
            target = phases[1]["steps"][-1](human)["l"]
            self.assertEqual(target, dict(x=0.4, y=0.1, z=0.3))
            self.assertAlmostEqual(abs(human.wrist_rotation["l"][2, 2]), 1.0)
            self.assertLess(human._emit.call_args_list[0].kwargs["total_deg"], 3.0)
            human._hand_pose = lambda _: (np.zeros(3), human.wrist_rotation["l"].copy())
            command = phases[3]["steps"][0](human)["l"]
            self.assertEqual(len(command["poses"]), 8)
            for pose in command["poses"]:
                carried = np.asarray(pose["rotation"])
                self.assertAlmostEqual(abs(carried[2, 2]), 1.0)
                placed = points @ carried.T + np.array([pose[k] for k in ("x", "y", "z")])
                np.testing.assert_allclose((placed.min(0)[:2] + placed.max(0)[:2]) / 2, [0.0, 0.0], atol=1e-12)
                self.assertAlmostEqual(placed[:, 2].min(), 0.03)

    def test_bottle_release_requires_measured_support(self):
        from cooke.human.bowl_skill_motion import bowl_place

        gap = [0.06]
        scene = SimpleNamespace(centre=lambda _: np.zeros(3), box=lambda _: (np.array([0, 0, gap[0]]), np.ones(3)))
        scene.model = scene.data = None
        human = SimpleNamespace(
            release_checks={},
            _emit=Mock(),
            holding=lambda _: "l",
            hand_geoms={"l": [0]},
            model=None,
            data=None,
            frame=SimpleNamespace(world_point=lambda p: p, point=lambda p: p),
            body=SimpleNamespace(pinch=lambda _: np.array([0.0, 0.0, 0.1])),
        )
        phases = bowl_place(scene, "bottle", lambda: np.zeros(3), support_z=lambda: 0.0)
        lower = next(p for p in phases if p.get("name") == "straight down to place")["steps"][0]
        with (
            patch(
                "cooke.human.bowl_skill_motion.measured_pinch",
                return_value=np.array([0.0, 0.0, 0.1]),
            ),
            patch(
                "cooke.kitchen.props.geom_points",
                return_value=np.array([[0.0, 0.0, 0.062]]),
            ),
        ):
            lower(human)
        release = next(p for p in phases if p.get("name") == "release the piece")["steps"][0]
        with patch.object(sk, "grip", return_value=lambda h: "released"):
            with self.assertRaisesRegex(sk.SkillError, "6.0 cm gap"):
                release(human)
            gap[0] = 0.002
            self.assertEqual(release(human), "released")
            gap[0] = 0.06
            self.assertIn("6.0 cm gap", human.release_checks["bottle"]())


if __name__ == "__main__":
    unittest.main()
