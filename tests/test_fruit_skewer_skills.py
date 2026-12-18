"""The person's fruit-skewer skills (tasks/fruit_skewer/skills.py): the result checks read the tracked
state honestly (fake scenes), the hand-off offer rule, the grasp frames, and the person body's carry details on the real
scene (plugs never touched by the hand's contact bits, a held item carried as hand-held and restored on release)."""

import math
import unittest
from unittest import mock

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer import transfer_plans


class FakeModel:
    class _B:
        id = 0

    def body(self, name):
        return self._B()


class FakeData:
    def __init__(self):
        self.xpos = np.zeros((1, 3))
        self.time = 0.0


class FakeScene:
    """Just what the checks read."""

    def __init__(self, order=None, pierced=None, boxes=None, touched=(), level=0.0, stick_centre=(0.3, 0.0, 0.15)):
        self.model, self.data = FakeModel(), FakeData()
        self._order = order or {}
        self._pierced = pierced or {}
        self._boxes = boxes or {}
        self._touched = set(touched)
        self._level = level
        self._stick_centre = np.asarray(stick_centre, float)
        self.pieces = {"strawberry_1": "strawberry", "pineapple_3": "pineapple", "grape_red_2": "grape_red"}
        self.skewers = ["skewer_person_1", "skewer_person_2", "skewer_person_3", "skewer_robot_1"]
        self._offers = {}

    def on(self, skewer):
        return list(self._order.get(skewer, []))

    def pierced_by(self, piece):
        return self._pierced.get(piece)

    def box(self, name):
        lo, hi = self._boxes.get(name, ((0, 0, 0), (0.02, 0.02, 0.02)))
        return np.asarray(lo, float), np.asarray(hi, float)

    def centre(self, name):
        lo, hi = self.box(name)
        return (lo + hi) / 2

    def top(self, name):
        return float(self.box(name)[1][2])

    def inside_xy(self, name, container, margin=0.0):
        c = self.centre(name)
        lo, hi = self.box(container)
        return bool(lo[0] - margin < c[0] < hi[0] + margin and lo[1] - margin < c[1] < hi[1] + margin)

    def finger_touch(self, name):
        return name in self._touched

    def robot_touched(self):
        return set(self._touched)

    def level_deg(self, skewer):
        return self._level

    def stick(self, skewer):
        return self._stick_centre, np.array([0.0, -1.0, 0.0]), 0.1, -0.12

    def worktop_z(self):
        return -0.015


class FakeHuman:
    def __init__(self, attached=None):
        self.attached = attached or {}


class AlignmentTargetTests(unittest.TestCase):
    def test_alignment_stops_on_physical_pierce_and_resumes_if_freed(self):
        scene = FakeScene(pierced={"grape": "skewer_3"})
        target = mock.Mock(return_value=np.array([.1, .2, .3]))
        point = fs.alignment_target(scene, "grape", "skewer_3", target)
        with mock.patch.object(motion_settings, "NATURAL_PLAN", True):
            self.assertIsNone(point(None))
            target.assert_not_called()
            scene._pierced.clear()
            np.testing.assert_array_equal(point(None), [.1, .2, .3])
            scene._pierced["grape"] = "skewer_4"
            np.testing.assert_array_equal(point(None), [.1, .2, .3])
        self.assertEqual(target.call_count, 2)

    def test_disabled_natural_planner_keeps_existing_corrections(self):
        scene = FakeScene(pierced={"grape": "skewer_3"})
        target = mock.Mock(return_value="existing target")
        with mock.patch.object(motion_settings, "NATURAL_PLAN", False):
            self.assertEqual(fs.alignment_target(scene, "grape", "skewer_3", target)(None),
                             "existing target")
        target.assert_called_once_with(None)


BOARD_BOX = ((0.255, -0.185, -0.015), (0.505, 0.185, -0.007))
PLATE_BOX = ((0.549, -0.097, -0.019), (0.753, 0.115, 0.0))


class CheckTests(unittest.TestCase):
    def test_skewer_piece_needs_the_pierce_rule_and_the_order(self):
        info = dict(item="pineapple_3", skewer="skewer_person_1", kind="pineapple", before=["strawberry_1"])
        sc = FakeScene(order={"skewer_person_1": ["strawberry_1", "pineapple_3"]}, pierced={"pineapple_3": "skewer_person_1"})
        ok, text = fs.check_skewer_piece(sc, FakeHuman(), info)
        self.assertTrue(ok, text)
        self.assertIn("place 2", text)
        sc = FakeScene(order={"skewer_person_1": ["pineapple_3", "strawberry_1"]}, pierced={"pineapple_3": "skewer_person_1"})
        self.assertFalse(fs.check_skewer_piece(sc, FakeHuman(), info)[0])
        sc = FakeScene(order={"skewer_person_1": ["strawberry_1"]})
        ok, text = fs.check_skewer_piece(sc, FakeHuman(), info)
        self.assertFalse(ok)
        self.assertIn("not on", text)
        sc = FakeScene(order={"skewer_person_1": ["strawberry_1", "pineapple_3"]}, pierced={"pineapple_3": "skewer_person_1"})
        self.assertFalse(fs.check_skewer_piece(sc, FakeHuman({"pineapple_3": ("r", 0, 0)}), info)[0])

    def test_take_off_top_wants_it_off_and_on_the_board(self):
        info = dict(item="pineapple_3", skewer="skewer_person_1", kind="pineapple", before=["strawberry_1", "pineapple_3"])
        on_board = ((0.40, -0.13, -0.007), (0.42, -0.11, 0.013))
        sc = FakeScene(order={"skewer_person_1": ["strawberry_1"]}, boxes={"pineapple_3": on_board, fs.BOARD: BOARD_BOX})
        self.assertTrue(fs.check_take_off_top(sc, FakeHuman(), info)[0])
        on_table = ((0.60, -0.40, -0.015), (0.62, -0.38, 0.005))
        sc = FakeScene(order={"skewer_person_1": ["strawberry_1"]}, boxes={"pineapple_3": on_table, fs.BOARD: BOARD_BOX})
        self.assertFalse(fs.check_take_off_top(sc, FakeHuman(), info)[0])
        sc = FakeScene(
            order={"skewer_person_1": ["strawberry_1", "pineapple_3"]},
            pierced={"pineapple_3": "skewer_person_1"},
            boxes={"pineapple_3": on_board, fs.BOARD: BOARD_BOX},
        )
        self.assertFalse(fs.check_take_off_top(sc, FakeHuman(), info)[0])
        sc = FakeScene(order={"skewer_person_1": []}, boxes={"pineapple_3": on_board, fs.BOARD: BOARD_BOX})
        self.assertFalse(fs.check_take_off_top(sc, FakeHuman(), info)[0])

    def test_serve_needs_every_piece_still_on_and_the_stick_on_the_plate(self):
        info = dict(item="skewer_person_1", before=["strawberry_1", "pineapple_3"])
        order = {"skewer_person_1": ["strawberry_1", "pineapple_3"]}
        sc = FakeScene(order=order, boxes={fs.PLATE: PLATE_BOX}, stick_centre=(0.64, 0.02, 0.01))
        self.assertTrue(fs.check_serve(sc, FakeHuman(), info)[0])
        sc = FakeScene(
            order={"skewer_person_1": ["strawberry_1"]}, boxes={fs.PLATE: PLATE_BOX}, stick_centre=(0.64, 0.02, 0.01)
        )
        ok, text = fs.check_serve(sc, FakeHuman(), info)
        self.assertFalse(ok)
        self.assertIn("lost pineapple", text)
        sc = FakeScene(order=order, boxes={fs.PLATE: PLATE_BOX}, stick_centre=(0.45, 0.02, 0.0))
        self.assertFalse(fs.check_serve(sc, FakeHuman(), info)[0])
        sc = FakeScene(order=order, boxes={fs.PLATE: PLATE_BOX}, stick_centre=(0.64, 0.02, 0.01))
        self.assertFalse(fs.check_serve(sc, FakeHuman({"skewer_person_1": ("l", 0, 0)}), info)[0])

    def test_pick_skewer_wants_it_held_level_in_front(self):
        info = dict(item="skewer_person_1")
        held = FakeHuman({"skewer_person_1": ("l", 0, 0)})
        sc = FakeScene(boxes={"skewer_person_1": ((0.2, -0.1, 0.14), (0.4, 0.2, 0.16))})
        self.assertTrue(fs.check_pick_skewer(sc, held, info)[0])
        sc = FakeScene(boxes={"skewer_person_1": ((0.2, -0.1, 0.14), (0.4, 0.2, 0.16))}, level=30.0)
        self.assertFalse(fs.check_pick_skewer(sc, held, info)[0])
        sc = FakeScene(boxes={"skewer_person_1": ((0.2, -0.1, -0.01), (0.4, 0.2, 0.0))})
        self.assertFalse(fs.check_pick_skewer(sc, held, info)[0])
        self.assertFalse(fs.check_pick_skewer(sc, FakeHuman(), info)[0])

    def test_hand_offs_check_who_holds_it(self):
        sc = FakeScene(touched={"skewer_robot_1"}, boxes={"skewer_robot_1": ((0.6, -0.1, 0.13), (0.7, 0.1, 0.16))})
        info = dict(item="skewer_robot_1", before=[])
        self.assertTrue(fs.check_hand_skewer(sc, FakeHuman(), info)[0])
        self.assertFalse(fs.check_hand_skewer(sc, FakeHuman({"skewer_robot_1": ("l", 0, 0)}), info)[0])
        sc = FakeScene(boxes={"skewer_robot_1": ((0.6, -0.1, -0.01), (0.7, 0.1, 0.0))})
        self.assertFalse(fs.check_hand_skewer(sc, FakeHuman(), info)[0])
        box = ((0.2, -0.1, 0.14), (0.4, 0.2, 0.16))
        held = FakeHuman({"skewer_robot_1": ("l", 0, 0)})
        self.assertTrue(fs.check_take_skewer(FakeScene(boxes={"skewer_robot_1": box}), held, info)[0])
        sc = FakeScene(boxes={"skewer_robot_1": box}, touched={"skewer_robot_1"})
        self.assertFalse(fs.check_take_skewer(sc, held, info)[0])
        p_up = {"melon_1": ((0.66, -0.01, 0.12), (0.68, 0.01, 0.14))}
        self.assertTrue(fs.check_hand_piece(FakeScene(boxes=p_up, touched={"melon_1"}), FakeHuman(),
                                            dict(item="melon_1"))[0])  # fmt: skip
        self.assertFalse(fs.check_hand_piece(FakeScene(boxes=p_up), FakeHuman(), dict(item="melon_1"))[0])
        on_board = {"banana_2": ((0.40, -0.13, -0.007), (0.42, -0.11, 0.013)), fs.BOARD: BOARD_BOX}
        self.assertTrue(fs.check_take_piece(FakeScene(boxes=on_board), FakeHuman(),
                                            dict(item="banana_2", kind="banana"))[0])  # fmt: skip
        self.assertFalse(fs.check_take_piece(FakeScene(boxes=on_board, touched={"banana_2"}), FakeHuman(),
                                             dict(item="banana_2", kind="banana"))[0])  # fmt: skip

    def test_check_adds_knocked_props(self):
        info = dict(item="pineapple_3", skewer="skewer_person_1", kind="pineapple", before=[])
        sc = FakeScene(order={"skewer_person_1": ["pineapple_3"]}, pierced={"pineapple_3": "skewer_person_1"})
        ok, text = fs.check("SkewerPiece_pineapple_1", sc, info, FakeHuman(), dict(knocked=[]))
        self.assertTrue(ok)
        ok, text = fs.check("SkewerPiece_pineapple_1", sc, info, FakeHuman(), dict(knocked=["skewer_person_2"]))
        self.assertFalse(ok)
        self.assertIn("KNOCKED: skewer_person_2", text)


class OfferTests(unittest.TestCase):
    def test_an_offer_needs_the_jaw_still_for_a_while(self):
        old_area, old_still = transfer_plans.in_handover_area, transfer_plans.still
        try:
            transfer_plans.in_handover_area = lambda scene, item: True
            moving = {"v": False}
            transfer_plans.still = lambda scene, item: not moving["v"]
            sc = FakeScene(touched={"skewer_robot_1"})
            h = FakeHuman()
            for k in range(5):
                sc.data.time = 0.1 * k
                fs.update_offers(sc, h)
            self.assertFalse(fs.robot_offers(sc, "skewer_robot_1"))
            for k in range(5, 10):
                sc.data.time = 0.1 * k
                fs.update_offers(sc, h)
            self.assertTrue(fs.robot_offers(sc, "skewer_robot_1"))
            moving["v"] = True
            sc.data.time = 1.0
            fs.update_offers(sc, h)
            self.assertTrue(fs.robot_offers(sc, "skewer_robot_1"))
            sc._touched = set()
            fs.update_offers(sc, h)
            self.assertFalse(fs.robot_offers(sc, "skewer_robot_1"))
            sc._touched, moving["v"] = {"skewer_robot_1"}, False
            h2 = FakeHuman({"skewer_robot_1": ("l", 0, 0)})
            for k in range(12):
                sc.data.time = 2.0 + 0.1 * k
                fs.update_offers(sc, h2)
            self.assertFalse(fs.robot_offers(sc, "skewer_robot_1"))
        finally:
            transfer_plans.in_handover_area, transfer_plans.still = old_area, old_still


class GeometryTests(unittest.TestCase):
    def test_angles_and_segments(self):
        self.assertAlmostEqual(fs.wrap180(100.0), -80.0)
        self.assertAlmostEqual(fs.wrap180(-95.0), 85.0)
        self.assertAlmostEqual(fs.yaw_of([0.0, 1.0, 0.0]), 90.0)
        self.assertAlmostEqual(fs.tilt_between([1.0, 0, 0], [-1.0, 0, 0]), 0.0)
        a, b = np.zeros(3), np.array([1.0, 0, 0])
        self.assertAlmostEqual(fs.segment_distance(np.array([0.5, 0.2, 0]), a, b), 0.2)
        self.assertAlmostEqual(fs.segment_distance(np.array([1.5, 0.0, 0]), a, b), 0.5)
        self.assertEqual(fs.kind_of("grape_red_3"), "grape_red")

    def test_pinch_frame_is_palm_down_with_the_pads_along_the_asked_axis(self):
        from cooke.human.bowl_pinch import IndexPinch
        from cooke.human.scripted_human import gr1_dex_model

        pinch = IndexPinch(gr1_dex_model(), "r")
        closure = pinch.closure_for(0.029)
        for yaw in (-45.0, 0.0, 30.0):
            f = fs.yaw_rotation(yaw) @ [1.0, 0.0, 0.0]
            R = fs.pinch_rotation(pinch, closure, f)
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
            opp = R @ pinch.at(closure)[1]
            self.assertGreater(float(opp @ f), 0.999)
            palm = R @ np.array([-1.0, 0.0, 0.0])
            self.assertLess(float(palm[2]), -0.99)

    def test_turn_and_level_helpers(self):
        R = fs.yaw_rotation(90.0)
        np.testing.assert_allclose(R @ [1.0, 0, 0], [0.0, 1.0, 0.0], atol=1e-12)
        self.assertTrue(fs.natural_pose(0.002, 10.0))
        self.assertFalse(fs.natural_pose(0.002, -12.0))
        self.assertFalse(fs.natural_pose(0.002, 30.0))
        self.assertFalse(fs.natural_pose(0.01, 0.0))
        self.assertFalse(fs.natural_pose(0.002, 20.0, fs.NEAR_LEAN_RANGE))


class PersonBodyTests(unittest.TestCase):
    """The person body on the real scene: loaded once (a few seconds), no skill played."""

    @classmethod
    def setUpClass(cls):
        try:
            from scripts.run.fruit_skewer.skills_world import World
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(f"fruit-skewer scene not available: {exc}")
        cls.w = World(avatar=False)
        cls.w.reset()

    def test_plugs_are_never_marked_by_the_hand(self):
        h = self.w.skills.human
        plugs = {p.plug for p in self.w.rule.pieces}
        for name, geoms in h.item_geoms.items():
            self.assertFalse(plugs & set(int(g) for g in geoms), name)

    def test_cached_grip_geometry_matches_uncached_without_moving_scene(self):
        from cooke.kitchen.props import geom_points
        h, scene = self.w.skills.human, self.w.skills.scene
        item = scene.bowl_pieces("strawberry")[0]
        state = self.w.data.qpos.copy()
        geometry = dict(points=geom_points(scene.model, scene.data, scene.geoms(item)),
                        boxes=fs.neighbour_boxes(scene, item))
        for shift in ((0., 0.), (.006, -.006)):
            plain = fs.choose_pinch(scene, h, "r", item, fs.PAD_ABOVE_M,
                                     yaws=(-45.,), absolute=True, pinch_shift=shift)
            cached = fs.choose_pinch(scene, h, "r", item, fs.PAD_ABOVE_M,
                                      yaws=(-45.,), absolute=True, pinch_shift=shift, _geometry=geometry)
            for a, b in zip(plain, cached):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(self.w.data.qpos, state)

    def test_held_item_is_hand_held_then_restored(self):
        h, m, d = self.w.skills.human, self.w.model, self.w.data
        sub = [int(b) for b in fs.sk.sh._subtree(m, h.body_id["skewer_person_3"])]
        mass0 = [float(m.body_mass[b]) for b in sub]
        with mock.patch.object(h, "validate_attach", lambda *a: None):
            h._attach("l", "skewer_person_3")
        try:
            for b, m0 in zip(sub, mass0):
                self.assertAlmostEqual(float(m.body_mass[b]), m0 * fs.HELD_MASS_SCALE)
                self.assertAlmostEqual(float(d.xfrc_applied[b, 2]), float(m.body_mass[b]) * 9.81, places=6)
        finally:
            h._detach("skewer_person_3")
        for b in sub:
            self.assertEqual(float(np.abs(d.xfrc_applied[b]).max()), 0.0)
        heavy = [float(m.body_mass[b]) for b in sub]
        for _ in range(fs.RELEASE_RAMP_TICKS):
            h._ease_masses()
        for b, m0, mh in zip(sub, mass0, heavy):
            self.assertAlmostEqual(float(m.body_mass[b]), m0)
            self.assertLessEqual(m0, mh)

    def test_skills_refuse_without_their_precondition(self):
        sk = self.w.skills
        self.assertIn("do not hold", sk.start("SkewerPiece_strawberry_1"))
        self.assertIn("do not hold", sk.start("TakeOffTop_1"))
        self.assertIsNotNone(sk.start("ServeSkewer_1"))
        self.assertIn("holds no skewer", sk.start("TakeSkewerFromRobot"))
        self.assertIn("holds no piece", sk.start("TakePieceFromRobot"))
        self.assertIsNone(sk.current)

    def test_free_hand_rests_on_the_worktop_beside_him(self):
        """The free hand rests just inside the worktop's edge beside his hip, off the props and the stick."""
        h, sc = self.w.skills.human, self.w.skills.scene
        top, edge = h.body.table
        edge_x = float(h.frame.world_point(np.array([0.0, edge, top]))[0])
        board_lo, _ = sc.box(fs.BOARD)
        base = self.w.data.xpos[self.w.model.body("base").id]
        for side, sign, skewer in (("l", 1.0, None), ("r", -1.0, "skewer_person_1")):
            p = fs.rest_point(sc, h, side, skewer)
            self.assertLess(edge_x, p[0])
            self.assertLess(p[0], edge_x + 0.06)
            self.assertGreater(sign * (p[1] - base[1]), 0.18)
            self.assertLess(sign * (p[1] - base[1]), 0.33)
            self.assertAlmostEqual(float(p[2]), sc.worktop_z() + fs.REST_ABOVE_M, places=6)
            on_board = board_lo[0] - fs.REST_PROP_CLEAR_M < p[0] and abs(p[1]) < 0.185 + fs.REST_PROP_CLEAR_M
            self.assertFalse(on_board, side)
            if skewer is not None:
                centre, axis, tip_end, back = sc.stick(skewer)
                a, b = centre + axis * back, centre + axis * tip_end
                self.assertGreaterEqual(fs.segment_distance(p[:2], a[:2], b[:2]), fs.REST_STICK_CLEAR_M - 1e-9)

    def test_lift_off_rest_leaves_a_hanging_hand(self):
        h, sc = self.w.skills.human, self.w.skills.scene
        self.assertIsNone(h.body.engaged["r"])
        self.assertIsNone(fs.lift_off_rest(sc, "r", "lift")[0]["steps"][0](h))

    def test_skewer_piece_ends_with_the_free_hand_at_rest(self):
        h, sc = self.w.skills.human, self.w.skills.scene
        with mock.patch.object(h, "validate_attach", lambda *a: None):
            h._attach("l", "skewer_person_1")
        try:
            phases, _ = fs.plan_skewer_piece(sc, h, "strawberry", "skewer_person_1")
        finally:
            h._detach("skewer_person_1")
            for _ in range(fs.RELEASE_RAMP_TICKS):
                h._ease_masses()
        names = [p.get("name", p["kind"]) for p in phases]
        self.assertTrue(names[0].startswith("lift the hand off the table"), names[0])
        back = names.index("hand back beside you")
        self.assertIn("rest the hand on the table", names[back + 1 :])
        self.assertEqual(names[-1], "watch it stay on")

    def test_relax_frames_bring_a_resting_hand_to_hang(self):
        """An engaged empty hand over the worktop goes back past the edge and down to the arm's rest pose; a hand
        that already hangs has nothing to do."""
        from cooke.human.human_retarget import ARM

        h = self.w.skills.human
        body = h.body
        self.assertEqual(h.relax_frames("r"), [])
        saved, pending = body.save(), h.natural.pending
        try:
            top, edge = body.table
            body.solve({"r": np.array([-0.24, edge - 0.04, top + 0.03])})
            body.engaged["r"] = body.pinch("r").copy()
            frames = h.relax_frames("r")
            self.assertGreater(len(frames), 10)
            self.assertIsNone(body.engaged["r"])
            arm = [k for k, name in enumerate(body.names) if name[:2] == "r_" and name[2:] in ARM]
            rest = body.ik.rest[[body.ik._qadr(body.names[k]) for k in arm]]
            np.testing.assert_allclose(frames[-1][arm], rest, atol=1e-6)
            self.assertGreater(float(body.pinch("r")[1]), edge)
        finally:
            body.restore(saved)
            h.natural.pending = pending

    def test_stiffened_arms(self):
        import mujoco

        a = mujoco.mj_name2id(self.w.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "l_elbow_pitch")
        self.assertAlmostEqual(float(self.w.model.actuator_gainprm[a, 0]), 300.0 * 4.0)
        self.assertAlmostEqual(float(self.w.model.actuator_biasprm[a, 2]), -20.0 * math.sqrt(4.0))


if __name__ == "__main__":
    unittest.main()
