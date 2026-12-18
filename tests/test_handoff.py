"""Hand-off and top-item removal regressions in small local physics scenes."""

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from cooke.human import human_skills as sk


class SkillSceneTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="base"/>
          <body name="prop_plate" pos=".65 0 0"><geom type="box" size=".10 .10 .005"/></body>
          <body name="prop_cutting_board" pos=".38 0 0"><geom type="box" size=".14 .10 .01"/></body>
          <body name="prop_bread_1" pos=".65 0 .015"><freejoint/><geom type="box" size=".05 .04 .01"/></body>
          <body name="prop_swiss_1" pos=".65 0 .028"><freejoint/><geom type="box" size=".035 .03 .003"/></body>
          <body name="prop_red_bottle_1" pos=".8 .3 .06"><freejoint/><geom type="box" size=".02 .02 .06"/></body>
          </worldbody></mujoco>""")
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        specs = dict(
            bread_1=dict(kind="bread", ingredient="bread_white", colour="white"),
            swiss_1=dict(kind="cheese", ingredient="swiss"),
            red_bottle_1=dict(kind="sauce", ingredient="ketchup"),
        )
        engine = SimpleNamespace()
        engine.model, engine.data = self.model, self.data
        engine.items = []
        engine.geom_item = np.full(self.model.ngeom, -1)
        for i, (name, spec) in enumerate(specs.items()):
            b = self.model.body(sk.PREFIX + name).id
            g = self.model.body_geomadr[b]
            size = self.model.geom_size[g]
            engine.items.append(dict(spec, name=name, body=b, lo=-size, hi=size))
            engine.geom_item[g] = i
        engine.item_bodies = np.array([it["body"] for it in engine.items])
        engine.item_centres = np.zeros((3, 3))
        engine._plate_arrival = {0: 0.0, 1: 1.0}
        engine.state = dict(where=dict(bread_1="serving_plate", swiss_1="serving_plate", red_bottle_1="table"))
        self.scene = sk.SkillScene.from_engine(self.model, self.data, engine)
        self.held = set()
        self.scene.finger_touch = lambda n: n in self.held
        self.human = SimpleNamespace(grab_points={}, attached={})

    def move(self, item, xyz, quat=(1, 0, 0, 0)):
        b = self.scene.body(item)
        j = self.model.body_jntadr[b]
        q = self.model.jnt_qposadr[j]
        self.data.qpos[q : q + 7] = [*xyz, *quat]
        mujoco.mj_forward(self.model, self.data)

    def dwell(self, seconds=0.9):
        start = self.data.time
        for dt in np.arange(0, seconds + 0.001, 0.01):
            self.data.time = start + dt
            sk.update_offers(self.scene)

    def test_robot_carry_and_pour_are_not_offers(self):
        item = "red_bottle_1"
        self.held.add(item)
        self.move(item, [0.65, 0, 0.24])
        self.dwell()
        self.assertFalse(sk.robot_offers(self.scene, item))
        with self.assertRaisesRegex(sk.SkillError, "holds nothing out"):
            sk.plan("TakeFromRobot", self.scene, self.human)
        self.move(item, [0.58, 0.10, 0.24], [0, 1, 0, 0])
        self.dwell()
        self.assertFalse(sk.robot_offers(self.scene, item))

    def test_deliberate_hold_out_then_withdrawal(self):
        item = "swiss_1"
        self.held.add(item)
        self.move(item, [0.58, 0.10, 0.20])
        self.dwell(0.5)
        self.assertFalse(sk.robot_offers(self.scene, item))
        self.dwell(0.4)
        self.assertTrue(sk.robot_offers(self.scene, item))
        phases, info = sk.plan("TakeFromRobot", self.scene, self.human)
        self.assertEqual(info["item"], item)
        self.move(item, [0.70, 0.10, 0.20])
        with self.assertRaisesRegex(sk.SkillError, "no longer holding"):
            next(p for p in phases if p.get("steps"))["steps"][-1](self.human)

    def test_motion_or_missing_ticks_reset_offer(self):
        item = "swiss_1"
        self.held.add(item)
        self.move(item, [0.58, 0.10, 0.20])
        self.dwell()
        j = self.model.body_jntadr[self.scene.body(item)]
        self.data.qvel[self.model.jnt_dofadr[j]] = 0.1
        mujoco.mj_forward(self.model, self.data)
        sk.update_offers(self.scene)
        self.assertFalse(sk.robot_offers(self.scene, item))
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.dwell()
        self.data.time += 0.2
        sk.update_offers(self.scene)
        self.assertFalse(sk.robot_offers(self.scene, item))

    def test_only_named_top_item_can_be_removed(self):
        self.assertEqual(sk.top_plate_item(self.scene), "swiss_1")
        with self.assertRaisesRegex(sk.SkillError, "not the top item"):
            sk.plan("TakeOff_bread_1", self.scene, self.human)
        phases, info = sk.plan("TakeOff_swiss_1", self.scene, self.human)
        self.assertEqual(info, dict(item="swiss_1", on="cutting_board", recovery=True, recovery_events=[]))
        self.assertTrue(any("lift straight off" in p.get("name", "") for p in phases))
        self.scene.engine.state["where"]["swiss_1"] = "table"
        self.move("swiss_1", [0.8, -0.2, 0.03])
        self.assertEqual(sk.top_plate_item(self.scene), "bread_1")
        sk.plan("TakeOff_bread_1", self.scene, self.human)

    def test_removed_hand_to_robot_has_no_motion_entry(self):
        with self.assertRaisesRegex(sk.SkillError, "no registered motion"):
            sk.plan("HandToRobot_swiss", self.scene, self.human, arg="swiss_1")

    def test_robot_held_or_obstructed_top_is_not_offered(self):
        self.held.add("swiss_1")
        self.assertIsNone(sk.top_plate_item(self.scene))
        self.held.clear()
        self.move("red_bottle_1", [0.65, 0, 0.092])
        self.assertIsNone(sk.top_plate_item(self.scene))

    def test_catalogue_and_feasible_list_name_only_the_top_removal(self):
        skills = sk.HumanTaskExecutor.__new__(sk.HumanTaskExecutor)
        skills.scene, skills.human = self.scene, SimpleNamespace(grab_points={}, group={})
        skills.tasks = {k: v for k, v in sk.catalogue(self.scene).items() if k.startswith("TakeOff_")}
        self.assertEqual(set(skills.tasks), {"TakeOff_bread_1", "TakeOff_swiss_1"})
        self.assertIn("cutting board", skills.tasks["TakeOff_swiss_1"])
        self.assertEqual([k for k, why in skills.available().items() if not why], ["TakeOff_swiss_1"])

    def test_takeoff_uses_either_arm_by_placement_and_rechecks_before_pinch(self):
        for selected in ("l", "r"):
            h = SimpleNamespace(natural=SimpleNamespace(side_for=lambda *args: selected), objects_h=lambda: {})
            phases = sk.take_off_pick(self.scene, "swiss_1", {})
            self.assertEqual(phases[0]["side"](h), selected)
            self.assertLessEqual(phases[0]["max_step"], 0.20)
        close = next(p for p in phases if p.get("name") == "pinch only the top item")["steps"][0]
        self.held.add("swiss_1")
        with self.assertRaisesRegex(sk.SkillError, "no longer the top"):
            close(h)


class PregraspBindingTests(unittest.TestCase):
    def human(self, allowed):
        human = sk.HumanMotionController.__new__(sk.HumanMotionController)
        human.items = ["adjacent", "selected"]
        human.allowed = allowed
        human.target = np.zeros(1)
        human.natural = None
        human.released, human.attached = [], {}
        human.body = SimpleNamespace(
            held={"l": None, "r": None},
            engaged={"l": None, "r": np.array([0.0, 0.0, 0.1])},
            pinch=lambda side: np.array([0.0, 0.0, 0.2]),
        )
        human.objects_h = lambda: {"adjacent": np.zeros(3), "selected": np.array([0.02, 0.0, 0.0])}
        human.disabled = []
        human._disable_contacts = lambda side, item: human.disabled.append((side, item))
        return human

    def test_unbound_motion_accepts_none_without_crashing(self):
        human = self.human(None)
        human._play(0.0, [np.zeros(1)], [], "moving")
        self.assertEqual(human.disabled, [("r", "adjacent")])

    def test_bound_and_empty_targets_never_shield_other_food(self):
        for allowed, expected in [(["selected"], [("r", "selected")]), ([], [])]:
            with self.subTest(allowed=allowed):
                human = self.human(allowed)
                human._play(0.0, [np.zeros(1)], [], "moving")
                self.assertEqual(human.disabled, expected)
        human = self.human([])
        human.body.pinch = lambda side: np.zeros(3)
        self.assertIsNone(human._nearest("r", human.objects_h()))


if __name__ == "__main__":
    unittest.main()
