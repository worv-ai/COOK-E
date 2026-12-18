"""Real MuJoCo contacts and dynamics for placement and final-state scoring."""

from types import SimpleNamespace
import unittest
import mujoco
from cooke.human import human_skills as sk
from cooke.tasks.state_base import StateBase, load_script


class WorktopSupportTests(unittest.TestCase):

    def test_worktop_support_includes_released_bottles_but_not_floor_or_held_props(self):
        from cooke.tasks.sandwich.state import StateEngine

        model = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".002"/>
          <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
            <geom name="worktop" type="box" pos="0 0 .475" size=".3 .3 .025"/>
            <body name="prop_plate" pos="0 0 .51"><freejoint/>
              <geom type="box" size=".1 .1 .01" mass="1"/></body>
            <body name="prop_bottle" pos=".2 0 .54"><freejoint/>
              <geom type="box" size=".02 .02 .04" mass=".1"/></body>
            <body name="prop_fallen" pos=".65 0 .04"><freejoint/>
              <geom type="box" size=".02 .02 .04" mass=".1"/></body>
          </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        engine = StateEngine(
            model,
            data,
            objects=dict(
                plate=dict(asset="plate/plate_1"),
                bottle=dict(asset="ketchup/bottle"),
                fallen=dict(asset="ketchup/bottle"),
            ),
        )
        for _ in range(500):
            mujoco.mj_step(model, data)
            engine.observe()
        surface = engine.work_surface["name"]
        self.assertIn(surface, engine.state["settled_supports"]["bottle"])
        self.assertNotIn("fallen", engine.state["settled_supports"])
        engine.set_carrier(lambda: {"bottle": ("person", "right")}, actors=("person",))
        engine.observe()
        self.assertNotIn("bottle", engine.state["settled_supports"])


class PhysicalSuccessTests(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string("""<mujoco>
        <option timestep="0.001"><flag multiccd="enable"/></option><default><geom solref="0.005 1" solimp="0.99 0.99 0.001"/></default>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="lh_index_distal" mocap="true" pos="2 2 2"><geom type="sphere" size=".008"/></body>
          <body name="lh_middle_distal" mocap="true" pos="2 2 3"><geom type="sphere" size=".008"/></body>
          <site name="prop_final_serving_area_region" pos="0 0 .05" size=".15 .15 .15" type="box"/>
          <body name="prop_plate" pos="0 0 .01"><freejoint/><geom type="box" size=".12 .12 .01" mass="1"/></body>
          <body name="prop_bottom" pos="0 0 .027"><freejoint/><geom type="box" size=".05 .05 .005" mass=".05"/></body>
          <body name="prop_top" pos="0 0 .10"><freejoint/><geom type="box" size=".05 .05 .005" mass=".05"/></body>
          <body name="prop_pickle" pos=".4 0 .02"><freejoint/><geom type="cylinder" size=".01 .0024" mass=".006"/></body>
        </worldbody></mujoco>""")
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        script = load_script()
        script["profile"] = dict(bread="brown", toast="none", cheese="none", sauces=[], fillings={}, must_not=[])
        objects = dict(
            plate=dict(asset="plate/plate_1"),
            bottom=dict(asset="custom/bread/brown_plain"),
            top=dict(asset="custom/bread/brown_plain"),
            pickle=dict(asset="custom/pickle/chip"),
        )
        self.e = StateBase(self.m, self.d, script=script, objects=objects)
        self.s = sk.SkillScene.from_engine(self.m, self.d, self.e)
        self.h = SimpleNamespace(attached={})

    def step(self, seconds):
        for _ in range(round(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            self.e.observe()
        mujoco.mj_forward(self.m, self.d)

    def move(self, name, xyz):
        b = self.s.body(name)
        j = self.m.body_jntadr[b]
        q = self.m.jnt_qposadr[j]
        v = self.m.jnt_dofadr[j]
        self.d.qpos[q : q + 3] = xyz
        self.d.qvel[v : v + 6] = 0
        mujoco.mj_forward(self.m, self.d)
        self.e.observe()

    def test_airborne_lid_is_not_placement_or_closed_sandwich(self):
        self.step(0.01)
        outcome = sk.check("CloseSandwich_brown", self.s, dict(item="top", on="bottom"), self.h, {})
        self.assertFalse(outcome.satisfied)
        self.assertIn(("sandwich_bread", "top", "top"), outcome.missing)
        self.assertNotIn(("wanted_toast", "top"), outcome.missing)
        self.assertFalse(self.e.state["sandwich"]["closed"])

    def test_settled_lid_is_accepted(self):
        self.step(1)
        self.assertTrue(sk.check("CloseSandwich_brown", self.s, dict(item="top", on="bottom"), self.h, {}).satisfied)
        self.assertTrue(self.e.state["sandwich"]["closed"])

    def test_filling_above_bread_fails_then_settled_filling_passes(self):
        self.e.profile["fillings"] = {"pickle": 1}
        self.move("top", [0.4, 0.3, 0.02])
        self.step(0.6)
        self.move("pickle", [0, 0, 0.06])
        self.assertFalse(
            sk.check("PlaceFilling_pickle", self.s, dict(item="pickle", on="bottom"), self.h, {}).satisfied
        )
        self.step(0.8)
        self.assertTrue(sk.check("PlaceFilling_pickle", self.s, dict(item="pickle", on="bottom"), self.h, {}).satisfied)
        self.assertEqual(self.e.state["sandwich"]["inside"].get("pickle"), 1)

    def test_deep_penetration_is_not_success(self):
        self.e.profile["fillings"] = {"pickle": 1}
        self.move("top", [0.4, 0.3, 0.02])
        self.step(0.6)
        self.move("pickle", self.s.centre("bottom"))
        self.assertFalse(
            sk.check("PlaceFilling_pickle", self.s, dict(item="pickle", on="bottom"), self.h, {}).satisfied
        )
        self.assertFalse(self.e.state["sandwich"]["inside"].get("pickle"))

    def test_filling_beside_bread_not_in_stack(self):
        self.e.profile["fillings"] = {"pickle": 1}
        self.move("top", [0.4, 0.3, 0.02])
        self.step(0.6)
        self.move("pickle", [0.09, 0, 0.027])
        self.step(0.8)
        self.assertFalse(
            sk.check("PlaceFilling_pickle", self.s, dict(item="pickle", on="bottom"), self.h, {}).satisfied
        )
        self.assertFalse(self.e.state["sandwich"]["inside"].get("pickle"))

    def test_top_bread_must_cover_the_fillings(self):
        self.e.profile["fillings"] = {"pickle": 1}
        self.move("top", [0.04, 0, 0.10])
        self.move("pickle", [-0.035, 0, 0.04])
        self.step(1)
        self.e.robot_done("done")
        self.step(0.6)
        self.assertTrue(self.e.state["sandwich"]["assembly_settled"])
        self.assertEqual(self.e.state["sandwich"]["inside"].get("pickle"), 1)
        self.assertFalse(self.e.state["sandwich"]["closed"])
        self.assertFalse(self.e.score(final=True)["success"])
        self.move("top", [0, 0, 0.10])
        self.step(1)
        self.e.robot_done("covered now")
        self.step(0.6)
        self.assertTrue(self.e.state["sandwich"]["closed"])
        self.assertTrue(self.e.score(final=True)["success"])

    def test_serving_history_does_not_override_current_location(self):
        self.step(1)
        self.e.robot_done("done")
        self.step(0.6)
        self.assertTrue(self.e.score(final=True)["success"])
        first = self.e.step_done["served"]
        for n in ("plate", "bottom", "top"):
            self.move(n, self.s.centre(n) + [0.4, 0, 0])
        self.step(0.6)
        self.assertEqual(self.e.step_done["served"], first)
        self.assertFalse(self.e.score(final=True)["success"])

    def test_expired_done_claim_cannot_be_accepted_at_a_late_observation(self):
        self.move("top", [0.4, 0.3, 0.02])
        self.step(0.6)
        self.e.robot_done("done too early")
        self.d.time += float(self.e.served_cfg["claim_grace_s"]) + 0.1
        joint = self.m.body_jntadr[self.s.body("top")]
        q = self.m.jnt_qposadr[joint]
        self.d.qpos[q : q + 3] = self.s.centre("bottom") + [0, 0, 0.02]
        for _ in range(800):
            mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.e.observe()
        self.assertTrue(self.e.state["sandwich"]["assembly_settled"])
        self.assertFalse(self.e.done_claims[-1]["valid"])
        self.step(0.6)
        self.assertFalse(self.e.score(final=True)["success"])
        self.e.robot_done("done now")
        self.step(0.6)
        self.assertTrue(self.e.done_claims[-1]["valid"])
        self.assertTrue(self.e.score(final=True)["success"])

    def test_unsupported_plate_invalidates_serving_but_preserves_history(self):
        self.step(1)
        self.e.robot_done("done")
        self.step(0.6)
        self.assertTrue(self.e.score(final=True)["success"])
        first = self.e.step_done["served"]
        for name in ("plate", "bottom", "top"):
            self.move(name, self.s.centre(name) + [0, 0, 0.02])
        self.assertTrue(self.e.state["sandwich"]["closed"])
        self.assertFalse(self.e.state["sandwich"]["plate_on_fixture"])
        self.assertFalse(self.e.score(final=True)["success"])
        self.assertEqual(self.e.step_done["served"], first)
        self.step(1)
        self.assertTrue(self.e.score(final=True)["success"])

    def test_plate_gripped_by_two_fingers_is_not_released(self):
        self.step(1)
        self.e.robot_done("done")
        self.step(0.6)
        self.assertTrue(self.e.score(final=True)["success"])
        centre = self.s.centre("plate")
        self.d.mocap_pos[0] = centre + [0.127, 0, 0]
        self.d.mocap_pos[1] = centre + [-0.127, 0, 0]
        mujoco.mj_forward(self.m, self.d)
        self.e.observe()
        self.assertFalse(self.e.state["sandwich"]["plate_released"])
        self.assertFalse(self.e.score(final=True)["success"])

    def test_moving_plate_preserves_contents_and_serving_requires_a_new_dwell(self):
        self.step(1)
        self.e.robot_done("done")
        self.step(0.6)
        self.assertTrue(self.e.score(final=True)["success"])
        stack = self.e.state["sandwich"]["stack"]
        first_served = self.e.step_done["served"]
        for name in ("plate", "bottom", "top"):
            joint = self.m.body_jntadr[self.s.body(name)]
            self.d.qvel[self.m.jnt_dofadr[joint]] = 0.01
        mujoco.mj_forward(self.m, self.d)
        self.e.observe()
        self.assertEqual(self.e.state["sandwich"]["stack"], stack)
        self.assertTrue(self.e.state["sandwich"]["closed"])
        self.assertFalse(self.e.state["sandwich"]["assembly_settled"])
        self.assertFalse(self.e.score(final=True)["success"])
        self.assertFalse(self.e.task_evaluation("CloseSandwich_brown", dict(item="top", on="bottom")).satisfied)
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.e.observe()
        self.assertTrue(self.e.state["sandwich"]["assembly_settled"])
        self.assertFalse(self.e.score(final=True)["success"])
        self.step(0.6)
        self.assertTrue(self.e.score(final=True)["success"])
        self.assertEqual(self.e.step_done["served"], first_served)

    def test_moving_lower_bread_keeps_supported_upper_bread_but_blocks_success(self):
        self.step(1)
        self.e.robot_done("done")
        self.step(0.6)
        joint = self.m.body_jntadr[self.s.body("bottom")]
        self.d.qvel[self.m.jnt_dofadr[joint]] = 0.01
        mujoco.mj_forward(self.m, self.d)
        self.e.observe()
        self.assertEqual(self.e.state["sandwich"]["stack"], ["bottom", "top"])
        self.assertTrue(self.e.state["sandwich"]["plate_on_fixture"])
        self.assertFalse(self.e.state["sandwich"]["assembly_settled"])
        self.assertFalse(self.e.score(final=True)["success"])
        self.assertFalse(self.e.task_evaluation("CloseSandwich_brown", dict(item="top", on="bottom")).satisfied)

    def test_forbidden_hover_is_not_contamination_but_contact_latches(self):
        self.e.profile["must_not"] = ["pickle"]
        self.move("top", [0.4, 0.3, 0.02])
        self.step(0.6)
        self.move("pickle", [0, 0, 0.07])
        self.assertEqual(self.e.state["violations"], [])
        self.step(0.8)
        self.assertEqual(self.e.state["violations"], ["pickle"])
        self.move("pickle", [0.4, 0, 0.02])
        self.assertEqual(self.e.state["violations"], ["pickle"])

    def test_food_contact_at_plate_corner_counts_as_contamination(self):
        self.e.profile["must_not"] = ["pickle"]
        self.step(0.6)
        self.move("pickle", [0.105, 0.105, 0.022])
        self.step(0.3)
        self.assertEqual(self.e.state["violations"], ["pickle"])

    def test_executor_waits_for_released_object_to_settle(self):
        runner = sk.HumanTaskExecutor.__new__(sk.HumanTaskExecutor)
        runner.shared_contact_policy = SimpleNamespace(refresh=lambda: None)
        runner.model, runner.data, runner.engine, runner.scene = self.m, self.d, self.e, self.s
        runner.human = SimpleNamespace(
            attached={},
            failed=None,
            blocked_reason=None,
            recovery_error=None,
            update=lambda *args, **kwargs: None,
            busy=lambda: False,
            grab_points={},
            group={},
        )
        runner.pnp_replay = runner.pending_pnp_fallback = None
        runner.results = []
        runner.current = dict(task="CloseSandwich_brown", info=dict(item="top", on="bottom"), t_start=0.0, track={})
        self.assertIsNone(runner.update({}, 0.01))
        result = None
        for _ in range(200):
            self.step(0.01)
            result = runner.update({}, 0.01)
            if result is not None:
                break
        self.assertIsNotNone(result)
        self.assertTrue(result["ok"])
        self.assertGreater(result["t_end"], 0)
        self.assertGreater(result["track"]["settle_wait_s"], 0)
        self.assertTrue(result["task_evaluation"]["satisfied"])

    def test_historical_touch_does_not_mean_received(self):
        self.step(1)
        self.assertFalse(
            sk.check("HandToRobot_brown", self.s, dict(item="bottom"), self.h, dict(robot_touched=True)).satisfied
        )


class HandoverMetricTests(unittest.TestCase):
    def test_failed_handover_touch_is_not_counted(self):
        from scripts.run.hybrid_run import coordinate_metrics

        skills = [dict(task="HandToRobot_brown", ok=False, t_start=0, t_end=1, track=dict(robot_touched=True))]
        self.assertEqual(coordinate_metrics([], skills, [], None, 1)["handovers_person_to_robot"], 0)
        skills[0]["ok"] = True
        self.assertEqual(coordinate_metrics([], skills, [], None, 1)["handovers_person_to_robot"], 1)


class BoardSupportTests(unittest.TestCase):
    def test_tall_object_uses_actual_support_not_food_height_band(self):
        m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.002"/>
        <worldbody><geom type="plane" size="2 2 .1"/>
        <body name="prop_plate" pos="0 0 .02"><geom type="box" size=".1 .1 .01"/></body>
        <body name="prop_board" pos=".4 0 .01"><geom type="box" size=".15 .15 .01"/></body>
        <body name="prop_bottle" pos=".4 0 .13"><freejoint/>
          <geom type="box" size=".02 .02 .1" mass=".15"/></body>
        </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        e = StateBase(
            m,
            d,
            script=load_script(),
            objects=dict(
                plate=dict(asset="plate/plate_1"),
                board=dict(asset="cutting_board/cutting_board_13"),
                bottle=dict(asset="ketchup/ketchup_1"),
            ),
        )
        self.assertTrue(any(it["name"] == "bottle" for it in e.items))

        def step(seconds):
            for _ in range(round(seconds / m.opt.timestep)):
                mujoco.mj_step(m, d)
                e.observe()

        def result():
            return e.task_evaluation("PutDownHeld", dict(item="bottle", on="board"))

        step(1.0)
        self.assertTrue(result().satisfied, result())
        self.assertEqual(e.state["where"]["bottle"], "board:board")
        d.qpos[2] += 0.15
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        e.observe()
        self.assertFalse(result().satisfied)
        step(0.9)
        self.assertTrue(result().satisfied, result())
        d.qpos[0] = 0.9
        d.qvel[:] = 0
        step(1.0)
        self.assertFalse(result().satisfied)


if __name__ == "__main__":
    unittest.main()
