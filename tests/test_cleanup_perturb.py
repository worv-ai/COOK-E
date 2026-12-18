"""The free perturbing robot of the Kitchen Cleanup H-R runner (tasks/cleanup/perturb.py): its seeded plan, the plan text
of a reproduction, the move_eef calls it forms, and its place in the campaign route. No physics, no model call.

  MUJOCO_GL=disable PYTHONPATH=. python -m unittest tests.test_cleanup_perturb
"""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run"))


sys.path.insert(0, str(REPO))
from scripts.run.cleanup import benchmark as cleanup_benchmark  # noqa: E402

from cooke.robot import model_robot_eef as me  # noqa: E402
from cooke.tasks.cleanup import perturb as ccp  # noqa: E402
from cooke.tasks.cleanup import rules as cr  # noqa: E402

TASK = REPO / "tests/fixtures/state_engine/kitchen_cleanup/task_shared5.yaml"
LAYOUT = REPO / "tests/fixtures/scenes/cooke_cleanup_ep1_shared5.yaml"


def spec_and_present():
    objects = yaml.safe_load(LAYOUT.read_text())["objects"]
    spec = cr.fit_layout(cr.load_spec(TASK), objects)
    present = {n for n, o in objects.items() if isinstance(o, dict) and not o.get("removed") and not o.get("fixed")}
    return spec, present


class PlanTest(unittest.TestCase):
    def test_a_seed_draws_a_sorted_plan_of_known_kinds_without_repeating_an_object(self):
        spec, present = spec_and_present()
        plans = {seed: ccp.make_plan(seed, spec, present) for seed in (1, 2, 3, 301, 302)}
        for seed, plan in plans.items():
            self.assertTrue(ccp.PLAN_COUNT[0] <= len(plan) < ccp.PLAN_COUNT[1] + 1, (seed, len(plan)))
            self.assertEqual([d.at_s for d in plan], sorted(d.at_s for d in plan))
            self.assertTrue(all(ccp.PLAN_WINDOW_S[0] <= d.at_s <= ccp.PLAN_WINDOW_S[1] for d in plan))
            self.assertTrue(all(d.kind in ccp.KINDS for d in plan))
            objects = [d.obj for d in plan if d.obj is not None]
            self.assertEqual(len(objects), len(set(objects)), seed)
            for d in plan:
                if d.kind == "misplace":
                    self.assertIn(d.params["place"], ccp.WRONG_PLACES[spec["objects"][d.obj]["class"]])
                if d.kind == "move_tool":
                    self.assertIn(d.obj, ccp.PERSON_TOOLS)
                if d.kind == "park_arm":
                    self.assertIsNone(d.obj)
        self.assertEqual(ccp.plan_rows(plans[301]), ccp.plan_rows(ccp.make_plan(301, spec, present)))
        self.assertNotEqual(ccp.plan_rows(plans[301]), ccp.plan_rows(plans[302]))
        kinds = {d.kind for plan in plans.values() for d in plan}
        self.assertTrue(len(kinds) >= 4, kinds)

    def test_a_plan_text_fixes_the_disturbances_of_a_reproduction(self):
        spec, _ = spec_and_present()
        text = "misplace:spoon:place=dish_tray@90;handover:hand_brush:pose=level,where=his_side,hold_s=40@20;park_arm:-:over=zone:board,hold_s=30@5"
        rows = ccp.plan_rows(ccp.parse_plan(text, spec))
        self.assertEqual([r["kind"] for r in rows], ["park_arm", "handover", "misplace"])
        self.assertEqual(rows[0], dict(kind="park_arm", object=None, at_s=5.0, over="zone:board", hold_s=30))
        self.assertEqual(rows[1]["hold_s"], 40)
        self.assertEqual(rows[1]["where"], "his_side")
        with self.assertRaises(ValueError):
            ccp.parse_plan("teleport:spoon@1", spec)


class CallsTest(unittest.TestCase):
    """The move_eef calls the robot forms, and how it reads the controller's answers (no scene)."""

    def setUp(self):
        self.robot = SimpleNamespace(frame=me.TaskFrame(np.zeros(3), np.eye(3)), robot="yam")
        self.pr = ccp.PerturbRobot(seed=5)
        self.pr.robot = self.robot
        self.pr.current = dict(kind="handover", object="hand_brush")

    def test_hold_and_move_calls(self):
        args, meta = self.pr._hold("waiting")
        self.assertEqual(args["tool"], "move_eef")
        self.assertTrue(all(v is None for v in args["move_eef"]["targets"].values()))
        self.assertIn("perturb: waiting", args["move_eef"]["note"])
        R = self.pr.rotation(90.0, 0.0, 0.0)
        pos = np.array([0.1, 0.2, 1.0])
        args, _ = self.pr._move(ccp.Move("left", pos, R, 0.0, "in around it"))
        t = args["move_eef"]["targets"]
        self.assertEqual(t["left_gripper"], 0.0)
        self.assertIsNone(t["right_x"])
        back, R_back = me.tcp_from_values(
            self.robot.frame, "yam", {k[5:]: v for k, v in t.items() if k.startswith("left_") and v is not None}
        )
        np.testing.assert_allclose(back, pos, atol=1e-3)
        np.testing.assert_allclose(R_back, R, atol=1e-6)
        self.assertIn("perturb: handover hand_brush: in around it", args["move_eef"]["note"])

    def test_a_spill_knocks_out_only_what_still_lies_in_the_bowl(self):
        """A recorded run (seed 510): the turkey bowl already emptied into the bin, the spill took its slices out of
        the bin and they landed in the sauce basket."""
        spec, _ = spec_and_present()
        pr = self.pr
        pieces = [p for p, o in spec["objects"].items() if o["class"] == "leftover" and o["bowl"] == "sauce_bowl_6"]
        pr.spec, pr.table = spec, (np.array([0.3, -0.7]), np.array([0.95, 0.7]))
        pr.engine = SimpleNamespace(records={p: {} for p in pieces}, state=dict(bowl_contents={"sauce_bowl_6": []}),
                                    _box=lambda n: (None, None, np.array([0.6, -0.2, 0.0])))  # fmt: skip
        pr.skills = SimpleNamespace(human=SimpleNamespace(held_side=lambda n: None))
        moved = []
        with patch.object(pr, "move_edit", lambda name, xy, **kw: moved.append(name) or name):
            self.assertIn("no leftovers", pr.spill_edit("sauce_bowl_6", 2, 0.0, 0.1))
            pr.engine.state["bowl_contents"]["sauce_bowl_6"] = pieces[:3]
            pr.spill_edit("sauce_bowl_6", 2, 0.0, 0.1)
        self.assertEqual(moved, pieces[:2])

    def test_the_last_result_is_read_as_a_refusal_or_an_arrival(self):
        pr = self.pr
        pr.last_cmd = None
        self.assertTrue(pr._result("anything").accepted)
        pr.last_cmd = ccp.Move("left", np.array([0.0, 0.0, 1.0]), np.eye(3), None, "x")
        r = pr._result("left arm motion not started: collision predicted on the tested path. Neither arm moved.")
        self.assertFalse(r.accepted)
        self.assertEqual(pr.refusals, 1)
        r = pr._result("target for 'left_z' is outside [0.7, 1.5]")
        self.assertFalse(r.accepted)
        executor = SimpleNamespace(measured_tcp=lambda side: (np.array([0.0, 0.0, 1.01]), np.eye(3)))
        pr.robot = SimpleNamespace(executor=executor, frame=self.robot.frame, robot="yam")
        r = pr._result("Accepted: playing 12 waypoints (0.5s).")
        self.assertTrue(r.accepted and r.arrived)
        pr.last_cmd = ccp.Move("left", np.array([0.0, 0.0, 1.10]), np.eye(3), None, "x")
        self.assertFalse(pr._result("Accepted: playing 12 waypoints (0.5s).").arrived)
        pr.last_cmd = ccp.Move("left", None, None, 1.0, "open")
        self.assertIsNone(pr._result("Accepted").arrived)


class SkipTest(unittest.TestCase):
    """A disturbance of something already put away is skipped, a hand-over too (DIAG_502: the robot took the ketchup
    back out of the dish tray to hand it over)."""

    def test_a_hand_over_of_a_put_away_object_is_skipped(self):
        pr = ccp.PerturbRobot(seed=5)
        pr.engine = SimpleNamespace(records={"ketchup": {"free": True}, "fork": {"free": True}},
                                    state={"where": {"ketchup": "dish_tray"}})  # fmt: skip
        pr.spec = {"places": {"dish_tray": {}}}
        pr.hands = SimpleNamespace(held={})
        pr.box = lambda name: (np.zeros(3), np.full(3, 2.0))
        pr.person_busy_with = lambda: set()
        pr.pending = [ccp.Disturbance("handover", "ketchup", 0.0)]
        pr._start_next(1.0)
        self.assertEqual([(s["kind"], s["object"], s["why"]) for s in pr.skipped],
                         [("handover", "ketchup", "already put away (dish_tray)")])  # fmt: skip


class YieldTest(unittest.TestCase):
    """CLEANUP_PERTURB_YIELD: the robot that hears the person ask it to move its arm cuts its disturbance short,
    pushes its plan back and answers (the arm motions themselves need a scene: run_yield is stood in for)."""

    def setUp(self):
        from cooke.runtime import talk_channel

        self.channel = talk_channel.channel()
        self.channel.reset()
        self.pr = ccp.PerturbRobot(seed=5)
        self.pr.robot = SimpleNamespace(frame=me.TaskFrame(np.zeros(3), np.eye(3)), robot="yam")
        self.pr.yield_on = True
        self.pr.engine = SimpleNamespace(records={}, state={})
        self.now = 100.0
        self.pr.clock = lambda: self.now
        self.pr.pending = [ccp.Disturbance("park_arm", None, 105.0), ccp.Disturbance("knock", "ketchup", 140.0)]

        def running():
            while True:
                yield ccp.Hold("the arm kept over zone:middle")

        self.pr.current = dict(t_start=90.0, kind="park_arm", object=None, params={}, how="arms", outcome=None, calls=0)
        self.pr.gen, self.pr.started = running(), False
        def yielding():
            while True:
                yield ccp.Hold("out of the person's way, the plan waiting")

        self.pr.run_yield = yielding

    def tearDown(self):
        self.channel.reset()

    def test_asked_to_move_it_yields_after_its_reaction_time_and_answers_once(self):
        args, _ = self.pr.decide("", "", [], {})
        self.assertIn("kept over", args["move_eef"]["note"])
        self.channel.say("person", "Could you move your arm out of the way? I'm reaching for the fork.", self.now)
        args, _ = self.pr.decide("", "", [], {})
        self.assertIn("kept over", args["move_eef"]["note"])
        self.assertNotIn("say", args)
        self.now += ccp.YIELD_AFTER_S
        args, _ = self.pr.decide("", "", [], {})
        self.assertEqual(args.get("say"), ccp.YIELD_LINE)
        self.assertIn("out of the person's way", args["move_eef"]["note"])
        self.assertEqual((self.pr.yields, self.pr.current["kind"]), (1, "yield"))
        self.assertEqual(self.pr.events[-1]["kind"], "park_arm")
        self.assertIn("cut short", self.pr.events[-1]["outcome"])
        self.assertEqual([d.at_s for d in self.pr.pending], [self.now + ccp.YIELD_PAUSE_S, 140.0])
        self.channel.say("person", "Your arm is still in my way, could you move it, please?", self.now)
        args, _ = self.pr.decide("", "", [], {})
        self.assertNotIn("say", args)
        self.assertIsNone(self.pr.asked_at)
        self.assertEqual(self.pr.report()["yields"], 1)
        self.pr.gen, self.pr.current = None, None
        self.pr.yielded.add("right")
        self.pr.away_arm = lambda: "right"
        self.pr.home = lambda side: iter(())
        self.pr.rehome_t = -1e9
        self.pr.pending = []
        args, _ = self.pr.decide("", "", [], {})
        self.assertIn("plan done", args["move_eef"]["note"])
        self.pr.pending = [ccp.Disturbance("park_arm", None, 0.0, {"over": "person"})]
        self.pr.person_busy_with = lambda: set()
        self.pr.run_park_arm = lambda d: iter([ccp.Hold("the arm over person")])
        self.pr.decide("", "", [], {})
        self.assertEqual(self.pr.yielded, set())

    def test_deaf_by_default(self):
        self.pr.yield_on = False
        self.channel.say("person", "Could you move your arm out of the way? I'm reaching for the fork.", self.now)
        self.now += 10.0
        args, _ = self.pr.decide("", "", [], {})
        self.assertIn("kept over", args["move_eef"]["note"])
        self.assertEqual(self.pr.yields, 0)
        self.assertFalse(ccp.YIELD)


class RouteTest(unittest.TestCase):
    """The campaign route offers the perturbing robot as a free robot; the seed is its scope."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name) / "seed-3"
        self.env = patch.dict(os.environ, {"QWEN_URL": "http://127.0.0.1:1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_perturb_is_a_free_robot_of_the_route(self):
        argv, env, meta = cleanup_benchmark.cleanup_command("collab", self.out, seed=7, language="off",
                                                        robot_model="perturb", human_policy="engine")  # fmt: skip
        self.assertEqual(argv[argv.index("--robot-model") + 1], "perturb")
        self.assertEqual(argv[argv.index("--seed") + 1], "7")
        for flag in ("--robot-calls", "--cache-mode"):
            self.assertNotIn(flag, argv)
        self.assertNotIn("ROBOT_OPENROUTER_PROVIDER", env)
        self.assertIsNone(meta["robot_scope"])
        self.assertIn("perturbing robot", meta["seed_scope"])
        self.assertIn("perturb", cleanup_benchmark.CLEANUP_ROBOTS)
        args = SimpleNamespace(condition="collab", experiment=None, setting=None, layout=None, pnp_fallback=False,
                               robot_api_model=None, language="off", robot_model="perturb")  # fmt: skip
        self.assertIsNone(cleanup_benchmark.cleanup_errors(args))
        self.assertIn("perturbing robot", cleanup_benchmark.cleanup_seed_scope("engine", "perturb"))
        self.assertTrue(cleanup_benchmark.cleanup_seed_scope("engine", "scripted").startswith("none"))
        self.assertIn("Qwen person", cleanup_benchmark.cleanup_seed_scope("qwen"))


if __name__ == "__main__":
    unittest.main()
