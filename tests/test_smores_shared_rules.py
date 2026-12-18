"""S'mores H-R on the same human rules as every other task (evaluation/blocked_rule.py, retract_rule.py, own_stall.py),
wired into the S'mores branch's ingredient-mat runner for the model person: the motion guard's pause, the 1 s decision and the 15 s
give-up, the retry once the way is clear, the own-stall exit with S'mores' park, the pause clock. The robot stop rule:
test_robot_stop_rule. No simulation and no model call.
"""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

TICK = 0.01


def episode(held=None, current=True):
    """An Episode with its PersonSeat (robot partner) and fakes for the executor, the guard and the recorder."""
    from scripts.run.smores import run as runner
    from cooke.evaluation.retract_rule import RetractRelief
    from cooke.human.person_seat import RobotPartner

    e = runner.Episode.__new__(runner.Episode)
    world = NS(reason=None, clear=False, blocked=[], events=[], started=[], offers={}, robot_stopped=False,
               released=[], release_refusal=None)
    human = NS(blocked_reason=None, failed=None, attached=dict(held or {}), frames=[1], queue=[], skill_recovery="x",
               reach_failure=None, phase_name="reach",
               block=lambda why, clock: world.blocked.append((why, round(clock, 2))))  # fmt: skip
    job = dict(task="PlaceChocolate", t_start=0.0, execution_id="e1") if current else None

    def release_in_place(text):
        if world.release_refusal is None:
            world.released.append(sorted(human.attached))
            human.attached.clear()
        return world.release_refusal

    executor = NS(current=job, human=human, adapter=NS(motion=NS(execution_now=lambda now: now)),
                  reservation_preview=lambda t, dt: [dict(q=t)], release_in_place=release_in_place)  # fmt: skip

    def start(command, available=None):
        world.started.append(command)
        return None

    agent = NS(candidates=lambda: dict(world.offers), candidate_details={"ParkHeldSkewer": dict(item="01")},
               start=start)  # fmt: skip
    e.c = NS(executor=executor, data=NS(time=0.0), agent=agent, actor=dict(id="0"), runtime=NS())
    e.space_guard = NS(reasons=lambda paths: [world.reason], deepens=lambda path: True, blockers=[set()],
                       clear_of_partners=lambda actor, path, margin: world.clear,
                       robot_gap_shrinks=lambda path, actor=0, geoms=None: True, _latest=None)  # fmt: skip
    e.recorder = NS(event=lambda event_type, time_s, **row: world.events.append((event_type, round(time_s, 2), row)))
    e.spec = dict(human_wake_obstruction=True, human_decisions=400)
    e.talk = NS(lines=[], since=lambda cursor, who: ([], cursor), say=lambda *a: None, log=lambda *a: [])
    e.pause_reason, e.human_paused, e.robot_frozen_at = None, False, None
    e.next_human, e.last_wake_reason = 1e9, None
    e.last_available, e.atomic_results, e.command_results = {}, [], []
    partner = RobotPartner(lambda: {}, [], lambda: world.robot_stopped, blocker="the robot")
    e.seat_person(partner, retract=RetractRelief())
    return e, world


def run(e, start, seconds):
    t = start
    for _ in range(int(round(seconds / TICK))):
        t += TICK
        e.c.data.time = t
        e.guard_step(t)
    return t


class BlockedByTheRobot(unittest.TestCase):
    def test_pause_decide_after_1_s_give_up_after_15_s_then_retry_when_clear(self):
        e, world = episode()
        world.reason = "shared space: robot arm within 15 mm"
        t = run(e, 0.0, 0.5)
        self.assertTrue(e.human_paused)
        self.assertEqual(e.next_human, 1e9)
        t = run(e, t, 0.7)
        self.assertLessEqual(e.next_human, t)
        self.assertEqual(world.blocked, [])
        e.next_human = 1e9
        t = run(e, t, 14.5)
        self.assertEqual(len(world.blocked), 1)
        self.assertIn("gave up after 15 s: the robot kept your way blocked", world.blocked[0][0])
        self.assertTrue(e.retry_clear.waiting("PlaceChocolate"))
        self.assertEqual(e.c.executor.human.reach_failure["kind"], "given_up")
        self.assertLessEqual(e.next_human, t)
        record = e.seat.record(t)["human_blocked"]
        self.assertEqual((record["by"], record["give_ups"], record["decisions"]), ("robot", 1, 1))
        self.assertGreater(record["paused_s"], 15.0)
        self.assertFalse(e.c.runtime.robot_nearness_refusals)
        e.c.executor.current, world.reason = None, None
        t = run(e, t, 0.5)
        self.assertFalse(e.human_paused)
        self.assertTrue(e.retry_clear.waiting("PlaceChocolate"))
        world.clear = True
        t = run(e, t, 1.2)
        self.assertFalse(e.retry_clear.waiting("PlaceChocolate"))
        self.assertIn("retry_released", [kind for kind, _, _ in world.events])

    def test_a_motion_that_comes_no_closer_goes_on_and_his_own_block_is_not_the_robots(self):
        e, world = episode()
        world.reason = "shared space: robot arm within 15 mm"
        e.space_guard.deepens = lambda path: False
        t = run(e, 0.0, 2.0)
        self.assertFalse(e.human_paused)
        self.assertEqual(e.seat.block_clock.record(t)["paused_s"], 0.0)
        world.reason = None
        e.c.executor.human.blocked_reason = "current recovery segment refused"
        t = run(e, t, 2.0)
        self.assertFalse(e.human_paused)
        self.assertEqual(e.seat.block_clock.record(t)["pauses"], 0)

    def test_a_given_up_job_is_withheld_from_the_offers_until_released(self):
        source = (ROOT / "scripts/run/smores/run.py").read_text()
        self.assertIn("if not why and retry_clear.waiting(task):", source)
        self.assertIn("available[task] = RETRY_HELD", source)


class OwnStall(unittest.TestCase):
    def test_a_held_piece_with_no_job_and_no_work_is_parked_after_15_s(self):
        e, world = episode(held={"human_skewer_01": ("r", None, None)}, current=False)
        world.offers = {"ParkHeldSkewer": "", "PlaceOnRack": "no free rack position"}
        e.last_available = dict(world.offers)
        t = run(e, 0.0, 14.5)
        self.assertEqual(world.started, [])
        t = run(e, t, 1.0)
        self.assertEqual([c["task_id"] for c in world.started], ["ParkHeldSkewer"])
        self.assertEqual(world.started[0]["binding"], "01")
        record = e.seat.record(t)["human_own_stall"]
        self.assertEqual((record["exits"], record["events"][0]["action"]), (1, "put_down"))
        self.assertTrue(record["events"][0]["reason"].startswith("own stall: "))
        self.assertEqual(e.seat.record(t)["human_blocked"]["paused_s"], 0.0)

    def test_offered_work_or_the_robots_pause_is_not_an_own_stall(self):
        e, world = episode(held={"human_skewer_01": ("r", None, None)}, current=False)
        world.offers = {"ParkHeldSkewer": "", "PlaceOnRack": ""}
        e.last_available = dict(world.offers)
        run(e, 0.0, 20.0)
        self.assertEqual(world.started, [])
        e, world = episode(held={"cracker": ("l", None, None)})
        world.reason = "shared space: robot arm within 15 mm"
        run(e, 0.0, 14.0)
        self.assertEqual(e.seat.own_stall.record()["attempts"], 0)

    def test_a_refused_park_is_recorded_and_the_person_is_asked(self):
        e, world = episode(held={"human_skewer_01": ("r", None, None)}, current=False)
        world.offers = {"ParkHeldSkewer": "no free park spot"}
        e.last_available = dict(world.offers)
        world.release_refusal = "human_skewer_01 is not let go here: it is over prop_grill"
        t = run(e, 0.0, 15.5)
        event = e.seat.own_stall.record()["events"][0]
        self.assertEqual(event["action"], "none")
        self.assertIn("no free park spot", event["detail"])
        self.assertLessEqual(e.next_human, t)
        t = run(e, t, 6.0)
        row = e.seat.ladder.record()["events"][0]
        self.assertEqual((row["rung"], row["action"]), ("release", "none"))
        self.assertEqual(row["skipped"][0]["rung"], "park_retry")
        self.assertEqual(world.released, [])
        world.release_refusal = None
        e.next_human = 1e9
        t = run(e, t, 6.0)
        self.assertEqual(world.released, [["human_skewer_01"]])
        self.assertEqual(e.seat.ladder.record()["releases"], 1)
        self.assertLessEqual(e.next_human, t)

    def test_his_own_stop_with_a_piece_in_hand_is_lifted(self):
        e, world = episode(held={"cracker": ("l", None, None)})
        e.c.executor.human.frames = []
        e.stopped = True
        self.assertTrue(e.seat.own_stop)
        run(e, 0.0, 15.5)
        self.assertFalse(e.stopped)
        self.assertEqual(e.seat.own_stall.record()["events"][0]["action"], "resume")


class RunnerWiring(unittest.TestCase):
    def test_the_shared_rules_are_built_for_the_model_person_and_recorded(self):
        source = (ROOT / "scripts/run/smores/run.py").read_text()
        output = (ROOT / "scripts/run/smores/episode_output.py").read_text()
        self.assertIn("episode.update(self.seat.record(end))", output)
        for text in ("SharedSpaceGuard(", "PersonSeat(", "RobotPartner(", "RetryWhenClear()", "RetractRelief(held_time_only=True)",
                     "OwnStallClock()", "HoldLadder()", "robot_limit(run",
                     "seat.retract_step(", "seat.block_step(", "seat.stall_step(",
                     "provider_history=model_robot.history_settings(s)", "hp.OpenRouterClient("):  # fmt: skip
            self.assertIn(text, source)
        for text in ("transient_retry", "RetryPolicy", "RequestContext", "ApiFailure", "episode_start_cursor=",
                     "FRUIT_ROBOT_", "JointSpend"):
            self.assertNotIn(text, source)

    def test_no_early_stop_in_h_r(self):
        source = (ROOT / "scripts/run/smores/run.py").read_text()
        self.assertIn('and not shared_rules):  # H-R: no early stop', source)
        self.assertIn("if not shared_rules:\n                self.stop = c.runtime.fail", source)
        self.assertNotIn('"robot_invalid_outputs"', source)
        self.assertNotIn('"api_failure"\n', source)
        self.assertIn('elif args.condition not in ("collab", "pair-qwen") and episode.stop != "success":', source)


class OnlyHeldRefuses(unittest.TestCase):
    """The all-task rule: in H-R a job is refused only for what the robot holds."""

    def runtime(self, contact_with=None, external_held=(), switch=None):
        import numpy as np

        names = {0: "world", 1: "prop_cracker_1", 2: contact_with or "none"}
        model = NS(geom_bodyid=np.array([1, 2]), body=lambda i: NS(name=names[int(i)]), body_parentid=np.array([0, 0, 0]))
        contacts = [NS(geom1=0, geom2=1, dist=0.0)] if contact_with else []
        rt = NS(model=model, data=NS(ncon=len(contacts), contact=contacts), actors=[],
                external_held=set(external_held), claims=NS(owners=lambda key: set()), body=lambda name: 1)
        if switch is not None:
            rt.robot_nearness_refusals = switch
        return rt

    def test_with_the_shared_rules_only_a_grasp_or_a_jaw_refuses(self):
        from cooke.robot.kitchen_robots import robot_spec
        from cooke.tasks.smores.repair import partner_conflict

        finger = robot_spec("yam").arms[0].finger_bodies[0]
        held = self.runtime(external_held=["cracker_1"], switch=False)
        self.assertEqual(partner_conflict(held, "0", ["cracker_1"]), "target held by Robot")
        jaw = self.runtime(contact_with=finger, switch=False)
        self.assertEqual(partner_conflict(jaw, "0", ["cracker_1"]), "target held by Robot")
        arm = self.runtime(contact_with="yam_left_link_5", switch=False)
        self.assertIsNone(partner_conflict(arm, "0", ["cracker_1"]))
        self.assertIsNone(partner_conflict(self.runtime(switch=False), "0", ["cracker_1"]))

    def test_pr101s_body_check_stays_the_default(self):
        from cooke.tasks.smores.repair import partner_conflict

        arm = self.runtime(contact_with="yam_left_link_5")
        self.assertEqual(partner_conflict(arm, "0", ["cracker_1"]), "Robot is contacting the target")

    def test_the_robot_at_waits_follow_the_switch(self):
        source = (ROOT / "cooke/tasks/smores/free_board.py").read_text()
        self.assertIn('if not getattr(self, "robot_nearness_refusals", True):\n            return set()', source)


class GiveUpFeedback(unittest.TestCase):
    def test_the_blocked_rules_give_up_is_not_an_unidentified_stop(self):
        from scripts.run.smores.human_coordination import classify_failure

        result = dict(ok=False, result="gave up after 15 s: the robot kept your way blocked",
                      motion_error="gave up after 15 s: the robot kept your way blocked")
        failure = classify_failure(result, task="PlaceOnRack", item="human_skewer_01")
        self.assertEqual(failure["cause"], "partner_blocked_give_up")
        self.assertIn("stayed in the way", failure["text"])
        self.assertNotIn("without an identified obstacle", failure["text"])


class ReleaseInPlace(unittest.TestCase):
    """The hold ladder's S'mores rung lets a piece go only where it can be picked up again."""

    XML = """<mujoco><worldbody>
      <body name="counter"><geom name="preparation_counter_island_top" type="box" size="1 1 .02" pos="0 0 .88"/></body>
      <body name="prop_grill" pos=".5 0 .93"><geom name="grill_head" type="box" size=".1 .1 .03"/></body>
      <body name="mat_human_large" pos="-.5 0 .902"><geom name="mat_h" type="box" size=".1 .1 .002"/></body>
      <body name="mat_robot_large" pos="-.5 .5 .902"><geom name="mat_r" type="box" size=".1 .1 .002"/></body>
      <body name="cracker" pos="0 0 .95"><freejoint/><geom name="cracker_g" type="cylinder" size=".02 .003"/></body>
    </worldbody></mujoco>"""

    def executor(self, xyz):
        import mujoco
        import numpy as np

        from cooke.tasks.smores.adapter import SmoresTaskExecutor

        model = mujoco.MjModel.from_xml_string(self.XML)
        data = mujoco.MjData(model)
        data.qpos[:3] = xyz
        mujoco.mj_forward(model, data)
        ex = SmoresTaskExecutor.__new__(SmoresTaskExecutor)
        ex.model, ex.data = model, data
        ex.human = NS(item_geoms={"cracker": np.array([model.geom("cracker_g").id])}, attached={"cracker": ("l", 0, 0)})
        rt = NS(items={}, body=lambda name: model.body(name).id, resolved=dict(skewer=dict(length_m=0.4)))
        ex.adapter = NS(runtime=rt, actor=dict(id="0", side="human"))
        return ex

    def test_close_above_the_worktop_or_his_own_mat_only(self):
        self.assertIsNone(self.executor([0.0, 0.5, 0.95]).release_support("cracker")[0])
        self.assertIn("mat_human_large", self.executor([-0.5, 0.0, 0.95]).release_support("cracker")[0])
        self.assertIn("prop_grill", self.executor([0.5, 0.0, 1.05]).release_support("cracker")[0])
        self.assertIn("mat_robot_large", self.executor([-0.5, 0.5, 0.95]).release_support("cracker")[0])
        self.assertIn("above the worktop", self.executor([0.0, 0.5, 1.30]).release_support("cracker")[0])
        self.assertEqual(self.executor([3.0, 3.0, 0.95]).release_support("cracker")[0], "nothing is below it")


class PauseClock(unittest.TestCase):
    def motion(self):
        from cooke.tasks.smores.adapter import PausableMotion

        motion = PausableMotion.__new__(PausableMotion)
        held = []
        motion.pose = NS(last_time=10.0, enforce=lambda: None)
        motion.human = NS(update=lambda hold, execution_time, paused: held.append(execution_time))
        motion.carry_mounted_payloads = lambda: None
        motion.policy = NS(refresh=lambda: None)
        return motion, held

    def test_a_pause_after_a_replan_never_takes_the_trajectory_clock_back(self):
        motion, held = self.motion()
        motion.last_world_time, motion.was_paused, motion.paused_seconds = 9.9995, False, 0.0
        motion.before_physics(10.0, paused=True)
        self.assertGreaterEqual(held[-1], 10.0)
        motion.before_physics(10.0005, paused=True)
        self.assertAlmostEqual(held[-1], 10.0)

    def test_a_job_ended_during_a_pause_never_takes_the_clock_back(self):
        """A rehearsal run: the job was ended while the person was paused; cancel_stale_motion stored the clock read
        between two physics steps (one step ahead of the held clock) as the pose clock."""
        motion, held = self.motion()
        motion.last_world_time, motion.was_paused, motion.paused_seconds = 12.0095, True, 2.0
        motion.pose.last_time = motion.execution_now(12.01)
        motion.before_physics(12.01, paused=True)
        self.assertAlmostEqual(held[-1], motion.pose.last_time)
        motion.before_physics(12.0105, paused=True)
        self.assertAlmostEqual(held[-1], motion.pose.last_time)


if __name__ == "__main__":
    unittest.main()
