"""Production decision methods with explicit policy/preview stubs; no native proof."""

from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.run.smores.run import Episode
from test_smores_human_timing import fixture, episode


def runner(context, choose="PlaceBottomCracker"):
    seed, calls, observations = episode(context, choose)
    result = Episode.__new__(Episode)
    result.__dict__.update(seed.__dict__)
    return result, calls, observations


class OrdinaryDecisions(unittest.TestCase):
    def test_pending_park_does_not_hide_ordinary_assembly_or_robot_question(self):
        c = fixture()
        c.runtime.items["1"]["phase"] = "held_removed"
        c.runtime.sessions.update(100., {"1": False}, c.runtime.doses, .01)
        c.executor.human.attached = {"rod1": ("right", None, None)}
        c.offers.clear()
        c.offers.update(AssembleSkewer=dict(item="1", plate=1, rack=None, material=None))
        e, calls, observations = runner(c, "AssembleSkewer")
        order = []
        controller = NS(handle=NS(status="pending"), cancel=lambda reason: order.append("cancel"))
        c.executor.human.prepared_recovery_motion = NS(service=NS(controller=controller))
        c.executor.human.recovery_motion_service = controller
        e.held_planning_pending = True
        c.executor.adapter.begin_held_recovery_plan = lambda *args: self.fail("ordinary assembly must not preview Park")
        c.executor.adapter.poll_held_recovery_plan = lambda *args: self.fail("ordinary assembly must not preview Park")
        e.talk.since = lambda cursor, who: ([NS(t=99., text="Can you assemble that skewer?")], 1)
        start = c.agent.start
        def record_start(command, available):
            order.append("start")
            return start(command, available)
        c.agent.start = record_start

        e.human_control(100.)

        self.assertEqual(order, ["cancel", "start"])
        self.assertEqual(calls[0]["task_id"], "AssembleSkewer")
        self.assertIn("AssembleSkewer", observations[0]["human_engine"]["available_tasks"])
        self.assertEqual(observations[0]["partner_messages"][0]["text"], "Can you assemble that skewer?")
        self.assertIsNone(c.executor.human.prepared_recovery_motion)
        self.assertIsNone(c.executor.human.recovery_motion_service)

    def test_pending_optional_offer_still_allows_a_due_human_reply(self):
        c = fixture()
        c.offers = {}
        e, calls, observations = runner(c)
        c.agent.decide = lambda observation, images: (
            observations.append(deepcopy(observation)) or
            dict(command=dict(type="wait", duration_s=1.), partner_message=None))
        e.c.executor.adapter.begin_held_recovery_plan = lambda *args: self.fail("no automatic Park planning")
        e.c.executor.adapter.poll_held_recovery_plan = lambda *args: self.fail("no automatic Park planning")
        e.held_planning_pending = True
        e.human_control(100.)
        self.assertEqual(len(observations), 1)
        self.assertEqual(e.command_results[-1]["command"]["type"], "wait")
        self.assertEqual(calls, [])

    def test_optional_planning_is_not_pumped_between_decisions(self):
        e, _, _ = runner(fixture())
        e.next_human = 101.
        e.c.executor.adapter.begin_held_recovery_plan = lambda *args: self.fail("not a due Human decision")
        e.c.executor.adapter.poll_held_recovery_plan = lambda *args: self.fail("not a due Human decision")
        e.c.agent.decide = lambda *args: self.fail("not a due Human decision")
        e.human_control(100.)

    def test_optional_cancellation_never_clears_a_running_normal_skill(self):
        e, _, _ = runner(fixture())
        e.c.executor.current = dict(task="AssembleSkewer")
        prepared = NS(service=NS(controller=NS(cancel=lambda reason: self.fail("active normal motion"))))
        e.c.executor.human.prepared_recovery_motion = prepared
        self.assertFalse(e.cancel_held_recovery_plan("ordinary decision"))
        self.assertIs(e.c.executor.human.prepared_recovery_motion, prepared)

class ParkingLastResort(unittest.TestCase):
    def query(self, physical):
        e, calls, _ = runner(fixture())
        details = {task: dict(item="1", plate=None, material=None) for task, why in physical.items() if not why}
        e.c.agent.candidates = lambda **kwargs: dict(physical)
        e.c.agent.candidate_details = deepcopy(details)
        trace = dict(task_admission={task: dict(admitted=not why) for task, why in physical.items()})
        with patch("scripts.run.smores.human_timing.HumanTiming.filter",
                   return_value=(dict(physical), deepcopy(details), trace)):
            available = e.human_candidates()
        return e, available, calls

    def test_each_admitted_productive_action_hides_both_parking_skills(self):
        for task in ("AssembleSkewer", "TakeLoadedSkewer", "PlaceOnRack", "RemoveFromRack",
                     "PlaceBottomCracker", "PlaceChocolate", "PlaceTopCracker", "RecoverReleasedSkewer",
                     "TakeOffSmoresLayer", "DiscardSkewer"):
            with self.subTest(task=task):
                e, available, _ = self.query({task: "", "ParkHeldSkewer": "", "ParkHeldMaterial": ""})
                for parking in ("ParkHeldSkewer", "ParkHeldMaterial"):
                    self.assertIn("last resort", available[parking])
                    self.assertNotIn(parking, e.c.agent.candidate_details)
                    self.assertFalse(e.human_timing_admission["task_admission"][parking]["admitted"])
                self.assertEqual(e.human_timing_admission["parking_last_resort"]["alternative_actions"], [task])

    def test_wait_continue_inspect_and_blocked_actions_do_not_hide_necessary_parking(self):
        e, available, _ = self.query({"ParkHeldSkewer": "", "ParkHeldMaterial": "", "wait": "", "continue": "",
            "inspect": "", "AssembleSkewer": "no native base", "DiscardSkewer": "food remains usable"})
        self.assertEqual(available["ParkHeldSkewer"], "")
        self.assertEqual(available["ParkHeldMaterial"], "")
        self.assertEqual(e.human_timing_admission["parking_last_resort"]["alternative_actions"], [])
        self.assertIn("ParkHeldSkewer", e.c.agent.candidate_details)

    def test_actual_start_rechecks_last_resort_after_a_new_productive_offer(self):
        e, available, calls = self.query(dict(AssembleSkewer="", ParkHeldSkewer=""))
        e.human_candidates = lambda: dict(available)
        command = dict(type="start_task", task_id="ParkHeldSkewer", binding="1")
        reason = e.start_human_choice(command, {"ParkHeldSkewer": dict(item="1", plate=None, material=None)})
        self.assertIn("last resort", reason)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
