"""Placement results allow a bounded physical settling interval after motion."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from cooke.state_engine.core.engine import EvaluationResult
from cooke.human import human_skills as sk
from cooke.human import skill_geometry


class SettlingTest(unittest.TestCase):
    def executor(self):
        skills = object.__new__(sk.HumanTaskExecutor)
        skills.shared_contact_policy = Mock()
        skills.data = NS(time=10.0)
        skills.engine = NS(observe=Mock(), task_evaluation=Mock(return_value=self.unsettled()))
        skills.scene = NS(engine=skills.engine)
        skills.human = NS(
            blocked_reason=None,
            failed=None,
            recovery_error=None,
            attached={},
            busy=Mock(return_value=False),
            update=Mock(),
            grab_points={},
            group={},
            phase_name="finished retreat",
        )
        skills.current = dict(task="CloseSandwich_brown", info=dict(item="lid"), track={}, t_start=0.0)
        skills.pnp_replay = skills.pending_pnp_fallback = None
        skills.results = []
        skills._track = Mock()
        skills._fallback = Mock(return_value=False)
        self.addCleanup(patch.stopall)
        patch.object(skill_geometry, "update_offers").start()
        return skills

    @staticmethod
    def unsettled():
        return EvaluationResult(False, "live", missing=(("sandwich_bread", "lid", "top"),))

    def test_delayed_settling_uses_new_live_result_without_premature_failure(self):
        s = self.executor()
        self.assertIsNone(s.update({}, 0.01))
        self.assertTrue(s.running())
        self.assertEqual(s.results, [])
        self.assertEqual(s.activity()["category"], "wait")
        self.assertEqual(s.activity()["wait_reason"], "released_object_settling")
        s.data.time = 10.05
        s.engine.task_evaluation.return_value = EvaluationResult(True, "live", snapshot_id="settled:10.05")
        row = s.update({}, 0.01)
        self.assertTrue(row["ok"])
        self.assertTrue(row["motion_ok"])
        self.assertEqual(row["task_evaluation"]["snapshot_id"], "settled:10.05")
        self.assertAlmostEqual(row["track"]["settle_wait_s"], 0.05)
        self.assertEqual(row["t_end"], 10.05)
        self.assertEqual(s.engine.observe.call_count, 2)
        self.assertFalse(s.running())
        self.assertEqual(len(s.results), 1)

    def test_continuously_unsettled_placement_fails_at_deadline(self):
        s = self.executor()
        self.assertIsNone(s.update({}, 0.01))
        s.data.time = 10.49
        self.assertIsNone(s.update({}, 0.01))
        s.data.time = 10.5
        row = s.update({}, 0.01)
        self.assertFalse(row["ok"])
        self.assertEqual(row["track"]["settle_wait_s"], 0.5)
        self.assertFalse(s.running())

    def test_success_motion_failure_and_wrong_recipe_do_not_wait(self):
        for result, failure, expected in (
            (EvaluationResult(True, "live"), None, True),
            (self.unsettled(), "motion failed", False),
            (EvaluationResult(False, "live", missing=(("wanted_toast", "lid"),)), None, False),
        ):
            with self.subTest(result=result, failure=failure):
                s = self.executor()
                s.engine.task_evaluation.return_value = result
                s.human.failed = failure
                row = s.update({}, 0.01)
                self.assertEqual(row["ok"], expected)
                self.assertNotIn("settle_wait_s", row["track"])

    def test_geometric_retry_waits_for_settling_deadline(self):
        s = self.executor()
        s.human.skill_recovery = NS(can_retry_effect=Mock(return_value=True))
        s.human.block = Mock()
        self.assertIsNone(s.update({}, 0.01))
        s.human.block.assert_not_called()
        s.data.time = 10.5
        self.assertIsNone(s.update({}, 0.01))
        s.human.block.assert_called_once()
        s.human.busy.return_value = True
        s.update({}, 0.01)
        self.assertNotIn("settle_started", s.current)


if __name__ == "__main__":
    unittest.main()
