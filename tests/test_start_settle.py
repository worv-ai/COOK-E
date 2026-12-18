"""hybrid_run's start settle: the H+R model person is asked for his next job START_SETTLE_S after the last one ended
(his base is still swinging back when the result comes); the recipe-engine person is asked at once, as before."""

import math
from types import SimpleNamespace
import unittest


class StartSettleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.run import hybrid_run

        cls.hr = hybrid_run

    def episode(self, *, settle_until, running=False):
        from tests.sandwich_seat_stub import stub_episode

        skills = SimpleNamespace(running=lambda: running, dependency_wait=lambda: None,
                                 human=SimpleNamespace(blocked_reason=None))  # fmt: skip
        recorder = SimpleNamespace(event=lambda *a, **k: None, tick=lambda t: int(t * 100))
        ep, p = stub_episode(self.hr, skills, idle_s=2.0, recorder=recorder,
                             schedule=SimpleNamespace(applied={"human"}, allows=lambda who, now: True))  # fmt: skip
        ep.args.human_only = True
        p.settle_until = settle_until
        p.seat.asked = 1
        p.seat.next_ask, p.seat.next_reason = 0.0, "skill_end"
        return ep, p

    def test_the_constant_is_the_reference_persons_decision_grid(self):
        self.assertEqual(self.hr.START_SETTLE_S, 0.25)

    def test_not_asked_while_the_base_settles_and_the_wake_up_is_kept(self):
        ep, p = self.episode(settle_until=10.25)
        p.seat.next_ask = 10.0
        for now in (10.0, 10.1, 10.24):
            self.assertIsNone(ep.person_due(p, now))
        self.assertEqual((p.seat.next_ask, p.seat.next_reason), (10.0, "skill_end"))
        self.assertEqual(ep.person_due(p, 10.25), "skill_end")

    def test_a_running_job_is_never_held_back(self):
        ep, p = self.episode(settle_until=10.25, running=True)
        ep.talk.say("robot", "Moving aside.", 9.9)
        self.assertEqual(ep.person_due(p, 10.0), "partner_message")

    def test_the_recipe_engine_person_is_asked_at_once(self):
        ep, p = self.episode(settle_until=-math.inf)
        p.seat.next_ask = 10.0
        self.assertEqual(ep.person_due(p, 10.0), "skill_end")

    def test_only_the_model_person_gets_the_settle(self):
        import inspect

        src = inspect.getsource(self.hr.Episode.__init__)
        self.assertIn("self.start_settle_s = 0.0 if args.human_recipe_engine else START_SETTLE_S", src)
        switches = inspect.getsource(self.hr.Episode.model_person_switches)
        self.assertIn("skills.human.board_spot = not args.human_recipe_engine", switches)


if __name__ == "__main__":
    unittest.main()
