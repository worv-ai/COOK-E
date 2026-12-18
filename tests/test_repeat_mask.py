"""The Sandwich person's repeat mask (cooke/human/repeat_mask.py)."""

import unittest

from cooke.human.repeat_mask import REPEAT_MASK_S, RepeatMask

REFUSED = "obstruction sauce_bowl needs a different manipulation skill"


def row(t, task="TakeToastOut", ok=False, result=REFUSED, took=0.01):
    return dict(task=task, ok=ok, result=result, t_start=t, t_end=t + took)


class RepeatMaskTest(unittest.TestCase):
    def test_recorded_run_refusals_mask_the_job_after_two(self):
        """One run: TakeToastOut refused at once from 36.0 s on, every 0.26 s (a Qwen call each). The second refusal
        masks it; the cheese and pickle jobs stay offered."""
        mask = RepeatMask()
        self.assertIsNone(mask.note(row(36.00)))
        event = mask.note(row(36.26))
        self.assertEqual(event["task"], "TakeToastOut")
        self.assertEqual(event["failures"], 2)
        self.assertAlmostEqual(event["until_s"], 36.27 + REPEAT_MASK_S)
        offered = dict(TakeToastOut="", PlaceCheese_swiss="", PlaceFilling_pickle="", ToastBread_brown="slots taken")
        now = mask.apply(offered, 36.5)
        self.assertIn("failed 2 times in a row without moving", now["TakeToastOut"])
        self.assertIn(REFUSED, now["TakeToastOut"])
        self.assertNotIn("robot", now["TakeToastOut"])
        self.assertEqual((now["PlaceCheese_swiss"], now["PlaceFilling_pickle"]), ("", ""))
        self.assertEqual(now["ToastBread_brown"], "slots taken")
        self.assertEqual(offered["TakeToastOut"], "")
        self.assertEqual(mask.apply(offered, 36.27 + REPEAT_MASK_S + 0.01)["TakeToastOut"], "")
        self.assertEqual(mask.masked, {})

    def test_talk_mode_names_the_robot(self):
        mask = RepeatMask()
        mask.note(row(1.0), talk=True)
        mask.note(row(2.0), talk=True)
        self.assertIn("ask the robot", mask.apply(dict(TakeToastOut=""), 2.5)["TakeToastOut"])

    def test_normal_failures_do_not_mask(self):
        """Only identical failures that did not move count: a success, a slow failure or another result between
        two refusals ends the streak."""
        for between in (row(1.0, ok=True, result="satisfied", took=5.0),
                        row(1.0, took=3.0),
                        row(1.0, result="object is held by another actor"),
                        row(1.0, task="PlaceCheese_swiss")):
            with self.subTest(between=between):
                mask = RepeatMask()
                self.assertIsNone(mask.note(row(0.0)))
                self.assertIsNone(mask.note(between))
                self.assertIsNone(mask.note(row(2.0)))
                self.assertEqual(mask.apply(dict(TakeToastOut=""), 2.5), dict(TakeToastOut=""))
        mask = RepeatMask()
        mask.note(row(0.0, took=4.0))
        self.assertIsNone(mask.note(row(5.0, took=4.0)))

    def test_partner_caused_results_count_neither_way(self):
        """The blocked rule's give-up is the partner's doing: no count, and the streak goes on through it."""
        mask = RepeatMask()
        mask.note(row(0.0))
        self.assertIsNone(mask.note(row(0.5, result="the robot's arm kept your way blocked")))
        self.assertIsNotNone(mask.note(row(1.0)))

    def test_hybrid_run_person_has_one(self):
        """Every Sandwich model person (hybrid_run.Person, pair_qwen_run's two too) carries his own mask."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/run"))
        from scripts.run import hybrid_run as hr

        p = hr.Person(0, None, None, {})
        self.assertIsInstance(p.repeat_mask, RepeatMask)
        self.assertIsNot(p.repeat_mask, hr.Person(1, None, None, {}).repeat_mask)


if __name__ == "__main__":
    unittest.main()
