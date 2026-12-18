"""pair_run: a Canapé person stepping back from the worktop while idle (HumanTaskExecutor.stand_clear) is not asked
again until he stands, unless the shared-space guard holds that step. With no job, neither the blocked rule's give-up
nor the retract relief (evaluation/retract_rule.py) ends such a hold, so without this he would never be asked again."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class StandClearAskTest(unittest.TestCase):
    def test_a_held_step_back_does_not_stop_the_asking(self):
        text = (ROOT / "scripts/run/two_human/pair_run.py").read_text()
        self.assertIn('and not (getattr(ss, "clearing", None) and ss.clearing() and blocked_since[i] is None)', text)
        self.assertLess(text.index("blocked_since = [None] * PEOPLE"), text.index("ss.clearing() and blocked_since[i]"))
        self.assertIn("s.stand_clear()", text)


if __name__ == "__main__":
    unittest.main()
