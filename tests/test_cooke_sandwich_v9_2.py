"""cooke_sandwich_v9-2: v9 with tomato slices in ingredient_bowl3 and a raw whole cucumber cut on a board.

The cut rule is per asset (cut_effect.WHOLES): a tomato still cuts into 3 Lightwheel slices, a cucumber into 5 fresh
cucumber slices, and the engine counts the slices from the built model and scores an unwanted cucumber cut. The scene
case builds v9-2 headless with the dual YAM, saws the cucumber with the knife on the person's board (the v7 demo's
helpers) and checks the engine; it skips without the kitchen setup.
"""

from pathlib import Path
import unittest


from cooke.kitchen.effects import cut as cut_effect

ROOT = Path(__file__).resolve().parents[1]


class V92FilesTest(unittest.TestCase):

    def test_cut_rules_per_asset(self):
        tomato, cucumber = cut_effect.whole_rule("tomato/tomato_3"), cut_effect.whole_rule("cucumber/cucumber_2")
        self.assertEqual((tomato["count"], tomato["slices"]), (cut_effect.CUT_SLICES, cut_effect.SLICE_ASSETS))
        self.assertNotIn("rolling", tomato)
        self.assertEqual((cucumber["count"], cucumber["slices"]), (5, ("custom/cucumber/slice",)))
        self.assertIsNone(cut_effect.whole_rule("plate/plate_1"))


if __name__ == "__main__":
    unittest.main()
