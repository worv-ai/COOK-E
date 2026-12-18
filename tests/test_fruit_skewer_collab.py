"""The fruit-skewer collab runner's pure parts (scripts/run/fruit_skewer/collab.py): the free talking person's reply.
No scene is loaded."""

import unittest

from scripts.run.fruit_skewer import collab as fc

FRUITS = ["strawberry", "banana", "melon", "kiwi"]


class ReplyTests(unittest.TestCase):
    def test_answer_plain_words(self):
        text = fc.RuleReplies.answer(dict(skewers=[["strawberry", "grape_green"], ["banana"]], must_not=["kiwi"]))
        self.assertEqual(text, "The order is skewer 1: strawberry, grape green; skewer 2: banana. No kiwi.")

    def test_answer_without_bans(self):
        self.assertEqual(fc.RuleReplies.answer(dict(skewers=[["melon"]], must_not=[])), "The order is skewer 1: melon.")


if __name__ == "__main__":
    unittest.main()
