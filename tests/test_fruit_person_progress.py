"""Opt-in FRUIT_PERSON_PROGRESS: the item_progress fields for the fruit family order, and the
robot's board in the person's view. No scene and no model server: states are hand-written."""

import unittest
import unittest.mock

from cooke.tasks.fruit_skewer import qwen_person as fq
from cooke.tasks.fruit_skewer import live_person as shh

HOUSE, SAM = ["pineapple", "orange", "strawberry"], ["pineapple", "orange", "kiwi"]
PROFILE = dict(skewers=[HOUSE, HOUSE, HOUSE, SAM], people=["Mia", "Leo", "Mum", "Sam"], strict=[[], [], [], []],
               must_not=[], setup="pattern4x4")


def state(served, held=None, pieces=None, stock=None):
    skewers = {f"skewer_{i + 2}": dict(where="plate", owner="shared", stack=list(s), served=True)
               for i, s in enumerate(served)}
    if held is not None:
        skewers["skewer_9"] = dict(where="held_person", owner="shared", stack=list(held), served=False)
    return dict(t=10.0, skewers=skewers, pieces=pieces or {}, stock=stock or {}, robot_holds=[], person_holds=[])


class OrderProgressTests(unittest.TestCase):
    def test_sam_served_leaves_the_three_strawberry_skewers(self):
        p = fq.order_progress(PROFILE, state([SAM], held=["pineapple", "orange"],
                                             stock={"strawberry": 3, "orange": 0}))
        self.assertEqual(p["currently_valid"], {"Mia_skewer": False, "Leo_skewer": False, "Mum_skewer": False,
                                                "Sam_skewer": True})
        self.assertEqual(p["remaining_steps"], ["Mia_skewer", "Leo_skewer", "Mum_skewer"])
        self.assertEqual(p["ingredient_quantities"]["strawberry"]["still_needed"], 3)
        self.assertNotIn("kiwi", p["ingredient_quantities"])
        self.assertEqual(p["ingredient_quantities"]["orange"]["on_the_skewer_you_hold"], 1)

    def test_the_held_skewer_names_the_next_piece_per_waiting_member(self):
        p = fq.order_progress(PROFILE, state([SAM], held=["pineapple", "orange"]))
        self.assertEqual(p["held_skewer"], dict(next_piece_by_person={"Mia": "strawberry", "Leo": "strawberry",
                                                                      "Mum": "strawberry"}))
        off = fq.order_progress(PROFILE, state([SAM], held=["pineapple", "strawberry"]))["held_skewer"]
        self.assertEqual(off["next_piece_by_person"], {})
        self.assertIn("TakeOffTop", off["follows_nobodys_order"])
        full = fq.order_progress(PROFILE, state([SAM], held=HOUSE))["held_skewer"]
        self.assertEqual(full["complete_for"], ["Mia", "Leo", "Mum"])
        self.assertIsNone(fq.order_progress(PROFILE, state([SAM]))["held_skewer"])

    def test_a_second_sam_skewer_counts_for_nobody(self):
        p = fq.order_progress(PROFILE, state([SAM, SAM]))
        self.assertEqual(p["completed_steps"], ["Sam_skewer"])
        self.assertEqual(p["served_matching_nobody"], [SAM])

    def test_pieces_on_the_robots_board_are_located(self):
        pieces = {"orange_3": dict(kind="orange", where="board_robot"), "orange_1": dict(kind="orange", where="skewer"),
                  "kiwi_2": dict(kind="kiwi", where="bowl:kiwi")}
        p = fq.order_progress(PROFILE, state([], pieces=pieces, stock={"orange": 0, "kiwi": 1}))
        self.assertEqual(p["object_occupancy"], {"orange_3": "the robot's board"})
        self.assertEqual(p["ingredient_quantities"]["orange"]["elsewhere"], {"the robot's board": 1})
        self.assertEqual(p["ingredient_quantities"]["orange"]["in_its_bowl"], 0)


class OrderGuardTests(unittest.TestCase):
    def test_only_the_next_pieces_of_waiting_members_are_offered(self):
        house = ["pineapple", "orange", "strawberry"]
        prof = dict(PROFILE, skewers=[house, house, house, ["pineapple", "orange", "kiwi"]])
        view = fq.order_progress(prof, state([house], held=[]))["held_skewer"]
        avail = ["SkewerPiece_orange_4", "SkewerPiece_pineapple_4", "SkewerPiece_orange_3", "ServeSkewer_4", "wait"]
        blocked = fq.order_blocked("skewer_9", view, [a.replace("_4", "_9") for a in avail])
        self.assertEqual(sorted(blocked), ["ServeSkewer_9", "SkewerPiece_orange_9"])
        self.assertIn("pineapple", blocked["SkewerPiece_orange_9"])

    def test_a_complete_skewer_may_be_served_and_a_wrong_one_only_emptied(self):
        full = fq.order_progress(PROFILE, state([SAM], held=HOUSE))["held_skewer"]
        self.assertEqual(list(fq.order_blocked("skewer_9", full, ["ServeSkewer_9", "TakeOffTop_9"])), ["TakeOffTop_9"])
        part = fq.order_progress(PROFILE, state([SAM], held=["pineapple"]))["held_skewer"]
        self.assertIn("TakeOffTop_9", fq.order_blocked("skewer_9", part, ["TakeOffTop_9"]))
        off = fq.order_progress(PROFILE, state([SAM], held=["pineapple", "strawberry"]))["held_skewer"]
        self.assertEqual(sorted(fq.order_blocked("skewer_9", off, ["SkewerPiece_kiwi_9", "TakeOffTop_9"])),
                         ["SkewerPiece_kiwi_9"])
        self.assertEqual(fq.order_blocked(None, None, ["SkewerPiece_kiwi_9"]), {})


class FailRepeatTests(unittest.TestCase):
    def test_slow_failures_in_a_row_mask_the_skill(self):
        pol = object.__new__(fq.QwenFruitPolicy)
        pol.repeat_streak, pol.masked, pol.guard_note = None, {}, None
        fail = dict(task="TakeOffTop_4", ok=False, t_start=467.0, t_end=499.2, result="stopped: did not come off")
        with unittest.mock.patch.object(fq, "FAIL_REPEAT", 3):
            pol.note_repeat(fail)
            pol.note_repeat(dict(fail, ok=True))
            for _ in range(2):
                pol.note_repeat(fail)
            self.assertEqual(pol.masked, {})
            pol.note_repeat(fail)
        self.assertAlmostEqual(pol.masked["TakeOffTop_4"], 499.2 + fq.FAIL_REPEAT_MASK_S)
        self.assertIn("3 times in a row", pol.guard_note)


class RobotBoardReachTests(unittest.TestCase):
    def test_only_the_strip_nearest_him_is_in_reach(self):
        import numpy as np

        from cooke.tasks.fruit_skewer import state as fst

        class Scene:
            at = {"kiwi_1": 0.815, "kiwi_2": 0.89}

            def centre(self, n):
                return np.array([self.at[n], 0.0, 0.0])

            def box(self, n):
                return np.array([0.765, -0.185, -0.015]), np.array([1.016, 0.185, -0.007])

        self.assertTrue(fst.robot_board_in_reach(Scene(), "kiwi_1"))
        self.assertFalse(fst.robot_board_in_reach(Scene(), "kiwi_2"))


class PromptTextTests(unittest.TestCase):
    def test_the_flag_replacements_find_their_text(self):
        if fq.PROGRESS:
            self.assertIn("human_engine.currently_valid", shh.CAN_DO)
            self.assertIn("in unmet", shh.STATE_REASONING)
        else:
            self.assertIn("Check task completion using the current observation, human_engine.skewers_on_plate, "
                          "human_engine.you_hold and\nhuman_engine.last_executor_result.", shh.CAN_DO)
            self.assertIn("human_engine.finalization reports how many skewers are served and whether the order is "
                          "complete.", shh.STATE_REASONING)

    def test_progress_keys_reach_his_human_engine(self):
        for key in ("currently_valid", "remaining_steps", "ingredient_quantities", "object_occupancy"):
            self.assertIn(key, shh.PROGRESS_KEYS)


if __name__ == "__main__":
    unittest.main()
