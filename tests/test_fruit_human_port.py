"""The fruit person's port of the human fixes, on stand-ins (no scene, no model server):
recovery sources and bounds, out-of-reach sticks, help requests, executor activity labels, the release checks, the
bounded in-skill retry's guards, and B from recorded activity intervals."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cooke.evaluation import fruit_metrics as fm
from cooke.tasks.fruit_skewer import person_recovery as rec
from cooke.tasks.fruit_skewer import scripted_person as ap
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class RecoveryTests(unittest.TestCase):
    def test_loose_counts_skip_floor_bowls_and_robot(self):
        pieces = {"kiwi_1": dict(kind="kiwi", where="table"), "kiwi_2": dict(kind="kiwi", where="floor"),
                  "kiwi_3": dict(kind="kiwi", where="bowl:kiwi"), "kiwi_4": dict(kind="kiwi", where="board_person"),
                  "orange_1": dict(kind="orange", where="held_robot"), "orange_2": dict(kind="orange", where="plate"),
                  "orange_3": dict(kind="orange", where="board_robot")}  # fmt: skip
        self.assertEqual(rec.loose_counts(pieces), {"kiwi": 2, "orange": 1})

    def test_reach_failure_text(self):
        self.assertTrue(rec.reach_failure("stopped: grasp rejected: actual hand is 7.3 cm from skewer_7"))
        self.assertTrue(rec.reach_failure("right hand pose unreachable (the body ends 4.0 cm from the target)"))
        self.assertFalse(rec.reach_failure("could not bring the kiwi to the tip (off the stick line by 1.2 cm)"))

    def test_note_try_bounds_a_piece(self):
        h = SimpleNamespace()
        for _ in range(rec.MAX_PIECE_TRIES):
            rec.note_try(h, "kiwi_2")
        self.assertEqual(h.recovery_piece_tries["kiwi_2"], rec.MAX_PIECE_TRIES)

    def test_rule_person_gives_up_an_out_of_reach_stick_at_once(self):
        r = ap.RulePerson(engine=None)
        row = dict(task="PickSkewer_7", ok=False, result="stopped: grasp rejected: actual hand is 7.3 cm from skewer_7")
        with mock.patch.object(rec, "ENABLED", False):
            r.note_result(row)
        self.assertEqual(r.bad_sticks, set())
        with mock.patch.object(rec, "ENABLED", True):
            r.note_result(dict(row, task="PickSkewer_8"))
        self.assertEqual(r.bad_sticks, {"skewer_person_8"})


class AssistanceTests(unittest.TestCase):
    def test_plate_blocked_and_out_of_reach(self):
        plate = fs.reach_assistance("stopped: no serving spot on the plate clear of the robot within a natural reach",
                                    {}, ["skewer_3"])  # fmt: skip
        self.assertEqual(plate["reason"], "plate_blocked")
        far = fs.reach_assistance("stopped: grasp rejected: actual hand is 7.3 cm from skewer_7", {"item": "skewer_7"}, [])
        self.assertEqual((far["reason"], far["target"]), ("approach_plan_failed", "skewer_7"))
        self.assertIsNone(fs.reach_assistance("stopped: could not bring the kiwi to the tip", {}, []))

    def test_the_model_person_sees_the_need_as_a_fact_not_a_request(self):
        """No-assign rule (release): the person's last_executor_result.assistance states the need as a fact; the
        row's "Ask your partner to ..." request is not shown (fruit_skewer.live_person.person_assistance)."""
        from cooke.tasks.fruit_skewer import live_person as sh

        plate = fs.reach_assistance("stopped: no serving spot on the plate clear of the robot within a natural reach",
                                    {}, ["skewer_3"])  # fmt: skip
        far = fs.reach_assistance("stopped: grasp rejected: actual hand is 7.3 cm from skewer_7", {"item": "skewer_7"}, [])
        held = fs.reach_assistance("stopped: grasp rejected: actual hand is 7.3 cm from board", {"on": "board"}, ["kiwi_1"])
        for row in (plate, far, held):
            shown = sh.person_assistance(row)
            self.assertNotIn("request", shown)
            self.assertNotIn("Ask your partner", json.dumps(shown))
            self.assertTrue(shown["need"].endswith("."))
            self.assertEqual(shown["retry_when"], row["retry_when"])
        self.assertIn("out of your reach from your side of the table", sh.person_assistance(far)["need"])
        self.assertIn("Where the item you hold goes", sh.person_assistance(held)["need"])
        self.assertIn("serving plate", sh.person_assistance(plate)["need"])


def skills_stub(state="idle", frames=(), queue=(), blocked=None, current=True, putting_down=False, track=None):
    human = SimpleNamespace(phase_name="p", blocked_reason=blocked, state=state, frames=list(frames), queue=list(queue),
                            putting_down=putting_down, attached={})  # fmt: skip
    cur = dict(task="SkewerPiece_kiwi_3", t_start=0.0, track=track or {}) if current else None
    return SimpleNamespace(human=human, current=cur, space=None)


class ActivityTests(unittest.TestCase):
    def act(self, **kw):
        return fs.FruitSkills.activity(skills_stub(**kw))

    def test_labels(self):
        self.assertEqual(self.act(current=False)["category"], "wait")
        self.assertEqual(self.act(state="moving", frames=[1])["category"], "active_work")
        settle = dict(kind="hold", name="let the hand settle")
        self.assertEqual(self.act(queue=[settle])["category"], "active_work")
        robot = dict(kind="hold", name="wait for the robot to let go")
        a = self.act(queue=[robot])
        self.assertEqual((a["category"], a["wait_reason"]), ("wait", "waiting_for_robot_release"))
        self.assertEqual(self.act(blocked="arrival timeout")["category"], "wait")
        self.assertTrue(self.act(state="moving", frames=[1], putting_down=True)["recovery"])
        self.assertFalse(self.act(queue=[robot], putting_down=True)["recovery"])


class ReleaseTests(unittest.TestCase):
    def test_release_required_fields(self):
        with mock.patch.object(motion_settings, "RELEASE_REQUIRED", False):
            self.assertEqual(fs.release_required("the piece"), {})
        with mock.patch.object(motion_settings, "RELEASE_REQUIRED", True):
            f = fs.release_required("the piece")
        self.assertTrue(f["required"])
        self.assertEqual(f["activity"], "wait")

    def test_release_check_refuses_far_from_the_spot(self):
        scene = SimpleNamespace(centre=lambda n: np.array([0.30, 0.10, 0.96]), pieces={"kiwi_2": "kiwi"})
        with mock.patch.object(motion_settings, "RELEASE_CHECK", True):
            phases = fs.lower_and_release(scene, "kiwi_2", "r", lambda h: np.array([0.40, 0.10, 0.95]), 0.006,
                                          lambda h: ["kiwi_2"], "onto your board")  # fmt: skip
        check = next(p for p in phases if p.get("name", "").endswith("over the spot?"))
        with self.assertRaises(fs.sk.SkillError):
            check["fn"](None)
        with mock.patch.object(motion_settings, "RELEASE_CHECK", True):
            near = fs.lower_and_release(SimpleNamespace(centre=lambda n: np.array([0.39, 0.10, 0.96]), pieces={}), "x",
                                        "r", lambda h: np.array([0.40, 0.10, 0.95]), 0.006, lambda h: ["x"], "n")
        next(p for p in near if p.get("name", "").endswith("over the spot?"))["fn"](None)


class RetryGuardTests(unittest.TestCase):
    def stub(self, attached=None, retries=0):
        human = SimpleNamespace(putting_down=False, attached=attached or {})
        return SimpleNamespace(human=human, current=dict(task="PickSkewer_7", retries=retries, track={}, info={}))

    def test_guards(self):
        with mock.patch.object(motion_settings, "SKILL_RECOVERY", True):
            retry = fs.FruitSkills._retry_current
            self.assertFalse(retry(self.stub(), "could not bring the kiwi to the tip", 1.0))
            self.assertFalse(retry(self.stub(retries=1), "grasp rejected: actual hand is 7 cm away", 1.0))
            self.assertFalse(retry(self.stub(attached={"kiwi_2": ("r",)}), "pose unreachable", 1.0))
        with mock.patch.object(motion_settings, "SKILL_RECOVERY", False):
            self.assertFalse(fs.FruitSkills._retry_current(self.stub(), "pose unreachable", 1.0))


class ActivityMetricTests(unittest.TestCase):
    def test_active_work_until_reads_the_intervals(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "episode.json").write_text(json.dumps(dict(time_origin_s=1.0, human=dict(skills=[]))))
        rows = [dict(event_type="human_activity", actor_id="human",
                     payload=dict(started_s=a, ended_s=b, category=c, phase="x")) for a, b, c in
                ((1.0, 11.0, "active_work"), (11.0, 15.0, "wait"), (15.0, 25.0, "recovery"), (25.0, 40.0, "active_work"))]
        with gzip.open(folder / "interfaces.jsonl.gz", "wt") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        self.assertAlmostEqual(fm.active_work_until(folder, 1000.0), 10 + 10 + 15)
        self.assertAlmostEqual(fm.active_work_until(folder, 29.0), 10 + 10 + 5)


if __name__ == "__main__":
    unittest.main()
