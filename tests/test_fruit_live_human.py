"""The fruit person on the human rollout setting (fruit_skewer.live_person, opt-in FRUIT_PERSON_HUMAN=live):
his response format and validation, speech only for accepted commands, the wait / rejected-start timing, and no
sandwich text in the fruit prompt. No scene and no model server: the engine and the client are stand-ins."""

import json
import tempfile
import unittest
from pathlib import Path

from cooke.tasks.fruit_skewer import live_person as shh

TASKS = {"PickSkewer_3": "", "PickSkewer_4": "no natural stance", "SkewerPiece_kiwi_3": "hold a skewer first"}


class Engine:
    profile = dict(skewers=[["pineapple", "orange", "kiwi"]], must_not=[], people=["Sam"], strict=[[]], differs=[])
    scene = None

    def feasible(self):
        return dict(TASKS)


def state(t=10.0, finished=False):
    return dict(
        t=t,
        skewers={"skewer_3": dict(where="holder_shared", owner="shared", stack=[], served=False)},
        person_holds=[],
        pieces={},
        stock={"kiwi": 4},
        robot_holds=[],
        verdict=dict(finished=finished),
    )


def answer(command, speech=None):
    return dict(
        text=json.dumps(
            dict(
                assessment="a",
                partner_work=[],
                intent="b",
                command=command,
                goal_complete=False,
                partner_message=speech,
            )
        ),
        prompt_tokens=1,
    )


class Client:
    def __init__(self, *replies):
        self.replies = list(replies)

    def __call__(self, body):
        return self.replies.pop(0)


def policy(client, said):
    folder = Path(tempfile.mkdtemp())
    return shh.LiveFruitPolicy(
        Engine(), folder, "http://unused", world=None, client=client, family=True, say=lambda text, t: said.append(text)
    )


class LiveFruitHumanTests(unittest.TestCase):
    def test_prompt_has_no_sandwich_text(self):
        text = shh.fruit_system_prompt(False, True, False)
        for word in ("sandwich", "turkey", "tomato", "toaster", "bread", "guest", "put_down"):
            self.assertNotIn(word, text)
        self.assertIn("Shared goal: Work together to make the fruit skewers", text)

    def test_charged_timing_reaches_his_prompt(self):
        folder = Path(tempfile.mkdtemp())
        charged = shh.LiveFruitPolicy(
            Engine(), folder, "http://unused", world=None, client=Client(None), family=True, robot_timing="charged"
        )
        self.assertIn("The world keeps moving while the robot thinks.", charged.prompt)
        self.assertIn("Physics also pauses while the robot thinks.", policy(Client(None), []).prompt)

    def test_start_speech_waits_for_the_executor(self):
        said = []
        pol = policy(
            Client(
                answer(
                    dict(type="start_task", task_id="PickSkewer_3", duration_s=None, destination=None),
                    "I'll take a skewer.",
                )
            ),
            said,
        )
        self.assertEqual(pol.next(state()), "PickSkewer_3")
        self.assertEqual(said, [])
        pol.started("PickSkewer_3", None, 10.0)
        self.assertEqual(said, ["I'll take a skewer."])
        self.assertTrue(pol.history[-1]["accepted"])

    def test_rejected_start_drops_speech_and_asks_the_idle_interval_later(self):
        said = []
        pol = policy(
            Client(
                answer(
                    dict(type="start_task", task_id="PickSkewer_3", duration_s=None, destination=None), "Taking it now."
                )
            ),
            said,
        )
        pol.next(state(t=11.2))
        pol.started("PickSkewer_3", "the skewer moved", 11.2)
        self.assertEqual(said, [])
        self.assertEqual(pol.resume_at, 11.2 + 5.0)
        self.assertFalse(pol.history[-1]["accepted"])

    def test_wait_uses_its_duration_and_speaks(self):
        said = []
        pol = policy(
            Client(answer(dict(type="wait", task_id=None, duration_s=4.0, destination=None), "Go ahead.")), said
        )
        self.assertEqual(pol.next(state(t=20.0)), "wait")
        self.assertEqual(pol.resume_at, 24.0)
        self.assertEqual(said, ["Go ahead."])

    def test_unavailable_task_is_repaired_then_held(self):
        said = []
        bad = answer(dict(type="start_task", task_id="PickSkewer_4", duration_s=None, destination=None), "Hi.")
        pol = policy(Client(bad, bad), said)
        self.assertEqual(pol.next(state(t=7.0)), "wait")
        self.assertEqual(said, [])
        self.assertEqual(pol.resume_at, 7.0 + 5.0)
        self.assertEqual(pol.rows[-1]["source"], "invalid_output_hold")

    def test_finished_order_ends_without_a_call(self):
        pol = policy(Client(), [])
        self.assertIsNone(pol.next(state(finished=True)))

    def test_observation_has_his_fields(self):
        pol = policy(Client(), [])
        obs = pol.observation(state(), None)
        for key in (
            "observation_id",
            "running_skill",
            "current_execution",
            "human_engine",
            "partner_messages",
            "recent_dialogue",
            "command_history",
        ):
            self.assertIn(key, obs)
        eng = obs["human_engine"]
        self.assertEqual(eng["available_tasks"], ["PickSkewer_3"])
        self.assertEqual(eng["blocked_tasks"]["PickSkewer_4"], "no natural stance")
        self.assertIn("order", eng)


if __name__ == "__main__":
    unittest.main()
