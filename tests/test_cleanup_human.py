"""Kitchen Cleanup's person on the shared QwenHuman: same request path as the other tasks, Cleanup's own words."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.tasks.cleanup import person as ch
from cooke.human import human_policy as hp
from cooke.tasks.cleanup.collab import JOBS_SHOWN, PERSON_TAKE, StopRun

SPEC = dict(instructions=dict(person=["Bottles go in the bins."]), robot_note="A robot works on the other side.")


class Engine:
    state = dict(holders={})

    def observation_view(self):
        return dict(cup="on the table")


def agent(current=None):
    skills = SimpleNamespace(current=current, results=[dict(task="Sweep_a", ok=True, task_satisfied=True)],
                             tasks=dict(Sweep_a="sweep the crumbs", Wipe_b="wipe the stain"),
                             human=SimpleNamespace(body=SimpleNamespace(held=dict(l=None, r="cup"))))  # fmt: skip
    return SimpleNamespace(skills=skills, engine=Engine())


def selector(folder, client=None, language=True, context=None, views=None, **options):
    with mock.patch.multiple(ch, instructions=lambda spec, who, **_: spec["instructions"][who], person_pass=lambda spec: "",
                             person_take=lambda spec: PERSON_TAKE.format(where="over the table")):  # fmt: skip
        return ch.SharedHumanSelector(
            folder, SPEC, language, catalogue=dict(Sweep_a="sweep", Wipe_b="wipe"), context=context or (lambda: {}),
            views=views or (lambda: ["previous.jpg", "current.jpg"]), client=client or ch.RehearsalClient(language),
            **options,
        )  # fmt: skip


class Prompt(unittest.TestCase):
    def test_shared_blocks_with_cleanup_words(self):
        with tempfile.TemporaryDirectory() as folder:
            prompt = selector(folder).system
        for shared in (hp.ACTOR_CONTRACT, hp.DECISION_OUTPUTS, hp.IMAGES, hp.PARTNER_WORK):
            self.assertIn(shared, prompt)
        self.assertIn("Bottles go in the bins.", prompt)
        self.assertIn(ch.GOAL, prompt)
        for sandwich in ("toaster", "toast", "top bread", "filling", "guest", "dish name"):
            self.assertNotIn(sandwich, prompt)

    def test_the_card_names_only_fields_qwenhuman_has(self):
        with tempfile.TemporaryDirectory() as folder:
            prompt = selector(folder).system
        self.assertIn("answer it in partner_message", prompt)
        for old in ("ask_robot", "robot_said", "you_asked", '"say"', "in say"):
            self.assertNotIn(old, prompt)

    def test_the_card_never_tells_him_to_give_the_robot_a_job(self):
        """The no-assign / quiet rules (release): the H-R and the Qwen H-H talk cards have no "give it one of
        the remaining jobs" sentence; the shared rules say how to answer "what should I do?"."""
        with tempfile.TemporaryDirectory() as folder:
            prompt = selector(folder).system
        self.assertNotIn("remaining jobs", prompt)
        self.assertNotIn("give it one of", prompt)
        self.assertIn("most helpful", prompt)
        with mock.patch.object(ch, "instructions", lambda spec, who, **_: spec["instructions"][who]):
            pair = ch.card(SPEC, True, "the other person")
        self.assertNotIn("remaining jobs", pair)
        self.assertNotIn("give them one of", pair)

    def test_a_changed_shared_text_is_an_error(self):
        with self.assertRaises(ValueError):
            ch.swap("nothing to replace", (("sandwich words", ""),))

    def test_silent_mode_says_communication_is_off(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("Communication is disabled.", selector(folder, language=False).system)

    def test_the_turn_text_has_no_sandwich_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder)
            text = human.q.user_text(human.observation(agent(), "person", ["Sweep_a"], dict(t=1.0)))
        for sandwich in ("dish name", "toast level", "recipe details"):
            self.assertNotIn(sandwich, text)


class Decisions(unittest.TestCase):
    def test_the_person_sees_the_tool_notes_and_a_short_job_list(self):
        jobs = {f"job_{i}": "a job" for i in range(JOBS_SHOWN + 5)}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ch, "tool_notes", lambda skills: ["not yet"]):
            talk = selector(folder, context=lambda: dict(remaining_jobs=jobs))
            silent = selector(folder, language=False, context=lambda: dict(remaining_jobs=jobs))
            seen = talk.observation(agent(), "person", ["Sweep_a"], {})["human_engine"]
            quiet = silent.observation(agent(), "person", ["Sweep_a"], {})["human_engine"]
        self.assertEqual(seen["notes"], ["not yet"])
        self.assertNotIn("remaining_jobs", seen)
        self.assertNotIn("notes", quiet)
        self.assertNotIn("remaining_jobs", quiet)

    def test_the_model_gets_both_camera_grids_and_starts_a_task(self):
        client = ch.RehearsalClient(True)
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, client, max_new_tokens=32768)
            chosen, reason = human.bind(agent(), {}, dict(t=2.0))("person", ["person:Sweep_a"], None, None, None)
        self.assertEqual(chosen, "person:Sweep_a")
        self.assertIn("qwen", reason)
        self.assertEqual(client.requests[0], dict(images=["previous.jpg", "current.jpg"], max_new_tokens=32768))
        self.assertEqual(human.last_choice["say"], "I am working on my side of the table.")
        self.assertIsInstance(human.q, hp.QwenHuman)

    def test_a_task_not_offered_is_repaired_then_held(self):
        def client(body):
            answer = dict(assessment="a", partner_work=[], intent="b", goal_complete=False, partner_message=None,
                          command=dict(type="start_task", task_id="Wipe_b", duration_s=None, destination=None))  # fmt: skip
            return dict(text=json.dumps(answer), answer_text=json.dumps(answer), prompt_tokens=0)

        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, client)
            chosen, _ = human.bind(agent(), {}, dict(t=2.0))("person", ["person:Sweep_a"], None, None, None)
        self.assertIsNone(chosen)
        self.assertEqual(human.fallbacks, 1)
        self.assertIs(human.last_choice["wait"], True)

    def test_a_wait_comes_back_after_the_shared_interval(self):
        def client(body):
            answer = dict(assessment="a", partner_work=[], intent="b", goal_complete=False, partner_message=None,
                          command=dict(type="wait", task_id=None, duration_s=None, destination=None))  # fmt: skip
            return dict(text=json.dumps(answer), answer_text=json.dumps(answer), prompt_tokens=0)

        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, client)
            human.bind(agent(), {}, dict(t=2.0))("person", ["person:Sweep_a"], None, None, None)
        self.assertEqual(human.last_choice["resume_s"], hp.DEFAULT_WAIT_S)

    def test_an_idle_person_with_nothing_to_start_is_asked_the_idle_interval_after_his_turn(self):
        """The shared idle re-ask (settings.yaml human.idle_interval_s; the shared re-ask rule): with
        no job to start and no robot line he is still asked when the wait he chose ends (the stand-in waits
        DEFAULT_WAIT_S), else the idle interval after his last turn (not on fixed boundaries from the start), so he can
        state a need (quiet rule (d)); formerly, Cleanup never asked him."""
        client = ch.RehearsalClient(True)
        idle = hp.DEFAULT_WAIT_S
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, client)
            asked = []
            for t in (0.3, 0.55, idle, idle + 0.3, idle + 0.55, 2 * idle + 0.4):
                n = len(client.requests)
                chosen, reason = human.bind(agent(), {}, dict(t=t))("person", [], None, None, None)
                self.assertIsNone(chosen)
                asked.append(len(client.requests) > n)
        self.assertEqual(asked, [True, False, False, True, False, True])
        self.assertIs(human.last_choice["wait"], True)
        held = agent()
        held.block_hold, held.fails, held.total_fails, held.max_fails = {"Sweep_a"}, {}, {}, 2
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, client)
            n = len(client.requests)
            human.bind(held, {}, dict(t=20.0))("person", [], None, None, None)
            self.assertEqual(len(client.requests), n)
            held.block_hold = set()
            human.bind(held, {}, dict(t=20.0))("person", [], None, None, None)
            self.assertEqual(len(client.requests), n + 1)

    def test_a_running_skill_answers_without_starting_another(self):
        said = lambda: dict(robot_said=[dict(t=1.0, text="Can you help?")], busy="sweep")  # noqa: E731
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, context=said)
            choice = human.reply(agent(dict(task="Sweep_a")), "person", dict(t=3.0))
            observation = human.q.turns[-1]["observation"]
        self.assertIsNone(choice["task"])
        self.assertEqual(observation["running_skill"], "Sweep_a")
        self.assertEqual(observation["partner_messages"][0]["text"], "Can you help?")
        self.assertEqual(observation["own_state"]["hands"]["right"]["holding"], "cup")

    def test_nothing_to_do_and_nothing_heard_makes_no_call_before_the_next_boundary(self):
        client = ch.RehearsalClient(True)
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, client)
            human.idle_due = ch.IDLE_ASK_S
            chosen, reason = human.bind(agent(), {}, dict(t=2.0))("person", [], None, None, None)
        self.assertIsNone(chosen)
        self.assertEqual(reason, "idle: no executable task")
        self.assertEqual(client.requests, [])

    def test_the_call_cap_ends_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            human = selector(folder, max_calls=0)
            with self.assertRaises(StopRun):
                human.bind(agent(), {}, dict(t=2.0))("person", ["person:Sweep_a"], None, None, None)


if __name__ == "__main__":
    unittest.main()
