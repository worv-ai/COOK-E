"""molmoact2+planner (cooke/robot/vla_robot_seat.py): VLA + planner as molmoact2+astra, the planner
the person's Qwen with the State Engine summary. No GPU, no network: the planner on a stub control and summary."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cooke.robot import eef_interface as ex  # noqa: E402
from cooke.robot import model_robot_vla as mrv  # noqa: E402
from cooke.runtime import talk_channel  # noqa: E402
from cooke.robot import vla_robot_seat as vs  # noqa: E402


class StubSummary(vs.TaskSummary):
    task = "stub"

    def summary(self):
        return dict(completed_steps=["canape_1/base"], remaining_steps=["canape_1/ham"],
                    held={"the person": ["ham_h_1"]})  # fmt: skip


def stub_control(folder):
    conversation = ex.Conversation("make canapes")
    conversation.observe(ex.Observation("Instruction: make canapes\nstep 0", "state", "The person said: hi"), 0, {})
    conversation.answer(dict(tool="instruct_vla"), "The VLA runs 'x' for up to 4 s.")
    conversation.observe(ex.Observation("Instruction: make canapes\nThe VLA ran 'x' for 4.0 s", "s", "ended"), 4, {})
    run = SimpleNamespace(t0=0.0, log_dir=Path(folder), history=[], conversation=conversation)
    return SimpleNamespace(run=run, data=SimpleNamespace(time=3.0))


def answer(text="pick up the cracker on the right", duration=4, say=None, talk=False):
    out = dict(tool="instruct_vla", instruct_vla=dict(text=text, duration_s=duration, note="n"))
    if talk:
        out["say"] = say
    return json.dumps(out)


class Planner(unittest.TestCase):
    def make(self, folder, brain=None):
        planner = vs.SeatBrainPlanner(standin=True, steps=["pick up a cracker", "put it on the plate"])
        planner.bind(stub_control(folder))
        planner.attach(StubSummary())
        planner.tool_description = mrv.INSTRUCT_DESCRIPTION
        if brain is not None:
            planner.standin, planner.brain = False, brain
        return planner

    def test_standin_uses_the_agents_tool_and_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            planner = self.make(folder)
            schema = mrv.instruct_schema()
            args, meta = planner.decide("ROBOT INTERFACE\n...", None, [b"jpeg"], schema)
            self.assertEqual(args["tool"], "instruct_vla")
            self.assertEqual(args["instruct_vla"]["text"], "pick up a cracker")
            self.assertNotIn("say", args)
            self.assertEqual(meta["tokens"]["cost_usd"], 0.0)
            row = json.loads((Path(folder) / "planner_decisions.jsonl").read_text().splitlines()[0])
            self.assertIn("CURRENT OBSERVATION\nInstruction: make canapes", row["user"])
            self.assertIn("STATE ENGINE SUMMARY", row["user"])
            self.assertIn("remaining_steps", row["user"])
            self.assertIn("EARLIER TURNS", row["user"])
            self.assertIn("The person said: hi", row["user"])
            system = (Path(folder) / "planner_system_prompt.txt").read_text()
            self.assertTrue(system.startswith("ROBOT INTERFACE"))
            self.assertIn(mrv.INSTRUCT_DESCRIPTION, system)
            self.assertFalse(hasattr(planner, "done"))

    def test_talk_says_and_repairs_once(self):
        replies = ["not json", answer(say="I'll take the crackers on my side.", talk=True)]
        seen = []

        def brain(system, user, images, schema, retry=None):
            seen.append(retry)
            return replies[len(seen) - 1], dict(cost_usd=0.004, usage=dict(input=100, output=20))

        with tempfile.TemporaryDirectory() as folder:
            planner = self.make(folder, brain)
            args, meta = planner.decide("", None, [], talk_channel.extend_schema(mrv.instruct_schema()))
        self.assertIsNone(seen[0])
        self.assertIn("not a JSON object", seen[1][1])
        self.assertEqual(args["say"], "I'll take the crackers on my side.")
        self.assertAlmostEqual(meta["tokens"]["cost_usd"], 0.008)

    def test_two_invalid_answers_hold(self):
        def brain(system, user, images, schema, retry=None):
            return json.dumps(dict(tool="move_eef")), dict(cost_usd=0.001, usage={})

        with tempfile.TemporaryDirectory() as folder:
            args, meta = self.make(folder, brain).decide("", None, [], mrv.instruct_schema())
        self.assertIsNone(args["instruct_vla"]["text"])
        self.assertAlmostEqual(meta["tokens"]["cost_usd"], 0.002)

    def test_failed_call_keeps_the_billed_cost(self):
        class Meter:
            cost_usd = 0.0

        class Brain:
            chat = SimpleNamespace(meter=Meter(), spend_summary=lambda: {})
            calls = 0

            def __call__(self, system, user, images, schema, retry=None):
                self.calls += 1
                Meter.cost_usd += 0.005
                if self.calls == 2:
                    raise RuntimeError("provider failed")
                return "```json\n{\"tool\": \"nope\"}\n```", dict(cost_usd=0.004, usage={})

        with tempfile.TemporaryDirectory() as folder:
            planner = self.make(folder, Brain())
            with self.assertRaises(RuntimeError) as caught:
                planner.decide("", None, [], mrv.instruct_schema())
        self.assertAlmostEqual(caught.exception.meta["tokens"]["cost_usd"], 0.010)
        self.assertAlmostEqual(planner.cost, 0.010)

    def test_no_summary_is_an_error(self):
        planner = vs.SeatBrainPlanner(standin=True)
        with self.assertRaises(RuntimeError):
            planner.decide("", None, [], mrv.instruct_schema())

    def test_holder_words(self):
        self.assertEqual(vs.held_by({"prop_ham_1": ("robot", "left"), "cup": ("person", "r"), "x": None}),
                         {"you (the robot)": ["ham_1"], "the person": ["cup"]})  # fmt: skip


class QwenWire(unittest.TestCase):
    """The paid brain's request on a fake transport: the person's model and settings, the agents' tool schema."""

    def test_request_and_cost(self):
        sent = []

        class Response:
            status_code = 200

            def __init__(self, payload):
                self.payload = payload

            def json(self):
                return self.payload

        class Session:
            def post(self, url, data, headers, timeout):
                sent.append(json.loads(data))
                return Response(dict(choices=[dict(message=dict(content=answer()), finish_reason="stop")],
                                     usage=dict(prompt_tokens=4000, completion_tokens=900, cost=0.0031),
                                     model="qwen/qwen3.5-27b", provider="Alibaba"))  # fmt: skip

        from cooke.runtime.run_spec import shared_settings

        human = shared_settings()["human"]
        with tempfile.TemporaryDirectory() as folder:
            planner = vs.SeatBrainPlanner(standin=True)
            planner.brain, planner.standin = vs._QwenBrain(5.0, key="test-not-a-key", session=Session()), False
            planner.bind(stub_control(folder))
            planner.attach(StubSummary())
            jpeg = bytes.fromhex("ffd8ffe000104a464946") + b"0" * 64
            args, meta = planner.decide("ROBOT INTERFACE", None, [jpeg, jpeg, jpeg], mrv.instruct_schema())
        body = sent[0]
        self.assertEqual(body["model"], human["model"])
        self.assertEqual(body["response_format"]["json_schema"]["schema"]["properties"]["tool"]["enum"],
                         ["instruct_vla"])  # fmt: skip
        user = next(m for m in body["messages"] if m["role"] == "user")
        self.assertEqual(sum(part["type"] == "image_url" for part in user["content"]), 3)
        self.assertEqual(body["provider"]["order"], human["provider"]["order"])
        self.assertEqual(args["instruct_vla"], dict(text="pick up the cracker on the right", duration_s=4, note="n"))
        self.assertAlmostEqual(meta["tokens"]["cost_usd"], 0.0031)
        self.assertEqual(meta["tokens"]["input"], 4000)


class Routing(unittest.TestCase):
    def test_names(self):
        self.assertEqual(mrv.VLA_MODES, ("molmoact2", "molmoact2+planner", "molmoact2+astra",
                                         "pi05", "pi05+planner", "pi05+astra"))  # fmt: skip
        self.assertIsNone(mrv.agent_route("molmoact2+planner"))
        self.assertEqual(mrv.agent_route("molmoact2+astra"), "astra")
        self.assertTrue(mrv.seat_planner("molmoact2+planner") and mrv.seat_planner("pi05+planner"))
        self.assertFalse(mrv.seat_planner("molmoact2+astra") or mrv.seat_planner("molmoact2"))
        self.assertEqual(mrv.seat_cap("molmoact2+planner"), 5.0)

    def test_robot_control_builds_the_planner(self):
        with mock.patch.object(mrv, "VlaAgentControl") as control, mock.patch.object(vs, "SeatBrainPlanner") as planner:
            mrv.robot_control("c", "yam", "molmoact2+planner", vla={"url": "u"}, timing=("charged", None))
        args, kwargs = control.call_args
        self.assertEqual(args[2], "planner")
        self.assertIs(kwargs["provider"], planner.return_value)
        planner.assert_called_once_with(cap_usd=5.0, timing="charged")

    def test_attach_seat(self):
        planner = vs.SeatBrainPlanner(standin=True)
        control = SimpleNamespace(_provider=planner, provider=None)
        mrv.attach_seat(control, StubSummary())
        self.assertIsInstance(planner.task_summary, StubSummary)
        with self.assertRaises(ValueError):
            mrv.attach_seat(SimpleNamespace(_provider=object(), provider=None), StubSummary())

    def test_every_task_and_mode_has_an_experiment(self):
        from cooke.runtime.run_spec import evaluation_experiment

        for task in ("canape", "sandwich", "cleanup", "fruit-skewer", "smores"):
            for mode in ("latency-free-comm-on", "latency-aware-comm-off"):
                doc = evaluation_experiment(task, mode, "molmoact2+planner")
                self.assertEqual(doc["agents"]["robot"]["model"], "molmoact2+planner")

    def test_hold_rule_is_the_agents(self):
        import inspect

        self.assertNotIn("hold_s\")", inspect.getsource(mrv.VlaAgentControl._collect))


if __name__ == "__main__":
    unittest.main()
