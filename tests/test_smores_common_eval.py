"""Offline common contracts; Slurm execution still required. No native/model proof."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


from scripts.run.smores import launch
from scripts.run.smores.run import Episode
from cooke.runtime.run_spec import ROOT, write_evaluation
from cooke.robot.model_robot import due
from cooke.robot.model_robot_providers import reasoning_trimmed, trimmed_text, windowed_images
from cooke.evaluation.human_rules import with_no_assign
import test_smores_grounded_runner as grounded_fixture


class CommonContracts(unittest.TestCase):
    def test_four_modes_actual_launch_and_human_wire_body(self):
        modes = ("latency-free-comm-on", "latency-free-comm-off", "latency-aware-comm-on", "latency-aware-comm-off")
        for mode in modes:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                path = write_evaluation("smores", mode, "argon", folder)
                args = NS(
                    condition="collab",
                    experiment=path,
                    out=Path(folder),
                    seed=0,
                    validate=True,
                    layout=None,
                    pnp_fallback=False,
                )
                with patch.dict(
                    os.environ, {"COOKE_ROBOT_API_PROVIDER": "wrong", "ROBOT_OPENROUTER_PROVIDER": "wrong"}
                ):
                    _, env, metadata = launch.command(args)
                self.assertNotIn("COOKE_ROBOT_API_PROVIDER", env)
                self.assertNotIn("ROBOT_OPENROUTER_PROVIDER", env)
                self.assertFalse([k for k in env if k.startswith("FRUIT_ROBOT_")])
                spec = metadata["resolved"]
                self.assertEqual(spec["timing"], "charged" if "aware" in mode else "free")
                self.assertEqual(spec["dialogue_enabled"], mode.endswith("comm-on"))
                self.assertEqual((spec["robot_calls"], spec["at_robot_call_cap"]), (400, "freeze"))
                self.assertEqual(
                    (spec["human_decisions"], spec["qwen_max_cost_usd"], spec["robot_max_cost_usd"]), (400, 5, 60)
                )
                self.assertEqual((spec["robot_replan_s"], spec["robot_image_max_bytes"]), (2, 24576))
                self.assertFalse(
                    [k for k in ("robot_image_window", "robot_text_trim", "robot_reasoning_trim") if spec.get(k)]
                )
                self.assertEqual(spec["initial_order"], "human_first")
                self.assertEqual(
                    (spec["qwen_model"], spec["human_max_tokens"], spec["qwen_reasoning"]),
                    ("qwen/qwen3.5-27b", 32768, "off"),
                )
                self.assertEqual(
                    spec["qwen_sampling"], dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
                )
                self.assertEqual(
                    (spec["qwen_provider"]["order"], spec["qwen_provider"]["only"]),
                    (["alibaba", "deepinfra"], ["alibaba", "deepinfra"]),
                )
                self.assertEqual(
                    (spec["robot_model"], spec["robot_api_model"]), ("gemini-openrouter", "google/gemini-4-argon")
                )

    def test_no_assign_prompt_provenance_and_schema_have_no_request_work_instruction(self):
        from cooke.human import human_policy as hp
        from scripts.run.smores.human_prompt import grounded_interface

        base = hp.system_prompt(
            "candidates",
            {"PlaceOnRack": "Place the held skewer on a rack."},
            "public recipe",
            "grid",
            public_task=True,
            task_family="smores",
            robot_timing="free",
            interface=grounded_interface(),
        )
        sources = {}
        on, off = with_no_assign(base, True, sources), with_no_assign(base, False, {})
        rule = (ROOT / "configs/prompts/person_comm_on.md").read_text().strip()
        self.assertTrue(on.endswith(rule))
        self.assertEqual(off, base)
        self.assertEqual(
            sources["configs/prompts/person_comm_on.md"],
            hashlib.sha256((ROOT / "configs/prompts/person_comm_on.md").read_bytes()).hexdigest(),
        )
        self.assertIn("do not ask it to do task work", hp.ACTOR_CONTRACT)
        self.assertIn("The robot chooses its own jobs and you do not assign them", hp.PARTNER_WORK)
        schema = json.dumps(hp.schema("candidates", ["PlaceOnRack"]))
        self.assertNotIn("Request robot work through", schema)
        self.assertNotIn("including requests you make", schema)
        self.assertIn("current private measured heating facts", on)
        self.assertIn("Speech repair is separate", on)

    def test_wire_window_drops_old_reasoning_details_preserves_tools_and_native_history(self):
        messages = []
        for k in range(10):
            messages += [
                dict(
                    role="user",
                    content=[
                        dict(type="text", text="turn-" + str(k)),
                        dict(type="image_url", image_url={"url": str(k)}),
                    ],
                ),
                dict(
                    role="assistant",
                    reasoning="think-" + str(k),
                    reasoning_details=[{"data": str(k)}],
                    tool_calls=[{"id": str(k), "function": {"name": "act"}}],
                ),
                dict(role="tool", tool_call_id=str(k), content="accepted"),
            ]
        original = deepcopy(messages)
        wire = reasoning_trimmed(trimmed_text(windowed_images(messages, 3, 6), 3, 6), 3, 6)
        for k in range(10):
            assistant = wire[3 * k + 1]
            self.assertEqual("reasoning_details" in assistant, k >= 6)
            self.assertEqual("reasoning" in assistant, k >= 6)
            self.assertEqual(assistant["tool_calls"], original[3 * k + 1]["tool_calls"])
            self.assertEqual(wire[3 * k + 2], original[3 * k + 2])
        self.assertEqual(messages, original)

    def test_free_and_charged_response_application_keep_distinct_simulated_time(self):
        job = NS(join=Mock(), is_alive=lambda: False)
        pending = dict(thread=job, t_issue=3.0, latency=2.0)
        self.assertTrue(due(pending, 3.0, ("free", None)))
        self.assertFalse(due(pending, 4.99, ("charged", None)))
        self.assertTrue(due(pending, 5.0, ("charged", None)))

    def test_freeze_uses_measured_pose_and_never_home(self):
        events = Mock()
        model = NS(jnt_bodyid=[0], joint=lambda name: NS(id=0, qposadr=[0]))
        robot = NS(request_enabled=True, run=NS(calls=400), executor=NS(tracker=NS(body_arm=[0])))
        e = NS(
            robot_frozen=False,
            robot=robot,
            actuators={"arm_joint": [0]},
            c=NS(model=model, data=NS(qpos=[0.37])),
            robot_controls={0: -2.0},
            recorder=NS(event=events),
            spec={"robot_calls": 400},
        )
        Episode.freeze_robot(e, 1.0, "call_cap")
        self.assertEqual(e.robot_controls, {0: 0.37})
        self.assertEqual((e.robot_frozen, e.robot_frozen_at, e.robot_stop), (True, 1.0, "call_cap"))
        events.assert_called_once()

    def test_grounded_comm_on_delivery_and_off_silence_remain(self):
        helper = grounded_fixture.GroundedRunner()
        traces = []
        for enabled in (True, False):
            runner, calls, observations, sent = helper.runner(communication=enabled)
            runner.human_control(100.0)
            traces.append(calls)
            self.assertEqual(bool(sent), enabled)
            self.assertTrue(runner.command_results[-1]["command_receipt"]["accepted"])
        self.assertEqual(traces[0], traces[1])


if __name__ == "__main__":
    unittest.main()
