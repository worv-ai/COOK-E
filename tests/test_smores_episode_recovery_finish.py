"""Episode teardown with the production executor, recorder and compiled contacts."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from scripts.run.smores.run import Episode, GoalHold
from cooke.human.contact_rules import ContactPolicy
from cooke.runtime.episode_runtime import Recorder
from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease
from cooke.tasks.smores.adapter import SmoresTaskExecutor


@dataclass
class Goal:
    satisfied: bool = False


class EpisodeRecoveryFinish(unittest.TestCase):
    def exercise(self, exit_kind):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "benchmark.json").write_text(json.dumps(dict(task="smores")))
            model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
              <body name="a"><freejoint/><geom name="a" size=".02" mass=".01"/></body>
              <body name="b" pos=".03 0 0"><freejoint/><geom name="b" size=".02" mass=".01"/></body>
              <body name="c" pos="1 0 0"><freejoint/><geom name="c" size=".02" mass=".01"/></body>
              <body name="d" pos="1.03 0 0"><freejoint/><geom name="d" size=".02" mass=".01"/></body>
            </worldbody></mujoco>''')
            data = mujoco.MjData(model)
            policy = ContactPolicy(model)
            self.assertIsNotNone(policy.native)
            recorder = Recorder(out, model, numeric_providers={"smores_dose": (["held"], lambda: [12.5])})
            policy.record_to(recorder, data)
            runtime_events = []
            lease = HumanRecoveryPairLease(policy, "fixture", [(0, 1)], actor="human", phase="recover",
                emit=lambda kind, **row: runtime_events.append(dict(kind=kind, **row))).begin(0., "fixture")
            policy.set_pairs(("robot", "grasp"), [(2, 3)])
            policy.allow(("robot", "task"), [(0, 2)])
            policy.owners["held"] = "human"
            attached = {"held": object()}
            cleanup_calls = []
            human = NS(recovery_pair_lease=lease, recovery_pair_lifecycle=True, attached=attached, log=[],
                       putdown_motion_context=NS(cleanup=lambda h: cleanup_calls.append(h)),
                       phase_name="recover", state="idle", frames=[], queue=[], blocked_reason=None)
            executor = SmoresTaskExecutor.__new__(SmoresTaskExecutor)
            executor.human, executor.model, executor.data = human, model, data
            executor.current, executor.pending_pnp_fallback, executor.pnp_replay = None, None, None
            thermal = dict(dose=12.5, fallen=False)
            native_goal = dict(satisfied=False, completed=0)
            runtime = NS(events=runtime_events, task_id="smores_flat", goal=lambda: dict(native_goal),
                         heat=NS(record=lambda: dict(thermal)), heat_report=lambda: dict(thermal),
                         goal_version="fixture", sessions=NS(state={}), items=["held"], item_fallen=lambda key: False)
            episode = Episode.__new__(Episode)
            episode.c = NS(model=model, data=data, executor=executor, policy=policy, runtime=runtime,
                           rules=NS(goal=lambda: Goal()))
            episode.args = NS(out=out, native_check=False, native_models=False, seed=0)
            episode.spec = dict(sim_cap_s=1., wall_cap_min=1, robot_calls=150)
            if exit_kind == "wholecap":
                episode.spec["at_robot_call_cap"] = "stop"
            episode.started, episode.next_control = time.monotonic(), 0.
            episode.recorder, episode.hold = recorder, GoalHold(2)
            episode.events, episode.raw = (out / "events.jsonl").open("w"), (out / "actor-diagnostics.jsonl").open("w")
            episode.event_cursor, episode.raw_previous, episode.raw_next = 0, None, 0.
            episode.stop, episode.error, episode.api_failure = "sim_cap", None, None
            episode.human_decisions, episode.human_paused, episode.robot_frozen = 0, False, False
            episode.robot, episode.qwen, episode.views, episode.observer = None, None, None, None
            episode.atomic_results, episode.command_results, episode.goal_progress = [], [], []
            episode.goal, episode.robot_controls, episode.actuators = "fixture", {}, {}
            episode.talk = NS(log=lambda: [])
            episode.joint_budget = None
            snapshot = {key: getattr(data, key).copy() for key in ("qpos", "qvel", "ctrl", "eq_active")}
            masks = model.geom_contype.copy(), model.geom_conaffinity.copy()
            permissions = dict(policy.permissions)

            def control():
                if exit_kind == "callcap":
                    episode.robot = NS(run=NS(calls=150, decisions=[]), max_calls=150, request_enabled=True,
                                       finish=lambda **kw: None, render=NS(close=lambda: None),
                                       executor=NS(busy=False))
                    episode.freeze_robot(0., "call_cap")
                    self.assertTrue(lease.active, "Human continues after Robot freezes")
                    self.assertFalse(episode.robot.request_enabled)
                    episode.stop = "wall_limit"
                elif exit_kind == "wholecap":
                    episode.robot = NS(run=NS(calls=150, decisions=[], pending=dict(k=150,
                        thread=NS(join=Mock()), result=({"move_eef": {}}, {"cost_usd": .01}))),
                        max_calls=150, request_enabled=True, finish=lambda **kw: None,
                        render=NS(close=lambda: None), executor=NS(busy=False))
                    self.assertTrue(episode.robot_call_cap_boundary(float(data.time)))
                    self.assertTrue(lease.active, "boundary restores during ordinary finish, before final state")
                elif exit_kind == "ordinary":
                    episode.stop = "success"
                elif exit_kind == "exception":
                    raise ValueError("declared control error")
                return False

            episode.control = control
            original_state = recorder.state
            def final_state(*args, **kwargs):
                self.assertFalse(lease.active)
                self.assertIsNone(human.recovery_pair_lease)
                self.assertNotIn(lease.owner, policy.exclusions)
                self.assertEqual(policy.exclusions[("robot", "grasp")], {(2, 3)})
                self.assertEqual(policy.permissions, permissions)
                mujoco.mj_forward(model, data)
                pairs = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in data.contact}
                self.assertIn((0, 1), pairs)
                self.assertNotIn((2, 3), pairs)
                return original_state(*args, **kwargs)

            try:
                with patch.object(recorder, "state", side_effect=final_state), \
                     patch("scripts.run.smores.native.physics", side_effect=AssertionError("no physics")) as physics:
                    if exit_kind == "exception":
                        with self.assertRaisesRegex(ValueError, "declared control"):
                            episode.run()
                    else:
                        episode.run()
                    physics.assert_not_called()
                self.assertEqual(cleanup_calls, [human])
                self.assertIs(human.attached, attached)
                self.assertEqual(policy.owners, {"held": "human"})
                for key, value in snapshot.items():
                    np.testing.assert_array_equal(getattr(data, key), value)
                np.testing.assert_array_equal(model.geom_contype, masks[0])
                np.testing.assert_array_equal(model.geom_conaffinity, masks[1])
                saved = json.loads((out / "episode.json").read_text())
                self.assertEqual(saved["thermal"], thermal)
                self.assertEqual(saved["native_goal"], native_goal)
                self.assertEqual(saved["stop"], dict(callcap="wall_limit", wholecap="robot_call_cap",
                    ordinary="success", exception="exception")[exit_kind])
                if exit_kind == "callcap":
                    self.assertEqual((saved["robot_stop"], saved["robot_frozen_at_s"]), ("call_cap", 0.))
                if exit_kind == "wholecap":
                    episode.robot.run.pending["thread"].join.assert_called_once()
                    self.assertEqual(saved["robot_call_cap_stop"]["actual_calls"], 150)
                    self.assertEqual(saved["robot_call_cap_stop"]["termination_scope"], "whole_episode")
                    self.assertFalse(saved["robot_call_cap_drain"]["response_applied"])
                    self.assertEqual(saved["robot_call_cap_drain"]["result"][1]["cost_usd"], .01)
                    self.assertEqual(saved["robot_call_limit"]["after_cap"], "stop whole episode; no further physics")
                    self.assertFalse(saved["success"])
                    self.assertFalse(saved["robot_frozen"])
                self.assertEqual([r["event"] for r in map(json.loads, (out / "events.jsonl").read_text().splitlines())], ["begin", "end"])
                with gzip.open(out / "interfaces.jsonl.gz", "rt") as stream:
                    changes = [json.loads(line) for line in stream]
                self.assertTrue(any(row.get("payload", {}).get("removed") == [[0, 1]] for row in changes))
                if exit_kind == "wholecap":
                    cap = next(row for row in changes if row.get("event_type") == "robot_call_cap_stop")
                    self.assertEqual(cap["actor_id"], "robot")
                    self.assertEqual(cap["payload"]["actual_calls"], 150)
                    self.assertEqual(cap["payload"]["termination_scope"], "whole_episode")
                metrics = json.loads((out / "metrics.json").read_text())
                self.assertIsNone(metrics["runs"][0]["AUC"])
                executor.close()
                self.assertEqual(cleanup_calls, [human])
            finally:
                recorder.close(float(data.time))
                episode.events.close()
                episode.raw.close()
                executor.close()
                policy.close()

    def test_all_episode_exit_paths_restore_before_final_recording(self):
        for exit_kind in ("ordinary", "callcap", "wholecap", "exception"):
            with self.subTest(exit_kind=exit_kind):
                self.exercise(exit_kind)


if __name__ == "__main__":
    unittest.main()
