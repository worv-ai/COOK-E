"""Applied controls and launch conditions survive module boundary changes."""

import importlib.util
import gzip
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cooke.runtime.episode_runtime import Recorder

ROOT = Path(__file__).resolve().parents[1]


class InterfaceTest(unittest.TestCase):
    def test_conflict_audit_after_candidate_policy_cleanup(self):
        spec = importlib.util.spec_from_file_location("hybrid_audit", ROOT / "scripts/run/hybrid_run.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        episode = runner.Episode.__new__(runner.Episode)
        episode.skills = SimpleNamespace(current=dict(task="PlaceBottomBread_brown", t_start=0))
        episode.hp = SimpleNamespace(task_ingredient=lambda task: "bread")
        episode._robot_held = lambda: [
            ("left", dict(name="slice", kind="bread", ingredient="bread_brown", colour="brown"))
        ]
        episode._conflict_seen, episode.lock_conflicts, episode.t0 = set(), [], 0
        episode.note_lock_conflicts(1)
        episode.note_lock_conflicts(2)
        self.assertEqual(len(episode.lock_conflicts), 1)
        self.assertEqual(episode.skills.current["task"], "PlaceBottomBread_brown")

    def test_hybrid_command_keeps_observation_id_after_model_delay(self):
        spec = importlib.util.spec_from_file_location("hybrid_run", ROOT / "scripts/run/hybrid_run.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        observation = dict(
            decision_snapshot_id="live:2000",
            human_engine={},
            partner_messages=[],
            motion_phase="idle",
            running_skill=None,
        )
        from tests.sandwich_seat_stub import stub_episode

        skills = SimpleNamespace(current=None, running=lambda: False, dependency_wait=lambda: None,
                                 execution_observation=lambda: None, human=SimpleNamespace(blocked_reason=None))  # fmt: skip
        episode, person = stub_episode(
            runner,
            skills,
            out=Path("/tmp/decision-test"),
            schedule=SimpleNamespace(mark=Mock(), allows=lambda who, now: True),
            dialogue_reveals=Mock(),
            recorder=SimpleNamespace(event=Mock(), tick=lambda t: int(t * 2000)),
            hp=SimpleNamespace(hallucinated_claims=lambda *args: []),
            engine=SimpleNamespace(state=dict(steps={}, sandwich=dict(closed=False))),
            timeline=io.StringIO(),
            robot_log_since=lambda p: [],
            view=None,
        )
        episode.data.time = 1.0
        person.qwen = SimpleNamespace(calls=0, failed_calls=0)
        person.metrics = dict(hallucinated=0, rejected=0)
        grid = np.full((8, 8, 3), 255, dtype=np.uint8)

        def observe(p, partner_messages, recent_dialogue):
            p.pending = dict(grid=grid, obs=observation)
            return observation

        episode.observation = observe

        def model_reply(obs, images, engine_command=None):
            self.assertEqual(obs["decision_snapshot_id"], "live:2000")
            episode.data.time = 2.0
            return dict(command=dict(type="start_task", task_id="PlaceFilling_pickle"), command_source="qwen")

        def start(command):
            command["start_snapshot_id"] = "live:4000"
            return None

        person.agent = SimpleNamespace(decide=model_reply, start=start, begin_inspection=lambda: None,
                                       finish_inspection=lambda obs: None)  # fmt: skip
        person.seat.asked, person.seat.next_ask = 1, 0.0

        def decide(now):
            with patch.object(runner, "_jpeg"), patch.object(runner.GL, "glGetError", return_value=0):
                episode.person_decision(now)
            return [c for c in episode.recorder.event.call_args_list if c.args[0] == "task_command"][-1]

        applied = decide(1.0)
        self.assertEqual(applied.args[1], 2.0)
        payload = applied.kwargs
        self.assertEqual(payload["decision_snapshot_id"], "live:2000")
        self.assertEqual(payload["start_snapshot_id"], "live:4000")
        self.assertEqual(person.timeline_rows[0]["command"]["decision_snapshot_id"], "live:2000")
        self.assertEqual(person.timeline_rows[0]["command"]["start_snapshot_id"], "live:4000")

        person.protocol = SimpleNamespace(said=Mock(), heard=lambda lines: None, clearance_blocked=False)
        person.agent.decide = Mock(
            return_value=dict(
                command=dict(type="start_task", task_id="PlaceFilling_turkey"),
                command_source="qwen",
                partner_message="I'll add the turkey now.",
            )
        )
        person.agent.start = Mock(return_value="destination occupied")
        person.seat.next_ask = 0.0
        decide(2.0)
        person.protocol.said.assert_called_once()
        self.assertEqual(person.timeline_rows[-1]["partner_message"], "I'll add the turkey now.")
        self.assertNotIn("speech_suppressed", person.timeline_rows[-1])

    def test_exact_applied_controls_and_tick_intervals(self):
        model = SimpleNamespace(
            opt=SimpleNamespace(timestep=0.0005),
            nu=2,
            actuator=lambda i: SimpleNamespace(name=("arm", "gripper")[i]),
            actuator_trnid=np.array([[0, -1], [1, -1]]),
            actuator_trntype=np.zeros(2),
            actuator_gear=np.ones((2, 6)),
        )
        with TemporaryDirectory() as folder:
            recorder = Recorder(folder, model, "test")
            controls = np.array([1.234567890123456, -0.002])
            expected = controls.copy()
            for tick in (100, 101):
                recorder.control("human", tick * 0.0005, [0, 1], controls, execution_id="human/1")
            recorder.control("human", 102 * 0.0005, [0, 1], controls, execution_id="human/2")
            recorder.close()
            with gzip.open(Path(folder) / "interfaces.jsonl.gz", "rt") as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual([(r["tick"], r["duration_ticks"]) for r in rows], [(100, 2), (102, 1)])
            self.assertEqual([r["execution_id"] for r in rows], ["human/1", "human/2"])
            self.assertEqual(rows[0]["targets"], expected.tolist())
            np.testing.assert_array_equal(controls, expected)

    def test_adaptive_controls_use_actual_intervals_for_each_actor(self):
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002), nu=0)
        with TemporaryDirectory() as folder:
            recorder = Recorder(folder, model, "adaptive")
            start = 0.0
            for index, dt in enumerate((0.002, 0.002, 0.0005, 0.0005, 0.0005, 0.0005, 0.002)):
                model.opt.timestep = dt
                recorder.control("A", start, [0], [1.0], execution_id="A/1")
                recorder.control(
                    "B", start, [1], [0.0 if index < 2 else 2.0], execution_id="B/1" if index < 3 else "B/2"
                )
                start += dt
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                recorder.control("A", start - 0.001, [0], [1.0], execution_id="A/1")
            recorder.close()
            with gzip.open(Path(folder) / "interfaces.jsonl.gz", "rt") as stream:
                rows = [json.loads(line) for line in stream]
            for actor in ("A", "B"):
                intervals = [row for row in rows if row["actor_id"] == actor]
                self.assertEqual(intervals[0]["time_s"], 0.0)
                self.assertAlmostEqual(intervals[-1]["end_time_s"], 0.008)
                for left, right in zip(intervals, intervals[1:]):
                    self.assertAlmostEqual(left["end_time_s"], right["time_s"])
                for row in intervals:
                    self.assertAlmostEqual(row["tick"] * 0.002, row["time_s"])
                    self.assertAlmostEqual(row["duration_ticks"] * 0.002, row["duration_s"])
            a = [row for row in rows if row["actor_id"] == "A"]
            b = [row for row in rows if row["actor_id"] == "B"]
            self.assertEqual(len(a), 1)
            self.assertEqual([(row["tick"], row["duration_ticks"]) for row in b], [(0, 2), (2, 0.25), (2.25, 1.75)])

    def test_benchmark_entrypoints_preserve_conditions(self):
        spec = importlib.util.spec_from_file_location("sandwich_launch", ROOT / "scripts/run/sandwich/launch.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with patch.dict(os.environ, {}, clear=True):
            for condition, people in (("solo", 1), ("pair", 2), ("collab", 1)):
                collab = Path(__file__).resolve().parent / "fixtures/experiments/sandwich_collab.yaml" if condition == "collab" else None
                argv, env, meta = runner.sandwich_command(
                    condition, None, Path("/tmp/check"), pnp_fallback=True, experiment=collab
                )
                self.assertEqual(env["PEOPLE"], str(people))
                self.assertEqual(env["PAIR_CAP"], "300")
                self.assertEqual(env["PAIR_WALL_CAP"], "21000")
                self.assertNotIn("PAIR_PHYSICS_DT", env)
                self.assertEqual(env["COOKE_PNP_ROUTE"], "fallback")
                self.assertEqual(env["COOKE_ORIGINAL_PNP_DIRECT"], "0")
                if condition != "collab":
                    self.assertTrue(argv[1].endswith("/two_human/pair_run.py"))
                else:
                    self.assertTrue(argv[1].endswith("/hybrid_run.py"))
                    self.assertNotIn("--skill-check", argv)
                    self.assertNotIn("--human-model", argv)
                    self.assertEqual(meta["configuration"]["robot"], meta["experiment_settings"]["robot_model"])
                    self.assertEqual(meta["experiment_settings"]["robot_calls"], 150)
                    self.assertEqual(argv[argv.index("--robot-max-cost-usd") + 1], "0")
                    self.assertEqual(argv[argv.index("--human-scheduler") + 1], "greedy")
                    self.assertEqual(meta["experiment_settings"]["timing"], "free")


if __name__ == "__main__":
    unittest.main()
