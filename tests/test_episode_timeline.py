"""Rendered episode timeline behaviour."""

import json
from pathlib import Path
import tempfile
import unittest

from cooke.runtime.episode_timeline import (
    end_description,
    read_intervals,
    read_process_intervals,
    visualize,
)


class EpisodeTimelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def episode(self, manifest, events):
        directory = Path(self.temp.name) / f"episode_{len(list(Path(self.temp.name).glob('episode_*')))}"
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        return directory

    def test_orphan_process_end_does_not_invent_a_start(self):
        events = [
            {
                "type": "process_end",
                "process": "GrillingSideA",
                "reason": "completed",
                "episode_time": 4.0,
            }
        ]
        self.assertEqual(read_process_intervals(events, 5.0), [])

    def test_retry_closes_background_process_and_reopens_only_from_restored_state(self):
        events = [
            {"type": "process_start", "process": "GrillingSideA", "episode_time": 2.0},
            {"type": "step_retry", "episode_time": 5.0},
            {
                "type": "runtime_restored",
                "episode_time": 5.0,
                "hotdog_process_state": {
                    "grill_side_a_seconds": 1.0,
                    "grill_side_b_seconds": 0.0,
                    "seared": False,
                    "flipped": False,
                    "cooked": False,
                },
            },
            {"type": "process_end", "process": "GrillingSideA", "reason": "completed", "episode_time": 9.0},
            {"type": "step_retry", "episode_time": 11.0},
            {"type": "runtime_restored", "episode_time": 11.0, "hotdog_process_state": {}},
            {"type": "process_start", "process": "GrillingSideB", "episode_time": 12.0},
        ]
        intervals = read_process_intervals(events, 15.0)
        self.assertEqual(
            [
                (
                    row["process"],
                    row["start"],
                    row["end"],
                    row["reason"],
                    row.get("continuation"),
                )
                for row in intervals
            ],
            [
                ("GrillingSideA", 2.0, 5.0, "retry", None),
                ("GrillingSideA", 5.0, 9.0, "completed", "retry"),
                ("GrillingSideB", 12.0, 15.0, "open_at_end", None),
            ],
        )

    def test_toy_render_keeps_original_goal_count_and_has_no_background_interval(self):
        manifest = {
            "configuration": {
                "scenario": "toy-hri",
                "hri_task": {
                    "goal": "Fetch together.",
                    "subgoals": [{"id": "A1", "object": "salad1", "instruction": "Fetch salad1 together."}],
                },
            },
            "completed_subgoals": ["A1"],
            "task_success": True,
        }
        events = [
            {"type": "episode_start", "episode_time": 0.0},
            {"type": "subgoal_start", "actor": "robot", "activity": "A1", "episode_time": 0.1},
            {
                "type": "subgoal_end",
                "actor": "robot",
                "activity": "A1",
                "reason": "completed",
                "episode_time": 1.0,
            },
            {"type": "episode_end", "episode_time": 1.2},
        ]
        directory = self.episode(manifest, events)
        result = visualize(directory, directory / "visualizations", jpg_only=True)
        self.assertEqual(result["foreground_completed"], 1)
        self.assertEqual(result["foreground_total"], 1)
        self.assertEqual(result["process_intervals"], [])
        self.assertEqual([path.name for path in (directory / "visualizations").iterdir()], ["timeline.jpg"])

    def test_directed_labels_keep_start_source_and_partner_completion(self):
        self.assertEqual(
            end_description({"reason": "completed_by_partner", "activity": "LayTurkey"}),
            "Physically completed by the partner; this label was not executed",
        )
        self.assertEqual(end_description({"reason": "completed", "activity": "LayTurkey"}), "Physically completed")
        events = [
            {"type": "activity_start", "actor": "human", "activity": "wait", "episode_time": 0.0},
            {
                "type": "activity_end",
                "actor": "human",
                "activity": "wait",
                "reason": "target_changed",
                "episode_time": 0.1,
            },
            {
                "type": "subgoal_start",
                "actor": "human",
                "activity": "LayTurkey",
                "role": "worker",
                "source": "state_engine",
                "selection_reason": "robot is busy",
                "episode_time": 0.1,
            },
            {
                "type": "subgoal_end",
                "actor": "human",
                "activity": "LayTurkey",
                "reason": "completed_by_partner",
                "source": "physical_state",
                "episode_time": 2.0,
            },
        ]
        wait, turkey = read_intervals(events, 3.0)
        self.assertNotIn("start_source", wait)
        self.assertEqual(turkey["start_source"], "state_engine")
        self.assertEqual((turkey["source"], turkey["reason"]), ("physical_state", "completed_by_partner"))

        manifest = {
            "configuration": {
                "scenario": "sandwich",
                "recording_provenance": "engine_directed",
                "hri_task": {
                    "goal": "Make a sandwich.",
                    "subgoals": [{"id": "LayTurkey", "object": "turkey, bread", "instruction": "Lay the turkey."}],
                },
            },
            "completed_subgoals": ["LayTurkey"],
            "task_success": False,
        }
        directory = self.episode(manifest, events)
        visualize(directory, directory / "visualizations")
        page = (directory / "visualizations" / "timeline.html").read_text()
        self.assertIn("assigned by the local state engine", page)
        self.assertIn("Physically completed by the partner", page)


if __name__ == "__main__":
    unittest.main()
