"""hybrid_run --at-robot-call-cap: the default still stops the episode; the freeze opt-in freezes once.

No simulation, rendering or model calls (fake robot objects). Run with:
    PYTHONPATH=.:scripts/run python -m unittest tests.test_robot_call_cap_freeze
"""

import io
import json
import unittest
from types import SimpleNamespace

from scripts.run.hybrid_run import (
    Episode,
    call_cap_action,
    robot_call_limit_reached,
    robot_motion_blocks_served,
)


def robot(calls, motion=None):
    return SimpleNamespace(run=SimpleNamespace(calls=calls), executor=SimpleNamespace(motion=motion))


class CallCapTest(unittest.TestCase):
    def test_default_stop_unchanged(self):
        self.assertIsNone(call_cap_action(robot(149), 150))
        self.assertEqual(call_cap_action(robot(150), 150), "stop")
        self.assertEqual(call_cap_action(robot(151), 150, "stop"), "stop")
        self.assertTrue(robot_call_limit_reached(robot(150), 150))

    def test_freeze_fires_once(self):
        self.assertIsNone(call_cap_action(robot(149), 150, "freeze"))
        self.assertEqual(call_cap_action(robot(150), 150, "freeze", frozen=False), "freeze")
        self.assertIsNone(call_cap_action(robot(150), 150, "freeze", frozen=True))

    def test_human_only_and_missing_run_never_cap(self):
        for policy in ("stop", "freeze"):
            self.assertIsNone(call_cap_action(robot(500), 150, policy, human_only=True))
            self.assertIsNone(call_cap_action(SimpleNamespace(run=None), 150, policy))

    def test_unfinished_motion_blocks_served_only_while_not_frozen(self):
        self.assertTrue(robot_motion_blocks_served(robot(10, motion=object()), frozen=False))
        self.assertFalse(robot_motion_blocks_served(robot(10, motion=object()), frozen=True))
        self.assertFalse(robot_motion_blocks_served(robot(10, motion=None), frozen=False))
        self.assertFalse(robot_motion_blocks_served(SimpleNamespace(), frozen=False))

    def test_freeze_robot_logs_one_timeline_row_and_event(self):
        events = []
        fake = SimpleNamespace(
            t0=0.5,
            args=SimpleNamespace(robot_calls=150),
            timeline=io.StringIO(),
            recorder=SimpleNamespace(event=lambda kind, t, **kw: events.append((kind, t, kw))),
            robot_frozen_at=None,
        )
        Episode.freeze_robot(fake, 194.8)
        self.assertEqual(fake.robot_frozen_at, 194.8)
        rows = [json.loads(line) for line in fake.timeline.getvalue().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event"], "robot_frozen")
        self.assertAlmostEqual(rows[0]["t"], 194.3)
        self.assertEqual(rows[0]["note"], "robot call cap reached: robot frozen")
        self.assertEqual([e[0] for e in events], ["robot_frozen"])


if __name__ == "__main__":
    unittest.main()
