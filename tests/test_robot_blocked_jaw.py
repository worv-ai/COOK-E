"""A rejected arm movement must not execute the queued release/grasp."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np


class BlockedJawTest(unittest.TestCase):
    def executor(self, status="moving"):
        tree = ast.parse(Path("cooke/robot/model_robot_exec.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EefExecutor")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("update", "_abort_motion")]
        namespace = dict(
            np=np,
            CONTROL_DT=0.01,
            BLOCKED_S=0.15,
            _smoothstep=lambda x: x,
            SETTLE_QVEL=0.05,
            SETTLE_MIN_S=0.3,
            SETTLE_MAX_S=1.0,
            SETTLE_M=0.005,
            SETTLE_DEG=2.0,
            JAW_STILL=0.01,
            JAW_MAX_S=1.5,
            STEP_S=0.04,
            angle_between=lambda a, b: 0.0,
        )
        code = ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                ast.ClassDef(name="Executor", bases=[], keywords=[], body=methods, decorator_list=[]),
            ],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(code), "<executor>", "exec"), namespace)
        exe = namespace["Executor"]()
        arm = NS(index=0, side="left", status=status, detail="", blocked_s=0.14, pose_at=lambda u: (None, None))
        exe.motion = NS(phase="arm", arms=[arm], jaws={"left": (0.0, 1.0)}, t0=0.0, duration=1.0)
        exe.tracker = NS(arms=[NS(blocked=True)], aim=Mock(), drive=Mock(), release=Mock(), contact={0: "partner hand"})
        exe._jaws = Mock()
        return exe

    def test_blocked_arm_does_not_open_jaw(self):
        exe = self.executor()
        result = exe.update({}, 2.0)
        self.assertEqual(result["left"], ("blocked", "partner hand"))
        self.assertIsNone(exe.motion)
        exe._jaws.assert_not_called()
        self.assertIsNone(exe.update({}, 3.0))

    def test_abort_cancels_other_arm_too(self):
        exe = self.executor()
        exe.motion.arms.append(NS(index=1, side="right", status="moving", detail=""))
        exe.motion.arms[0].status = "timeout"
        result = exe._abort_motion(exe.motion)
        self.assertEqual(result["left"][0], "timeout")
        self.assertEqual(result["right"][0], "blocked")
        exe._jaws.assert_not_called()

    def test_stationary_offset_is_reported_without_changing_jaw_playout(self):
        for offset, expected in ((0.002, "done"), (0.025, "settled")):
            with self.subTest(offset=offset):
                exe = self.executor("settling")
                exe.motion.phase, exe.motion.phase_t, exe.motion.steps_jaw = "settle", 0.0, 1
                arm = exe.motion.arms[0]
                arm.goal_pos, arm.goal_rot = np.zeros(3), np.eye(3)
                exe.tracker.arms[0] = NS(
                    blocked=False, vadr=[0], finger=NS(settled=True), spec=NS(finger_joints=["finger"])
                )
                exe.measured_tcp = lambda side: (np.array([offset, 0.0, 0.0]), np.eye(3))
                exe.index = lambda side: 0
                exe.data = NS(qvel=np.zeros(1), joint=lambda name: NS(qvel=np.zeros(1)))
                self.assertIsNone(exe.update({}, 0.4))
                exe._jaws.assert_called_once()
                result = exe.update({}, 0.5)
                self.assertEqual(result["left"][0], expected)
                self.assertIn(f"{offset * 1000:.1f} mm", result["left"][1])

    def test_jaw_only_completion_and_timeout_are_recorded(self):
        for settled, expected in ((True, "done"), (False, "jaw_timeout")):
            with self.subTest(settled=settled):
                exe = self.executor()
                exe.motion.arms = []
                exe.motion.phase, exe.motion.phase_t, exe.motion.steps_jaw = "jaw", 0.0, 1
                exe.tracker.arms[0] = NS(blocked=False, finger=NS(settled=settled), spec=NS(finger_joints=["finger"]))
                exe.index = lambda side: 0
                exe.data = NS(joint=lambda name: NS(qvel=np.zeros(1)))
                self.assertIsNone(exe.update({}, 0.02))
                result = exe.update({}, 1.6)
                self.assertEqual(result["left"][0], expected)
                self.assertIsNone(exe.motion)


if __name__ == "__main__":
    unittest.main()
