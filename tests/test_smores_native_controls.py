"""Differential native controls/physics against the original dispatch loop.

No throughput claim: the full immutable scene still needs allocated timing.
"""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from scripts.run.smores.native import physics


def original_physics(c, *, paused=False, robot_controls=None):
    """Frozen pre-cache production function, independent differential oracle."""
    c.data.ctrl[:] = c.idle_ctrl
    c.executor.before_physics(c.hold, float(c.data.time), paused=paused)
    for joint, value in c.hold.items():
        for actuator in range(c.model.nu):
            index = int(c.model.actuator_trnid[actuator, 0])
            if index >= 0 and c.model.joint(index).name == joint:
                c.data.ctrl[actuator] = value
    for actuator, value in (robot_controls or {}).items():
        c.data.ctrl[actuator] = value
    mujoco.mj_step(c.model, c.data)
    c.executor.after_physics()
    c.runtime.advance_thermal(float(c.data.time))


def model(order=("a", "a", "b")):
    actuators = "".join(f'<motor name="m{i}" joint="{joint}"/>' for i, joint in enumerate(order))
    return mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".002" gravity="0 0 0"/>
      <worldbody><body name="first"><joint name="a" type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".01" mass="1"/></body>
      <body name="second" pos="1 0 0"><joint name="b" type="hinge" axis="0 1 0"/>
        <geom type="sphere" size=".01" mass="1"/></body></worldbody>
      <actuator>''' + actuators + '</actuator></mujoco>')


def context(native_model):
    c = NS(model=native_model, data=mujoco.MjData(native_model), idle_ctrl=np.array([.1, .2, .3]),
           hold={}, trace=[], upcoming={})
    def before(hold, now, *, paused=False):
        c.trace.append(("before", now, paused))
        hold.clear()
        hold.update(c.upcoming)
    c.executor = NS(before_physics=before,
                    after_physics=lambda: c.trace.append(("after", float(c.data.time))))
    c.runtime = NS(advance_thermal=lambda now: c.trace.append(("thermal", now)))
    return c


class NativeControlEquivalence(unittest.TestCase):
    def compare(self, baseline, cached):
        np.testing.assert_array_equal(baseline.data.ctrl, cached.data.ctrl)
        np.testing.assert_array_equal(baseline.data.qpos, cached.data.qpos)
        np.testing.assert_array_equal(baseline.data.qvel, cached.data.qvel)
        np.testing.assert_array_equal(baseline.data.qacc, cached.data.qacc)
        self.assertEqual(float(baseline.data.time), float(cached.data.time))
        self.assertEqual(baseline.trace, cached.trace)

    def test_multiple_actuators_changing_holds_unknown_keys_and_robot_override_step_equivalence(self):
        native_model = model()
        baseline, cached = context(native_model), context(native_model)
        for step in range(64):
            upcoming = ({"a": .4, "missing": 100., "b": -.2} if step % 3 == 0 else
                        {"b": .15} if step % 3 == 1 else {})
            baseline.upcoming = cached.upcoming = upcoming
            robots = {1: -.6, 2: .7} if step % 4 == 0 else None
            original_physics(baseline, paused=step % 5 == 0, robot_controls=robots)
            physics(cached, paused=step % 5 == 0, robot_controls=robots)
            self.compare(baseline, cached)
            if step == 0:
                np.testing.assert_array_equal(cached.data.ctrl, [.4, -.6, .7])

    def test_negative_transmission_and_unknown_joint_keep_original_controls_and_call_order(self):
        native_model = model()
        native_model.actuator_trnid[1, 0] = -1
        baseline, cached = context(native_model), context(native_model)
        baseline.upcoming = cached.upcoming = {"a": .4, "missing": 10., "b": -.2}
        with patch("mujoco.mj_step", lambda m, d: None):
            original_physics(baseline, robot_controls={2: .7})
            physics(cached, robot_controls={2: .7})
        self.compare(baseline, cached)
        np.testing.assert_array_equal(cached.data.ctrl, [.4, .2, .7])
        self.assertEqual([row[0] for row in cached.trace], ["before", "after", "thermal"])

    def test_model_replacement_rebuilds_indices_including_empty_hold_interval(self):
        first, replacement = model(), model(("b", "a", "a"))
        baseline, cached = context(first), context(first)
        baseline.upcoming = cached.upcoming = {"a": .5}
        original_physics(baseline)
        physics(cached)
        self.compare(baseline, cached)
        for c in (baseline, cached):
            c.model, c.data, c.upcoming = replacement, mujoco.MjData(replacement), {}
        original_physics(baseline)
        physics(cached)
        self.compare(baseline, cached)
        self.assertIsNone(cached._native_joint_actuators)
        baseline.upcoming = cached.upcoming = {"a": -.25, "b": .75}
        original_physics(baseline)
        physics(cached)
        self.compare(baseline, cached)
        np.testing.assert_array_equal(cached.data.ctrl, [.75, -.25, -.25])


if __name__ == "__main__":
    unittest.main()
