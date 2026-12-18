"""Production executor lifecycle hooks with real exact-pair ContactPolicy state."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.human.contact_rules import ContactPolicy
from cooke.human.human_skills import HumanTaskExecutor
from cooke.tasks.smores.adapter import SmoresTaskExecutor
from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease


class RecoveryLifecycle(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="a" pos="0 0 .02"><freejoint/><geom name="a" size=".01" mass=".01"/></body>
          <body name="b" pos=".015 0 .02"><freejoint/><geom name="b" size=".01" mass=".01"/></body>
        </worldbody></mujoco>''')
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.policy = ContactPolicy(self.m, backend="python")
        self.h = NS(queue=[{}], frames=[object()], failed=None, blocked_reason=None, putdown_motion_context=None)

        def block(reason, now):
            self.h.blocked_reason = reason
            self.h.queue, self.h.frames = [], []

        self.h.block = block
        self.executor = SmoresTaskExecutor.__new__(SmoresTaskExecutor)
        self.executor.human, self.executor.model, self.executor.data = self.h, self.m, self.d
        self.executor.current = dict(task="DiscardSkewer")
        self.executor.adapter = NS(motion=NS(before_physics=lambda *a, **kw: {}, after_physics=lambda: None),
                                   skills=NS(grip_site={}, _material_names={}))
        self.executor.scene = NS(commit_plan=False)
        self.events = []
        self.lease = HumanRecoveryPairLease(self.policy, "fixture", [(0, 1)], actor="0", phase="recover",
                                           duration_s=.1, emit=lambda *a, **kw: self.events.append(kw)).begin(0., "fixture")
        self.h.recovery_pair_lease = self.lease
        self.masks = self.m.geom_contype.copy(), self.m.geom_conaffinity.copy()

    def tearDown(self):
        self.executor.close()
        self.policy.close()

    def restored(self):
        self.assertFalse(self.lease.active)
        self.assertIsNone(self.h.recovery_pair_lease)
        self.assertNotIn(self.lease.owner, self.policy.exclusions)
        np.testing.assert_array_equal(self.m.geom_contype, self.masks[0])
        np.testing.assert_array_equal(self.m.geom_conaffinity, self.masks[1])

    def test_task_end_and_explicit_close_restore_actor_owned_state(self):
        def end(*args, **kwargs):
            self.executor.current = None
            return dict(ok=True)

        self.executor._update_task = end
        self.executor.update({}, .01)
        self.restored()
        self.executor.close()
        self.restored()

    def test_update_exception_restores_before_propagating(self):
        def fail(*args, **kwargs):
            raise ValueError("declared update exception")

        self.executor._update_task = fail
        with self.assertRaisesRegex(ValueError, "declared update"):
            self.executor.update({}, .01)
        self.restored()

    def test_cancelled_queue_is_restored_before_next_physics(self):
        self.h.queue, self.h.frames = [], []
        self.executor.adapter.motion.before_physics = lambda *a, **kw: self.restored() or {}
        with patch.object(HumanTaskExecutor, "before_physics", return_value=None):
            self.executor.before_physics({}, 0.)
        self.restored()

    def test_pause_and_native_physics_exception_restore(self):
        def fail(*args, **kwargs):
            self.restored()
            raise ValueError("declared physics exception")

        self.executor.adapter.motion.before_physics = fail
        with patch.object(HumanTaskExecutor, "before_physics", return_value=None):
            with self.assertRaisesRegex(ValueError, "declared physics"):
                self.executor.before_physics({}, 0., paused=True)
        self.restored()

    def test_expiry_blocks_motion_with_contacts_restored_before_world_step(self):
        self.d.time = .1
        with patch.object(HumanTaskExecutor, "before_physics", return_value=None):
            self.executor.before_physics({}, .1)
        self.assertIn("expired before separation", self.h.blocked_reason)
        self.restored()

    def test_new_task_reset_clears_lease_before_parent_start(self):
        self.executor.current = None

        def parent(*args, **kwargs):
            self.restored()
            return "declared parent refusal"

        with patch.object(HumanTaskExecutor, "start", side_effect=parent):
            self.assertEqual(self.executor.start("DiscardSkewer"), "declared parent refusal")
        self.restored()

    def test_explicit_cancel_restores_local_putdown_settings_once(self):
        calls = []
        self.h.putdown_motion_context = NS(cleanup=lambda h: calls.append(h))
        self.executor.clear_recovery_contacts("explicit cancel")
        self.executor.close()
        self.assertEqual(calls, [self.h])
        self.assertIsNone(self.h.putdown_motion_context)
        self.restored()


if __name__ == "__main__":
    unittest.main()
