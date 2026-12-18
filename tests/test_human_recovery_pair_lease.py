"""Actual native contact-policy pair filtering and bounded restoration."""

import json
import unittest

import mujoco
import numpy as np

from cooke.human.contact_rules import ContactPolicy
from cooke.human.human_recovery_pair_lease import (
    HumanRecoveryPairLease, RecoveryPairLeaseExpired,
)


class ExactPairLease(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".002"/>
          <worldbody><geom name="worktop" type="plane" size="1 1 .1"/>
          <body name="rod_a" pos="0 0 .003"><freejoint/><geom name="a" type="capsule" size=".003 .2" quat=".70710678 0 .70710678 0" mass=".01"/></body>
          <body name="rod_b" pos="0 .005 .003"><freejoint/><geom name="b" type="capsule" size=".003 .2" quat=".70710678 0 .70710678 0" mass=".01"/></body>
          <body name="food" pos=".3 .1 .004"><freejoint/><geom name="food" size=".004" mass=".01"/></body>
          </worldbody></mujoco>''')
        self.d = mujoco.MjData(self.m)
        self.policy = ContactPolicy(self.m, backend="python")
        self.a, self.b = (self.m.geom(n).id for n in ("a", "b"))
        self.masks = (self.m.geom_contype.copy(), self.m.geom_conaffinity.copy())
        self.events = []

    def tearDown(self):
        self.policy.close()

    def lease(self):
        return HumanRecoveryPairLease(self.policy, "putdown/01", [(self.a, self.b)],
                                      actor="0", phase="separate one rod", duration_s=.1,
                                      emit=lambda *a, **kw: self.events.append(kw))

    def contacts(self):
        mujoco.mj_forward(self.m, self.d)
        return {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in self.d.contact[:self.d.ncon]}

    def test_only_exact_pair_removed_unrelated_food_support_and_owner_survive(self):
        pair = tuple(sorted((self.a, self.b)))
        before = self.contacts()
        self.assertIn(pair, before)
        other = (self.m.geom("food").id, self.m.geom("worktop").id)
        self.policy.set_pairs("other-owner", [other])
        unrelated = set(self.policy.exclusions["other-owner"])
        lease = self.lease().begin(0., "checked route alternatives exhausted")
        after = self.contacts()
        self.assertNotIn(pair, after)
        self.assertEqual(before-{pair, tuple(sorted(other))}, after)
        lease.close("separated")
        self.assertEqual(self.policy.exclusions["other-owner"], unrelated)
        self.assertIn(pair, self.contacts())
        np.testing.assert_array_equal(self.m.geom_contype, self.masks[0])
        np.testing.assert_array_equal(self.m.geom_conaffinity, self.masks[1])

    def test_exception_and_cancel_restore_without_overwriting_callback(self):
        callback = mujoco.get_mjcb_contactfilter()
        lease = self.lease()
        with self.assertRaisesRegex(RuntimeError, "test exception"):
            with lease.scoped(0., "native preview"):
                raise RuntimeError("test exception")
        self.assertFalse(lease.active)
        self.assertNotIn(lease.owner, self.policy.exclusions)
        self.assertIs(mujoco.get_mjcb_contactfilter(), callback)
        other = self.lease().begin(1., "cancel case")
        other.tick(1.01, active=False, separated=False)
        self.assertFalse(other.active)
        self.assertNotIn(other.owner, self.policy.exclusions)

    def test_expiry_is_bounded_and_does_not_silently_extend(self):
        lease = self.lease().begin(0., "TTL case")
        with self.assertRaises(RecoveryPairLeaseExpired):
            lease.tick(.1, separated=False)
        self.assertFalse(lease.active)
        self.assertNotIn(lease.owner, self.policy.exclusions)
        with self.assertRaises(RuntimeError):
            lease.begin(.11, "forbidden restart")
        for _ in range(50):
            mujoco.mj_step(self.m, self.d)
        self.assertTrue(np.isfinite(self.d.qvel).all())
        self.assertLess(np.max(np.abs(self.d.qvel)), 10.)
        self.assertEqual([row["event"] for row in self.events], ["begin", "end"])

    def test_original_deep_food_overlap_reproduces_prior_failure_without_a_lease(self):
        food = self.m.body("food").id
        qadr = int(self.m.jnt_qposadr[int(self.m.body_jntadr[food])])
        self.d.qpos[qadr:qadr+3] = [.005, .005, .003]
        baseline = mujoco.MjData(self.m)
        baseline.qpos[:] = self.d.qpos
        mujoco.mj_forward(self.m, baseline)
        mujoco.mj_forward(self.m, self.d)
        for _ in range(50):
            mujoco.mj_step(self.m, baseline)
        lease = self.lease().begin(0., "counterfactual fixture only")
        lease.close("restore before any native step")
        for _ in range(50):
            mujoco.mj_step(self.m, self.d)
        np.testing.assert_allclose(self.d.qvel, baseline.qvel, atol=1e-10)
        self.assertGreater(np.max(np.abs(baseline.qvel)), 10., "old unsafe fixture was not reproduced")
        print(json.dumps(dict(original_fixture_no_lease_qvel=baseline.qvel.tolist(),
                              restored_before_step_qvel=self.d.qvel.tolist())), flush=True)

    def test_native_separating_motion_restores_before_expiry_without_persistent_overlap(self):
        self.policy.close()
        self.m = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".002"/>
          <worldbody><geom name="worktop" type="plane" size="1 1 .1"/>
          <body name="rod_a" pos="0 0 .003"><freejoint/><geom name="a" type="capsule" size=".003 .2" quat=".70710678 0 .70710678 0" mass=".01"/></body>
          <body name="rod_b" pos="0 .005 .003" mocap="true"><geom name="b" type="capsule" size=".003 .2" quat=".70710678 0 .70710678 0"/></body>
          <body name="food" pos=".3 .1 .004"><freejoint/><geom name="food" size=".004" mass=".01"/></body>
          </worldbody></mujoco>''')
        self.d = mujoco.MjData(self.m)
        self.policy = ContactPolicy(self.m, backend="python")
        self.a, self.b = (self.m.geom(n).id for n in ("a", "b"))
        lease = self.lease().begin(0., "bounded separating primitive fixture")
        separated = False
        for k in range(40):
            self.d.mocap_pos[0] = [0., .005+.0005*(k+1), .003]
            mujoco.mj_step(self.m, self.d)
            distance = mujoco.mj_geomDistance(self.m, self.d, self.a, self.b, .02, None)
            if distance > .001:
                separated = True
                lease.close("native pair separated before expiry")
                break
            lease.tick(self.d.time, separated=False)
        self.assertTrue(separated)
        self.assertLess(self.d.time, .1)
        separated_at = float(self.d.time)
        for _ in range(50):
            mujoco.mj_step(self.m, self.d)
        self.assertFalse(lease.active)
        self.assertNotIn(lease.owner, self.policy.exclusions)
        self.assertGreaterEqual(mujoco.mj_geomDistance(self.m, self.d, self.a, self.b, .02, None), 0.)
        self.assertLess(np.max(np.abs(self.d.qvel)), 10.)
        print(json.dumps(dict(held_primitive_separation_sim_s=separated_at,
                              final_max_abs_qvel=float(np.max(np.abs(self.d.qvel))))), flush=True)


if __name__ == "__main__":
    unittest.main()
