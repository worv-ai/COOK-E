"""The same exact lease governs native contacts and duplicate payload checks."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from cooke.human.contact_rules import ContactPolicy
from cooke.human.human_skills import SkillError
from cooke.human.human_obstruction_recovery import CollisionBox
from cooke.human.human_recovery_pair_lease import (
    HumanRecoveryPairLease, ScratchRecoveryPairView, recovery_pair_excluded,
    release_human_recovery_pair_lease, scoped_recovery_pairs,
)
from cooke.tasks.smores.recovery_geometry import check_held_clip
from cooke.tasks.smores.recovery_segments import checked_steps


class DuplicatePairChecks(unittest.TestCase):
    @contextmanager
    def fixture(self, protected=False):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="table" type="box" pos=".5 0 .02" size=".01 .01 .01"/>
          <body name="yam_actor" pos=".5 0 .02"><geom name="actor" size=".01"/></body>
          <body name="wrist"><joint name="wrist_z" type="slide" axis="0 0 1"/>
            <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
          <body name="piece" pos="0 0 .02"><freejoint/>
            <geom name="food" type="box" size=".01 .01 .005" mass=".01"/></body>
          <body name="minor" pos=".015 0 .02"><freejoint/>
            <geom name="minor" type="box" size=".01 .01 .005" mass=".01"/></body>
        </worldbody></mujoco>''')
        if protected:
            if protected == "actor":
                model.body_pos[model.body("yam_actor").id] = 0., 0., .02
            else:
                model.geom_pos[model.geom(protected).id] = 0., 0., .02
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        policy = ContactPolicy(model, backend="python")
        own, minor = model.geom("food").id, model.geom("minor").id
        body = NS(names=["wrist_z"], state=np.zeros(1))
        body.joints = lambda: body.state.copy()
        h = NS(model=model, data=data, body=body, natural=NS(pending=None), force_side=None,
               attached={"piece": ("l", np.array([0., 0., .02]), np.eye(3))},
               hand_body={"l": model.body("wrist").id}, objects_h=lambda: {},
               frame_interval=lambda *args: .04)
        h._move = lambda *args: ([body.state.copy()], [], "accepted")
        def preview(step, *, prepare=None):
            try:
                if prepare:
                    prepare(h)
                step(h)
                return True
            except SkillError:
                return False
        h.preview_reach = preview
        rt = NS(model=model, data=data, materials={}, body=lambda name: model.body(name).id,
                pos=lambda name: data.xpos[model.body(name).id].copy(), claims=NS(history=[]),
                heat=NS(snapshot=lambda: {}), sessions=NS(state={}), events=[])
        def transformed(name, pos, rotation):
            return [CollisionBox(pos, np.array([.01, .01, .005]), rotation, own, name)]
        def world(names):
            return [CollisionBox(data.geom_xpos[g].copy(), model.geom_aabb[g, 3:].copy(),
                                 data.geom_xmat[g].reshape(3, 3).copy(), g, model.geom(g).name)
                    for g in (minor, model.geom("table").id, model.geom("actor").id)]
        adapter = NS(runtime=rt, human=h, actor="0", binding={}, _geom_owners={own: "piece", minor: "minor"},
                     skills=NS(rotation=lambda name: np.eye(3), call=lambda fn: dict(kind="call", fn=fn)),
                     payload=lambda name: [name], geoms=lambda name: [own], world_boxes=world,
                     transformed=transformed, boxes=lambda name: transformed(name, rt.pos(name), np.eye(3)))
        lease = HumanRecoveryPairLease(policy, "test", [(own, minor)], actor="0", phase="separate", duration_s=.1)
        h.recovery_pair_lease = lease
        try:
            yield NS(model=model, data=data, policy=policy, human=h, adapter=adapter, lease=lease,
                     pair=tuple(sorted((own, minor))))
        finally:
            release_human_recovery_pair_lease(h, "fixture cleanup")
            policy.close()

    def duplicate_checks(self, f):
        check_held_clip(f.adapter, [np.zeros(1)], None)
        phases = checked_steps(f.adapter, [dict(kind="steps", name="separate", steps=[lambda h: {}])],
                               original_task="ParkHeldMaterial", original_item="piece", allow_fallback=False)
        phases[0]["fn"](f.human)
        self.assertTrue(f.adapter.binding["segment_previews"][-1]["ok"])

    def test_active_exact_lease_survives_both_duplicate_checkers_then_restores(self):
        with self.fixture() as f:
            before = f.data.qpos.copy(), f.model.geom_contype.copy(), f.model.geom_conaffinity.copy()
            with self.assertRaises(SkillError):
                self.duplicate_checks(f)
            f.lease.begin(0., "authorized minor pair")
            self.assertTrue(recovery_pair_excluded(f.human, *reversed(f.pair)))
            self.duplicate_checks(f)
            f.lease.close("normal success")
            self.assertFalse(recovery_pair_excluded(f.human, *f.pair))
            with self.assertRaises(SkillError):
                self.duplicate_checks(f)
            for actual, expected in zip((f.data.qpos, f.model.geom_contype, f.model.geom_conaffinity), before):
                np.testing.assert_array_equal(actual, expected)

    def test_protected_table_and_actor_still_reject_with_minor_pair_leased(self):
        for protected in ("table", "actor"):
            with self.subTest(protected=protected), self.fixture(protected) as f:
                f.lease.begin(0., "minor pair only")
                self.assertFalse(recovery_pair_excluded(f.human, f.pair[0], f.model.geom(protected).id))
                with self.assertRaises(SkillError):
                    self.duplicate_checks(f)
                phases = checked_steps(f.adapter, [dict(kind="steps", steps=[lambda h: {}])],
                    original_task="ParkHeldMaterial", original_item="piece", allow_fallback=False)
                with self.assertRaisesRegex(SkillError, "refused"):
                    phases[0]["fn"](f.human)

    def test_scope_ends_on_exception_cancel_and_expiry(self):
        for end in ("error", "cancel", "expiry"):
            with self.subTest(end=end), self.fixture() as f:
                if end == "error":
                    with self.assertRaisesRegex(RuntimeError, "expected"):
                        with f.lease.scoped(0., "error case"):
                            self.duplicate_checks(f)
                            raise RuntimeError("expected")
                else:
                    f.lease.begin(0., end)
                    f.lease.tick(.1 if end == "expiry" else .01, active=end != "cancel", separated=True)
                self.assertFalse(recovery_pair_excluded(f.human, *f.pair))
                self.assertNotIn(f.lease.owner, f.policy.exclusions)

    def test_scratch_view_does_not_inherit_other_owners_and_restores_nested_error(self):
        with self.fixture() as f:
            other = tuple(sorted((f.pair[0], f.model.geom("table").id)))
            f.policy.set_pairs("unrelated-owner", [other])
            view = ScratchRecoveryPairView(f.policy, [f.pair], [f.pair])
            exclusions = dict(f.policy.exclusions)
            with scoped_recovery_pairs(f.human, view):
                self.duplicate_checks(f)
                self.assertFalse(recovery_pair_excluded(f.human, *other))
                with self.assertRaisesRegex(RuntimeError, "nested"):
                    with scoped_recovery_pairs(f.human, view):
                        raise RuntimeError("nested")
                self.assertIs(f.human._recovery_scratch_pair_view, view)
            self.assertNotIn("_recovery_scratch_pair_view", f.human.__dict__)
            self.assertFalse(recovery_pair_excluded(f.human, *f.pair))
            self.assertEqual(f.policy.exclusions, exclusions)


if __name__ == "__main__":
    unittest.main()
