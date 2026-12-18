"""Small shared lifecycle and Phase2 qualification boundaries."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.human.human_skills import HumanMotionController, HumanTaskExecutor
from cooke.tasks.smores.adapter import SmoresTaskExecutor
from cooke.tasks.smores.motion import SmoresMotionController
from cooke.tasks.smores.recovery_motion import SmoresRecoveryMotion, released_minor_names


class FinalizationLifecycle(unittest.TestCase):
    def test_actor_begin_block_finish_and_failure_close_once(self):
        for boundary in ("begin", "block", "_finish", "_fail"):
            with self.subTest(boundary=boundary):
                h = SmoresMotionController.__new__(SmoresMotionController)
                calls = []
                h.smores_finalization = NS(close=lambda reason: calls.append(reason))
                compliance_calls = []
                h.smores_grasp_compliance = NS(close=lambda reason: compliance_calls.append(reason))
                h.natural = None
                for name in ("restore_clamp_pair_position_weight", "restore_rail_placement_tolerance",
                             "release_empty_engagements"):
                    setattr(h, name, lambda: None)
                h.clear_clamp_support = lambda reason: None
                args = dict(begin=([], 0.), block=("test", 0.), _finish=(0.,), _fail=(0., "test"))[boundary]
                with patch.object(HumanMotionController, boundary):
                    getattr(h, boundary)(*args)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(compliance_calls), 1)
                self.assertNotIn("smores_finalization", h.__dict__)
                self.assertNotIn("smores_grasp_compliance", h.__dict__)

    def test_executor_success_exception_cancel_and_close_clear_before_return(self):
        for boundary in ("success", "exception", "cancel", "close", "physics_error"):
            with self.subTest(boundary=boundary):
                calls = []
                h = NS(smores_finalization=NS(close=lambda reason: calls.append(reason)),
                       smores_grasp_compliance=NS(close=lambda reason: calls.append(reason)),
                       failed=None, blocked_reason=None)
                executor = SmoresTaskExecutor.__new__(SmoresTaskExecutor)
                executor.human, executor.current = h, dict(task="fixture")
                def update(*args, **kwargs):
                    if boundary == "exception":
                        raise ValueError("test error")
                    executor.current = None
                    return dict(ok=True)
                executor._update_task = update
                if boundary == "exception":
                    with self.assertRaisesRegex(ValueError, "test error"):
                        executor.update({}, .01)
                elif boundary == "physics_error":
                    executor._guard_recovery_contacts = lambda **kwargs: None
                    with patch.object(HumanTaskExecutor, "before_physics", side_effect=ValueError("physics")):
                        with self.assertRaisesRegex(ValueError, "physics"):
                            executor.before_physics({}, 0.)
                elif boundary == "success":
                    executor.update({}, .01)
                elif boundary == "cancel":
                    executor.clear_recovery_contacts("explicit cancel")
                else:
                    executor.close()
                executor.close()
                self.assertEqual(len(calls), 2)
                self.assertNotIn("smores_finalization", h.__dict__)
                self.assertNotIn("smores_grasp_compliance", h.__dict__)

    def test_cleanup_helper_survives_outer_cancel_exception(self):
        calls = []
        def fail(reason):
            raise ValueError("outer cancellation")
        h = NS(smores_finalization=NS(close=lambda reason: calls.append("C")),
               smores_grasp_compliance=NS(close=lambda reason: calls.append("B")),
               skill_recovery=NS(guard_before_physics=lambda: None, cancel=fail))
        executor = SmoresTaskExecutor.__new__(SmoresTaskExecutor)
        executor.human = h
        with self.assertRaisesRegex(ValueError, "outer cancellation"):
            executor.clear_recovery_contacts("cancel")
        self.assertEqual(calls, ["C", "B"])


class ReleasedMinorQualification(unittest.TestCase):
    def fixture(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="table" type="box" size="1 1 .01"/>
          <body name="minor" pos="0 0 .02"><freejoint/><geom name="minor" size=".01" mass=".01"/></body>
          <body name="yam_peer" pos="1 0 0"><geom name="peer" size=".1"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        h = NS(attached={})
        rt = NS(model=model, data=data, materials={"minor": {}}, material_used=set(), items={}, sandwiches={},
                actors=[dict(id="0", kind="human", human=h)], attached=lambda: set(h.attached),
                body=lambda name: model.body(name).id, speed=lambda name: 0.,
                material_measure=lambda name: NS(hot=False), in_assembly=lambda name: False,
                claims=NS(owners=lambda key: set()))
        motion = NS(s=NS(runtime=rt, model=model), binding=dict(actor="0"), scene=NS(carried={"held_rod"}))
        return motion, rt, h, model

    def test_cold_released_minor_is_eligible_but_fixed_table_and_actor_are_not(self):
        motion, rt, h, model = self.fixture()
        self.assertEqual(released_minor_names(motion, model.geom("minor").id), ("minor",))
        for name in ("table", "peer"):
            self.assertEqual(released_minor_names(motion, model.geom(name).id), ())

    def test_heat_assembly_ownership_and_motion_revoke_minor_permission(self):
        for guard in ("hot", "used", "assembled", "held", "robot", "claim", "moving"):
            with self.subTest(guard=guard):
                motion, rt, h, model = self.fixture()
                if guard == "hot":
                    rt.material_measure = lambda name: NS(hot=True)
                elif guard == "used":
                    rt.material_used.add("minor")
                elif guard == "assembled":
                    rt.in_assembly = lambda name: True
                elif guard == "held":
                    h.attached["minor"] = ("l",)
                elif guard == "robot":
                    rt.external_held = {"minor"}
                elif guard == "claim":
                    rt.claims.owners = lambda key: {"actor:1"}
                else:
                    rt.speed = lambda name: .1
                self.assertEqual(released_minor_names(motion, model.geom("minor").id), ())

    def test_phase2_requires_observed_shallow_pair_and_never_qualifies_table(self):
        from cooke.human.contact_rules import ContactPolicy
        from cooke.tasks.smores.discard_motion import Box
        for kind in ("shallow", "deep", "table", "unobserved"):
            with self.subTest(kind=kind):
                motion, rt, h, _ = self.fixture()
                xml = '''<mujoco><worldbody><geom name="table" type="box" size="1 1 .01"/>
                  <body name="minor" pos="0 0 .02"><freejoint/><geom name="minor" size=".01" mass=".01"/></body>
                  <body name="held" pos="{x} 0 .02"><freejoint/><geom name="held" size=".01" mass=".01"/></body>
                </worldbody></mujoco>'''.format(x=.005 if kind == "deep" else .019)
                model = mujoco.MjModel.from_xml_string(xml)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                rt.model, rt.data, rt.body = model, data, lambda name: model.body(name).id
                carried, minor = model.geom("held").id, model.geom("minor").id
                other = model.geom("table").id if kind == "table" else minor
                motion.s = NS(model=model, data=data, runtime=rt)
                motion.scene = NS(carried={"held"}, own_bodies=set(),
                    payload=[Box("held", data.geom_xpos[carried].copy(), np.eye(3), np.full(3, .01), geom=carried)])
                motion.scene.box = lambda geom, d: Box("obstacle", d.geom_xpos[geom].copy(), np.eye(3), model.geom_aabb[geom, 3:].copy())
                motion.snapshot = lambda: (np.zeros(3), np.eye(3))
                motion.task, motion.temporary, motion.item = "DiscardSkewer", None, "rod"
                for name in ("hand", "grasp", "saved_tol", "saved_retract", "saved_hold_stance", "saved_soft_wrist"):
                    setattr(motion, name, None)
                candidate = NS(measured_scene=lambda: motion.scene, candidates=lambda: iter([("route", [])]))
                recovery = SmoresRecoveryMotion.__new__(SmoresRecoveryMotion)
                recovery.motion = motion
                policy = ContactPolicy(model, backend="python")
                try:
                    if kind == "unobserved":
                        policy.set_pairs("unrelated-owner", [(carried, minor)])
                        mujoco.mj_forward(model, data)
                    failure = dict(evidence=dict(blocker=dict(geom_id=other, payload_geom_id=carried,
                        body_id=int(model.geom_bodyid[other]))))
                    with patch("cooke.tasks.smores.discard_motion.DiscardMotion", return_value=candidate):
                        choices = list(recovery.assisted_candidates({}, [failure]))
                    self.assertEqual(len(choices), 1 if kind == "shallow" else 0)
                    if choices:
                        self.assertEqual(candidate.assisted_pairs["minor_geoms"], {minor: ("minor",)})
                finally:
                    policy.close()


if __name__ == "__main__":
    unittest.main()
