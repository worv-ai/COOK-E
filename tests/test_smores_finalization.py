"""Focused finalization tests; run in the coordinator's coalesced Slurm gate."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_skills import HumanMotionController, SkillError
from cooke.tasks.smores.finalization import HumanFinalization
from cooke.tasks.smores.pose_contract import material_face_status
from test_smores_free_board import fixture


class NativeFinalizationProbe:
    """Read-only assertions for B's coalesced original-scene native driver.

    Capture before an atomic, then call native(lambda: unchanged_native_ok)
    after its existing unassisted support dwell. Save the returned bounded row.
    For cancellation call the production cancellation first, then clean().
    """
    def __init__(self, human):
        self.human, self.log_start = human, len(human.log)
        self.had_carry = "_carry" in human.__dict__
        self.carry = human.__dict__.get("_carry")
        self.contype = human.model.geom_contype.copy()
        self.affinity = human.model.geom_conaffinity.copy()
        self.callback = mujoco.get_mjcb_contactfilter()

    def clean(self):
        h = self.human
        assert getattr(h, "smores_finalization", None) is None, "finalization still active"
        assert ("_carry" in h.__dict__) == self.had_carry, "carry hook ownership changed"
        assert h.__dict__.get("_carry") is self.carry, "carry hook not restored"
        np.testing.assert_array_equal(h.model.geom_contype, self.contype)
        np.testing.assert_array_equal(h.model.geom_conaffinity, self.affinity)
        assert mujoco.get_mjcb_contactfilter() is self.callback, "contact callback changed"
        return dict(helper_removed=True, carry_hook_restored=True, native_masks_and_callback_unchanged=True)

    def native(self, native_check, *, require_scope=True):
        cleanup = self.clean()
        h = self.human
        events = h.log[self.log_start:]
        relevant = [dict(event) for event in events if event.get("kind", "").startswith("human_finalization_")
                    or event.get("kind") == "scripted_human_release"]
        assert len(relevant) <= 64, "unexpected unbounded finalization events"
        begins = [i for i, event in enumerate(relevant) if event["kind"] == "human_finalization_begin"]
        assert begins or not require_scope, "no actual finalization scope ran"
        scopes = []
        completed = 0
        for offset, index in enumerate(begins):
            end_index = begins[offset+1] if offset+1 < len(begins) else len(relevant)
            scope = relevant[index:end_index]
            item = scope[0]["item"]
            def one(kind):
                found = [event for event in scope if event["kind"] == kind and event.get("item") == item]
                assert len(found) == 1, ("missing/duplicate finalization stage", item, kind, found)
                return found[0]
            closed = one("human_finalization_end")
            if not closed["released"] and closed["reason"].startswith("assistance declined:"):
                scopes.append(dict(item=item, assist_end_s=closed["time"],
                                   assistance_declined=True, reason=closed["reason"]))
                continue
            alignment = one("human_finalization_alignment")
            aligned = one("human_finalization_aligned")
            released = one("scripted_human_release")
            assert scope[0]["time"] <= alignment["time"] <= aligned["time"] < released["time"] <= closed["time"]
            assert aligned["actual_held"] and closed["released"], "alignment/release ownership is not actual"
            assert closed["assistance_removed"] and closed["native_support_pending"]
            elapsed = float(h.data.time)-closed["time"]
            assert elapsed >= .5-1e-6, "native result borrowed assisted dwell time"
            scopes.append(dict(item=item, aligned_s=aligned["time"], released_s=released["time"],
                               assist_end_s=closed["time"], unassisted_s=elapsed,
                               correction_used=alignment["correction_used"]))
            completed += 1
        assert completed or not require_scope, "no completed actual finalization/release scope"
        assert bool(native_check()), "unchanged native support/face/stability predicate failed after assistance"
        return dict(**cleanup, scopes=scopes, native_after_cleanup=True,
                    checked_sim_time_s=float(h.data.time), events=relevant)


class NativeHuman(HumanMotionController):
    """Real free joints/native geometry with a fixed achievable wrist."""
    def __init__(self, *, obstacle=False):
        blocker = '<geom type="box" size=".01 .01 .01" pos=".058 0 .025"/>' if obstacle else ''
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".002"/>
          <worldbody><geom type="plane" size="1 1 .01"/>
          <body name="hand" pos="0 0 .3"><geom size=".01"/></body>
          <body name="rod" pos="0 0 .02"><freejoint/>
            <geom type="box" size=".02 .006 .005" mass=".02"/></body>
          <body name="food" pos=".04 0 .025"><freejoint/>
            <geom type="box" size=".006 .006 .005" mass=".01"/></body>
          '''+blocker+'''</worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.body_id = {name: self.model.body(name).id for name in ("rod", "food")}
        self.free = {name: (int(self.model.jnt_qposadr[self.model.body_jntadr[body]]),
                            int(self.model.jnt_dofadr[self.model.body_jntadr[body]]))
                     for name, body in self.body_id.items()}
        self.item_geoms = {name: [int(self.model.body_geomadr[body])] for name, body in self.body_id.items()}
        self.hand_body = dict(r=self.model.body("hand").id)
        self.body = SimpleNamespace(held=dict(r="rod", l=None))
        self.attached = dict(rod=("r", np.array([0., 0., .02]), np.eye(3)))
        self.events, self.queue = [], []
        self.hold_stance, self.retract, self.slowdown = False, True, 1.
        self.placement_tolerance_m = None

    def _hand_pose(self, side):
        return np.zeros(3), np.eye(3)

    def measured_pinch(self, side):
        return np.array([0., 0., .02])

    def _emit(self, kind, **detail):
        self.events.append(dict(kind=kind, **detail))

    def _carry(self):
        for item, (_, p, R) in self.attached.items():
            adr, _ = self.free[item]
            self.data.qpos[adr:adr+3] = p
            q = Rotation.from_matrix(R).as_quat()
            self.data.qpos[adr+3:adr+7] = q[[3, 0, 1, 2]]
        mujoco.mj_kinematics(self.model, self.data)


def scope(*, goal=(.004, 0., .02), yaw=3., obstacle=False):
    h = NativeHuman(obstacle=obstacle)
    skills = SimpleNamespace(human=h, runtime=SimpleNamespace(attached=lambda: set(h.attached)),
                             position=lambda name: h.data.xpos[h.body_id[name]].copy(),
                             rotation=lambda name: h.data.xmat[h.body_id[name]].reshape(3, 3).copy(),
                             call=lambda fn: dict(kind="call", fn=fn))
    f = HumanFinalization(skills, "rod", lambda: (np.array(goal), Rotation.from_euler("z", yaw, degrees=True).as_matrix()),
                          payload=("rod", "food"))
    h.queue = [f.tag(dict(kind="hold"))]
    return h, f


class Finalization(unittest.TestCase):
    def test_native_payload_alignment_is_continuous_and_precedes_release(self):
        h, f = scope()
        initial = h.data.xpos[h.body_id["rod"]].copy()
        food_before = h.data.xpos[h.body_id["food"]].copy()
        f.begin(h); f.align(h)
        h._carry()
        np.testing.assert_allclose(h.data.xpos[h.body_id["rod"]], initial)
        self.assertFalse(f.ready)
        h.data.time = .125; h._carry()
        np.testing.assert_allclose(h.data.xpos[h.body_id["rod"]], initial+[.002, 0, 0], atol=1e-9)
        h.data.time = .25; h._carry()
        self.assertTrue(f.ready)
        np.testing.assert_allclose(h.data.xpos[h.body_id["rod"]], [.004, 0, .02], atol=1e-9)
        self.assertGreater(np.linalg.norm(h.data.xpos[h.body_id["food"]]-food_before), .001)
        self.assertIn("rod", h.attached)
        f.close()

    def test_distant_authored_xy_yaw_is_diagnostic_without_teleport_or_failure(self):
        h, f = scope(goal=(.12, -.07, .02), yaw=90.)
        before = h.data.qpos.copy()
        f.begin(h); f.align(h)
        h.data.time = .25; h._carry()
        self.assertTrue(f.ready)
        self.assertFalse(f.adjust)
        np.testing.assert_allclose(h.data.qpos, before)
        f.close()

    def test_release_stabilizes_then_cleanup_restores_native_gravity(self):
        h, f = scope(goal=(0, 0, .02), yaw=0.)
        f.begin(h); f.align(h)
        h.data.time = .25; h._carry()
        h.attached.clear(); h.body.held["r"] = None
        h.data.time = .3; h._carry()
        f.close("after short withdrawal")
        self.assertIsNone(h.smores_finalization)
        self.assertNotIn("_carry", h.__dict__)
        start = float(h.data.qpos[h.free["rod"][0]+2])
        for _ in range(20):
            h._carry(); mujoco.mj_step(h.model, h.data)
        self.assertLess(h.data.qpos[h.free["rod"][0]+2], start-.001)
        self.assertFalse(f.active)

    def test_error_and_phase_cancel_remove_own_hook_and_preserve_prior_hook(self):
        for cancel in (True, False):
            h, f = scope()
            calls = []
            original = h._carry
            h._carry = lambda: (calls.append(1), original())
            prior = h._carry
            f.begin(h); f.align(h)
            if cancel:
                h.queue = []
                h._carry()
            else:
                h.attached.clear()
                with self.assertRaisesRegex(SkillError, "preceded"):
                    h._carry()
            self.assertFalse(f.active)
            self.assertIsNone(h.smores_finalization)
            self.assertIs(h._carry, prior)
            self.assertTrue(calls)
            f.close("idempotent")

    def test_released_assistance_expires_instead_of_becoming_permanent(self):
        h, f = scope()
        f.begin(h); f.align(h)
        h.data.time = .25; h._carry()
        h.attached.clear(); h.body.held["r"] = None
        h.data.time = .3; h._carry()
        h.data.time = 1.301
        h._carry()
        self.assertFalse(f.active)
        self.assertNotIn("_carry", h.__dict__)

    def test_mounted_food_collision_declines_only_extra_correction_before_any_live_write(self):
        h, f = scope(goal=(.008, 0, .02), yaw=0., obstacle=True)
        f.begin(h)
        before = h.data.qpos.copy()
        f.align(h)
        np.testing.assert_array_equal(h.data.qpos, before)
        self.assertFalse(f.adjust)
        self.assertIn("declined", f.check_audit)
        h.data.time = .25; h._carry()
        self.assertTrue(f.ready)
        f.close()
        self.assertFalse(f.active)

    def test_helper_construction_and_phase_authoring_have_no_live_effect(self):
        h, f = scope()
        before = h.data.qpos.copy()
        phases = f.phases(dict(kind="steps", steps=[]), dict(kind="steps", steps=[]))
        np.testing.assert_array_equal(h.data.qpos, before)
        self.assertIsNone(getattr(h, "smores_finalization", None))
        self.assertNotIn("_carry", h.__dict__)
        self.assertEqual(len(phases), 7)
        self.assertIs(phases[0]["human_finalization"], f)
        self.assertNotIn("human_finalization", phases[-1])

    def test_admission_callback_prefix_preserves_scope_but_other_physical_phase_cancels(self):
        h, f = scope()
        f.begin(h); f.align(h)
        h.queue = [dict(kind="call", fn=lambda h: None), f.tag(dict(kind="hold"))]
        h.data.time = .125; h._carry()
        self.assertTrue(f.active)
        h.queue = [dict(kind="call", fn=lambda h: None), dict(kind="hold"), f.tag(dict(kind="hold"))]
        h._carry()
        self.assertFalse(f.active)

    def test_no_correction_does_not_add_geometry_admission_or_per_tick_distance_queries(self):
        h, f = scope(goal=(.12, -.07, .02), yaw=90.)
        f.begin(h)
        with patch.object(f, "check_correction", side_effect=AssertionError("ordinary pose rechecked")):
            f.align(h)
            with patch("mujoco.mj_geomDistance", side_effect=AssertionError("per-tick native query")):
                h.data.time = .25; h._carry()
        self.assertTrue(f.ready)
        self.assertEqual(f.check_audit["native_queries"], 0)
        f.close()

    def test_only_actual_active_authorized_exact_pair_applies_to_correction_check(self):
        for active in (False, True):
            h, f = scope(goal=(.008, 0, .02), yaw=0., obstacle=True)
            obstacle = next(g for g in range(h.model.ngeom)
                            if h.model.geom_bodyid[g] == 0 and h.model.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_BOX))
            pair = tuple(sorted((h.item_geoms["food"][0], obstacle)))
            h._recovery_scratch_pair_view = SimpleNamespace(pairs={pair})
            h.recovery_pair_lease = SimpleNamespace(active=active, pairs={pair}, owner="actual",
                policy=SimpleNamespace(exclusions={"actual": {pair}}))
            f.begin(h); f.align(h)
            self.assertEqual(f.adjust, active)
            self.assertLessEqual(f.check_audit["native_queries"], 512)
            if active:
                self.assertGreater(f.check_audit["active_pair_skips"], 0)
            f.close()

    def test_shared_native_face_and_alternate_board_placement_remain_valid(self):
        for yaw in (.13, .63, np.pi/2, 2.4):
            rt = fixture(positions=((.123, -.07, yaw),))
            rt.package = dict(runtime=dict(assembly=dict(broad_face=dict(
                enabled=True, max_tilt_deg=10., max_relative_tilt_deg=10.))))
            self.assertTrue(rt.goal()["satisfied"], rt.goal())
            self.assertTrue(material_face_status(rt, "chocolate0", "bottom0")["satisfied"])
            old = rt.data.xmat[rt.body("chocolate0")].copy()
            rt.data.xmat[rt.body("chocolate0")] = Rotation.from_euler("x", 11., degrees=True).as_matrix().ravel()
            self.assertFalse(material_face_status(rt, "chocolate0", "bottom0")["satisfied"])
            rt.data.xmat[rt.body("chocolate0")] = old


if __name__ == "__main__":
    unittest.main()
