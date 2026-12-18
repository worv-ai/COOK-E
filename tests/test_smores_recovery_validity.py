"""Real small-model geometry plus controller-contract stubs; no full Human route proof."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from test_human_recovery_motion import Adapter
from cooke.human.human_recovery_motion import HumanRecoveryMotion, RecoveryIntent
from cooke.tasks.smores.discard_motion import Box, DiscardMotion, Scene
from cooke.tasks.smores.recovery_motion import SmoresRecoveryMotion
from cooke.tasks.smores.recovery_motion import PutdownPairLease


class RecoveryValidity(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="table" type="box" pos="0 0 -.05" size=".5 .5 .05"/>
          <geom name="heater" type="box" pos="0 .6 .3" size=".1 .1 .1"/>
          <body name="yam_peer" pos=".8 .6 .05"><freejoint name="robot_pose"/>
            <geom name="robot" type="box" size=".02 .02 .02"/></body>
          <body name="food" pos="-.2 0 .05"><freejoint/>
            <geom name="food" type="box" size=".01 .01 .01"/></body>
          <body name="minor" pos="0 .8 .03"><freejoint/>
            <geom name="minor" type="box" size=".01 .01 .01"/></body>
        </worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.human = NS(model=self.model, data=self.data, attached={"food": ("r", "fixed-grasp")},
            body=NS(save=lambda: dict(fixed=True), T=np.eye(4)), queue=[], frames=[], log=[],
            wrist_rotation={}, extra_rot={}, base_adr=np.array([], dtype=int),
            natural=NS(kind={}, item={}, width={}, carried_grasps={}, bowl_grasps={}, steps=[]))
        leases = {}
        claims = NS(leases=leases, history=[], owners=lambda key: {v.owner for v in leases.values() if key in v.keys})
        self.runtime = NS(model=self.model, data=self.data, actors=[], claims=claims,
            heat=NS(snapshot=lambda: dict(fixed_dose=40.)), events=[],
            sessions=NS(state={"r": dict(exit_dose=40., heated=False)}), items={"r": dict(phase="held_removed")},
            facts=lambda *args: dict(mounted=True), body=lambda name: self.model.body(name).id,
            attached=lambda: set(self.human.attached), external_held=set(), materials={"minor": {}},
            material_used=set(), in_assembly=lambda name: False, material_measure=lambda name: NS(hot=False))
        self.motion = DiscardMotion.__new__(DiscardMotion)
        m = self.motion
        m.item, m.rod, m.task, m.hand, m.temporary = "r", "food", "ParkHeldSkewer", "r", None
        m.binding = dict(actor="0", resources=("food", "material/food"), pose_region=dict(center=[.2, 0]))
        m.s = NS(data=self.data, model=self.model, surface=0., human=self.human, runtime=self.runtime,
            position=lambda name: self.data.xpos[self.model.body(name).id],
            heat_zone=lambda: NS(contains=lambda point: False))
        m.snapshot = lambda: (self.data.xpos[self.model.body("food").id].copy(), np.eye(3))
        m.zone = lambda: dict(center_xy_m=[0., 0.], size_xyz_m=[1., 1., .1])
        grasp = deepcopy(self.human.attached)
        m.grasp_unchanged = lambda human: human.attached == grasp
        m.signature = lambda: dict(qpos=self.data.qpos.copy(), geom=self.data.geom_xpos.copy(),
            claims=[(key, v.owner, v.keys) for key, v in leases.items()])
        m.measured_scene = self.scene
        m.scene = self.scene()
        self.native = SmoresRecoveryMotion.__new__(SmoresRecoveryMotion)
        self.native.motion, self.native.selected, self.native.human, self.native.runtime = m, m, self.human, self.runtime
        self.native.cancelled = False
        self.native.history = deepcopy(self.runtime.sessions.state["r"])
        self.native.terminal = dict(phase="held_removed")
        self.route = dict(actions=[dict(lower=True, fk_path=[(np.array([-.1, 0., .05]), np.eye(3)),
            (np.array([.2, 0., .015]), np.eye(3))])], temporary=None, assisted_pairs=None)

    def scene(self):
        scene = Scene.__new__(Scene)
        scene.model, scene.data, scene.skills = self.model, self.data, self.motion.s
        scene.external = [self.model.geom(name).id for name in ("table", "heater", "robot", "minor")]
        scene.ids, scene.ignored_pairs = list(scene.external), frozenset()
        scene.carried, scene.food, scene.own_bodies = {"food"}, "food", set()
        scene.payload = [Box("food", np.zeros(3), np.eye(3), np.full(3, .01), "food", self.model.geom("food").id)]
        scene.radius, scene.support_geoms = .02, {self.model.geom("table").id}
        scene.worktops = [scene.box(self.model.geom("table").id, self.data)]
        scene.blocker = lambda geom, role: dict(geom_id=geom, payload_role=role)
        return scene

    def move_robot(self, position):
        address = int(self.model.joint("robot_pose").qposadr[0])
        self.data.qpos[address:address+3] = position
        mujoco.mj_forward(self.model, self.data)

    def valid_after(self, change):
        before = self.native.capture_observation()
        change()
        after = self.native.capture_observation()
        qpos = self.data.qpos.copy()
        answer = self.native.recovery_observation_valid(before, after, self.route)
        np.testing.assert_array_equal(qpos, self.data.qpos)
        return answer

    def test_remote_robot_motion_and_minor_jitter_keep_retained_route(self):
        self.assertTrue(self.valid_after(lambda: self.move_robot([.9, .6, .05])))
        self.assertTrue(self.valid_after(lambda: self.move_robot([.900001, .6, .05])))

    def test_robot_entering_remaining_corridor_is_rejected(self):
        self.assertFalse(self.valid_after(lambda: self.move_robot([0., 0., .05])))

    def test_current_pose_bridge_and_singleton_route_cannot_skip_a_blocker(self):
        self.route["actions"][0]["fk_path"] = [(np.array([.2, 0., .015]), np.eye(3))]
        self.assertFalse(self.valid_after(lambda: self.move_robot([0., 0., .05])))

    def test_changed_grasp_or_requested_target_is_rejected(self):
        self.assertFalse(self.valid_after(lambda: self.human.attached.update(food=("r", "other-grasp"))))
        self.human.attached = {"food": ("r", "fixed-grasp")}
        self.assertFalse(self.valid_after(lambda: self.motion.binding.update(pose_region=dict(center=[.3, 0]))))

    def test_unrelated_claim_does_not_invalidate_but_payload_claim_does(self):
        self.assertTrue(self.valid_after(lambda: self.runtime.claims.leases.update(
            remote=NS(owner="actor:9", kind="motion", keys=("unrelated/cup",)))))
        self.assertFalse(self.valid_after(lambda: self.runtime.claims.leases.update(
            payload=NS(owner="actor:9", kind="motion", keys=("material/food",)))))

    def test_a_bare_rod_keeps_its_route_but_a_mount_change_during_planning_does_not(self):
        """An H-R run: a DiscardSkewer of a rod whose marshmallow had fallen (mounted False at planning and now) was
        refused 25 times with scene_changed_during_planning. Only a change of the mount since planning refuses it."""
        mounted = dict(value=False)
        self.runtime.facts = lambda *args: dict(mounted=mounted["value"])
        self.assertFalse(self.valid_after(lambda: None))
        self.native.start_mounted = False
        self.assertTrue(self.valid_after(lambda: None))
        self.assertIsNone(self.native.execution_guard(tick_lease=False))
        self.route = None
        self.assertTrue(self.valid_after(lambda: None))
        self.assertFalse(self.valid_after(lambda: mounted.update(value=True)))
        self.assertFalse(self.valid_after(lambda: mounted.update(value=False)))
        mounted["value"] = True
        self.assertTrue(self.valid_after(lambda: None))

    def test_lowered_actual_support_is_rejected(self):
        before = self.native.capture_observation()
        self.model.geom_pos[self.model.geom("table").id, 2] = -.3
        mujoco.mj_forward(self.model, self.data)
        self.assertFalse(self.native.recovery_observation_valid(before, self.native.capture_observation(), self.route))

    def test_parking_heat_crossing_is_rejected(self):
        before = self.native.capture_observation()
        self.motion.s.heat_zone = lambda: NS(contains=lambda point: -.04 < point[0] < .04)
        self.assertFalse(self.native.recovery_observation_valid(before, self.native.capture_observation(), self.route))

    def test_distant_high_worktop_cannot_mask_lowered_payload_support(self):
        before = self.native.capture_observation()
        self.model.geom_pos[self.model.geom("table").id, 2] = -.3
        mujoco.mj_forward(self.model, self.data)
        scene = self.scene()
        scene.worktops.append(Box("remote top", np.array([.8, .8, .2]), np.eye(3), np.full(3, .05)))
        self.motion.measured_scene = lambda: scene
        self.assertFalse(self.native.recovery_observation_valid(before, self.native.capture_observation(), self.route))

    def test_raised_support_still_checks_actual_collision(self):
        def raise_support():
            self.model.geom_pos[self.model.geom("table").id, 2] = -.025
            mujoco.mj_forward(self.model, self.data)
        self.assertFalse(self.valid_after(raise_support))

    def test_missing_or_nonfinite_relevant_support_cannot_supply_release_height(self):
        scene = self.scene()
        final = self.route["actions"][-1]["fk_path"][-1]
        for tops in ([], [Box("invalid top", np.full(3, np.nan), np.eye(3), np.full(3, .05))]):
            with self.subTest(tops=tops):
                scene.worktops = tops
                self.assertIsNone(scene.release_support_height(final))

    def controller(self):
        adapter = Adapter()
        adapter.normal = [True]
        adapter.capture_observation = self.native.capture_observation
        adapter.recovery_observation_valid = self.native.recovery_observation_valid
        preview = adapter.preview
        def outcome(candidate, mode):
            return dict(preview(candidate, mode), route=deepcopy(self.route))
        adapter.preview = outcome
        service = HumanRecoveryMotion(adapter, clock=lambda: 0.)
        handle = service.begin(RecoveryIntent("ParkHeldSkewer", "r", "0", "park"))
        return adapter, service, handle

    def test_pending_search_keeps_handle_iterator_and_original_deadline(self):
        adapter, service, handle = self.controller()
        deadline, iterator = handle.deadline, handle.candidates
        self.move_robot([.9, .6, .05])
        service.advance(handle)
        self.assertIs(service.handle, handle)
        self.assertIs(handle.candidates, iterator)
        self.assertEqual(handle.deadline, deadline)
        self.assertIsNotNone(handle.certificate)
        self.assertEqual(len(adapter.previews), 1)

    def test_readonly_offer_keeps_certificate_and_actual_start_records_revalidation(self):
        adapter, service, handle = self.controller()
        service.advance(handle)
        certificate = handle.certificate
        self.move_robot([.9, .6, .05])
        live = self.native.capture_observation()
        offer = service.held_chain_options("0", live["scene_token"])[0]
        self.assertEqual(offer["feasibility"], "verified")
        self.assertIs(handle.certificate, certificate)
        self.assertNotEqual(certificate.fingerprint, live["fingerprint"])
        self.assertTrue(service.start(certificate))
        self.assertTrue(adapter.started)
        self.assertEqual(handle.certificate.fingerprint, live["fingerprint"])
        proof = next(e for e in adapter.events if e.get("issue_code") == "same_route_current_geometry_revalidated")
        self.assertEqual(proof["previous_plan_token"], certificate.token)
        self.assertFalse(proof["route_changed"])

    def test_blocking_robot_prevents_actual_start_and_does_not_apply_old_certificate(self):
        adapter, service, handle = self.controller()
        service.advance(handle)
        certificate = handle.certificate
        self.move_robot([0., 0., .05])
        self.assertFalse(service.start(certificate))
        self.assertFalse(adapter.started)

    def test_readonly_query_does_not_tick_or_release_an_active_lease_even_on_rejection(self):
        for expired in (False, True):
            with self.subTest(expired=expired):
                lease = PutdownPairLease.__new__(PutdownPairLease)
                lease.active, lease.started, lease.duration_s = True, -3. if expired else 0., 2.
                lease.policy = NS(exclusions={"owned": {(1, 2)}})
                lease.bound_violation = lambda: "minor ownership changed"
                def stateful_tick(now):
                    lease.active = False
                    lease.policy.exclusions.clear()
                    self.runtime.events.append(dict(kind="lease_closed_by_query"))
                lease.tick = stateful_tick
                self.human.recovery_pair_lease = lease
                before = self.native.capture_observation()
                masks = self.model.geom_contype.copy(), self.model.geom_conaffinity.copy()
                self.assertFalse(self.native.recovery_observation_valid(before, before, self.route))
                self.assertTrue(lease.active)
                self.assertEqual(lease.policy.exclusions, {"owned": {(1, 2)}})
                self.assertEqual(self.runtime.events, [])
                np.testing.assert_array_equal(self.model.geom_contype, masks[0])
                np.testing.assert_array_equal(self.model.geom_conaffinity, masks[1])

    def test_old_assisted_minor_pair_cannot_exclude_a_now_robot_held_payload(self):
        food, minor = self.model.geom("food").id, self.model.geom("minor").id
        self.route["assisted_pairs"] = dict(pairs=[(food, minor)], minor_geoms={minor: ("minor",)})
        before = self.native.capture_observation()
        self.runtime.external_held.add("minor")
        after = self.native.capture_observation()
        self.assertEqual(before["fingerprint"], after["fingerprint"])
        controller = HumanRecoveryMotion(self.native)
        self.assertFalse(controller.observation_matches(before, after, self.route))
        self.assertFalse(hasattr(self.human, "_recovery_scratch_pair_view"))

    def test_old_pair_cannot_exclude_protected_table_without_current_minor_authority(self):
        self.route["assisted_pairs"] = dict(pairs=[(self.model.geom("food").id, self.model.geom("table").id)])
        before = self.native.capture_observation()
        self.assertFalse(self.native.recovery_observation_valid(before, before, self.route))
        self.assertFalse(hasattr(self.human, "_recovery_scratch_pair_view"))


class DefaultAdapterValidity(unittest.TestCase):
    def test_non_smores_adapter_keeps_original_certificate_scene_token_requirement(self):
        adapter = Adapter()
        adapter.normal = [True]
        service = HumanRecoveryMotion(adapter, clock=lambda: 0.)
        handle = service.begin(RecoveryIntent("ParkHeldSkewer", "random-rod", "7", "park"))
        service.advance(handle)
        certificate = handle.certificate
        capture = adapter.capture_observation
        adapter.capture_observation = lambda: dict(capture(), scene_token="later-scene", snapshot_id="later")
        self.assertEqual(service.held_chain_options("7", "later-scene")[0]["feasibility"], "unknown")
        self.assertIs(handle.certificate, certificate)


if __name__ == "__main__":
    unittest.main()
