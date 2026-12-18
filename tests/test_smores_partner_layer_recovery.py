"""Human recovery of a Robot layer left off-centre on a shared-board base (an H+R run).

FlatRules withholds PlaceChocolate / AssembleSkewer / PlaceTopCracker on a started base where partner food
intrudes outside the slot chain or the Robot hand is near (layer_partner_blockers). The recovery bindings
(TakeOffSmoresLayer) are separate: they must still offer the intruding Robot layer once the Robot has left it
(hand away, released, settled), so the base is not blocked forever, and must not offer it while the Robot
holds it, touches it, has its hand at it or it is still moving (the Human waits). Goal predicates are unchanged.

The toy XML case is an artificial fixture; the ingredient-mat case builds the real ingredient-mat scene. Execution belongs to
the root-submitted regression allocation.
"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from test_smores_park_release_height import board

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs/tasks/smores"
TAKE_OFF = "TakeOffSmoresLayer"


def push(model, data, body, speed):
    dof = int(model.jnt_dofadr[int(model.body_jntadr[body])])
    data.qvel[dof:dof+3] = [speed, 0., 0.]


class RecoveryWait(unittest.TestCase):
    """FreeBoardRuntime.recovery_wait_reason on the toy board (base + intruding partner chocolate + Robot finger)."""

    def test_free_piece_may_be_taken(self):
        rt = board()
        self.assertEqual(rt.layer_partner_blockers(1, "human"), ["partner partner_choc"])
        self.assertIsNone(rt.recovery_wait_reason("partner_choc"))

    def test_robot_hand_at_the_piece_waits_until_it_has_moved_away(self):
        rt = board()
        for xyz, waiting in (([.035, 0., .05], True), ([.08, 0., .02], True), ([.035, 0., .30], False),
                             ([.20, -.20, .03], False)):
            rt.data.mocap_pos[0] = xyz
            mujoco.mj_forward(rt.model, rt.data)
            reason = rt.recovery_wait_reason("partner_choc")
            if waiting:
                self.assertIn("Robot hand is at this food", reason or "", xyz)
            else:
                self.assertIsNone(reason, xyz)

    def test_moving_piece_waits_until_it_has_settled(self):
        rt = board()
        push(rt.model, rt.data, rt.body("partner_choc"), .1)
        self.assertIn("still moving", rt.recovery_wait_reason("partner_choc"))
        push(rt.model, rt.data, rt.body("partner_choc"), .01)
        self.assertIsNone(rt.recovery_wait_reason("partner_choc"))

    def test_non_material_names_are_not_judged_here(self):
        rt = board()
        self.assertIsNone(rt.recovery_wait_reason("not_a_material"))


class V3bRobotLayerOffCentre(unittest.TestCase):
    """Real ingredient-mat scene: a Robot cracker on the shared board with a Robot chocolate leaning off-centre on it."""

    @classmethod
    def setUpClass(cls):
        try:
            cls._set_up_scene()
        except BaseException:
            if getattr(cls, "env", None) is not None:
                cls.env.stop()
            raise

    @classmethod
    def _set_up_scene(cls):
        from scripts.run.smores import launch
        from scripts.run.smores.native import physics, setup

        cls.env = patch.dict(os.environ, COOKE_TASK="smores",
                             COOKE_TASK_DIR="configs/tasks/smores/engine")
        cls.env.start()
        cls.tmp = tempfile.TemporaryDirectory()
        try:
            cls.c = setup(Path(cls.tmp.name), launch.experiment_spec(EXP / "solo.yaml"), "collab")
        except (FileNotFoundError, OSError) as error:
            cls.tmp.cleanup()
            cls.env.stop()
            raise unittest.SkipTest(f"native scene assets unavailable: {error}")
        c = cls.c
        rt, model, data = c.runtime, c.model, c.data
        robot = sorted(n for n, s in rt.materials.items() if s["source_side"] == "robot")
        cls.cracker = next(n for n in robot if rt.materials[n]["kind"] == "cracker")
        cls.choc = next(n for n in robot if rt.materials[n]["kind"] == "chocolate")
        bottom = np.asarray(rt.support.slot_targets(rt, min(rt.sandwiches))["bottom"], float)
        lift = (float(rt.materials[cls.cracker]["size_xyz_m"][2]) + float(rt.materials[cls.choc]["size_xyz_m"][2])) / 2
        for name, xyz in ((cls.cracker, bottom), (cls.choc, bottom + [.030, 0., lift + .001])):
            joint = int(model.body_jntadr[rt.body(name)])
            adr, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            data.qpos[adr:adr+7] = [*xyz, 1., 0., 0., 0.]
            data.qvel[dof:dof+6] = 0.
        mujoco.mj_forward(model, data)
        end, tick = float(data.time) + 1.5, float(data.time)
        while float(data.time) < end:
            if float(data.time) >= tick - 1e-9:
                rt.update(float(data.time))
                c.rules.observe()
                c.executor.update(c.hold, .01)
                tick = float(data.time) + .01
            physics(c)
        rt.reconcile_slots(float(data.time))
        c.rules.observe()
        cls.slot = next((s for s, e in rt.sandwiches.items() if e.get("bottom") == cls.cracker), None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        cls.env.stop()

    def offers(self):
        rules = self.c.rules
        rules.binding_diagnostics.pop(("0", TAKE_OFF), None)
        rows = rules.bind_repair("0", dict(actor="0", side="human", task=TAKE_OFF), set(), None)
        excluded = rules.binding_diagnostics[("0", TAKE_OFF)]["excluded"]
        return [r["item"] for r in rows], {e["item"]: e["reason"] for e in excluded}

    def test_00_scene_reproduces_the_partner_layer_off_centre(self):
        rt = self.c.runtime
        self.assertIsNotNone(self.slot, "the Robot cracker was not adopted as a started base")
        entry = rt.sandwiches[self.slot]
        self.assertNotIn(self.choc, entry.values())
        self.assertLess(rt.speed(self.choc), .05)
        self.assertEqual(rt.layer_partner_blockers(self.slot, "human"), ["partner " + self.choc])

    def test_a_layer_exclusion_does_not_withhold_the_recovery(self):
        available = self.c.agent.candidates()
        self.assertIn("partner is working at this base: partner " + self.choc, available["PlaceChocolate"])
        self.assertEqual(available[TAKE_OFF], "")
        offered, _ = self.offers()
        self.assertIn(self.choc, offered)

    def test_b_robot_gone_and_piece_settled_offers_take_off(self):
        rt = self.c.runtime
        self.assertEqual(set(getattr(rt, "external_held", ()) or ()), set())
        self.assertIsNone(rt.recovery_wait_reason(self.choc))
        offered, _ = self.offers()
        self.assertIn(self.choc, offered)

    def test_c_robot_holding_hand_at_it_or_still_moving_withholds_take_off(self):
        c = self.c
        rt, model, data = c.runtime, c.model, c.data
        rt.external_held = {self.choc}
        try:
            offered, excluded = self.offers()
            self.assertNotIn(self.choc, offered)
            self.assertEqual(excluded[self.choc], "target held by Robot")
        finally:
            rt.external_held = set()
        tips = [b for b in range(model.nbody) if (model.body(b).name or "").startswith("yam_")
                and "_tip_" in (model.body(b).name or "")]
        self.assertTrue(tips)
        tip = min(tips, key=lambda b: np.linalg.norm(data.xpos[b] - rt.pos(self.choc)))
        root = tip
        while (model.body(int(model.body_parentid[root])).name or "").startswith("yam_"):
            root = int(model.body_parentid[root])
        self.assertEqual(int(model.body_jntnum[root]), 0)
        saved = model.body_pos[root].copy()
        try:
            parent = data.xmat[int(model.body_parentid[root])].reshape(3, 3)
            model.body_pos[root] += parent.T @ (rt.pos(self.choc) + [0., 0., .03] - data.xpos[tip])
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(data.xpos[tip], rt.pos(self.choc) + [0., 0., .03], atol=1e-6)
            offered, excluded = self.offers()
            self.assertNotIn(self.choc, offered)
            self.assertIn(excluded[self.choc], ("Robot hand is at this food: wait until the Robot has moved away",
                                                "Robot is contacting the target"))
            self.assertIn("Robot hand", rt.layer_partner_blockers(self.slot, "human"))
        finally:
            model.body_pos[root] = saved
            mujoco.mj_forward(model, data)
        offered, _ = self.offers()
        self.assertIn(self.choc, offered)
        body = rt.body(self.choc)
        dof = int(model.jnt_dofadr[int(model.body_jntadr[body])])
        saved_v = data.qvel[dof:dof+6].copy()
        try:
            push(model, data, body, .1)
            offered, excluded = self.offers()
            self.assertNotIn(self.choc, offered)
            self.assertEqual(excluded[self.choc], "food is still moving: wait until it has settled")
        finally:
            data.qvel[dof:dof+6] = saved_v


if __name__ == "__main__":
    unittest.main()
