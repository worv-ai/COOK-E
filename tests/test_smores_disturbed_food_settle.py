"""An H+R run (sim 152 s): a held cracker entangled with jostled food, and a base start on occupied board food.

Small XML cases are artificial fixtures, not recipe evidence. Execution
belongs to the root-submitted regression allocation.
"""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from cooke.human.human_skills import SkillError
from cooke.tasks.smores.material_extraction import (
    DISTURBED_FOOD_SPEED_M_S, MaterialExtractionMotion, disturbed_food,
    settle_disturbed_food_then,
)
from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter
from test_smores_free_board import fixture as board_fixture


def fixture(other_x=.03):
    """Held piece on a counter with a released chocolate ``other_x`` away (centre to centre)."""
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="counter" type="box" pos="0 0 -.05" size=".3 .3 .05"/>
      <body name="wrist" pos="0 0 .003"><joint name="wrist_z" type="slide" axis="0 0 1"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
      <body name="piece" pos="0 0 .002"><freejoint/>
        <geom name="piece_geom" type="box" size=".0225 .0225 .002" mass=".01"/></body>
      <body name="choc" pos="{other_x} 0 .0035"><freejoint/>
        <geom name="choc_geom" type="box" size=".017 .0105 .0035" mass=".01"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    h = NS(model=model, data=data, attached={"piece": ("l", np.zeros(3), np.eye(3))},
           hand_geoms={}, recovery_pair_lease=None, queue=[], recovery_motion_service=None)
    h._hand_pose = lambda hand: (data.xpos[model.body("wrist").id].copy(), np.eye(3))

    def speed(name):
        joint = int(model.body_jntadr[model.body(name).id])
        dof = int(model.jnt_dofadr[joint])
        return float(np.linalg.norm(data.qvel[dof:dof+3]))
    rt = NS(model=model, data=data, events=[], items={}, material_used=set(), external_held=set(),
            materials={"piece": dict(kind="cracker", source_side="human"),
                       "choc": dict(kind="chocolate", source_side="human")},
            body=lambda name: model.body(name).id, pos=lambda name: data.xpos[model.body(name).id].copy(),
            manipulable_items=lambda: ["piece", "choc"], claims=NS(owners=lambda key: set()),
            attached=lambda: set(h.attached), speed=speed, sessions=NS(state={}))
    rt.actors = [dict(id="0", kind="human", human=h)]
    skills = NS(runtime=rt, human=h, rotation=lambda name: data.xmat[model.body(name).id].reshape(3, 3).copy(),
                call=lambda fn: dict(kind="call", fn=fn))
    adapter = SmoresObstructionAdapter(skills, "ParkHeldMaterial",
                                       dict(actor="0", item="piece", material="piece"), dict(clearance_m=.0002))
    return NS(model=model, data=data, h=h, rt=rt, adapter=adapter)


def push(f, name, speed):
    joint = int(f.model.body_jntadr[f.model.body(name).id])
    dof = int(f.model.jnt_dofadr[joint])
    f.data.qvel[dof:dof+3] = [speed, 0., 0.]


class DisturbedFood(unittest.TestCase):
    def test_only_moving_released_unowned_food_near_the_payload_counts(self):
        f = fixture()
        self.assertEqual(disturbed_food(f.adapter, "piece"), {})
        push(f, "choc", .13)
        self.assertEqual(set(disturbed_food(f.adapter, "piece")), {"choc"})
        f.rt.external_held = {"choc"}
        self.assertEqual(disturbed_food(f.adapter, "piece"), {})
        far = fixture(other_x=.08)
        push(far, "choc", .13)
        self.assertEqual(disturbed_food(far.adapter, "piece"), {})

    def test_one_bounded_hold_then_the_same_readmission(self):
        f = fixture()
        push(f, "choc", .13)
        expectation, readmit = {}, (lambda h: None)
        phases = settle_disturbed_food_then(f.adapter, "piece", expectation, readmit, segment="raise")
        self.assertEqual([p["kind"] for p in phases], ["hold", "call"])
        self.assertIs(phases[1]["fn"], readmit)
        self.assertLessEqual(phases[0]["timeout"], 1.5)
        self.assertFalse(phases[0]["until"](f.h))
        push(f, "choc", 0.)
        self.assertTrue(phases[0]["until"](f.h))
        self.assertEqual(f.rt.events[-1]["kind"], "human_disturbed_food_settle_wait")
        push(f, "choc", .13)
        self.assertIsNone(settle_disturbed_food_then(f.adapter, "piece", expectation, readmit))
        self.assertLess(DISTURBED_FOOD_SPEED_M_S, .06)

    def test_poll_uses_the_settle_hook_once_and_otherwise_refuses_unchanged(self):
        f = fixture()
        motion = MaterialExtractionMotion.__new__(MaterialExtractionMotion)
        motion.extraction, motion.skills, motion.blocked = NS(), f.adapter.skills, None
        motion.controller = NS(handle=None, advance=lambda handle: NS(status="blocked", certificate=None))
        hold = [dict(kind="hold"), dict(kind="call", fn=lambda h: None)]
        motion.settle_retry = lambda human: hold
        f.h.recovery_motion_service = object()
        motion.poll(f.h)
        self.assertEqual(f.h.queue[:2], hold)
        self.assertIsNone(f.h.recovery_motion_service)
        motion.settle_retry = lambda human: None
        with self.assertRaisesRegex(SkillError, "no certified material separating route"):
            motion.poll(f.h)
        del motion.settle_retry
        with self.assertRaisesRegex(SkillError, "no certified material separating route"):
            motion.poll(f.h)


class FreeStart(unittest.TestCase):
    def board(self, authored_one=(-.20, -.10)):
        rt = board_fixture(positions=((.021, .027, .63),), target=2, partial=1)
        rt.sandwiches[1]["bottom"] = None
        for slot, xy in ((1, authored_one), (2, (.03, .03))):
            for key in ("bottom_cracker_xyz_m", "chocolate_xyz_m", "mount_xyz_m", "top_cracker_xyz_m",
                        "skewer_center_xyz_m", "grasp_xyz_m"):
                rt.assembly_slots[slot][key] = [xy[0], xy[1], rt.assembly_slots[slot][key][2]]
        return rt

    def test_empty_handle_starts_at_a_free_authored_position(self):
        rt = self.board()
        rt.sandwiches[1]["bottom"] = "bottom0"
        self.assertEqual(rt.start_blockers(2), ["bottom0"])
        self.assertEqual(rt.empty_start_positions(), {2: 1})
        self.assertEqual(rt.empty_start_blockers(2), [])
        np.testing.assert_allclose(rt.support.slot_targets(rt, 2)["bottom"][:2], [-.20, -.10])
        np.testing.assert_allclose(rt.support.slot_targets(rt, 1)["bottom"][:2], rt.pos("bottom0")[:2])

    def test_no_free_start_is_reported_and_held_food_is_ignored(self):
        rt = self.board(authored_one=(.025, .02))
        rt.sandwiches[1]["bottom"] = "bottom0"
        self.assertEqual(rt.empty_start_positions(), {2: 2})
        self.assertEqual(rt.empty_start_blockers(2), ["bottom0"])
        rt._held = {"bottom0"}
        rt._cache.clear()
        self.assertEqual(rt.empty_start_blockers(2), [])

    def test_free_own_start_is_unchanged(self):
        rt = self.board()
        rt.assembly_slots[2] = dict(rt.assembly_slots[1])
        rt.assembly_slots[1] = {k: [.3, .2, v[2]] for k, v in rt.assembly_slots[1].items()}
        self.assertEqual(rt.empty_start_positions(), {1: 1, 2: 2})


if __name__ == "__main__":
    unittest.main()
