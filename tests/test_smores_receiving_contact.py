"""Declared board contact uses native tolerances in both duplicate sweeps."""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_obstruction_recovery import CollisionBox
from cooke.human.human_skills import SkillError
from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter
from cooke.tasks.smores.recovery_geometry import check_held_clip
from cooke.tasks.smores.recovery_segments import checked_steps

LOWER = "lower ingredient onto measured receiving support"


class DeclaredReceivingContact(unittest.TestCase):
    def fixture(self, *, z=.005, x=0., tilt=0., declared=True, phase=LOWER):
        model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
          <geom name="board" type="box" size=".1 .1 .005"/>
          <geom name="unrelated_board" type="box" pos=".5 0 0" size=".1 .1 .005"/>
          <body name="wrist" pos="{x} 0 .04"><joint name="wrist_z" type="slide" axis="0 0 1"/>
            <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
          <body name="piece" pos="{x} 0 .04"><freejoint/>
            <geom name="food" type="box" size=".01 .01 .002" mass=".01"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        rotation = Rotation.from_euler("x", tilt, degrees=True).as_matrix()
        body = model.body("piece").id
        adr = int(model.jnt_qposadr[model.body_jntadr[body]])
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation.reshape(9))
        data.qpos[adr+3:adr+7] = quaternion
        mujoco.mj_forward(model, data)
        food, board = model.geom("food").id, model.geom("board").id
        def box(g):
            return CollisionBox(data.geom_xpos[g].copy(), model.geom_size[g].copy(),
                                data.geom_xmat[g].reshape(3,3).copy(),g,"piece" if g == food else "@geom:"+str(g))
        human = NS(model=model,data=data,body=NS(names=["wrist_z"],state=np.zeros(1)),
            hand_body={"l":model.body("wrist").id},attached={"piece":("l",np.zeros(3),rotation)},
            natural=NS(pending=None),force_side=None,phase_name=phase,frame_interval=lambda *a:.04,
            objects_h=lambda:{})
        human.body.joints = lambda: human.body.state.copy()
        def move(*args):
            human.body.state = np.array([z-.04])
            return [human.body.state.copy()],[],"accepted"
        human._move = move
        def preview(command, *, prepare=None):
            previous = human.body.state.copy()
            try:
                if prepare:
                    prepare(human)
                command(human)
                return True
            except SkillError:
                return False
            finally:
                human.body.state = previous
        human.preview_reach = preview
        rt = NS(model=model,data=data,body=lambda name:body,pos=lambda name:data.xpos[body].copy(),
            materials={"piece":dict(size_xyz_m=[.02,.02,.004])},events=[],
            package=dict(runtime=dict(assembly=dict(broad_face=dict(enabled=True,max_tilt_deg=10.,max_relative_tilt_deg=10.)))),
            claims=NS(history=[]),heat=NS(snapshot=lambda:{}),sessions=NS(state={}))
        adapter = NS(runtime=rt,human=human,task="PlaceBottomCracker",binding=dict(material="piece"),
            actor="0",_geom_owners={food:"piece"},payload=lambda name:[name],geoms=lambda name:[food],
            boxes=lambda name:[box(food)],world_boxes=lambda excluding:[box(board)],
            intended=lambda:(set(),{board if declared else model.geom("unrelated_board").id}),
            floor_contains=SmoresObstructionAdapter.floor_contains,
            skills=NS(rotation=lambda name:rotation,call=lambda fn:dict(kind="call",fn=fn)))
        adapter.receiving_floor = lambda g:SmoresObstructionAdapter.receiving_floor(adapter,g)
        adapter.transformed = lambda name,p,r:[CollisionBox(np.asarray(p),model.geom_size[food].copy(),r,food,name)]
        return NS(model=model,data=data,human=human,adapter=adapter,frame=np.array([z-.04]))

    def both(self, f):
        before = (f.data.qpos.copy(),f.data.qvel.copy(),f.model.geom_contype.copy(),
                  f.model.geom_conaffinity.copy(),mujoco.get_mjcb_contactfilter())
        results = []
        try:
            check_held_clip(f.adapter,[f.frame],None)
            results.append(True)
        except SkillError:
            results.append(False)
        phases = checked_steps(f.adapter,[dict(kind="steps",name=f.human.phase_name,steps=[lambda h:{}])],
            original_task="PlaceBottomCracker",original_item="piece",allow_fallback=False)
        try:
            phases[0]["fn"](f.human)
            results.append(True)
        except SkillError:
            results.append(False)
        for current, expected in zip((f.data.qpos,f.data.qvel,f.model.geom_contype,f.model.geom_conaffinity),before[:4]):
            np.testing.assert_array_equal(current,expected)
        self.assertIs(mujoco.get_mjcb_contactfilter(),before[4])
        return results

    def test_shallow_exact_receiving_board_passes_both_checks_without_masks_or_pose_write(self):
        f = self.fixture()
        self.assertEqual(self.both(f),[True,True])
        witness = f.adapter.binding["segment_previews"][-1]["native_clearance_witnesses"]
        self.assertTrue(any(row["reason"] == "native_intended_receiving_contact" for row in witness))
        self.assertFalse(f.adapter.runtime.events)

    def test_unrelated_support_deeper_contact_and_invalid_face_or_footprint_still_refuse(self):
        cases = [dict(declared=False),dict(z=.003),dict(phase="carry ingredient above shared assembly"),
                 dict(x=.095),dict(z=.0085,tilt=15.)]
        for options in cases:
            with self.subTest(options=options):
                self.assertEqual(self.both(self.fixture(**options)),[False,False])


if __name__ == "__main__":
    unittest.main()
