"""Human assists for a base the partner left out of reach on the shared plating board.

An H+R run (171.6 s): a Robot base rested 7.6 cm toward the Robot from the slot line and the Human's PlaceChocolate
was refused ("the body ends 6.0 cm from the target"). smores.far_base: (1) a refused tagged carry/lowering is planned
once more with a deeper lean (a via point also with a looser arrival); (2) still refused, the free hand pulls the
whole base stack along the board toward the Human, never while the Robot is at / holding / contacting the stack or
a piece moves, and only to a free, on-board footprint.

The pure cases need no scene. The ingredient-mat case builds the real ingredient-mat scene; execution belongs to a Slurm job.
"""

import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.tasks.smores import far_base as fb
from cooke.human.human_skills import SkillError

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs/tasks/smores"
REFUSED = (
    "left hand pose unreachable (the body ends 6.0 cm from the target). This motion was not executed. "
    "No feasible reach after 7 standing-pose plans."
)


class Tags(unittest.TestCase):
    def test_strip_and_relax(self):
        tag = dict(via=True, lean_deg=34.0, via_tolerance_m=0.08, max_extra_m=0.1)
        by_hand = {"l": dict(x=1.0, y=2.0, z=3.0, board_reach=tag), "r": dict(gripper=1.0)}
        clean, tags = fb.strip_board_reach(by_hand)
        self.assertEqual(clean, {"l": dict(x=1.0, y=2.0, z=3.0), "r": dict(gripper=1.0)})
        self.assertEqual(tags, {"l": tag})
        relaxed = fb.relaxed_commands(clean, tags)
        self.assertEqual(relaxed["l"]["accuracy"], {"position_m": 0.08})
        self.assertNotIn("accuracy", clean["l"])
        self.assertNotIn("accuracy", fb.relaxed_commands(clean, {"l": dict(tag, via=False)})["l"])
        self.assertEqual(fb.strip_board_reach({"l": dict(x=1.0)}), ({"l": dict(x=1.0)}, {}))

    def test_shortened_via_moves_only_a_via_point_back_toward_the_hand(self):
        via = dict(via=True, lean_deg=34.0, via_tolerance_m=0.08, max_extra_m=0.1)
        by_hand = {"l": dict(x=0.0, y=0.0, z=0.30, accuracy={"position_m": 0.08}), "r": dict(x=0.5, y=0.0, z=0.1)}
        pinch = {"l": np.array([0.0, 0.0, 0.10]), "r": np.array([0.0, 0.0, 0.0])}
        out = fb.shortened_via(by_hand, {"l": via, "r": dict(via, via=False)}, pinch, 0.06)
        self.assertAlmostEqual(out["l"]["z"], 0.23)
        self.assertEqual(out["l"]["accuracy"], {"position_m": 0.08})
        self.assertEqual(out["r"], by_hand["r"])
        self.assertEqual(by_hand["l"]["z"], 0.30)
        self.assertAlmostEqual(
            fb.shortened_via(by_hand, {"l": via}, {"l": np.array([0.0, 0.0, 0.28])}, 0.06)["l"]["z"], 0.28
        )

    def test_distance_refusals_only(self):
        self.assertTrue(fb.distance_refusal([REFUSED]))
        self.assertAlmostEqual(fb.reach_miss_m([REFUSED]), 0.06)
        self.assertTrue(
            fb.distance_refusal(
                [
                    "right hand pose unreachable (it needs the trunk bent 31 deg, more "
                    "than a person leans over a table). This motion was not executed."
                ]
            )
        )
        self.assertIsNone(fb.reach_miss_m(["it needs the trunk bent 31 deg"]))
        for text in (
            "left hand pose unreachable (the body or carried object would intersect a fixture).",
            "current recovery payload sweep intersects robot_cracker_bottom_03",
        ):
            self.assertFalse(fb.distance_refusal([text]))

    def test_only_board_layer_carry_and_lowering_are_tagged(self):
        rt = SimpleNamespace(package={"runtime": {}})
        skills = SimpleNamespace(runtime=rt, call=lambda fn: dict(kind="call", fn=fn))
        step = lambda h: {"l": dict(x=0.1, y=0.2, z=0.3)}  # noqa: E731
        phases = [
            dict(kind="steps", name="raise ingredient clear of supply", steps=[step]),
            dict(kind="steps", name="carry ingredient above shared assembly", steps=[step, step]),
            dict(kind="steps", name="lower ingredient onto measured receiving support", steps=[step]),
            dict(kind="call", fn=None),
        ]
        binding = dict(plate=3, material="robot_chocolate_03", actor="0")
        out = fb.tag_material_phases(skills, "PlaceChocolate", binding, phases)
        self.assertIs(out[0], phases[0])
        self.assertEqual([p["kind"] for p in out[1:3]], ["call", "call"])
        out = [out[0], *out[3:]]
        self.assertEqual(
            out[1]["far_base_pull"], dict(plate=3, task="PlaceChocolate", material="robot_chocolate_03", actor="0")
        )
        self.assertTrue(out[1]["steps"][0](None)["l"]["board_reach"]["via"])
        self.assertFalse(out[2]["steps"][0](None)["l"]["board_reach"]["via"])
        self.assertNotIn("board_reach", phases[1]["steps"][0](None)["l"])
        self.assertIs(fb.tag_material_phases(skills, "PlaceBottomCracker", binding, phases), phases)
        rt.package["runtime"]["human_far_base"] = dict(reach_enabled=False, pull_enabled=False)
        off = fb.tag_material_phases(skills, "PlaceChocolate", binding, phases)
        off = [p for p in off if p["kind"] != "call" or p is phases[3]]
        self.assertNotIn("far_base_pull", off[1])
        self.assertNotIn("board_reach", off[1]["steps"][0](None)["l"])


class LevelKeepFace(unittest.TestCase):
    """A recorded run: a chocolate taken off a stack was held upside down (174 deg from the z-up level pose)."""

    def test_upside_down_piece_levels_without_a_flip(self):
        from scipy.spatial.transform import Rotation
        from cooke.tasks.smores.task import FlatSkills

        for roll, heading in ((169.0, 30.0), (-172.0, -100.0), (11.0, 45.0), (0.0, 0.0)):
            R = (
                Rotation.from_euler("z", heading, degrees=True) * Rotation.from_euler("x", roll, degrees=True)
            ).as_matrix()
            L = FlatSkills.level_keep_face(R)
            self.assertAlmostEqual(abs(float(L[2, 2])), 1.0, places=9)
            self.assertEqual(np.sign(L[2, 2]), np.sign(R[2, 2]))
            turn = float(np.degrees(Rotation.from_matrix(L @ R.T).magnitude()))
            self.assertLess(turn, 12.0)
            np.testing.assert_allclose(
                L[:2, 0] / np.linalg.norm(L[:2, 0]), R[:2, 0] / np.linalg.norm(R[:2, 0]), atol=1e-9
            )


class ReachLadder(unittest.TestCase):
    """SmoresMotionController.far_board_reach with a recording planner (no scene)."""

    def human(self, miss=0.06, text=REFUSED):
        emitted = []
        h = SimpleNamespace(
            phase_name="carry ingredient above shared assembly",
            motion_lean_deg=26.0,
            natural=SimpleNamespace(reach_failure=dict(residual_m={"l": miss})),
            body=SimpleNamespace(pinch=lambda side: np.array([0.0, 0.0, 0.9]), lean_deg=lambda: 30.0),
            _emit=lambda kind, **row: emitted.append(dict(row, kind=kind)),
        )
        return h, emitted, (None, None, text)

    def run_ladder(self, h, refused, tags, accept_at=None):
        from cooke.human import human_skills
        from cooke.tasks.smores.motion import SmoresMotionController

        calls = []

        def plan(commands):
            calls.append(
                dict(
                    commands=commands,
                    lean=h.motion_lean_deg,
                    skill_lean=human_skills.SKILL_MAX_LEAN_DEG,
                    soft=getattr(h, "soft_wrist_turns", False),
                )
            )
            return ([np.zeros(3)], [], "ok") if len(calls) == accept_at else (None, None, "still refused")

        before = human_skills.SKILL_MAX_LEAN_DEG
        result = SmoresMotionController.far_board_reach(h, plan, [{"l": dict(x=0.0, y=0.0, z=1.2)}], tags, refused)
        self.assertEqual(human_skills.SKILL_MAX_LEAN_DEG, before)
        self.assertEqual(h.motion_lean_deg, 26.0)
        self.assertFalse(hasattr(h, "soft_wrist_turns"))
        return result, calls

    def test_via_point_soft_wrist_first_deeper_lean_last(self):
        h, emitted, refused = self.human()
        tag = dict(via=True, lean_deg=34.0, via_tolerance_m=0.08, max_extra_m=0.1)
        result, calls = self.run_ladder(h, refused, {"l": tag})
        self.assertIs(result, refused)
        self.assertEqual([(c["soft"], c["lean"]) for c in calls], [(True, 26.0), (True, 26.0), (True, 34.0)])
        self.assertTrue(all(c["commands"]["l"]["accuracy"] == {"position_m": 0.08} for c in calls))
        self.assertAlmostEqual(calls[1]["commands"]["l"]["z"], 1.2 - 0.07)
        self.assertEqual(emitted[-1]["kind"], "smores_far_board_reach_refused")
        self.assertEqual(h.natural.reach_failure, dict(residual_m={"l": 0.06}))
        h, emitted, refused = self.human()
        result, calls = self.run_ladder(h, refused, {"l": tag}, accept_at=1)
        self.assertEqual(result[2], "ok")
        self.assertEqual(emitted[-1]["accepted_by"], "via tolerance, soft wrist")

    def test_placement_keeps_tolerance_and_wrist_and_gets_only_the_deeper_lean(self):
        h, emitted, refused = self.human()
        tag = dict(via=False, lean_deg=34.0, via_tolerance_m=0.08, max_extra_m=0.1)
        result, calls = self.run_ladder(h, refused, {"l": tag}, accept_at=1)
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0]["soft"], calls[0]["lean"], calls[0]["skill_lean"] >= 34.0), (False, 34.0, True))
        self.assertNotIn("accuracy", calls[0]["commands"]["l"])
        self.assertEqual(emitted[-1]["accepted_by"], "deeper lean")

    def test_far_or_non_distance_refusals_are_not_retried(self):
        tag = dict(via=True, lean_deg=34.0, via_tolerance_m=0.08, max_extra_m=0.1)
        for miss, text in (
            (0.12, REFUSED),
            (
                0.03,
                "left hand pose unreachable (the body or carried object would "
                "intersect a fixture). This motion was not executed.",
            ),
        ):
            h, emitted, refused = self.human(miss, text)
            result, calls = self.run_ladder(h, refused, {"l": tag})
            self.assertIs(result, refused)
            self.assertEqual(calls, [])
            self.assertEqual(emitted[-1]["kind"], "smores_far_board_reach_skipped")


class V3bFarRobotBase(unittest.TestCase):
    """Real ingredient-mat scene: a Robot cracker + chocolate base 7.5 cm toward the Robot from the first lane."""

    OFFSET = 0.075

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

        cls.env = patch.dict(
            os.environ, COOKE_TASK="smores", COOKE_TASK_DIR="configs/tasks/smores/engine"
        )
        cls.env.start()
        cls.tmp = tempfile.TemporaryDirectory()
        try:
            cls.c = setup(Path(cls.tmp.name), launch.experiment_spec(EXP / "solo.yaml"), "collab")
        except (FileNotFoundError, OSError) as error:
            cls.tmp.cleanup()
            cls.env.stop()
            raise unittest.SkipTest(f"native scene assets unavailable: {error}")
        c = cls.c
        rt, data = c.runtime, c.data
        cls.h = c.executor.human
        cls.skills = c.executor.adapter.skills
        robot = sorted(n for n, s in rt.materials.items() if s["source_side"] == "robot")
        cls.cracker = next(n for n in robot if rt.materials[n]["kind"] == "cracker")
        cls.choc = next(n for n in robot if rt.materials[n]["kind"] == "chocolate")
        cls.lane = np.asarray(rt.support.slot_targets(rt, min(rt.sandwiches))["bottom"], float)
        person = np.asarray(cls.h.frame.world_point(np.r_[np.asarray(cls.h.natural.stance(), float)[:2], 0.0]))
        cls.away = np.r_[np.sign(cls.lane[0] - person[0]), 0.0, 0.0]
        base = cls.lane + cls.away * cls.OFFSET
        lift = (float(rt.materials[cls.cracker]["size_xyz_m"][2]) + float(rt.materials[cls.choc]["size_xyz_m"][2])) / 2
        for name, xyz in ((cls.cracker, base), (cls.choc, base + [0.0, 0.0, lift + 0.001])):
            cls.put(name, xyz)
        end, tick = float(data.time) + 1.5, float(data.time)
        while float(data.time) < end:
            if float(data.time) >= tick - 1e-9:
                rt.update(float(data.time))
                c.rules.observe()
                c.executor.update(c.hold, 0.01)
                tick = float(data.time) + 0.01
            physics(c)
        rt.reconcile_slots(float(data.time))
        c.rules.observe()
        cls.slot = next((s for s, e in rt.sandwiches.items() if e.get("bottom") == cls.cracker), None)

    @classmethod
    def put(cls, name, xyz):
        model, data, rt = cls.c.model, cls.c.data, cls.c.runtime
        joint = int(model.body_jntadr[rt.body(name)])
        adr, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        data.qpos[adr : adr + 7] = [*xyz, 1.0, 0.0, 0.0, 0.0]
        data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(model, data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        cls.env.stop()

    def pull(self):
        adapter = SimpleNamespace(skills=self.skills, actor="0", binding={})
        info = dict(plate=self.slot, task="PlaceChocolate", material=None, actor="0")
        return fb.FarBasePull(self.skills, self.h, adapter, info, [REFUSED])

    def test_00_scene_has_the_far_robot_base(self):
        rt = self.c.runtime
        self.assertIsNotNone(self.slot, "the Robot cracker was not adopted as a started base")
        self.assertEqual(rt.sandwiches[self.slot]["chocolate"], self.choc)
        self.assertTrue(rt.on_board(self.cracker))
        self.assertAlmostEqual(float((rt.pos(self.cracker) - self.lane) @ self.away), self.OFFSET, delta=0.01)
        self.assertEqual(rt.layer_partner_blockers(self.slot, "human"), [])

    def test_a_pull_goes_to_the_slot_line_as_one_stack(self):
        rt = self.c.runtime
        pull = self.pull()
        self.assertEqual(pull.choice, "slot line")
        self.assertEqual(pull.bodies_names, [self.cracker, self.choc])
        self.assertLess(float(pull.vector @ self.away), -0.06)
        self.assertLessEqual(float(np.linalg.norm(pull.vector)), pull.cfg["pull_max_m"])
        moved = pull.stack_hull() + pull.vector[:2]
        line_point, u = fb.slot_line(rt)
        self.assertLess(abs(float(np.cross(u, pull.stack_hull().mean(0) + pull.vector[:2] - line_point))), 0.01)
        for name, polygon in pull.obstacles():
            self.assertFalse(fb._polygon_overlap(moved, polygon, 0.0), name)
        self.assertIn(pull.hand, ("l", "r"))
        touch = pull.touch_point()
        self.assertGreater(float(touch[2]), float(rt.pos(self.cracker)[2]))
        names = [p.get("name") for p in pull.phases(lambda phases: phases)]
        self.assertIn("pull the base along the board toward the Human", names)
        self.assertIn("pulled base rests on the board", names)

    def test_b_robot_holding_contacting_or_moving_stack_is_not_pulled(self):
        rt, model, data = self.c.runtime, self.c.model, self.c.data
        rt.external_held = {self.choc}
        try:
            with self.assertRaisesRegex(SkillError, "a stack piece is held"):
                self.pull()
        finally:
            rt.external_held = set()
        tips = [
            b
            for b in range(model.nbody)
            if (model.body(b).name or "").startswith("yam_") and "_tip_" in (model.body(b).name or "")
        ]
        tip = min(tips, key=lambda b: np.linalg.norm(data.xpos[b] - rt.pos(self.choc)))
        root = tip
        while (model.body(int(model.body_parentid[root])).name or "").startswith("yam_"):
            root = int(model.body_parentid[root])
        saved = model.body_pos[root].copy()
        try:
            parent = data.xmat[int(model.body_parentid[root])].reshape(3, 3)
            model.body_pos[root] += parent.T @ (rt.pos(self.choc) + [0.0, 0.0, 0.03] - data.xpos[tip])
            mujoco.mj_forward(model, data)
            with self.assertRaisesRegex(SkillError, "wait: (Robot hand is at this food|Robot is contacting)"):
                self.pull()
        finally:
            model.body_pos[root] = saved
            mujoco.mj_forward(model, data)
        dof = int(model.jnt_dofadr[int(model.body_jntadr[rt.body(self.cracker)])])
        data.qvel[dof] = 0.1
        try:
            with self.assertRaisesRegex(SkillError, "wait: food is still moving"):
                self.pull()
        finally:
            data.qvel[dof : dof + 6] = 0.0
        self.assertEqual(self.pull().choice, "slot line")
        with self.assertRaisesRegex(SkillError, "not a reach-distance refusal"):
            fb.FarBasePull(
                self.skills,
                self.h,
                SimpleNamespace(skills=self.skills, actor="0", binding={}),
                dict(plate=self.slot, task="PlaceChocolate", actor="0"),
                ["current recovery payload sweep intersects robot_cracker_bottom_03"],
            )

    def test_c_occupied_slot_line_spot_is_never_overlapped(self):
        rt = self.c.runtime
        human = sorted(n for n, s in rt.materials.items() if s["source_side"] == "human" and s["kind"] == "cracker")
        other = next(n for n in human if n not in {e.get("bottom") for e in rt.sandwiches.values()})
        saved = rt.pos(other).copy(), self.c.data.xquat[rt.body(other)].copy()
        target = rt.pos(self.cracker) - self.away * self.OFFSET
        self.put(other, [target[0], target[1], rt.pos(self.cracker)[2]])
        try:
            pull = self.pull()
            self.assertNotEqual(pull.choice, "slot line")
            moved = pull.stack_hull() + pull.vector[:2]
            self.assertFalse(fb._polygon_overlap(moved, rt.food_polygon(other), pull.cfg["pull_clear_margin_m"]))
            self.assertLess(float(pull.vector @ self.away), 0.0)
        except SkillError as exc:
            self.assertIn("no free destination", str(exc))
        finally:
            joint = int(self.c.model.body_jntadr[rt.body(other)])
            adr = int(self.c.model.jnt_qposadr[joint])
            self.c.data.qpos[adr : adr + 3], self.c.data.qpos[adr + 3 : adr + 7] = saved
            mujoco.mj_forward(self.c.model, self.c.data)

    def board_pose(self):
        model, data, rt = self.c.model, self.c.data, self.c.runtime
        body = int(model.geom_bodyid[model.geom(rt.prefix + rt.support.floor_name).id])
        return int(model.body_jntnum[body]), np.r_[data.xpos[body], data.xquat[body]].copy()

    def test_d_overhanging_product_is_pulled_inward_first_and_the_board_never_moves(self):
        rt = self.c.runtime
        joints, board = self.board_pose()
        self.assertEqual(joints, 0)
        margin = fb.far_base_config(rt)["overhang_margin_m"]
        need = fb.product_overhang(rt, self.slot, margin)
        self.assertIsNotNone(need)
        self.assertLess(float(np.asarray(need) @ self.away[:2]), 0.0)
        adapter = SimpleNamespace(skills=self.skills, actor="0", binding={})
        info = dict(plate=self.slot, task="AssembleSkewer", material=None, actor="0")
        pull = fb.FarBasePull(self.skills, self.h, adapter, info, [], overhang=(need, margin))
        self.assertEqual((pull.choice, pull.row["mode"]), ("slot line", "overhang"))
        self.assertEqual(pull.bodies_names, [self.cracker, self.choc])
        after = fb.board_local_excess(
            rt, fb.product_centre(rt, self.slot) + pull.vector[:2], fb.product_radius(rt), margin
        )
        self.assertLess(float(np.linalg.norm(after)), 1e-9)
        queue, self.h.queue = self.h.queue, []
        try:
            call = fb.pre_layer_pull(self.skills, "AssembleSkewer", "01", dict(plate=self.slot, actor="0", item="01"))
            call["fn"](self.h)
            self.assertIn("pull the base along the board toward the Human", [p.get("name") for p in self.h.queue])
            self.h.queue = []
            call["fn"](self.h)
            self.assertEqual(self.h.queue, [])
            checks = [e for e in rt.events if e.get("kind") == "human_far_base_overhang_check"]
            self.assertEqual([e["tried"] for e in checks[-2:]], [False, True])
        finally:
            self.h.queue = queue
        self.assertTrue(np.allclose(self.board_pose()[1], board, atol=1e-12))
        self.assertIsNone(fb.board_local_excess(rt, [5.0, 5.0], 0.0275, margin))
        self.assertLess(
            float(np.linalg.norm(fb.board_local_excess(rt, self.lane[:2], fb.product_radius(rt), margin))), 1e-9
        )

    def test_e_a_tilted_held_piece_is_levelled_in_free_air_about_the_pinch(self):
        from scipy.spatial.transform import Rotation

        rt, model, data, h = self.c.runtime, self.c.model, self.c.data, self.h
        piece = next(
            n
            for n, s in sorted(rt.materials.items())
            if s["source_side"] == "human"
            and s["kind"] == "chocolate"
            and n not in {e.get("chocolate") for e in rt.sandwiches.values()}
        )
        joint = int(model.body_jntadr[rt.body(piece)])
        adr = int(model.jnt_qposadr[joint])
        saved = data.qpos[adr : adr + 7].copy()
        pinch = np.asarray(h.measured_pinch("l"), float)
        quat = Rotation.from_euler("x", 11.0, degrees=True).as_quat()
        data.qpos[adr : adr + 7] = [*pinch, quat[3], quat[0], quat[1], quat[2]]
        mujoco.mj_forward(model, data)
        h._bind_attachment("l", piece)
        queue, h.queue, start = h.queue, [], float(data.time)
        try:
            call = fb.inhand_level(self.skills, "PlaceChocolate", dict(material=piece, actor="0", plate=self.slot))
            call["fn"](h)
            self.assertEqual([p["name"] for p in h.queue], ["settle the held piece level in the fingers"])
            hold, done = h.queue[0], False
            for k in range(40):
                data.time = start + 0.02 * k
                done = hold["until"](h)
                h._carry()
                mujoco.mj_kinematics(model, data)
                if done:
                    break
            self.assertTrue(done)
            R = data.xmat[rt.body(piece)].reshape(3, 3)
            self.assertLess(float(np.degrees(np.arccos(min(1.0, abs(float(R[2, 2])))))), 0.5)
            self.assertLess(float(np.linalg.norm(np.asarray(h.measured_pinch("l")) - pinch)), 1e-6)
            row = [e for e in rt.events if e.get("kind") == "human_inhand_level"][-1]
            self.assertAlmostEqual(row["tilt_deg"], 11.0, delta=0.1)
            h.queue = []
            near = rt.pos(self.cracker) + [0.0, 0.0, 0.02]
            data.qpos[adr : adr + 7] = [*near, quat[3], quat[0], quat[1], quat[2]]
            mujoco.mj_forward(model, data)
            h.attached.pop(piece, None)
            h._bind_attachment("l", piece)
            call["fn"](h)
            self.assertEqual(h.queue, [])
            last = [e for e in rt.events if "inhand_level" in str(e.get("kind"))][-1]
            self.assertEqual(last["reason"], "not in free air")
        finally:
            data.time = start
            h.queue = queue
            h.attached.pop(piece, None)
            h._enable_contacts("l", piece)
            data.qpos[adr : adr + 7] = saved
            mujoco.mj_forward(model, data)


if __name__ == "__main__":
    unittest.main()
