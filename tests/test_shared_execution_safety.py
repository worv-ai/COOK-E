"""Regression checks for physical event gates, paused cursors and crossing actors."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np


def isolated_classes():
    """Load real executor methods without importing kitchen assets/model clients."""
    source = Path("cooke/human/scripted_human.py")
    tree = ast.parse(source.read_text())
    blocked = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "InteractionBlocked")
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScriptedPickPlaceHuman")
    names = {
        "prepare",
        "preview",
        "update",
        "block",
        "_advance",
        "validate_attach",
        "validate_release",
        "_attach",
        "validate_attachment_access",
    }
    base = ast.ClassDef(
        name="ScriptedPickPlaceHuman",
        bases=[],
        keywords=[],
        decorator_list=[],
        body=[n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names],
    )
    skill_tree = ast.parse(Path("cooke/human/human_skills.py").read_text())
    original_skill = next(
        n for n in skill_tree.body if isinstance(n, ast.ClassDef) and n.name == "HumanMotionController"
    )
    skill = ast.ClassDef(
        name="HumanMotionController",
        bases=[ast.Name(id="ScriptedPickPlaceHuman", ctx=ast.Load())],
        keywords=[],
        decorator_list=[],
        body=[
            n
            for n in original_skill.body
            if isinstance(n, ast.FunctionDef) and n.name in {"block", "_decide", "_fail", "_attach"}
        ],
    )
    namespace = dict(
        np=np,
        math=math,
        he=NS(GRAB_RADIUS_M=0.045),
        IK_DT=0.04,
        RETREAT_TIMEOUT_S=1.0,
        BASE_JOINTS=("base_x",),
        SkillError=RuntimeError,
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            blocked,
            base,
            skill,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    namespace["sh"] = NS(InteractionBlocked=namespace["InteractionBlocked"])
    return namespace


class PlacementAdmissionTest(unittest.TestCase):
    def test_ready_held_waiter_keeps_destination_priority_through_spatial_yield(self):
        from cooke.human.human_skills import _admit_placement

        older = dict(item="cheese", on=None, defer_destination=True, placement_wait_since=1.0)
        peer = NS(current=dict(task="PlaceCheese_swiss", info=older), human=NS(attached={"cheese": None}))
        engine = NS(phase_status=lambda task, binding, *args: dict(
            status="ready" if binding.get("on") else "waiting", evaluation={}, reason="", resumable=True
        ))
        scene = NS(data=NS(time=10.0), engine=engine, schedule_peers=[peer])
        info = dict(item="pickle", on="bread", defer_destination=True)
        self.assertFalse(_admit_placement("PlaceFilling_pickle", scene, info))
        self.assertFalse(info["placing"])
        peer.current = None
        self.assertTrue(_admit_placement("PlaceFilling_pickle", scene, info))
        self.assertTrue(info["placing"])
        self.assertEqual(info["placement_wait_since"], 10.0)

    def test_unready_waiter_does_not_block_its_prerequisite_provider(self):
        from cooke.human.human_skills import _admit_placement

        older = dict(item="cheese", on=None, defer_destination=True, placement_wait_since=1.0)
        peer = NS(current=dict(task="PlaceCheese_swiss", info=older), human=NS(attached={"cheese": None}))
        engine = NS(
            phase_status=lambda task, *args: dict(
                status="waiting" if task.startswith("PlaceCheese") else "ready",
                evaluation={},
                reason="",
                resumable=True,
            )
        )
        scene = NS(data=NS(time=10.0), engine=engine, schedule_peers=[peer])
        info = dict(item="bread", on="plate")
        self.assertTrue(_admit_placement("TakeToastOut", scene, info))


class EventSafetyTest(unittest.TestCase):
    def setUp(self):
        self.classes = isolated_classes()

    def human(self, held=False):
        h = self.classes["HumanMotionController"]()
        h.data = NS(time=0.0, qpos=np.array([0.0, 0.1, 0.2]))
        h.model = NS(joint=lambda name: NS(qposadr=[{"arm": 0, "base_x": 1, "leg": 2}[name]]))
        h.body = NS(names=["arm"], held={"l": None, "r": "item"}, engaged={"l": None, "r": np.zeros(3)})
        h.frame = NS(world_point=lambda x: x, point=lambda x: x)
        h.attached = {"item": ("r", np.zeros(3), np.eye(3))} if held else {}
        h.base_adr, h.leg_adr = [1], [2]
        h.base_names = ["base_x"]
        h.hold_base, h.hold_legs, h.leg_names = np.array([0.1]), np.array([0.2]), ["leg"]
        h.measured_pinch = lambda side: np.array([0.2171649033, 0.0, 0.0])
        h.objects_h = lambda: {"item": np.zeros(3)}
        h._bind_attachment = Mock()
        h._detach = Mock()
        h._result = Mock()
        h._emit = Mock()
        h._carry, h._restore_contacts, h._write = Mock(), Mock(), Mock()
        h.frames, h.events = [np.array([0.0])], []
        h.target = h.from_target = np.array([0.0])
        h.play_t0 = h.t0 = h.next_ask = 0.0
        h.play_dt = 0.04
        h.state, h.natural, h.blocked_reason, h.failed = "gripping", None, None, None
        h.phase_name = "approach"
        h.release_checks, h.pending_restore = {}, {}
        h.group = {}
        h.released, h.queue = [], []
        h._execution_paused = False
        h._clock_time = h._clock_sim = 0.0
        return h

    def test_far_actual_hand_cannot_attach_even_with_preview_hold(self):
        h = self.human()
        h.events = [(0, "attach", "r", "item")]
        h._advance(0.04)
        self.assertEqual(h.state, "blocked")
        self.assertEqual(h.attached, {})
        self.assertIsNone(h.body.held["r"])
        self.assertEqual(h.frames, [])
        h._bind_attachment.assert_not_called()

    def test_valid_measured_grasp_reaches_binding(self):
        h = self.human()
        h.measured_pinch = lambda side: np.array([0.0144, 0.0, 0.0])
        h._attach("r", "item")
        h._bind_attachment.assert_called_once_with("r", "item", manage_contacts=True)

    def test_group_grasp_rechecks_support_and_ownership_before_any_binding(self):
        h = self.human()
        h.measured_pinch = lambda side: np.zeros(3)
        h.group = {"item": ["bottom", "cheese"]}
        h.engine = NS(supported_items=Mock(return_value=["bottom", "item"]))
        with self.assertRaisesRegex(self.classes["InteractionBlocked"], "stack has separated"):
            h._attach("r", "item")
        h._bind_attachment.assert_not_called()
        h.engine.supported_items.return_value = ["bottom", "cheese", "item"]
        h.interaction_guard = lambda side, label: "partner holds cheese" if label == "cheese" else None
        with self.assertRaisesRegex(self.classes["InteractionBlocked"], "partner holds cheese"):
            h._attach("r", "item")
        h._bind_attachment.assert_not_called()
        h.interaction_guard = None
        h._attach("r", "item")
        self.assertEqual([call.args[1] for call in h._bind_attachment.call_args_list], ["item", "bottom", "cheese"])

    def test_failed_release_keeps_item_and_cancels_later_events(self):
        h = self.human(held=True)
        h.release_checks["item"] = lambda: "destination is 7.2 cm away"
        h.events = [(0, "release", "r", "item"), (1, "attach", "r", "other")]
        h._advance(0.0)
        self.assertEqual(h.state, "blocked_holding")
        self.assertIn("item", h.attached)
        self.assertEqual(h.body.held["r"], "item")
        self.assertEqual(h.events, [])
        h._detach.assert_not_called()

    def test_failure_while_holding_does_not_generate_open_motion(self):
        h = self.human(held=True)
        h._move = Mock()
        h._fail(0.1, "placement failed")
        self.assertEqual(h.state, "blocked_holding")
        self.assertIn("item", h.attached)
        h._move.assert_not_called()

    def test_explicit_held_recovery_keeps_failure_and_blocks_if_recovery_fails(self):
        h = self.human(held=True)
        returned = [dict(kind="steps", name="return bottle", steps=[])]
        h.queue = [dict(on_failure=lambda _: returned)]
        h._fail(0.1, "pour unreachable")
        self.assertEqual(h.queue, returned)
        self.assertEqual(h.recovery_error, "pour unreachable")
        self.assertIsNone(h.failed)
        self.assertIsNone(h.blocked_reason)
        self.assertIn("item", h.attached)
        h._fail(0.2, "return unreachable")
        self.assertEqual(h.state, "blocked_holding")
        self.assertEqual(h.failed, "return unreachable")
        self.assertEqual(h.queue, [])
        self.assertIn("item", h.attached)

    def test_required_arrival_timeout_never_reaches_close(self):
        h = self.human()
        h.frames = []
        h.queue = [
            dict(kind="hold", required=True, until=lambda h: False, timeout=0.6, t_start=0.0, name="arrival"),
            dict(kind="steps", steps=[Mock()]),
        ]
        h._decide(0.6)
        self.assertEqual(h.state, "blocked")
        self.assertIn("arrival timeout", h.blocked_reason)
        self.assertEqual(h.queue, [])

    def test_robot_release_timeout_cannot_start_transport(self):
        source = Path("cooke/tasks/sandwich/skills.py")
        tree = ast.parse(source.read_text())
        branch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_plan_take_from_robot")
        definition = next(
            n.value
            for n in branch.body
            if isinstance(n, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "released" for target in n.targets)
        )
        scene = NS(finger_touch=Mock(return_value=True))
        for released in (False, True):
            with self.subTest(released=released):
                scene.finger_touch.return_value = not released
                phase = eval(compile(ast.Expression(definition), str(source), "eval"), dict(scene=scene, item="item"))
                phase["t_start"] = 0.0
                h = self.human(held=True)
                h.frames = []
                h._finish = Mock()
                transport = Mock()
                h.queue = [phase, dict(kind="call", fn=transport)]
                h._decide(8.0)
                self.assertIn("item", h.attached)
                h._detach.assert_not_called()
                if released:
                    transport.assert_called_once_with(h)
                    self.assertIsNone(h.blocked_reason)
                else:
                    transport.assert_not_called()
                    self.assertEqual(h.state, "blocked_holding")
                    self.assertEqual(h.blocked_reason, "robot release timeout: the item is still held")
                    self.assertEqual(h.queue, [])

    def test_pause_freezes_cursor_and_resume_does_not_skip_attach(self):
        h = self.human()
        h.events = [(0, "attach", "r", "item")]
        h._attach = Mock()
        h.data.time = 1.0
        h.update({}, paused=True)
        h.data.time = 2.0
        h.update({}, paused=True)
        self.assertEqual(h._clock_time, 0.0)
        self.assertEqual(len(h.events), 1)
        h.data.time = 2.01
        h.update({})
        h._attach.assert_not_called()
        h.data.time = 2.04
        h.update({})
        h._attach.assert_called_once_with("r", "item")

    def test_resume_distinguishes_existing_tracking_lag_from_new_drift(self):
        h = self.human()
        h.data.qpos[0] = 0.2
        h.update({}, execution_time=0.0, paused=True)
        h.update({}, execution_time=0.0, paused=False)
        self.assertIsNone(h.blocked_reason)
        h.update({}, execution_time=0.0, paused=True)
        h.data.qpos[0] = 0.31
        h.update({}, execution_time=0.0, paused=False)
        self.assertIn("tracking error increased", h.blocked_reason)

    def test_pause_entry_records_exact_measured_pose_once(self):
        h = self.human(held=True)
        h.data.qpos[0] = 0.2
        h.update({}, execution_time=1.25, paused=True)
        h.data.qpos[0] = 0.31
        h.update({}, execution_time=1.25, paused=True)
        h._emit.assert_called_once()
        name = h._emit.call_args.args[0]
        event = h._emit.call_args.kwargs
        self.assertEqual(name, "motion_pause_entered")
        self.assertEqual(event["actual_pose"], dict(arm=0.2, base_x=0.1, leg=0.2))
        self.assertEqual(event["command_target"], dict(arm=0.0, base_x=0.1, leg=0.2))
        self.assertEqual(event["execution_time"], 1.25)
        self.assertEqual(event["phase"], "approach")

    def test_block_before_first_pause_retains_measured_hold(self):
        h = self.human(held=True)
        h.data.qpos[0] = 0.2
        h.block("release alignment failed", 0.0)
        hold = {}
        h.update(hold, execution_time=0.0, paused=True)
        self.assertEqual(hold, dict(arm=0.2, base_x=0.1, leg=0.2))
        self.assertIn("item", h.attached)
        self.assertEqual(h.blocked_reason, "release alignment failed")

    def test_pause_holds_measured_arm_and_base_instead_of_unreached_clip_target(self):
        h = self.human(held=True)
        h.body.names = ["arm", "rh_FFJ1"]
        h.data.qpos = np.array([0.2, 0.1, 0.2, 0.3])
        h.model.joint = lambda n: NS(qposadr=[{"arm": 0, "base_x": 1, "leg": 2, "rh_FFJ1": 3}[n]])
        h.target = np.array([1.4, 0.8])
        h.hold_base[:] = 0.6
        h.hold_legs[:] = 0.9
        h._write = lambda hold, target: hold.update(arm=target[0], rh_FFJ1=target[1], base_x=0.6, leg=0.9)
        frames, events, attached = h.frames, h.events, h.attached
        hold = {}
        h.update(hold, execution_time=0.0, paused=True)
        self.assertEqual(hold, dict(arm=0.2, base_x=0.1, leg=0.2, rh_FFJ1=0.8))
        h.data.qpos[0] = 0.21
        h.update(hold, execution_time=0.0, paused=True)
        self.assertEqual(hold["arm"], 0.2)
        np.testing.assert_array_equal(h.target, [1.4, 0.8])
        self.assertIs(h.frames, frames)
        self.assertIs(h.events, events)
        self.assertIs(h.attached, attached)

    def test_resume_connection_request_preserves_pending_skill_and_grasp(self):
        from cooke.human.human_skills import HumanTaskExecutor

        h = self.human(held=True)
        h.events = [(1, "release", "r", "item")]
        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        skills.human, skills.pnp_replay = h, None
        h.data.qpos[0] = 0.2
        h.update({}, execution_time=0.0, paused=True)
        self.assertIsNone(skills.resume_target(0.0))
        h.data.qpos[0] = 0.31
        self.assertEqual(skills.resume_target(0.0)["arm"], 0.2)
        for q in np.linspace(0.31, 0.2, 8):
            h.data.qpos[0] = q
            h.update({}, execution_time=0.0, paused=True)
            self.assertEqual(h.events, [(1, "release", "r", "item")])
            self.assertIn("item", h.attached)
        h.update({}, execution_time=0.0, paused=False)
        self.assertIsNone(h.blocked_reason)
        self.assertIsNone(skills.resume_target(0.0))

    def test_measured_resume_pose_preserves_original_clip_and_finger_controls(self):
        from cooke.human.human_skills import HumanTaskExecutor

        h = self.human(held=True)
        h.body.names = ["arm", "rh_FFJ1"]
        h.data.qpos = np.array([0.2, 0.1, 0.2, 0.3])
        h.model.joint = lambda name: NS(qposadr=[{"arm": 0, "base_x": 1, "leg": 2, "rh_FFJ1": 3}[name]])
        h.target = np.array([0.0, 0.8])
        h.events = [(1, "release", "r", "item")]
        frames, events, attachment = h.frames, h.events, h.attached["item"]
        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        skills.human, skills.pnp_replay = h, None
        h.update({}, execution_time=0.0, paused=True)
        h.data.qpos[0] = 0.31
        target = skills.resume_target(0.0)
        self.assertEqual(target["arm"], 0.2)
        self.assertEqual(target["rh_FFJ1"], 0.8)
        self.assertIs(h.frames, frames)
        self.assertIs(h.events, events)
        self.assertIs(h.attached["item"], attachment)
        np.testing.assert_array_equal(h.target, [0.0, 0.8])
        h.target = np.array([0.05, 0.8])
        h.data.qpos[0] = 0.4
        self.assertEqual(skills.resume_target(0.0)["arm"], 0.05)

    def test_preview_does_not_consume_events(self):
        h = self.human()
        h.frames = [np.array([0.1])]
        h.events = [(0, "attach", "r", "item")]
        self.assertAlmostEqual(h.preview(0.02)["arm"], 0.05)
        self.assertEqual(len(h.events), 1)
        np.testing.assert_array_equal(h.target, [0.0])


class SpaceAdmissionTest(unittest.TestCase):
    def test_native_finger_lag_does_not_stop_checked_arm_reconnection(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        model = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".002" gravity="0 0 0"/>
          <worldbody><body name="base"><joint name="arm" type="slide" axis="1 0 0" damping="20"/>
            <geom name="hand" type="sphere" size=".04" mass="1" group="3"/>
            <body pos=".06 0 0"><joint name="rh_FFJ1" axis="0 0 1" range="0 .1" damping=".1"/>
              <geom name="finger" type="capsule" fromto="0 0 0 .12 0 0" size=".01" mass=".02" group="3"/>
            </body></body></worldbody>
          <actuator><position joint="arm" kp="100"/><position joint="rh_FFJ1" kp="3"/></actuator>
        </mujoco>""")
        data = mujoco.MjData(model)
        human = NS(model=NS(body=model.body, joint=model.joint), attached={}, item_geoms={})
        guard = SharedSpaceGuard(model, data, [human])
        motion = SharedSpaceYield(guard)
        self.assertIn(model.geom("finger").id, guard._actor_geoms(0))
        completed = False
        for step in range(800):
            before = data.qpos.copy()

            def update():
                return motion.update(
                    [[]],
                    [None],
                    [True],
                    controls=[dict(arm=0.3, rh_FFJ1=1.0)],
                    resume_targets=[dict(arm=0.3, rh_FFJ1=1.0)],
                    tasks=["same task"],
                    allow_yield=False,
                )

            if step == 12:
                with patch.object(motion, "_clear", return_value=False):
                    targets, event = update()
            else:
                targets, event = update()
            np.testing.assert_array_equal(data.qpos, before)
            if event and event["yielding"] == "resumed":
                completed = True
                break
            data.ctrl[:] = [targets[0]["arm"], targets[0]["rh_FFJ1"]]
            self.assertEqual(data.ctrl[1], 1.0)
            mujoco.mj_step(model, data, nstep=5)
        self.assertTrue(completed)
        self.assertLess(abs(data.qpos[0] - 0.3), 0.02)
        self.assertGreater(1.0 - data.qpos[1], 0.5)
        self.assertEqual(data.ctrl[1], 1.0)

    def test_settled_control_respects_native_gravity_compensation(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceGuard

        for compensation, actuator_compensation in ((0, False), (0.5, False), (1, False), (1, True)):
            with self.subTest(compensation=compensation, actuator_compensation=actuator_compensation):
                model = mujoco.MjModel.from_xml_string(f"""<mujoco>
                  <option timestep="0.002"/>
                  <worldbody><body name="a" gravcomp="{compensation}">
                    <joint name="arm" type="slide" axis="0 0 1" damping="20"
                      actuatorgravcomp="{str(actuator_compensation).lower()}"/>
                    <geom type="sphere" size=".04" mass="1" group="3"/>
                  </body></worldbody>
                  <actuator><position joint="arm" kp="100"/></actuator>
                </mujoco>""")
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                human = NS(model=NS(body=lambda name: model.body("a"), joint=model.joint), attached={}, item_geoms={})
                guard = SharedSpaceGuard(model, data, [human])
                control, expected = guard.settled_controls(0, {"arm": 0.2}, {"arm": 0.2})
                self.assertAlmostEqual(control["arm"], 0.2 + 9.81 * (1 - compensation) / 100)
                self.assertEqual(expected, {"arm": 0.2})
                np.testing.assert_array_equal(data.qpos, [0.0])
                data.ctrl[0] = control["arm"]
                for _ in range(2000):
                    mujoco.mj_step(model, data)
                self.assertAlmostEqual(data.qpos[0], 0.2, places=5)

    def setUp(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceGuard

        self.model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="a" pos="-1 0 0"><joint name="a_x" type="slide" axis="1 0 0"/>
            <geom name="a_hand" type="sphere" size=".04" group="3" contype="0" conaffinity="0"/></body>
          <body name="b" pos="1 0 0"><joint name="b_x" type="slide" axis="1 0 0"/>
            <geom name="b_hand" type="sphere" size=".04" group="3" contype="0" conaffinity="0"/></body>
          </worldbody></mujoco>""")
        self.data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, self.data)
        humans = []
        for actor in ("a", "b"):
            view = NS(body=lambda name, actor=actor: self.model.body(actor), joint=self.model.joint)
            humans.append(NS(model=view, attached={}, item_geoms={}, state="moving"))
        self.guard = SharedSpaceGuard(self.model, self.data, humans)

    def test_crossing_future_paths_are_serialized_without_live_writes(self):
        before = self.data.qpos.copy()
        reasons = self.guard.reasons([[{"a_x": 1.0}], [{"b_x": -1.0}]])
        self.assertIsNone(reasons[0])
        self.assertIsNotNone(reasons[1])
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_withdrawal_duration_depends_on_motion_not_collision_sample_density(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        durations = []
        for samples in (3, 30):
            points = [{"a_x": float(x), "rh_FFJ1": float(x)} for x in np.linspace(0, 0.17, samples)]
            durations.append(sum(yielding._waypoint_duration(0, a, b) for a, b in zip(points, points[1:])))
        self.assertAlmostEqual(durations[0], durations[1])
        self.assertAlmostEqual(durations[0], 0.2)

    def test_parked_masked_actor_still_blocks(self):
        reasons = self.guard.reasons([[{"a_x": 2.0}], []])
        self.assertIsNotNone(reasons[0])

    def test_single_human_withdraws_from_external_robot_and_returns_after_passage(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        guard = SharedSpaceGuard(
            self.model, self.data, self.guard.humans[:1], other_geoms=[self.model.geom("b_hand").id]
        )
        yielding = SharedSpaceYield(guard)
        yielding.history[0].append(((), {"a_x": 0.4}))
        self.data.qpos[:] = [0.98, -1.0]
        mujoco.mj_kinematics(self.model, self.data)
        before = self.data.qpos.copy()
        paths, tasks = [[{"a_x": 1.0}]], [("unchanged task", 0.0)]
        reasons = guard.reasons(paths)
        targets, event = yielding.update(paths, reasons, [True], tasks=tasks)
        self.assertEqual(event["selection"], "external_partner")
        self.assertEqual(event["yielding"], "retreat")
        np.testing.assert_array_equal(self.data.qpos, before)
        for _ in range(100):
            self.data.qpos[0] = targets[0]["a_x"]
            self.data.time += 0.08
            mujoco.mj_kinematics(self.model, self.data)
            targets, _ = yielding.update(paths, guard.reasons(paths), [True], tasks=tasks)
            if yielding.active["phase"] == "wait":
                break
        self.assertEqual(yielding.active["phase"], "wait")
        self.assertTrue(yielding._clear(0, [yielding._actual(0)], parking=True))
        self.data.qpos[1] = -0.6
        for _ in range(100):
            self.data.qpos[0] = targets[0]["a_x"]
            self.data.time += 0.08
            mujoco.mj_kinematics(self.model, self.data)
            targets, _ = yielding.update(paths, guard.reasons(paths), [True], tasks=tasks)
            if yielding.active is None:
                break
        self.assertIsNone(yielding.active)
        self.assertAlmostEqual(self.data.qpos[0], 0.98)

    def test_placement_defers_partner_to_live_wait_guard(self):
        a, b = self.guard.humans
        self.assertIs(a.shared_space_guard, self.guard)
        np.testing.assert_array_equal(self.guard.partner_geoms(a), [self.model.geom("b_hand").id])
        np.testing.assert_array_equal(self.guard.partner_geoms(b), [self.model.geom("a_hand").id])
        self.assertIsNotNone(self.guard.reasons([[{"a_x": 2.0}], []])[0])
        self.assertIsNone(self.guard.reasons([[{"a_x": 0.2}], []])[0])
        b.attached["carried"] = ("r", np.zeros(3), np.eye(3))
        b.item_geoms["carried"] = np.array([99])
        self.assertIn(99, self.guard.partner_geoms(a))
        self.assertNotIn(99, self.guard.partner_geoms(b))

    def test_first_admitted_actor_keeps_priority_and_waiter_resumes(self):
        self.guard.reasons([[], [{"b_x": -0.2}]])
        for _ in range(4):
            reasons = self.guard.reasons([[{"a_x": 1.0}], [{"b_x": -1.0}]])
            self.assertIsNotNone(reasons[0])
            self.assertIsNone(reasons[1])
        reasons = self.guard.reasons([[{"a_x": 1.0}], []])
        self.assertIsNone(reasons[0])

    def test_intermediate_crossing_is_reserved_even_if_endpoints_clear(self):
        reasons = self.guard.reasons(
            [
                [{"a_x": 0.0}, {"a_x": 1.0}, {"a_x": 0.4}],
                [{"b_x": 0.0}, {"b_x": -1.0}, {"b_x": -0.4}],
            ]
        )
        self.assertEqual(sum(reason is not None for reason in reasons), 1)

    def test_foreign_joint_write_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "foreign joint"):
            self.guard.reasons([[{"b_x": 1.0}], []])

    def test_resume_connection_checks_intermediate_partner_and_honours_task_change(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        motion = SharedSpaceYield(self.guard)
        reasons = [None, None]
        targets, _ = motion.update(
            [[], []],
            reasons,
            [True, True],
            resume_targets=[{"a_x": 3.0}, None],
            allow_yield=False,
        )
        self.assertEqual(targets, {})
        self.assertIsNotNone(reasons[0])
        self.assertIsNone(motion.active)
        reasons = [None, None]
        targets, event = motion.update(
            [[], []],
            reasons,
            [True, True],
            resume_targets=[{"a_x": 0.3}, None],
            tasks=["original", None],
            allow_yield=False,
        )
        self.assertEqual(event["yielding"], "reconnect")
        self.assertIn(0, targets)
        targets, event = motion.update(
            [[], []], [None, None], [True, True], tasks=["replacement", None], allow_yield=False
        )
        self.assertIsNone(motion.active)
        self.assertEqual(event["yielding"], "connection_cancelled")
        self.assertEqual(targets[0], {"a_x": 0.0})

    def test_brief_clear_windows_keep_the_original_cursor_and_grasp_paused(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        factory = EventSafetyTest()
        factory.setUp()
        human = factory.human(held=True)
        human.frames = [np.array([0.0])] * 3
        human.events = [(2, "release", "r", "item")]
        frames, attachment = human.frames, human.attached["item"]
        motion = SharedSpaceYield(self.guard)
        task = ("carry original bread", 0.0)
        clock, resumes, was_paused = 0.0, 0, True
        paths = [[{"a_x": 1.95}], []]
        for now, clear in [(0.0, False), (0.05, True), (0.11, False), (0.13, True), (0.42, True), (0.44, True)]:
            self.data.time = human.data.time = now
            self.data.qpos[1] = 1.0 if clear else 0.0
            mujoco.mj_kinematics(self.model, self.data)
            reasons = self.guard.reasons(paths)
            motion.update(paths, reasons, [True, True], tasks=[task, None])
            paused = bool(reasons[0])
            resumes += int(was_paused and not paused)
            was_paused = paused
            if not paused:
                clock += 0.01
            human.update({}, execution_time=clock, paused=paused)
            if now < 0.44:
                self.assertTrue(paused)
                self.assertEqual(clock, 0.0)
                self.assertIs(human.frames, frames)
                self.assertEqual(motion.clearance_waits[0]["task"], task)
            self.assertEqual(human.events, [(2, "release", "r", "item")])
            self.assertIs(human.attached["item"], attachment)
            self.assertIsNone(motion.active)
        self.assertEqual(resumes, 1)
        self.assertNotIn(0, motion.clearance_waits)

    def test_clearance_wait_does_not_create_deadlock_or_survive_a_new_task(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        motion = SharedSpaceYield(self.guard)
        tasks = ["original", "partner"]
        motion.update([[], []], ["shared space: measured blockage", None], [True, True], tasks=tasks)
        self.data.time = 0.1
        reasons = [None, "shared space: partner blockage"]
        with patch.object(motion, "_retreat_route") as retreat:
            motion.update([[], []], reasons, [True, True], tasks=tasks)
        self.assertIn("continuous clearance", reasons[0])
        retreat.assert_not_called()
        self.data.time = 0.2
        reasons = ["policy stop", None]
        motion.update([[], []], reasons, [False, True], tasks=tasks)
        self.assertEqual(reasons[0], "policy stop")
        self.data.time = 1.0
        reasons = [None, None]
        motion.update([[], []], reasons, [True, True], tasks=["replacement", "partner"])
        self.assertIsNone(reasons[0])
        self.assertNotIn(0, motion.clearance_waits)

    def test_initial_and_active_connections_require_continuous_route_clearance(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        for active in (False, True):
            with self.subTest(active=active):
                self.data.time = 0.0
                self.data.qpos[:] = 0.0
                motion = SharedSpaceYield(self.guard)
                kwargs = dict(tasks=["original", None], resume_targets=[{"a_x": 0.3}, None], allow_yield=False)
                if active:
                    motion.update([[], []], [None, None], [True, True], **kwargs)
                    self.assertIsNotNone(motion.active)
                for now, clear in [(0.01, False), (0.05, True), (0.11, False), (0.13, True), (0.42, True)]:
                    self.data.time = now
                    self.data.qpos[1] = 0.0 if clear else -1.99
                    mujoco.mj_kinematics(self.model, self.data)
                    reasons = [None, None]
                    targets, _ = motion.update([[], []], reasons, [True, True], **kwargs)
                    self.assertIsNotNone(reasons[0])
                    if active:
                        self.assertEqual(targets[0], {"a_x": 0.0})
                    else:
                        self.assertIsNone(motion.active)
                self.data.time = 0.44
                targets, _ = motion.update([[], []], [None, None], [True, True], **kwargs)
                self.assertIsNotNone(motion.active)
                self.assertGreater(targets[0]["a_x"], 0.0)

    def test_connection_deadline_reports_once_and_preserves_task(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        for blocked in (False, True):
            with self.subTest(path_blocked=blocked):
                self.data.time = 0.0
                self.data.qpos[:] = 0.0
                motion = SharedSpaceYield(self.guard)
                human = self.guard.humans[0]
                human.frames, human.events = [object()], [object()]
                frames, pending = human.frames, human.events
                kwargs = dict(
                    tasks=["original", None],
                    resume_targets=[{"a_x": 0.3}, None],
                    controls=[{"a_x": 0.3}, {}],
                    allow_yield=False,
                )
                motion.update([[], []], [None, None], [True, True], **kwargs)
                self.assertIsNotNone(motion.active)
                if blocked:
                    self.data.qpos[1] = -1.99
                    mujoco.mj_kinematics(self.model, self.data)
                self.data.time = 30.1
                reasons = [None, None]
                target, event = motion.update([[], []], reasons, [True, True], **kwargs)
                self.assertEqual(event["yielding"], "recovery_required")
                status = human.motion_connection_status
                self.assertEqual(status["status"], "replan_required")
                self.assertEqual(status["cause"], "path_blocked" if blocked else "tracking_stalled")
                self.assertEqual(target[0]["a_x"], 0.0)
                self.assertEqual(motion.active["task"], "original")
                for now in (31.2, 32.3, 40.0):
                    self.data.time = now
                    _, event = motion.update([[], []], [None, None], [True, True], **kwargs)
                    self.assertIsNone(event)
                    self.assertEqual(human.motion_connection_status["status"], "replan_required")
                self.assertIs(human.frames, frames)
                self.assertIs(human.events, pending)
                self.data.time = 40.1
                _, event = motion.update([[], []], ["policy stop", None], [False, True], **kwargs)
                self.assertEqual(human.motion_connection_status["status"], "paused")
                self.assertIsNone(event)
                self.data.time = 40.2
                _, event = motion.update(
                    [[], []], [None, None], [True, True], **{**kwargs, "tasks": ["replacement", None]}
                )
                self.assertEqual(event["yielding"], "connection_cancelled")
                self.assertIsNone(human.motion_connection_status)
                self.assertIs(human.frames, frames)
                self.assertIs(human.events, pending)

    def test_stalled_connection_replans_only_after_measured_change(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        motion = SharedSpaceYield(self.guard)
        kwargs = dict(tasks=["original", None], resume_targets=[{"a_x": 0.3}, None], allow_yield=False)
        motion.update([[], []], [None, None], [True, True], **kwargs)
        self.data.time = 30.1
        motion.update([[], []], [None, None], [True, True], **kwargs)
        self.assertEqual(self.guard.humans[0].motion_connection_status["status"], "replan_required")
        self.data.time = 31.2
        self.data.qpos[1] = 0.1
        mujoco.mj_kinematics(self.model, self.data)
        before = self.data.qpos.copy()
        _, event = motion.update([[], []], [None, None], [True, True], **kwargs)
        self.assertEqual(event["yielding"], "connection_replan")
        self.assertIsNone(motion.active)
        np.testing.assert_array_equal(self.data.qpos, before)
        self.data.time = 31.3
        _, event = motion.update([[], []], [None, None], [True, True], **kwargs)
        self.assertEqual(event["yielding"], "reconnect")
        self.assertEqual(motion.active["task"], "original")

    def test_mutual_obstruction_yields_and_returns_without_world_writes(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.history[1].append(((), {"b_x": -0.5}))
        self.data.qpos[:] = [1.0, -0.91]
        mujoco.mj_kinematics(self.model, self.data)
        self.guard._order = {0: 1, 1: 2}
        paths = [[{"a_x": 1.02}], [{"b_x": -1.0}]]
        before = self.data.qpos.copy()
        targets, event = yielding.update(paths, ["blocked", "blocked"], [True, True])
        np.testing.assert_array_equal(self.data.qpos, before)
        self.assertEqual(event["actor"], 1)
        self.assertEqual(event["yielding"], "retreat")
        for _ in range(100):
            self.data.time += 0.1
            self.data.qpos[1] = targets[1]["b_x"]
            mujoco.mj_kinematics(self.model, self.data)
            targets, _ = yielding.update(paths, ["blocked", "blocked"], [True, True])
            if yielding.active["phase"] == "wait":
                break
        self.assertEqual(yielding.active["phase"], "wait")
        self.assertGreater(self.data.qpos[1], -0.85)
        self.data.qpos[0] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        for _ in range(100):
            self.data.time += 0.1
            targets, event = yielding.update([[{"a_x": 0.0}], []], [None, None], [True, True])
            self.data.qpos[1] = targets[1]["b_x"]
            mujoco.mj_kinematics(self.model, self.data)
            if yielding.active is None:
                break
        self.assertIsNone(yielding.active)
        self.assertAlmostEqual(self.data.qpos[1], -0.91)
        self.data.qpos[0] = 1.0
        mujoco.mj_kinematics(self.model, self.data)
        self.assertIsNotNone(yielding._retreat_route(1, paths))

    def test_dependency_waiter_yields_even_with_earlier_admission(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.history[1].append(((), {"b_x": -0.5}))
        self.data.qpos[:] = [1.0, -0.91]
        mujoco.mj_kinematics(self.model, self.data)
        self.guard._order = {1: 1, 0: 2}
        paths = [[{"a_x": 1.02}], [{"b_x": -0.91}]]
        reasons = self.guard.reasons(paths)
        self.assertIn(1, self.guard.blockers[0])
        targets, event = yielding.update(paths, reasons, [True, True], waiting=[False, True])
        self.assertEqual(event["actor"], 1)
        self.assertEqual(event["yielding"], "retreat")
        self.assertIn(1, targets)

    def test_grasp_change_keeps_arm_history_for_checked_retreat(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.history[1].append((("previous_object",), {"b_x": -0.5}))
        self.data.qpos[:] = [1.0, -0.91]
        paths = [[{"a_x": 1.02}], [{"b_x": -0.91}]]
        self.guard.blockers = [{1}, set()]
        targets, event = yielding.update(paths, ["blocked", None], [True, True], waiting=[False, True])
        self.assertEqual(event["actor"], 1)
        self.assertIn(1, targets)
        self.assertEqual(yielding.history[1][0][0], ("previous_object",))

    def test_no_passage_lease_for_a_dependency_waiter(self):
        from unittest.mock import patch
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        self.guard.blockers = [set(), {0}]
        with patch.object(yielding, "_retreat_route", return_value=None) as retreat:
            targets, _ = yielding.update([[], []], [None, "blocked"], [True, True], waiting=[True, False])
        self.assertEqual(targets, {})
        self.assertIsNone(yielding.active)
        self.assertEqual([call.args[0] for call in retreat.call_args_list], [0])

    def test_stationary_wait_preserves_retreat_history(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.history[1].append(((), {"b_x": -0.5}))
        for i in range(300):
            self.data.time = i * 0.1
            yielding.update([[], []], [None, None], [True, True])
        self.assertEqual(yielding.history[1][0][1], {"b_x": -0.5})
        self.assertLessEqual(len(yielding.history[1]), 2)

    def test_completed_stationary_partner_releases_yield_only_on_clear_route(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        for partner_x, clear in [(0.0, True), (1.95, False)]:
            with self.subTest(partner_x=partner_x):
                import mujoco

                self.data.time = 0.0
                self.data.qpos[:] = [partner_x, 0.2]
                mujoco.mj_kinematics(self.model, self.data)
                yielding = SharedSpaceYield(self.guard)
                yielding.active = dict(
                    actor=1,
                    route=[{"b_x": 0.0}, {"b_x": 0.2}],
                    index=1,
                    phase="wait",
                    target={"b_x": 0.2},
                    started_at=0.0,
                    progress_at=0.0,
                    peers={0: {"a_x": partner_x}},
                    peer_tasks={0: ("place", 0.0)},
                )
                paths = [[{"a_x": partner_x}], []]
                yielding.update(paths, [None, None], [True, True], tasks=[("place", 0.0), ("pick", 0.0)])
                self.assertEqual(yielding.active["phase"], "wait")
                yielding.update(paths, [None, None], [True, True], tasks=[None, ("pick", 0.0)])
                self.data.time = 0.4
                _, event = yielding.update(paths, [None, None], [True, True], tasks=[None, ("pick", 0.0)])
                self.assertEqual(yielding.active["phase"], "return" if clear else "wait")
                if clear:
                    self.assertEqual(event["partner_progress"], "task_changed")

    def test_retreat_does_not_count_unreached_waypoint_as_arrived(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.active = dict(
            actor=1,
            route=[{"b_x": 0.0}, {"b_x": 0.02}],
            index=1,
            phase="retreat",
            target={"b_x": 0.0},
            started_at=0.0,
            progress_at=0.0,
        )
        targets, event = yielding.update([[], []], [None, None], [True, True])
        self.assertEqual(yielding.active["phase"], "retreat")
        self.assertEqual(yielding.active["index"], 1)
        self.assertEqual(event["yielding"], "tracking")
        self.assertAlmostEqual(event["joint_errors"]["b_x"], 0.02)
        self.assertEqual(targets[1]["b_x"], 0.02)

    def test_insufficient_parking_extends_retreat(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        for q in (0.0, -0.3, -0.5, -0.9):
            yielding.history[1].append(((), {"b_x": q}))
        self.data.qpos[:] = [1.4, -0.5]
        mujoco.mj_kinematics(self.model, self.data)
        yielding.active = dict(
            actor=1,
            route=[{"b_x": -0.9}, {"b_x": -0.5}],
            index=1,
            phase="wait",
            target={"b_x": -0.5},
            started_at=0.0,
            progress_at=0.0,
        )
        targets, event = yielding.update([[{"a_x": 1.4}], []], ["blocked", None], [True, True])
        self.assertEqual(event["yielding"], "retreat_extended")
        self.assertEqual(yielding.active["phase"], "retreat")
        self.assertGreater(yielding.active["route"][-1]["b_x"], -0.5)

    def test_checked_retreat_streams_despite_small_actuator_lag(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.active = dict(
            actor=1,
            route=[{"b_x": 0.0}, {"b_x": 0.01}, {"b_x": 0.03}],
            index=1,
            phase="retreat",
            target={"b_x": 0.0},
            started_at=0.0,
            progress_at=0.0,
        )
        yielding.update([[], []], [None, None], [True, True])
        self.data.time += 0.1
        yielding.update([[], []], [None, None], [True, True])
        self.assertEqual(yielding.active["index"], 2)

    def test_large_physical_tracking_error_stops_path_cursor(self):
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.active = dict(
            actor=1,
            route=[{"b_x": 0.0}, {"b_x": 0.1}, {"b_x": 0.2}],
            index=1,
            phase="retreat",
            target={"b_x": 0.0},
            started_at=0.0,
            progress_at=0.0,
        )
        yielding.update([[], []], [None, None], [True, True])
        self.data.time += 1.0
        yielding.update([[], []], [None, None], [True, True])
        self.assertEqual(yielding.active["index"], 1)

    def test_retreat_replays_recorded_control_not_measured_joint_angle(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.history[1].append(((), {"b_x": -0.5}, {"b_x": -0.47}))
        self.data.qpos[:] = [1.0, -0.91]
        mujoco.mj_kinematics(self.model, self.data)
        self.guard._order = {0: 1, 1: 2}
        targets, _ = yielding.update(
            [[{"a_x": 1.02}], [{"b_x": -1.0}]],
            ["blocked", "blocked"],
            [True, True],
            controls=[{"a_x": 1.03}, {"b_x": -0.88}],
        )
        state = yielding.active
        self.assertAlmostEqual(state["commands"][0]["b_x"], -0.88)
        self.assertAlmostEqual(state["commands"][-1]["b_x"], -0.47)
        self.assertAlmostEqual(state["route"][-1]["b_x"], -0.5)
        self.assertAlmostEqual(targets[1]["b_x"] - state["route"][state["index"]]["b_x"], 0.03)

    def test_kinematic_retreat_applies_checked_pose_instead_of_actuator_target(self):
        import mujoco
        from cooke.human.shared_plate_guard import SharedSpaceYield

        yielding = SharedSpaceYield(self.guard)
        yielding.history[1].append(((), {"b_x": -0.5}, {"b_x": -0.47}))
        self.data.qpos[:] = [1.0, -0.91]
        mujoco.mj_kinematics(self.model, self.data)
        self.guard._order = {0: 1, 1: 2}
        targets, _ = yielding.update(
            [[{"a_x": 1.02}], [{"b_x": -1.0}]],
            ["blocked", "blocked"],
            [True, True],
            controls=[{"a_x": 1.03}, {"b_x": -0.88}],
            movable=[None, ["b_x"]],
            kinematic=[False, True],
        )
        state = yielding.active
        self.assertEqual(state["commands"], state["route"])
        self.assertEqual(targets[1], state["route"][state["index"]])


if __name__ == "__main__":
    unittest.main()
