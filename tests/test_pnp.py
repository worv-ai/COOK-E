"""Bridge mechanics only; these do not certify physical grasp success."""

import tempfile
from contextlib import contextmanager, ExitStack
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import mujoco
import numpy as np

from cooke.human.gr1_inside_grasp.live_skill import (
    Replay,
    require_inputs,
    accepted_goal,
    candidate_outcome,
)
from cooke.human.scripted_human import BASE_JOINTS, ScriptedPickPlaceHuman


class PhysicsRecordTest(unittest.TestCase):
    def test_supported_orientation_requires_support_and_task_check(self):
        from cooke.human.gr1_pick_place.types import Goal
        from cooke.human.gr1_inside_grasp.live_skill import plan_live

        pose = [0, 0, 0, 1, 0, 0, 0]
        self.assertTrue(Goal("item", pose=pose).match_rotation)
        with self.assertRaises(ValueError):
            Goal("item", pose=pose, match_rotation=False)
        self.assertFalse(Goal("item", pose=pose, support_body="support", match_rotation=False).match_rotation)
        with self.assertRaisesRegex(ValueError, "task evaluator"):
            plan_live(None, None, "item", pose, "scenario", "output", support_body="support", match_rotation=False)

    def test_effective_options_are_independent_snapshots(self):
        from cooke.human.gr1_inside_grasp.trace import physics_record

        model = mujoco.MjModel.from_xml_string('<mujoco><option timestep="0.002"/></mujoco>')
        host = physics_record(model)
        model.opt.timestep = 0.004
        model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        search = physics_record(model, backend="native", release_timestep=0.0005)
        self.assertEqual(host["timestep_s"], 0.002)
        self.assertEqual(search["timestep_s"], 0.004)
        self.assertNotEqual(host["enableflags"], search["enableflags"])
        self.assertEqual(search["release_timestep_s"], 0.0005)
        self.assertEqual(model.opt.timestep, 0.004)
        self.assertEqual(json.loads(json.dumps(search)), search)


class SearchBudgetTest(unittest.TestCase):
    @contextmanager
    def planning(self, shards=2):
        from cooke.human.gr1_inside_grasp import live_skill as live

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            inputs = root / "inputs"
            patch_file = inputs / "objects/bread/patch.json"
            patch_file.parent.mkdir(parents=True)
            patch_file.write_text("{}")
            clock = [1000.0]
            stack.enter_context(patch.dict(live.os.environ, {"GR1_PNP_SHARDS": str(shards)}, clear=True))
            stack.enter_context(patch.object(live.time, "monotonic", side_effect=lambda: clock[0]))
            stack.enter_context(patch.object(live, "input_paths", return_value=(inputs, root / "left")))
            stack.enter_context(patch.object(live, "require_inputs", return_value=(inputs, root / "left")))
            stack.enter_context(patch.object(live, "save_shared_model", return_value="compiled"))
            stack.enter_context(patch.object(live.prep, "state", return_value={}))
            spec = SimpleNamespace(to_json=lambda: {"sha256": "spec"})
            stack.enter_context(patch.object(live.scene_spec, "derive", return_value=spec))
            stack.enter_context(
                patch(
                    "cooke.kitchen.scene_layout.resolve_scenario", return_value=("test", {})
                )
            )
            stack.enter_context(patch("cooke.kitchen.scene_layout.use_layout"))
            stack.enter_context(
                patch("cooke.kitchen.kitchen_scene.load_config", return_value={})
            )
            model = SimpleNamespace(
                opt=SimpleNamespace(
                    timestep=0.002,
                    integrator=3,
                    solver=2,
                    iterations=100,
                    tolerance=1e-8,
                    enableflags=0,
                    disableflags=0,
                ),
                nbody=0,
            )
            args = (model, object(), "bread", [0, 0, 0, 1, 0, 0, 0], "scene.yaml", root)
            yield live, args, clock

    def test_tiers_share_budget_and_do_not_restart_after_exhaustion(self):
        with self.planning() as (live, args, clock):
            budgets = []

            def search(payload, env, timeout, count, **kwargs):
                budgets.append(timeout)
                clock[0] += 4.0 if len(budgets) == 1 else 6.0
                return None

            with patch.object(live, "run_candidate_shards", side_effect=search):
                with self.assertRaisesRegex(RuntimeError, "budget_exhausted"):
                    live.plan_live(*args, search_timeout_s=10)
            self.assertEqual(budgets, [10, 6])
            record = json.loads(next(args[-1].glob("pnp-*/search.json")).read_text())
            self.assertEqual(record["status"], "budget_exhausted")
            self.assertEqual(record["wall_s"], 10)
            self.assertEqual([r["tier"] for r in record["attempts"]], ["capped", "wrist_open"])
            self.assertEqual(record["attempts"][-1]["status"], "timeout")

    def test_worker_timeout_becomes_recorded_recovery_failure(self):
        for shards in (1, 2):
            with self.subTest(shards=shards), self.planning(shards) as (live, args, clock):
                proc = Mock(returncode=-15)
                proc.wait.side_effect = live.subprocess.TimeoutExpired("worker", 10)
                with (
                    patch.object(live.subprocess, "Popen", return_value=proc),
                    patch.object(live, "stop_worker") as stop,
                    patch.object(live, "run_candidate_shards", side_effect=TimeoutError("worker deadline")),
                ):
                    with self.assertRaisesRegex(RuntimeError, "search budget exhausted"):
                        live.plan_live(*args, search_timeout_s=10)
                    if shards == 1:
                        stop.assert_called_once_with(proc)
                    else:
                        stop.assert_not_called()
                record = json.loads(next(args[-1].glob("pnp-*/search.json")).read_text())
                self.assertEqual(record["status"], "budget_exhausted")
                self.assertEqual(len(record["attempts"]), 1)
                self.assertEqual(record["attempts"][0]["status"], "timeout")

    def test_executed_failure_keeps_continuation_instead_of_searching_again(self):
        with self.planning(1) as (live, args, clock):

            def launch(argv, **kwargs):
                payload = json.loads(Path(argv[-1]).read_text())
                result_dir = Path(payload["attempt_dir"]) / "runs/live" / payload["case"]["id"]
                result_dir.mkdir(parents=True)
                (result_dir / "result.json").write_text(json.dumps({"live_runs": 1, "assisted_success": False}))
                (result_dir / "execution_final_state.json").write_text("{}")
                return Mock(returncode=0)

            with patch.object(live.subprocess, "Popen", side_effect=launch) as popen, patch.object(live, "stop_worker"):
                result_dir, result = live.plan_live(*args, execute_after_validation=True, search_timeout_s=10)
            self.assertFalse(result["assisted_success"])
            self.assertTrue((result_dir / "execution_final_state.json").is_file())
            self.assertEqual(popen.call_count, 1)
            record = json.loads(next(args[-1].glob("pnp-*/search.json")).read_text())
            self.assertEqual(record["status"], "executed")

    def test_finished_parent_does_not_leave_its_children_running(self):
        from cooke.human.gr1_inside_grasp import live_skill as live

        child = "import os,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print(os.getpid(),flush=True);time.sleep(60)"
        parent = f"import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',{child!r}]);time.sleep(60)"
        proc = live.subprocess.Popen(
            [live.sys.executable, "-c", parent], stdout=live.subprocess.PIPE, text=True, start_new_session=True
        )
        try:
            pid = int(proc.stdout.readline())
            live.stop_worker(proc)
            until = live.time.monotonic() + 1
            while live.time.monotonic() < until:
                path = Path(f"/proc/{pid}/stat")
                if not path.exists() or path.read_text().split(") ", 1)[1].split()[0] == "Z":
                    break
                live.time.sleep(0.01)
            else:
                self.fail("Planner child survived process-group cleanup")
            self.assertIsNotNone(proc.returncode)
        finally:
            live.stop_worker(proc)
            proc.stdout.close()

    def test_finer_stage_rechecks_a_reused_candidate_number(self):
        from cooke.human.gr1_inside_grasp import live_skill as live

        descend = live.run_candidate_shards
        modes = []

        def worker(payload, env, timeout, count, **kwargs):
            mode = env["GR1_TIMESTEP_MODE"]
            modes.append(mode)
            folder = Path(payload["attempt_dir"]) / "shard-00/runs/live/bread"
            folder.mkdir(parents=True)
            if mode == "fixed4ms":
                live.save(
                    folder / "result.json",
                    {"preflight_attempts": [{"candidate_index": 0, "task_reason": "approach_collision:raise"}]},
                )
                return None
            if mode == "fixed2ms":
                excluded = json.loads(env.get("GR1_STATIC_REJECTIONS", "[]"))
                if not any(row["candidate_index"] == 0 for row in excluded):
                    return folder, {"assisted_success": True, "inside_success": True}
            return None

        with tempfile.TemporaryDirectory() as tmp, patch.object(live, "run_candidate_shards", side_effect=worker):
            found = descend(
                {"attempt_dir": str(Path(tmp) / "search"), "case": {"id": "bread"}},
                {"GR1_TIMESTEP_MODE": "descending"},
                10,
                2,
            )
        self.assertIsNotNone(found)
        self.assertEqual(modes, ["fixed4ms", "fixed2ms"])


class LiveBridgeTest(unittest.TestCase):
    def test_contact_log_preserves_owner_overlap_and_omits_unchanged_ticks(self):
        from cooke.human.contact_rules import ContactPolicy

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom name="a" size=".01"/>'
            '<geom name="b" size=".01" pos="1 0 0"/></worldbody></mujoco>'
        )
        data, recorder = mujoco.MjData(model), Mock()
        policy = ContactPolicy(model)
        self.addCleanup(policy.close)
        policy.record_to(recorder, data)
        policy.set_pairs(("human", "recipe"), {(0, 1)})
        policy.set_pairs(("human", "recipe"), {(1, 0)})
        policy.set_pairs(("human", "pnp"), {(0, 1)})
        policy.release(("human", "recipe"))
        self.assertEqual(policy._filter(model, data, 0, 1), 1)
        policy.release(("human", "pnp"))
        self.assertEqual(policy._filter(model, data, 0, 1), 0)
        self.assertEqual(recorder.event.call_count, 5)
        self.assertEqual(recorder.event.call_args_list[0].args[0], "contact_policy")
        self.assertEqual(recorder.event.call_args.kwargs["removed"], [(0, 1)])

    def test_candidate_evaluates_its_snapshot_and_never_accepts_unknown(self):
        from dataclasses import dataclass

        @dataclass
        class Evaluation:
            satisfied: bool | None
            scope: str = "candidate"

        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / "trace.npz", qpos=[[1.0], [2.0]], time=[3.0, 4.0])
            snapshot = object()
            engine = SimpleNamespace(
                candidate_snapshot=Mock(return_value=snapshot),
                task_evaluation=Mock(return_value=Evaluation(None)),
            )
            info, result = {"item": "bread"}, {"assisted_success": True, "inside_success": True}
            self.assertFalse(candidate_outcome(engine, "ToastBread_brown", info, folder, result))
            engine.task_evaluation.assert_called_once_with(
                "ToastBread_brown", info, scope="candidate", snapshot=snapshot
            )
            args, kwargs = engine.candidate_snapshot.call_args
            np.testing.assert_array_equal(args[0], [2.0])
            self.assertEqual(args[1], 4.0)
            self.assertEqual(kwargs, {"environment": None, "model_path": None, "qvel": None, "history": []})
            self.assertEqual(result["task_evaluation"], {"satisfied": None, "scope": "candidate"})
            engine.task_evaluation.return_value = Evaluation(True)
            self.assertTrue(candidate_outcome(engine, "ToastBread_brown", info, folder, result))

    def test_repeated_fillings_reserve_separate_footprints(self):
        from cooke.human.gr1_pick_place.geometry import spread_footprint_centres

        low, high = np.array([-0.059, -0.058]), np.array([0.059, 0.058])
        half = np.array([0.017, 0.017])
        slots = spread_footprint_centres(low, high, -half, half, 2)
        self.assertEqual(slots.shape, (2, 2))
        self.assertTrue(np.all(slots - half >= low))
        self.assertTrue(np.all(slots + half <= high))
        self.assertTrue(np.any(np.abs(slots[0] - slots[1]) >= 2 * half + 0.004 - 1e-12))
        np.testing.assert_allclose(slots.mean(0), [0, 0])
        self.assertEqual(len(spread_footprint_centres(low, high, -half, half, 20)), 0)

    def test_episode_success_uses_recipe_during_final_retreat(self):
        import ast

        path = Path("scripts/run/two_human/pair_run.py")
        tree = ast.parse(path.read_text())
        completion = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "goal_satisfied"
        )
        code = compile(ast.Module(body=[completion], type_ignores=[]), str(path), "exec")
        for goal, settle_s, expected in [(True, 0, True), (True, 1, False), (False, 0, False)]:
            context = dict(goal_satisfied=goal, success_since=None, success_hold_s=settle_s,
                           d=SimpleNamespace(time=10), t0=0, event=Mock(),
                           humans=[(None, SimpleNamespace(running=lambda: True), {})])
            exec(code, context)
            self.assertEqual(context["success"], expected)

    def test_named_uneven_stack_requires_support_below_com(self):
        from cooke.human.gr1_pick_place.geometry import collect_objects, _stack_height, _supported

        m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="lower" pos="-.025 0 -.01"><geom type="box" size=".025 .06 .01"/></body>
          <body name="higher" pos=".025 0 .005"><geom type="box" size=".025 .06 .01"/></body>
          <body name="prop_target" pos="0 0 1"><freejoint/>
          <geom type="box" size=".04 .04 .01" mass=".1"/></body>
          </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        obj = collect_objects(m, d, {"objects": {"target": {}}})["target"]
        pose = np.array([0.0, 0.0, 0.027, 1.0, 0.0, 0.0, 0.0])
        saved = d.qpos.copy()
        self.assertIsNone(_supported(m, d, obj, pose, check_pose_height=True, allow_free_support=True))
        self.assertIsNotNone(_stack_height(m, d, obj, pose, ["lower", "higher"]))
        off_edge = pose.copy()
        off_edge[0] = 0.07
        self.assertIsNone(_stack_height(m, d, obj, off_edge, ["lower", "higher"]))
        floating = pose.copy()
        floating[2] += 0.1
        self.assertIsNone(_stack_height(m, d, obj, floating, ["lower", "higher"]))
        self.assertIsNone(_stack_height(m, d, obj, pose, ["unknown"]))
        np.testing.assert_array_equal(d.qpos, saved)

    def test_named_support_includes_child_collision_geometry(self):
        from cooke.human.gr1_pick_place.geometry import placement_candidates, _support_height
        from cooke.human.gr1_pick_place.types import Goal

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="support"><body name="surface"><geom type="box" size=".06 .06 .01"/></body></body>
          <body name="prop_target" pos="0 0 1"><freejoint/>
            <geom type="box" size=".04 .04 .01" mass=".1"/></body>
          </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        height = _support_height(
            model, data, [0, 0, 0.2], model.body("prop_target").id, region_body=model.body("support").id
        )
        self.assertAlmostEqual(height, 0.01)
        goal = Goal("target", pose=[0, 0, 0.022, 1, 0, 0, 0], support_body="support")
        self.assertEqual(len(placement_candidates(model, data, {"objects": {"target": {}}}, "target", goal)), 1)

    def test_large_target_on_narrow_central_support(self):
        from cooke.human.gr1_pick_place.geometry import collect_objects, _stack_height

        m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="support"><geom type="box" size=".012 .012 .01"/></body>
          <body name="prop_target" pos="0 0 1"><freejoint/>
          <geom type="box" size=".08 .06 .005" mass=".1"/></body>
          </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        obj = collect_objects(m, d, {"objects": {"target": {}}})["target"]
        pose = np.array([0.0, 0.0, 0.017, 1.0, 0.0, 0.0, 0.0])
        self.assertIsNotNone(_stack_height(m, d, obj, pose, ["support"]))
        pose[0] = 0.04
        self.assertIsNone(_stack_height(m, d, obj, pose, ["support"]))

    def test_actor_tick_preserves_completed_worker_controls(self):
        import ast

        source = Path("scripts/run/two_human/pair_run.py")
        tree = ast.parse(source.read_text())
        tick = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tick_actor")
        data = SimpleNamespace(ctrl=np.array([0.7]))
        skills = SimpleNamespace(pnp_replay=SimpleNamespace(external_physics=True))
        result = dict(ok=True)

        def complete(hold, dt, *, execution_time, paused):
            self.assertEqual(execution_time, 0.25)
            self.assertFalse(paused)
            skills.pnp_replay = None
            return result

        skills.update = complete
        event = Mock()
        namespace = dict(
            humans=[(None, skills, {"stale_joint": -1.0})],
            dt=0.01,
            tick_dt=0.01,
            d=data,
            event=event,
            actor_clocks=[0.25],
        )
        exec(compile(ast.Module(body=[tick], type_ignores=[]), str(source), "exec"), namespace)
        self.assertIs(namespace["tick_actor"](0), result)
        np.testing.assert_array_equal(data.ctrl, [0.7])
        event.assert_called_once_with(actor=0, result=result)

    def test_takeout_readiness_distinguishes_pop_start_from_finished(self):
        from cooke.human import human_skills as skills
        from cooke.human import skill_geometry

        a = SimpleNamespace(tag="a", popping=0.0)
        b = SimpleNamespace(tag="b", popping=None)
        with patch.object(skill_geometry, "toaster_fixture", return_value=SimpleNamespace(groups=[a, b])):
            self.assertTrue(skills.toaster_popping(None, "a"))
            self.assertFalse(skills.toaster_popping(None, "b"))
            a.popping = None
            self.assertFalse(skills.toaster_popping(None))

    def test_recipe_goal_yaw_is_explicit_and_does_not_allow_tilt(self):
        request = [0, 0, 0, 1, 0, 0, 0]
        yaw = [0, 0, 0, 2**-0.5, 0, 0, 2**-0.5]
        result = {"metrics": {"goal_pose": yaw}}
        np.testing.assert_allclose(accepted_goal(request, result, allow_yaw=True), yaw)
        with self.assertRaisesRegex(ValueError, "orientation"):
            accepted_goal(request, result)
        result["metrics"]["goal_pose"] = [0, 0, 0, 2**-0.5, 2**-0.5, 0, 0]
        with self.assertRaisesRegex(ValueError, "orientation"):
            accepted_goal(request, result, allow_yaw=True)
        result["metrics"]["goal_pose"] = [0.1, 0, 0, 1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "2cm"):
            accepted_goal(request, result, allow_yaw=True)

    def test_goal_quaternion_scale_cannot_bypass_orientation_limit(self):
        request = [0, 0, 0, 1, 0, 0, 0]
        scaled_tilt = [0, 0, 0, 2**0.5, 2**0.5, 0, 0]
        for allow_yaw in (False, True):
            with self.subTest(allow_yaw=allow_yaw):
                with self.assertRaisesRegex(ValueError, "orientation"):
                    accepted_goal(request, {"metrics": {"goal_pose": scaled_tilt}}, allow_yaw=allow_yaw)
                with self.assertRaisesRegex(ValueError, "quaternion"):
                    accepted_goal(request, {"metrics": {"goal_pose": [0] * 7}}, allow_yaw=allow_yaw)
        result = {"metrics": {"goal_pose": [0, 0, 0, -2, 0, 0, 0]}}
        np.testing.assert_allclose(accepted_goal(request, result), [0, 0, 0, -1, 0, 0, 0])
        self.assertEqual(result["metrics"]["goal_pose"][3], -2)

    def test_external_contact_owner_does_not_leave_legacy_exclusions(self):
        from cooke.human.human_skills import HumanMotionController

        h = HumanMotionController.__new__(HumanMotionController)
        h.__dict__.update(
            _hand_pose=lambda side: (np.zeros(3), np.eye(3)),
            body_id={"food": 0},
            data=SimpleNamespace(xpos=np.array([[0.1, 0, 0]]), xmat=np.eye(3).reshape(1, 9)),
            attached={},
            pending_restore={},
            contacts_off=set(),
            saved_bits={},
            _emit=Mock(),
            group={},
            frame=SimpleNamespace(world_point=lambda point: point),
            objects_h=lambda: {"food": np.array([0.1, 0, 0])},
            measured_pinch=lambda side: np.array([0.09, 0, 0]),
        )
        h._disable_contacts = Mock(side_effect=lambda side, item: h.contacts_off.add((side, item)))
        h._attach("r", "food", manage_contacts=False)
        self.assertIn("food", h.attached)
        h._disable_contacts.assert_not_called()
        self.assertEqual(h.contacts_off, set())
        self.assertEqual(h.saved_bits, {})
        h._attach("r", "food")
        h._disable_contacts.assert_called_once_with("r", "food")

    def make_replay(self, folder, *, pelvis=False, swapped=False, trace_events=None):
        base = "".join(
            f'<joint name="{n}" type="slide" axis="{a}"/>' for n, a in zip(BASE_JOINTS[:3], ["1 0 0", "0 1 0", "0 0 1"])
        )
        extra = '<joint name="gr1_mobile_z" type="slide"/><joint name="gr1_mobile_pitch"/>' if pelvis else ""
        peer = (
            '<body name="other__base"><joint name="other__gr1_mobile_pitch"/><geom size=".01"/></body>'
            if pelvis
            else ""
        )
        constraints = (
            """<equality>
          <joint name="gr1_pitch_lock" joint1="gr1_mobile_pitch"/>
          <joint name="other__gr1_pitch_lock" joint1="other__gr1_mobile_pitch"/>
          </equality>"""
            if pelvis
            else ""
        )
        xml = f"""<mujoco><worldbody>
          <body name="base">{base}{extra}<geom size=".01"/>
            <body name="r_hand_pitch" pos=".99 0 0"><joint name="right"/><geom size=".01"/></body>
            <body name="l_hand_pitch"><joint name="left"/><geom size=".01"/></body>
          </body><body name="prop_plate" pos="2 0 0"><geom size=".1"/></body>
          <body name="prop_bread_5" pos="1 0 0"><freejoint/><geom size=".02"/></body>
          <body name="unrelated"><joint name="other"/><geom size=".01"/></body>
          {peer}</worldbody>{constraints}<keyframe><key name="home"/></keyframe></mujoco>"""
        if swapped:
            for name in ("base", "gr1_mobile_pitch", "gr1_pitch_lock"):
                xml = (
                    xml.replace(f'"other__{name}"', f'"TEMP_{name}"')
                    .replace(f'"{name}"', f'"other__{name}"')
                    .replace(f'"TEMP_{name}"', f'"{name}"')
                )
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        frames = np.repeat(data.qpos[None, :], 5, axis=0)
        frames[:, model.jnt_qposadr[model.joint("right").id]] = np.linspace(0, 0.4, 5)
        frames[:, model.jnt_qposadr[model.joint("other").id]] = 1
        np.savez(
            Path(folder) / "trace.npz",
            qpos=frames,
            time=[0, 1, 2, 3, 4],
            phase=["initial", "close", "lift", "release_open", "release_free"],
        )
        if trace_events is not None:
            (Path(folder) / "trace_events.json").write_text(json.dumps(trace_events))
        events = []
        h = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        target = model.body("prop_bread_5").id
        target_joint = model.body_jntadr[target]
        hand_body = {side: model.body(f"{side}_hand_pitch").id for side in ("r", "l")}
        h.__dict__.update(
            model=model,
            data=data,
            body=SimpleNamespace(names=["right", "left"]),
            base_names=BASE_JOINTS[:3],
            base_adr=np.array([model.jnt_qposadr[model.joint(n).id] for n in BASE_JOINTS[:3]]),
            body_id={"bread_5": target},
            hand_body=hand_body,
            hand_geoms={side: np.flatnonzero(model.geom_bodyid == body) for side, body in hand_body.items()},
            item_geoms={"bread_5": np.flatnonzero(model.geom_bodyid == target)},
            free={"bread_5": (model.jnt_qposadr[target_joint], model.jnt_dofadr[target_joint])},
            attached={},
            pending_restore={},
            contacts_off=set(),
            saved_bits={},
            release_checks={},
            frame=SimpleNamespace(world_point=lambda point: point),
            origin=lambda _: data.xpos[target].copy(),
            objects_h=lambda: {"bread_5": h.origin("bread_5")},
            measured_pinch=lambda side: data.xpos[hand_body[side]].copy(),
            _emit=lambda name, **kw: events.append((name, kw["hand"], kw["item"])),
        )
        h._bind_attachment = Mock(wraps=h._bind_attachment)
        frozen_patch = dict(hand="r", object_name="bread_5", sha256="fixture")
        patch_path = Path(folder) / "patch.json"
        patch_path.write_text(json.dumps(frozen_patch))
        scorer = patch(
            "cooke.human.gr1_inside_grasp.live_skill.enclosure.score_state",
            return_value={"pass": True},
        )
        self.score_grasp = scorer.start()
        self.addCleanup(scorer.stop)
        before = (model.geom_contype.copy(), model.geom_conaffinity.copy())
        from cooke.human.contact_rules import ContactPolicy

        policy = ContactPolicy(model)
        self.addCleanup(policy.close)
        policy.humans = [(0, h)]
        from cooke.human import contact_rules

        result = dict(
            hand="r",
            frozen_inputs=dict(patch_file=str(patch_path), patch_sha256="fixture"),
            contact_rules=contact_rules.describe(),
        )
        return Replay(h, "bread_5", folder, result, contact_policy=policy, actor_id=0), events, before

    def test_trace_records_only_active_actor_lock_and_initial_state(self):
        from cooke.human.gr1_inside_grasp.trace import make_trace
        from cooke.human.gr1_mobile_base import pelvis_lock

        for swapped in (False, True):
            with self.subTest(swapped=swapped), tempfile.TemporaryDirectory() as folder:
                replay, _, _ = self.make_replay(folder, pelvis=True, swapped=swapped)
                m, d = replay.human.model, replay.human.data
                own, peer = pelvis_lock(m), m.equality("other__gr1_pitch_lock").id
                self.assertNotEqual(own, peer)
                trace = make_trace(m, d)
                d.time = 0.1
                d.eq_active[peer] = False
                trace[-1](dict(time=d.time, phase="approach"))
                d.time = 0.2
                d.eq_active[own] = False
                trace[-1](dict(time=d.time, phase="approach"))
                recorded = [e for e in trace[3] if "actor_lock" in e]
                self.assertEqual([e["time"] for e in recorded], [0, 0.2])
                self.assertEqual(
                    [e["actor_lock"] for e in recorded],
                    [dict(name="gr1_pitch_lock", active=True), dict(name="gr1_pitch_lock", active=False)],
                )
                self.doCleanups()

    def test_replay_lock_preview_is_pure_and_pause_resume_preserves_peer(self):
        events = [
            dict(time=t, actor_lock=dict(name="gr1_pitch_lock", active=active))
            for t, active in ((0, True), (0.25, False), (0.75, True))
        ]
        for swapped in (False, True):
            with self.subTest(swapped=swapped), tempfile.TemporaryDirectory() as folder:
                replay, _, _ = self.make_replay(folder, pelvis=True, swapped=swapped, trace_events=events)
                m, d = replay.human.model, replay.human.data
                own, peer = m.equality("gr1_pitch_lock").id, m.equality("other__gr1_pitch_lock").id
                d.eq_active[:] = False
                preview = replay.sample(0)
                replay.preview(0.8)
                self.assertFalse(d.eq_active.any())
                replay.commit(preview, {})
                self.assertTrue(d.eq_active[own])
                self.assertFalse(d.eq_active[peer])
                replay.commit(replay.sample(0.5), {})
                self.assertFalse(d.eq_active.any())
                replay.hold({})
                replay.preview(0.8)
                self.assertFalse(d.eq_active.any())
                replay.commit(replay.sample(0.8), {})
                self.assertTrue(d.eq_active[own])
                self.assertFalse(d.eq_active[peer])
                self.doCleanups()

    def test_legacy_trace_preserves_live_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, _, _ = self.make_replay(folder, pelvis=True)
            replay.human.data.eq_active[:] = False
            replay.commit(replay.sample(0.2), {})
            self.assertFalse(replay.human.data.eq_active.any())

    def test_replay_rejects_missing_or_foreign_lock(self):
        for name, pelvis, pattern in (("gr1_pitch_lock", False, "missing"), ("other__gr1_pitch_lock", True, "foreign")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                events = [dict(time=0, actor_lock=dict(name=name, active=True))]
                with self.assertRaisesRegex(ValueError, pattern):
                    self.make_replay(folder, pelvis=pelvis, trace_events=events)
                self.doCleanups()

    def test_candidate_lock_history_is_actor_local_and_leaves_host_unchanged(self):
        from cooke.tasks.state_base import StateBase

        for swapped in (False, True):
            with self.subTest(swapped=swapped), tempfile.TemporaryDirectory() as folder:
                replay, _, _ = self.make_replay(folder, pelvis=True, swapped=swapped)
                m, d = replay.human.model, replay.human.data
                own, peer = m.equality("gr1_pitch_lock").id, m.equality("other__gr1_pitch_lock").id
                engine = StateBase.__new__(StateBase)
                engine.model, engine.data = m, d
                engine.profile, engine.items = {}, []
                path = str(Path(folder) / "scene.mjb")
                mujoco.mj_saveModel(m, path)
                history = [
                    dict(
                        qpos=d.qpos.copy(),
                        qvel=d.qvel.copy(),
                        time=t,
                        actor_lock=dict(name="gr1_pitch_lock", active=active),
                    )
                    for t, active in ((0, True), (0.02, False))
                ]
                observed = []

                def observe(candidate):
                    observed.append((bool(candidate.data.eq_active[own]), bool(candidate.data.eq_active[peer])))
                    return dict(t=candidate.data.time, tick=round(candidate.data.time / m.opt.timestep))

                with (
                    patch.object(StateBase, "observe", observe),
                    patch.object(StateBase, "_evaluation_context", return_value={}),
                    patch("cooke.tasks.state_rules.observed_facts", return_value=set()),
                ):
                    engine.candidate_snapshot(d.qpos.copy(), 0.02, model_path=path, history=history)
                self.assertEqual(observed, [(True, True), (False, True)])
                self.assertTrue(d.eq_active.all())
                self.assertEqual(d.time, 0)
                self.doCleanups()

    def test_replay_uses_live_enclosure_instead_of_human_pinch_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, _, _ = self.make_replay(folder)
            h = replay.human
            h.measured_pinch = lambda side: np.array([100.0, 0, 0])
            with self.assertRaisesRegex(RuntimeError, "actual hand"):
                h.validate_attach("r", "bread_5")
            replay.update({}, execution_time=1.0)
            self.assertTrue(replay.attached)
            self.score_grasp.assert_called_once_with(h.model, h.data, replay.patch)

    def test_replay_rejects_failed_live_enclosure_and_releases_claim(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, _ = self.make_replay(folder)
            self.score_grasp.return_value = {"pass": False, "reason": "max_best_digit_patch_gap_m"}
            with self.assertRaisesRegex(RuntimeError, "max_best_digit_patch_gap_m"):
                replay.update({}, execution_time=1.0)
            replay.human._bind_attachment.assert_not_called()
            self.assertEqual(events, [])
            self.assertEqual(replay.contact_policy.owners, {})

    def test_replay_keeps_common_interaction_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, _ = self.make_replay(folder)
            replay.human.interaction_guard = lambda side, item: "item reserved by partner"
            with self.assertRaisesRegex(RuntimeError, "reserved by partner"):
                replay.update({}, execution_time=1.0)
            replay.human._bind_attachment.assert_not_called()
            self.score_grasp.assert_not_called()
            self.assertEqual(events, [])

    def test_held_replay_hands_off_to_recipe_without_rebinding_or_changing_world(self):
        from cooke.human.human_skills import HumanTaskExecutor

        with tempfile.TemporaryDirectory() as folder:
            replay, events, _ = self.make_replay(folder)
            h = replay.human
            replay.update({}, execution_time=1.0)
            item, side = replay.item, replay.side
            h.body.names = []
            h.body.ik = SimpleNamespace(m=h.model, d=mujoco.MjData(h.model))
            h.body.held = {"r": item, "l": None}
            h.body.engaged = {"r": None, "l": None}
            h.natural = SimpleNamespace(adopt_grasp=Mock(), pending=object(), playing=None)
            h.frame.point = lambda p: p
            h.frame.rotation = lambda r: r
            h.leg_adr = np.array([], dtype=int)
            h.wrist_rotation, h.grab_points, h.group = {}, {}, {}
            h.release_checks[item] = lambda: "old PnP goal"
            h.blocked_reason, h.frames, h.queue = "support moved", [], []
            h.failed, h.recovery_error, h.skill_recovery = None, None, None
            h.sync_pose, h.reset_motion_constraints = Mock(), Mock()
            skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
            skills.human, skills.model, skills.data = h, h.model, h.data
            skills.pnp_replay, skills._pnp_done, skills._pnp_error = replay, False, "support moved"
            skills.execution_time = 1.0
            skills.results = []
            skills.current = dict(
                task="PlaceCheese_swiss", info={}, execution_id="interrupted", executor="canapeteam_original_pnp", t_start=0.0
            )
            skills.scene = SimpleNamespace(items={item: dict(kind="cheese")}, top=lambda _: 0.9)
            skills.put_down_offer = lambda: dict(item=item, destinations=[dict(on="board", xy=[0.1, 0.2])])
            saved_q, saved_v = h.data.qpos.copy(), h.data.qvel.copy()
            attachment = h.attached[item]
            with (
                patch("cooke.human.gr1_inside_grasp.live_skill.sync_human_after_motion"),
                patch("cooke.human.skill_geometry.all_bystanders", return_value={}),
                patch("cooke.human.bowl_skill_motion.bowl_place", return_value=[dict(kind="steps")]),
            ):
                self.assertIsNone(skills.put_down("board"))
            self.assertIsNone(skills.pnp_replay)
            self.assertIsNone(skills._pnp_error)
            self.assertEqual(skills.current["task"], "PutDownHeld")
            self.assertEqual(skills.current["info"]["interrupted_execution_id"], "interrupted")
            self.assertIs(h.attached[item], attachment)
            h._bind_attachment.assert_called_once()
            h.natural.adopt_grasp.assert_called_once_with(side, item)
            self.assertNotIn(item, h.release_checks)
            self.assertNotIn(replay.owner, replay.contact_policy.exclusions)
            self.assertNotIn(item, replay.contact_policy.owners)
            hand, target = int(h.hand_geoms[side][0]), int(h.item_geoms[item][0])
            self.assertTrue(replay.contact_policy._filter(h.model, h.data, hand, target))
            with self.assertRaisesRegex(RuntimeError, "held by"):
                replay.contact_policy.claim("other", item)
            np.testing.assert_array_equal(h.data.qpos, saved_q)
            np.testing.assert_array_equal(h.data.qvel, saved_v)
            self.assertFalse(any(event[0] == "scripted_human_release" for event in events))

    def test_failed_replay_retires_empty_hand_but_preserves_held_recovery(self):
        from cooke.state_engine.core.engine import EvaluationResult
        from cooke.human.human_skills import HumanTaskExecutor

        for held in (False, True):
            with self.subTest(held=held), tempfile.TemporaryDirectory() as folder:
                replay, events, _ = self.make_replay(folder)
                h = replay.human
                if held:
                    replay.update({}, execution_time=1.0)
                    replay._check_world = Mock(side_effect=RuntimeError("PnP support moved"))
                else:
                    self.score_grasp.return_value = {"pass": False, "reason": "enclosure failed"}
                h.failed, h.blocked_reason, h.state = None, None, "done"
                h.release_checks[replay.item] = lambda: None
                h.grab_points, h.group = {replay.item: [0, 0, 0]}, {}
                skills = object.__new__(HumanTaskExecutor)
                skills.shared_contact_policy = replay.contact_policy
                skills.human, skills.data = h, h.data
                skills.current = dict(
                    task="ToastBread_brown",
                    info=dict(item=replay.item),
                    t_start=0.0,
                    executor="canapeteam_original_pnp",
                )
                skills.pnp_replay, skills.pending_pnp_fallback = replay, None
                skills._pnp_done, skills._pnp_error, skills.results = False, None, []
                skills.engine = SimpleNamespace(
                    task_evaluation=Mock(
                        return_value=EvaluationResult(
                            satisfied=False,
                            scope="live",
                            missing=(("in", replay.item, "toaster"),),
                            unknown=(),
                            snapshot_id="live:1",
                        )
                    )
                )
                result = skills.update({}, 0.01, execution_time=1.0)
                stopped_pose = h.data.qpos.copy()
                self.assertFalse(result["ok"])
                self.assertFalse(result["task_satisfied"])
                self.assertEqual(result["needs_recovery"], held)
                self.assertEqual(skills.running(), held)
                self.assertEqual(bool(h.attached), held)
                if held:
                    self.assertIs(skills.pnp_replay, replay)
                    self.assertIsNotNone(h.blocked_reason)
                    self.assertIn(replay.item, h.release_checks)
                else:
                    self.assertTrue(result["replan_required"])
                    self.assertIsNone(skills.pnp_replay)
                    self.assertIsNone(skills._pnp_error)
                    self.assertIsNone(h.blocked_reason)
                    self.assertEqual(replay.contact_policy.owners, {})
                    self.assertNotIn(replay.item, h.release_checks)
                    self.assertEqual(h.grab_points, {})
                    self.assertIsNone(h.motion_contacts)
                    self.assertIsNone(h.allowed)
                self.assertIsNone(skills._blocked_result())
                self.assertEqual(len(skills.results), 1)
                np.testing.assert_array_equal(h.data.qpos, stopped_pose)
                self.doCleanups()

    def test_replay_only_actor_and_restore_contacts(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, masks = self.make_replay(folder)
            for t in [0, 1, 2, 3, 4]:
                replay.human.data.time = t
                done = replay.update({})
            self.assertTrue(done)
            self.assertEqual([e[0] for e in events], ["scripted_human_attach", "scripted_human_release"])
            h = replay.human
            h._bind_attachment.assert_called_once_with("r", "bread_5", manage_contacts=False)
            self.assertEqual(h.data.qpos[h.model.jnt_qposadr[h.model.joint("other").id]], 0)
            np.testing.assert_array_equal(h.model.geom_contype, masks[0])
            np.testing.assert_array_equal(h.model.geom_conaffinity, masks[1])

    def test_drift_requires_replan(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, masks = self.make_replay(folder)
            replay.human.origin = lambda _: replay.expected + [0.03, 0, 0]
            with self.assertRaisesRegex(RuntimeError, "re-plan"):
                replay.update({})
            self.assertEqual(events, [])
            np.testing.assert_array_equal(replay.human.model.geom_contype, masks[0])

    def test_recovery_observation_uses_active_replay_not_ended_recipe_state(self):
        from cooke.human.human_skills import HumanTaskExecutor

        with tempfile.TemporaryDirectory() as folder:
            replay, events, _ = self.make_replay(folder)
            skills = object.__new__(HumanTaskExecutor)
            h = skills.human = replay.human
            h.state, h.phase_name, h.blocked_reason = "done", "original PnP replay", None
            skills.current = dict(task="ToastBread_brown", info=dict(recovery=True))
            skills.pnp_replay, skills.pending_pnp_fallback, skills._pnp_done = replay, None, False
            skills.execution_time = replay.started + 2.0
            before_qpos = h.data.qpos.copy()
            self.assertEqual(skills.phase(), "MOVING: lift")
            replay.paused = True
            self.assertEqual(skills.phase(), "WAITING: lift")
            h.blocked_reason = "target moved"
            self.assertEqual(skills.phase(), "BLOCKED: target moved")
            h.blocked_reason, replay.paused = None, False
            skills.execution_time = replay.started + 4.0
            self.assertEqual(skills.phase(), "WAITING: release_free")
            skills._pnp_done = True
            self.assertEqual(skills.phase(), "FINISHING: release_free")
            skills.current = None
            self.assertEqual(skills.phase(), "IDLE")
            self.assertEqual(h.state, "done")
            self.assertEqual(events, [])
            np.testing.assert_array_equal(h.data.qpos, before_qpos)

    def test_pause_freezes_replay_events_until_actor_clock_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, masks = self.make_replay(folder)
            h = replay.human
            replay.mask_events = [(1.0, np.column_stack(masks))]
            replay.update({}, execution_time=0.95)
            approved = h.data.qpos[replay.adr].copy()
            for wall_time in (3.0, 6.0):
                h.data.time = wall_time
                self.assertFalse(replay.update({}, execution_time=0.95, paused=True))
                replay.after_physics()
            np.testing.assert_array_equal(h.data.qpos[replay.adr], approved)
            self.assertEqual(replay.mask_index, 0)
            self.assertEqual(events, [])
            self.assertEqual(replay.contact_policy.owners, {})

            replay.update({}, execution_time=1.0)
            self.assertEqual(replay.mask_index, 1)
            self.assertTrue(replay.attached)
            self.assertEqual(replay.contact_policy.owners, {"bread_5": 0})
            h.data.time = 9.0
            replay.update({}, execution_time=1.0, paused=True)
            self.assertFalse(replay.released)
            self.assertIn("bread_5", h.attached)
            replay.update({}, execution_time=1.04)
            replay.update({}, execution_time=3.0)
            self.assertEqual([e[0] for e in events], ["scripted_human_attach", "scripted_human_release"])
            self.assertEqual(replay.contact_policy.owners, {})

    def test_checked_withdrawal_preserves_grasp_cursor_and_other_actor(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, _ = self.make_replay(folder)
            h = replay.human
            replay.update({}, execution_time=1.2)
            saved = dict(zip(replay.names, replay.current_q))
            masks, attached = replay.mask_index, h.attached["bread_5"]
            before_other = h.data.qpos[h.model.jnt_qposadr[h.model.joint("other").id]]
            withdrawn = dict(saved, right=saved["right"] - 0.2)
            replay.hold({}, pause_target=withdrawn)
            replay.after_physics()
            self.assertTrue(replay.paused)
            self.assertFalse(replay.released)
            self.assertEqual(replay.mask_index, masks)
            self.assertIs(h.attached["bread_5"], attached)
            self.assertEqual(len(events), 1)
            self.assertAlmostEqual(h.data.qpos[h.model.jnt_qposadr[h.model.joint("right").id]], withdrawn["right"])
            self.assertEqual(h.data.qpos[h.model.jnt_qposadr[h.model.joint("other").id]], before_other)
            with self.assertRaisesRegex(ValueError, "foreign joints"):
                replay.hold({}, pause_target={"other": 1.0})
            replay.hold({}, pause_target=saved)
            replay.update({}, execution_time=1.24)
            self.assertEqual(len(events), 1)
            replay.update({}, execution_time=3.0)
            self.assertEqual([e[0] for e in events], ["scripted_human_attach", "scripted_human_release"])

    def test_displaced_paused_replay_reconnects_without_consuming_events(self):
        from cooke.human.human_skills import HumanTaskExecutor
        from cooke.human.shared_plate_guard import SharedSpaceGuard, SharedSpaceYield

        with tempfile.TemporaryDirectory() as folder:
            replay, events, _ = self.make_replay(folder)
            h = replay.human
            h.blocked_reason, h.state = None, "moving"
            skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
            skills.human, skills.pnp_replay = h, replay
            replay.update({}, execution_time=1.2)
            replay.hold({})
            h.data.qpos[replay.adr[0]] += 0.35
            mujoco.mj_kinematics(h.model, h.data)
            target = skills.resume_target(1.2)
            self.assertIsNotNone(target)
            motion = SharedSpaceYield(SharedSpaceGuard(h.model, h.data, [h]))
            mask_index = replay.mask_index
            for _ in range(100):
                reasons = [None]
                targets, _ = motion.update(
                    [[replay.preview(1.2)]],
                    reasons,
                    [True],
                    resume_targets=[skills.resume_target(1.2)],
                    movable=[replay.names],
                    kinematic=[True],
                    allow_yield=False,
                )
                if 0 in targets:
                    self.assertIsNotNone(reasons[0])
                    replay.hold({}, pause_target={n: targets[0][n] for n in replay.names})
                    replay.after_physics()
                self.assertEqual(len(events), 1)
                self.assertEqual(replay.mask_index, mask_index)
                if motion.active is None:
                    break
                h.data.time += 0.1
            self.assertIsNone(motion.active)
            self.assertIsNone(skills.resume_target(1.2))
            replay.update({}, execution_time=1.24)
            replay.update({}, execution_time=3.0)
            self.assertEqual([e[0] for e in events], ["scripted_human_attach", "scripted_human_release"])

    def test_replay_cannot_attach_another_actors_owned_item(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, masks = self.make_replay(folder)
            policy = replay.contact_policy
            policy.claim(1, "bread_5")
            with self.assertRaisesRegex(RuntimeError, "held by 1"):
                replay.update({}, execution_time=1.0)
            self.assertFalse(replay.attached)
            self.assertEqual(replay.human.attached, {})
            replay.human._bind_attachment.assert_not_called()
            self.assertEqual(events, [])
            replay.restore()
            self.assertEqual(policy.owners, {"bread_5": 1})
            np.testing.assert_array_equal(replay.human.model.geom_contype, masks[0])
            np.testing.assert_array_equal(replay.human.model.geom_conaffinity, masks[1])

    def test_replay_restore_preserves_other_actor_exclusions_and_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, _, masks = self.make_replay(folder)
            h, policy = replay.human, replay.contact_policy
            replay._set_contacts(True)
            own_pairs = policy.exclusions[replay.owner].copy()
            self.assertTrue(own_pairs)
            other_owner = (1, "pnp")
            other_pair = tuple(sorted((int(h.hand_geoms["l"][0]), int(h.item_geoms["bread_5"][0]))))
            policy.set_pairs(other_owner, {other_pair})
            policy.claim(0, "bread_5")
            policy.claim(1, "other_item")
            replay.restore()
            self.assertEqual(policy.exclusions, {other_owner: {other_pair}})
            self.assertEqual(policy.owners, {"other_item": 1})
            self.assertEqual(policy._filter(h.model, h.data, *other_pair), 1)
            for pair in own_pairs:
                self.assertEqual(policy._filter(h.model, h.data, *pair), 1)
            np.testing.assert_array_equal(h.model.geom_contype, masks[0])
            np.testing.assert_array_equal(h.model.geom_conaffinity, masks[1])

    def test_expected_appliance_motion_is_not_external_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            replay, events, masks = self.make_replay(folder)
            replay.target_times = np.array([0.0, 1.0])
            replay.target_positions = np.array([replay.expected, replay.expected + [0, 0, 0.04]])
            replay.target_quaternions = np.repeat(replay.expected_quat[None, :], 2, axis=0)
            replay.human.data.time = 0.5
            replay.human.origin = lambda _: replay.expected + [0, 0, 0.02]
            replay.update({})
            self.assertEqual(events, [])
            replay.human.origin = lambda _: replay.expected + [0.03, 0, 0.02]
            with self.assertRaisesRegex(RuntimeError, "re-plan"):
                replay.update({})

    def test_missing_inputs_never_uses_old_grasp(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"GR1_PNP_INPUTS": folder}):
            with self.assertRaisesRegex(ValueError, "grasp inputs missing"):
                require_inputs("bread_5")


if __name__ == "__main__":
    unittest.main()
