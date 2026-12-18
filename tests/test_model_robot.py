"""The model-driven dual-arm robot (--robot-control model): robot/model_robot.py, model_robot_eef.py,
model_robot_exec.py, model_robot_providers.py, model_robot_video.py.

Kitchen-free: RoboDojo's rig on a plane (yawed, so the task frame is not the world frame) with a free cube and a board,
the scripted stand-in or fake providers, a synchronous worker. Covers the frame and texts, the request bodies of both
paid providers (explicit caching fields, no key in anything recorded), the cost accounting, the spend cap, the cache
guard, the execution adapter reaching targets, refusals (unreachable, collision), a guard stop mid-motion reported back,
the timing rule, the run folder and the episode rows. Needs the RoboDojo arm sources (the YAM URDF built by
scripts/tools/yam_build_assets.py); EGL for the camera case.
"""

from concurrent.futures import Future
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.robot import eef_interface as ex
from cooke.robot import kitchen_dual_arm as kda
from cooke.robot import model_robot as mr
from cooke.robot import model_robot_eef as me
from cooke.robot import model_robot_providers as mp
from cooke.robot.kitchen_robots import arm_drive, finger_drive

YAW = 0.7
BASE = (0.3, -0.2, 0.0)
KEY = "sk-or-test-key-never-recorded"


class CameraEncodingTest(unittest.TestCase):
    def test_byte_bound_preserves_dimensions_and_reuses_fixed_encoding(self):
        import io
        from PIL import Image

        image = np.random.default_rng(23).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        original = mr._jpeg(image)
        encoded = mr._jpeg(image, 65536)
        self.assertGreater(len(original), 65536)
        self.assertLessEqual(len(encoded), 65536)
        self.assertEqual(Image.open(io.BytesIO(encoded)).size, mr.IMAGE_SIZE)
        self.assertEqual(encoded, mr._jpeg(image, 65536))
        self.assertEqual(original, mr._jpeg(image, len(original)))


def _have_arms() -> bool:
    try:
        from cooke.robot.robodojo_arms import arm_sources

        for robot in ("arx5", "yam"):
            arm_sources(robot)
    except (FileNotFoundError, ImportError):
        return False
    return True


HAVE_ARMS = _have_arms()


def _have_yam() -> bool:
    try:
        from cooke.robot.robodojo_arms import arm_sources

        arm_sources("yam")
    except (FileNotFoundError, ImportError):
        return False
    return True


HAVE_YAM = _have_yam()


def _rot(yaw):
    return np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])


class Rig:
    """The rig on a plane, a free cube ("prop_tomato") in front of the left arm, a board, a control loop."""

    def __init__(self, robot="arx5", arm="real", finger="real", wall=None):
        root = ET.fromstring(
            '<mujoco><compiler angle="radian" autolimits="true"/><option timestep="0.002" integrator="implicitfast"/>'
            '<worldbody><geom name="floor" type="plane" size="0 0 .05"/></worldbody></mujoco>'
        )
        home = kda.add_dual_arm_rig(
            root, robot, BASE, YAW, arm=arm_drive(robot, arm), finger=finger_drive(robot, finger)
        )
        rot = _rot(YAW)
        self.item = np.array(BASE) + rot @ np.array([0.35, 0.25, 0.025])
        world = root.find("worldbody")
        body = ET.SubElement(world, "body", name="prop_tomato", pos=" ".join(map(str, self.item)))
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="box", size="0.022 0.022 0.025", mass="0.05", friction="1.5 0.01 0.001")
        board = np.array(BASE) + rot @ np.array([0.30, -0.10, 0.005])
        body = ET.SubElement(world, "body", name="prop_cutting_board", pos=" ".join(map(str, board)))
        ET.SubElement(body, "geom", type="box", size="0.1 0.08 0.005")
        body = ET.SubElement(world, "body", name="obstacle", mocap="true", pos="5 5 0.5")
        ET.SubElement(body, "geom", type="box", size="0.04 0.04 0.04")
        if wall is not None:
            ET.SubElement(world, "geom", name="wall", type="box", size="0.01 0.15 0.15",
                          pos=" ".join(map(str, np.array(BASE) + rot @ np.asarray(wall))))  # fmt: skip
        self.model = model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = data = mujoco.MjData(model)
        for name, value in home.items():
            data.qpos[model.joint(name).qposadr[0]] = value
        self.actuators = {}
        for a in range(model.nu):
            joint = int(model.actuator_trnid[a, 0])
            data.ctrl[a] = data.qpos[model.jnt_qposadr[joint]]
            self.actuators[model.joint(joint).name] = a
        mujoco.mj_forward(model, data)
        self.controller = SimpleNamespace(mj_model=model, mj_data=data, episodes=None, pouring=None, fixtures=None)
        self.targets = {}

    def step(self, control, seconds=0.01):
        for _ in range(int(round(seconds / 0.01))):
            control.update(self.targets)
            for name, value in self.targets.items():
                if name in self.actuators:
                    self.data.ctrl[self.actuators[name]] = value
            for _ in range(5):
                mujoco.mj_step(self.model, self.data)

    def run(self, control, until, limit=60.0):
        while self.data.time < limit and not until():
            self.step(control)


class SyncWorker:
    """Runs each job at once (deterministic tests)."""

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001
            future.set_exception(exc)
        return future


class FakeCameras:
    names = me.CAMERAS

    def snapshot(self):
        return {}

    def render(self, row):
        return {name: np.full((480, 640, 3), 90, np.uint8) for name in self.names}

    def close(self):
        pass


class Replies:
    """A provider that answers from a list (args, meta) or raises the queued exception."""

    def __init__(self, replies, name="fake"):
        self.replies, self.prompts = list(replies), []
        self.metadata = dict(provider=name)

    def decide(self, instructions, prompt, jpegs, schema):
        self.prompts.append((prompt, len(jpegs)))
        reply = self.replies.pop(0) if self.replies else self.give_up()
        if isinstance(reply, BaseException):
            raise reply
        return reply

    @staticmethod
    def give_up():
        return dict(tool="give_up", move_eef=None, give_up=dict(reason="done", hindsight="")), {}

    def spend_summary(self):
        return {}


def move(**named):
    targets = {label: None for label in ex.labels()}
    targets.update(named)
    return dict(tool="move_eef", move_eef=dict(targets=targets, note="test"), give_up=None)


def control_for(rig, provider_name="scripted", provider=None, folder=None, **kw):
    kw.setdefault("timing", ("free", None))
    kw.setdefault("cameras", FakeCameras())
    return mr.ModelRobotControl(
        rig.controller,
        kw.pop("robot", "arx5"),
        provider_name,
        root=Path(folder),
        scenario="plane",
        kitchen_layout="layout000.hri.json",
        provider=provider,
        worker=SyncWorker(),
        **kw,
    )


def owned_control(case, rig, *args, **settings):
    """Keep test logs available until assertions finish, then close the control before removing its directory."""
    workspace = tempfile.TemporaryDirectory()
    case.addCleanup(workspace.cleanup)
    control = control_for(rig, *args, folder=workspace.name, **settings)
    case.addCleanup(control.close)
    return control


@unittest.skipUnless(HAVE_ARMS, "RoboDojo arm sources missing")
class FrameAndTextsTest(unittest.TestCase):
    def test_start_pose_reads_robodojo_numbers(self):
        for robot in ("arx5", "yam"):
            rig = Rig(robot)
            frame = me.TaskFrame.from_data(rig.model, rig.data)
            mounts = me.mount_poses(frame, rig.model, rig.data, robot)
            np.testing.assert_allclose(mounts["left"][:3], [-0.3, -0.45, 0.765], atol=1e-6)
            np.testing.assert_allclose(mounts["right"][:3], [0.3, -0.45, 0.765], atol=1e-6)
            site = rig.model.site(f"{robot}_left_tcp").id
            values = me.values_from_tcp(frame, robot, rig.data.site_xpos[site], rig.data.site_xmat[site].reshape(3, 3))
            self.assertAlmostEqual(values["pitch_deg"], 90.0, places=2)
            self.assertAlmostEqual(abs(values["roll_deg"]) + abs(values["yaw_deg"]), 0.0, places=2)
            self.assertLess(values["y"], -0.15)
            if robot == "arx5":
                self.assertAlmostEqual(values["z"], 0.9215, places=3)
                self.assertAlmostEqual(values["y"], -0.2073, places=3)
            pos, rot = me.tcp_from_values(frame, robot, values)
            np.testing.assert_allclose(pos, rig.data.site_xpos[site], atol=1e-9)
            np.testing.assert_allclose(rot, rig.data.site_xmat[site].reshape(3, 3), atol=1e-9)

    def test_command_bounds(self):
        rig = Rig("yam")
        frame = me.TaskFrame.from_data(rig.model, rig.data)
        mounts = me.mount_poses(frame, rig.model, rig.data, "yam")
        self.assertIn(me.YAM_DEVIATION, me.deviations("yam", False))
        limits = me.bounds(mounts)
        self.assertEqual(limits["left_z"][0], round(0.765 - ex.MIN_GRASP_BELOW_TABLE_M, 3))

    def test_gripper_units(self):
        from cooke.robot.kitchen_robots import robot_spec

        for robot in ("arx5", "yam"):
            arm = robot_spec(robot).arms[0]
            self.assertAlmostEqual(me.gripper_value(arm, arm.gripper_open), 1.0)
            self.assertAlmostEqual(me.gripper_value(arm, arm.gripper_closed), 0.0)
            self.assertAlmostEqual(me.gripper_metres(arm, 0.5), (arm.gripper_open + arm.gripper_closed) / 2)

    def test_due(self):
        done = Future()
        done.set_result(None)
        pending = dict(thread=mr._Job(done), t_issue=1.0, wall_issue=time.time() - 5.0, latency=2.0)
        self.assertTrue(mr.due(pending, 1.0, ("free", None)))
        self.assertFalse(mr.due(pending, 2.9, ("charged", None)))
        self.assertTrue(mr.due(pending, 3.0, ("charged", None)))
        self.assertFalse(mr.due(pending, 1.4, ("fixed", 0.5)))
        self.assertTrue(mr.due(pending, 1.5, ("fixed", 0.5)))
        running = dict(pending, thread=mr._Job(Future()), wall_issue=time.time() - 1.0)
        self.assertFalse(mr.due(running, 1.5, ("charged", None)))


@unittest.skipUnless(HAVE_ARMS, "RoboDojo arm sources missing")
class ExecutionTest(unittest.TestCase):
    def test_reach_targets_both_robots_and_presets(self):
        for robot, preset in (("arx5", "real"), ("yam", "real"), ("arx5", "isaac")):
            with self.subTest(robot=robot, preset=preset), tempfile.TemporaryDirectory() as folder:
                rig = Rig(robot, arm=preset, finger=preset)
                values = dict(x=-0.25, y=-0.10, z=0.90, pitch_deg=0.0, roll_deg=0.0, yaw_deg=30.0)
                right = dict(right_x=0.25, right_y=-0.10, right_z=0.88, right_pitch_deg=0.0, right_roll_deg=0.0)
                replies = [(move(**{f"left_{k}": v for k, v in values.items()}, **right), {})]
                control = control_for(rig, provider=Replies(replies), folder=folder, robot=robot)
                rig.run(control, lambda: control.finished)
                run = control.run
                self.assertEqual(run.history[0]["result"][:8], "Accepted", run.history)
                frame = control.frame
                for side, want in (("left", values), ("right", None)):
                    pos, rot = control.executor.measured_tcp(side)
                    got = me.values_from_tcp(frame, robot, pos, rot)
                    if want is not None:
                        off = np.linalg.norm([got[a] - want[a] for a in "xyz"])
                        self.assertLess(off, 0.012, (robot, preset, got))
                        self.assertLess(abs(got["yaw_deg"] - 30.0), 3.0)
                    else:
                        off = np.linalg.norm([got["x"] - 0.25, got["y"] + 0.10, got["z"] - 0.88])
                        self.assertLess(off, 0.012, (robot, preset, got))
                second = run.decisions[1]["input"]["observation"]
                self.assertIn("Arrival check for the previous move_eef target: left", second)
                self.assertIn("right", second.split("Arrival check")[1])

    def test_unreachable_and_collision_are_refused_before_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5", wall=(0.36, 0.30, 0.15))
            far = move(left_x=-0.3, left_y=0.35, left_z=1.3)
            through = move(left_x=-0.3, left_y=-0.05, left_z=0.92, left_pitch_deg=90.0)
            control = control_for(rig, provider=Replies([(far, {}), (through, {})]), folder=folder)
            q0 = rig.data.qpos.copy()
            rig.run(control, lambda: control.finished)
            results = [h["result"] for h in control.run.history]
            self.assertIn("left arm motion not started: IK search found no solution", results[0])
            self.assertIn("best candidate error: position", results[0])
            self.assertIn("collision predicted on the tested path (an external object or fixture", results[1])
            self.assertNotIn("world (wall)", results[1])
            self.assertNotIn("arx5_left_", results[1])
            self.assertTrue(all(d["input"].get("reask") for d in control.run.decisions[1:3]))
            arm = control.executor.tracker.arms[0]
            np.testing.assert_allclose(rig.data.qpos[arm.qadr], q0[arm.qadr], atol=2e-3)

    def test_guard_stop_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            reply = move(left_x=-0.30, left_y=0.05, left_z=0.92)
            control = control_for(rig, provider=Replies([(reply, {})]), folder=folder)
            rig.step(control, 0.02)
            self.assertTrue(control.executor.busy)
            obstacle = rig.model.body_mocapid[rig.model.body("obstacle").id]
            pos, _ = control.executor.measured_tcp("left")
            rig.data.mocap_pos[obstacle] = pos + control.frame.R.T @ np.array([0.0, 0.12, 0.0])
            mujoco.mj_forward(rig.model, rig.data)
            rig.run(control, lambda: control.finished, limit=20)
            outcome = [r for r in map(json.loads, (control.run.log_dir / "trace.jsonl").read_text().splitlines())
                       if r["kind"] == "execution"]  # fmt: skip
            self.assertEqual(outcome[0]["outcome"]["left"][0], "blocked", outcome)
            self.assertIn("obstacle", outcome[0]["outcome"]["left"][1])
            second = control.run.decisions[1]["input"]["observation"]
            self.assertIn("Execution: the left arm was stopped by contact on the way", second)


@unittest.skipUnless(HAVE_ARMS, "RoboDojo arm sources missing")
class LoopTest(unittest.TestCase):
    def test_scripted_standin_carries_the_cube_and_writes_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            control = control_for(rig, folder=folder)
            lifted = []
            cube = rig.model.body("prop_tomato").id

            def watch():
                lifted.append(float(rig.data.xpos[cube][2]))
                return control.finished

            rig.run(control, watch)
            run_dir = control.run.dir
            summary = control.finish(True, "test")
            self.assertTrue(summary["gave_up"])
            self.assertGreater(max(lifted) - rig.item[2], 0.08)
            moved = np.linalg.norm(rig.data.xpos[cube][:2] - rig.item[:2])
            self.assertGreater(moved, 0.1)
            log = run_dir / "model_policy" / "layout_0"
            for name in ("trace.jsonl", "prompts.jsonl", "summary.json", "instructions.txt", "tool_schema.json"):
                self.assertTrue((log / name).is_file(), name)
            self.assertTrue((log / "frames" / "000_cam_head.jpg").is_file())
            episode = json.loads((run_dir / "layout_0_episode.json").read_text())
            self.assertEqual(episode["timing"], ["free", None])
            np.testing.assert_allclose(episode["mounts"]["left"][:3], [-0.3, -0.45, 0.765], atol=1e-9)
            prompts = [json.loads(line) for line in (log / "prompts.jsonl").read_text().splitlines()]
            self.assertEqual(prompts[0]["breakpoints"], [1])
            self.assertEqual(prompts[1]["breakpoints"], [1, prompts[1]["blocks"] - 1])
            self.assertNotIn("Env steps remaining", json.dumps(prompts))
            saved = json.loads((log / "summary.json").read_text())
            self.assertEqual(saved["success"], True)
            self.assertEqual(saved["decisions"], summary["decisions"])
            usage = saved["agent_usage"]
            self.assertEqual(usage["cost_usd"], {"total": 0.0, "robot": 0.0})
            self.assertEqual(usage["robot"], {"model": "scripted-standin", "decisions": summary["decisions"]})
            self.assertEqual(set(usage["time_s"]), {"sim", "wall", "frozen", "frozen_share"})
            self.assertNotIn("notes", usage)

    def test_record_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("yam")
            reply = move(right_x=0.25, right_y=-0.10, right_z=0.90, right_gripper=0.0)
            control = control_for(rig, provider=Replies([(reply, {})]), folder=folder, robot="yam")
            rows = control.record()
            self.assertEqual(rows["robot_model_decisions"], -1)
            rig.step(control, 0.05)
            rows = control.record()
            self.assertEqual(rows["robot_model_active"].tolist(), [False, True])
            self.assertEqual(rows["robot_tcp_target"].shape, (2, 7))
            self.assertTrue(
                np.isnan(rows["robot_tcp_target"][0]).all() and np.isfinite(rows["robot_tcp_target"][1]).all()
            )
            self.assertFalse(rows["robot_model_thinking"])
            rig.run(control, lambda: control.finished, limit=10)
            rows = control.record()
            self.assertEqual(rows["robot_model_gripper"][1], 0.0)
            self.assertTrue(np.isnan(rows["robot_model_gripper"][0]))

    def test_runs_follow_the_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            timeline = SimpleNamespace(current={"human": "wait"}, label_source={"human": "state_engine"},
                                       annotation_ids=("PlaceBreadOnPlate", "CutTomato"), task_goal="the goal")  # fmt: skip
            rig.controller.episodes = SimpleNamespace(recording=False, timeline=timeline)
            control = control_for(rig, provider=Replies([]), folder=folder)
            rig.step(control, 0.05)
            self.assertIsNone(control.run)
            rig.controller.episodes.recording = True
            rig.step(control, 0.05)
            self.assertIsNotNone(control.run)
            self.assertTrue(control.finished)
            for task in ("PlaceBreadOnPlate", "wait", "CutTomato"):
                timeline.current["human"] = task
                rig.step(control, 0.02)
            first = control.run.dir
            rig.controller.episodes.recording = False
            rig.step(control, 0.02)
            self.assertIsNone(control.run)
            saved = json.loads((first / "model_policy/layout_0/summary.json").read_text())
            self.assertEqual(saved["goal"], "the goal")
            usage = saved["agent_usage"]
            self.assertEqual(usage["human"]["decisions"], 2)
            self.assertEqual(usage["cost_usd"]["human"], 0.0)


@unittest.skipUnless(HAVE_ARMS, "RoboDojo arm sources missing")
class BudgetTest(unittest.TestCase):
    def test_spend_cap_ends_the_run(self):
        from cooke.agents.openrouter_provider import SpendCapReached

        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            provider = Replies([SpendCapReached("OpenRouter spend cap reached: 0.50 of 0.50 USD; no request sent")])
            control = control_for(rig, "astra", provider=provider, folder=folder)
            rig.step(control, 0.05)
            self.assertTrue(control.finished)
            self.assertEqual(control.run.stopped, "spend_cap")
            self.assertEqual(control.summary()["stopped_by_harness"], "spend_cap")

    def test_cache_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            meta = lambda cached: dict(cost_usd=0.05, tokens=dict(input=10000, cached_input=cached, cache_write=0,  # noqa
                                                                  output=200, reasoning=50, cost_usd=0.05))  # fmt: skip
            replies = [(move(left_z=0.92 - 0.01 * k), meta(9000)) for k in range(4)] + [(move(left_z=0.86), meta(1000))]
            control = control_for(rig, "astra", provider=Replies(replies), folder=folder)
            rig.run(control, lambda: control.finished, limit=30)
            self.assertEqual(control.run.stopped, "cache_guard")
            self.assertEqual(control.run.calls, mp.CACHE_GUARD_CALLS)
            summary = control.summary()
            self.assertEqual(summary["tokens"]["input"], 50000)
            self.assertEqual(summary["tokens"]["cached_input"], 37000)
            self.assertAlmostEqual(summary["cost"]["usd"], 0.25)
            self.assertAlmostEqual(summary["cached_share"], 0.74)
            usage = summary["agent_usage"]
            self.assertEqual((usage["robot"]["decisions"], usage["robot"]["cache_hit"]), (5, 0.74))
            self.assertAlmostEqual(usage["cost_usd"]["total"], 0.25)
            self.assertNotIn("notes", usage)
            self.assertEqual(set(usage["robot"]["latency_s"]), {"mean", "p95"})

    def test_call_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            replies = [(move(left_z=0.92 - 0.01 * k), {}) for k in range(5)]
            control = control_for(rig, provider=Replies(replies), folder=folder, max_calls=2)
            rig.run(control, lambda: control.finished, limit=30)
            self.assertEqual(control.run.calls, 2)
            self.assertEqual(control.run.stopped, "call_cap")
            self.assertIn("170 LLM calls", control.instructions)

    def test_error_streak_ends_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = Rig("arx5")
            control = control_for(rig, provider=Replies([RuntimeError("HTTP 503")] * 5), folder=folder)
            rig.run(control, lambda: control.finished, limit=30)
            self.assertEqual(control.run.stopped, "errors")
            self.assertEqual(len(control.run.decisions), 3)
            self.assertEqual(control.run.calls, 0)


class ResponseContractTest(unittest.TestCase):
    def control(self, action, metadata=None):
        control = object.__new__(mr.ModelRobotControl)
        control.run = SimpleNamespace(
            pending=dict(generation=1, result=(action, metadata or {}), t_issue=2, latency=0.1, observed=None),
            generation=1,
            t0=0,
            decisions=[],
            trace=None,
            write=mock.Mock(),
            calls=0,
            error_streak=0,
            stopped=None,
            conversation=SimpleNamespace(answer=mock.Mock()),
        )
        control.timing, control.on_applied = ("free", None), None
        control.provider_name, control.replan_s = "astra", 2
        control.executor = SimpleNamespace(busy=True, resync=mock.Mock())
        control._speak, control._result = mock.Mock(return_value=True), mock.Mock()
        control._set_status = mock.Mock()
        return control

    def test_speech_does_not_cancel_an_accepted_motion(self):
        control = self.control(move())
        control._collect(3)
        control.executor.resync.assert_not_called()
        self.assertIn("Current motion continues", control.run.conversation.answer.call_args.args[1])

    def test_transport_failure_is_terminal_before_policy_error_limit(self):
        control = self.control(None, dict(error="transport exhausted", failure_kind="infrastructure"))
        control._collect(3)
        self.assertEqual(control.run.stopped, "provider_error")
        self.assertEqual(control.run.calls, 0)

    def test_malformed_actions_have_a_separate_terminal_reason(self):
        control = self.control(None, dict(error="invalid JSON", failure_kind="policy_output"))
        for i in range(mr.MAX_ERROR_STREAK):
            control.run.pending = dict(
                generation=1,
                result=(None, dict(error="invalid JSON", failure_kind="policy_output")),
                t_issue=2 + i,
                latency=0.1,
                observed=None,
            )
            control._collect(3 + i)
        self.assertEqual(control.run.stopped, "policy_output_error")


def guard_meta(cached, inp=10000):
    return dict(cost_usd=0.05, tokens=dict(input=inp, cached_input=cached, cache_write=0, output=200, reasoning=50,
                                           cost_usd=0.05))  # fmt: skip


class GuardReplies(Replies):
    """Replies whose ``wait_before`` calls (1-based) come as if long after the previous answer (the run's last answer
    moved back in wall time), for the cache guard's gap rule."""

    def __init__(self, replies, wait_before=(), gap_s=300.0):
        super().__init__(replies)
        self.control, self.wait_before, self.gap_s, self.k = None, set(wait_before), gap_s, 0

    def decide(self, instructions, prompt, jpegs, schema):
        self.k += 1
        if self.k in self.wait_before and self.control.run.last_answer_wall is not None:
            self.control.run.last_answer_wall -= self.gap_s
        return super().decide(instructions, prompt, jpegs, schema)


@unittest.skipUnless(HAVE_YAM, "RoboDojo YAM sources missing")
class CacheGuardTest(unittest.TestCase):
    """The opt-in cache guard (``cache_guard=True``, the Kitchen Cleanup runner) on every paid provider:
    OpenAI models stop on one low call from call 5, Gemini on three in a row; a call asked long after the previous
    answer is not judged."""

    def guarded(self, provider_name, shares, inp=30000, history=None, reply=None, enabled=True, **kw):
        rig = Rig("yam")
        replies = [(reply or move(left_z=0.9), guard_meta(int(inp * s), inp)) for s in shares]
        provider = GuardReplies(replies, **kw)
        control = owned_control(self, rig, provider_name, provider=provider, robot="yam", history=history,
                              cache_guard=True, cache_guard_enabled=enabled)  # fmt: skip
        provider.control = control
        rig.run(control, lambda: control.finished or not provider.replies, limit=60)
        rig.step(control, 0.05)
        return control, control.summary()

    def test_openai_models_stop_on_one_low_call(self):
        for name in ("astra", "sol-openrouter"):
            control, summary = self.guarded(name, [0.9, 0.9, 0.9, 0.9, 0.1, 0.9])
            self.assertEqual((control.run.stopped, control.run.calls), ("cache_guard", 5), name)
            self.assertTrue(summary["cache_guard"]["stopped"])
            self.assertEqual(summary["cache_guard"]["low_calls_to_stop"], 1)

    def test_gemini_needs_three_low_calls_in_a_row(self):
        control, summary = self.guarded("gemini-openrouter", [0.9, 0.9, 0.9, 0.9, 0.1, 0.9, 0.0, 0.06, 0.9, 0.2, 0.1,
                                                              0.0, 0.9])  # fmt: skip
        self.assertEqual((control.run.stopped, control.run.calls), ("cache_guard", 12))
        shares = [c["share"] for c in summary["cache_guard"]["checks"]]
        self.assertEqual(shares, [0.1, 0.9, 0.0, 0.06, 0.9, 0.2, 0.1, 0.0])
        self.assertIn("3 low calls in a row", control.run.history[-1]["result"])

    def test_the_calls_after_a_window_move_are_not_judged(self):
        shares = [0.9] * 8 + [0.0, 0.07, 0.0] + [0.9] * 2 + [0.0, 0.0, 0.9]
        control, summary = self.guarded("gemini-openrouter", shares, history=(4, 5), reply=move())
        self.assertIsNone(control.run.stopped)
        skipped = [c["call"] for c in summary["cache_guard"]["checks"] if "window moved" in c.get("skipped", "")]
        self.assertEqual(skipped, [9, 10, 11, 14, 15, 16])
        self.assertEqual(summary["cache_guard"]["skip_after_window_move"], mp.CACHE_GUARD_AFTER_MOVE)
        control, summary = self.guarded("gemini-openrouter", shares)
        self.assertEqual((control.run.stopped, control.run.calls), ("cache_guard", 11))

    def test_a_short_gemini_call_is_not_judged(self):
        control, summary = self.guarded("gemini-openrouter", [0.0] * 8, inp=12000)
        self.assertIsNone(control.run.stopped)
        self.assertEqual(summary["cache_guard"]["checks"], [])

    def test_a_late_call_is_not_judged(self):
        control, summary = self.guarded("astra", [0.9, 0.9, 0.9, 0.9, 0.1, 0.9], wait_before={5})
        self.assertIsNone(control.run.stopped)
        self.assertIn("skipped", summary["cache_guard"]["checks"][0])
        control, summary = self.guarded("gemini-openrouter", [0.9] * 4 + [0.0] * 3, enabled=False)
        self.assertIsNone(control.run.stopped)
        self.assertFalse(summary["cache_guard"]["enabled"])

    def test_scripted_has_no_cache_guard(self):
        control, summary = self.guarded("scripted", [0.9] * 4 + [0.0] * 3)
        self.assertIsNone(control.run.stopped)
        self.assertNotIn("cache_guard", summary)


class CacheGuardGapTest(unittest.TestCase):
    def test_the_gap_runs_from_the_answers_arrival(self):
        """Charged timing applies an answer only once the sim has caught up with its latency (minutes of wall time on
        a slow scene): the gap after which a call is not judged runs from when the previous answer came."""
        control = object.__new__(mr.ModelRobotControl)
        control.provider_name, control.provider = "gemini-openrouter", SimpleNamespace(cache_mode="implicit")
        control.cache_guard_enabled = True
        control._result = mock.Mock()
        run = SimpleNamespace(last_answer_wall=None, window_hidden=0, window_moved_at=None, calls=10, cache_checks=[],
                              cache_low=0, stopped=None)  # fmt: skip
        used = dict(input=30000, cached_input=3000)
        self.assertFalse(control._cache_guard(0.0, run, dict(wall_issue=1000.0, wall_answer=1010.0), used))
        self.assertEqual((run.last_answer_wall, run.cache_low), (1010.0, 1))
        control._cache_guard(0.0, run, dict(wall_issue=1300.0, wall_answer=1312.0), used)
        self.assertEqual(run.cache_checks[-1]["gap_s"], 290.0)
        self.assertIn("skipped", run.cache_checks[-1])
        self.assertEqual(run.cache_low, 1)
        control._cache_guard(0.0, run, dict(wall_issue=1320.0), used)
        self.assertEqual((run.cache_checks[-1]["gap_s"], run.cache_low), (8.0, 2))


@unittest.skipUnless(HAVE_YAM, "RoboDojo YAM sources missing")
class TurnInstructionAndCapTest(unittest.TestCase):
    def test_turn_instruction_replaces_the_goal_in_each_observation(self):
        rig = Rig("yam")
        provider = Replies([(move(left_z=0.9), {}), (move(left_z=0.9), {})])
        control = owned_control(self, rig, provider=provider, robot="yam",
                              goal="the long household recipe", turn_instruction="Follow the goal above.")
        rig.run(control, lambda: control.finished, limit=30)
        first = provider.prompts[0][0]
        self.assertEqual(first.blocks[0], "Goal: the long household recipe")
        self.assertIn("Instruction: Follow the goal above.", first.blocks[1])
        self.assertNotIn("the long household recipe", "\n".join(first.blocks[1:]))
        episode = json.loads((control.run.dir / "layout_0_episode.json").read_text())
        self.assertEqual(episode["turn_instruction"], "Follow the goal above.")
        rig = Rig("yam")
        provider = Replies([(move(left_z=0.9), {})])
        control = owned_control(self, rig, provider=provider, robot="yam", goal="the goal")
        rig.run(control, lambda: control.finished, limit=30)
        self.assertIn("Instruction: the goal", provider.prompts[0][0].blocks[1])

    def test_cap_print_and_cost_unknown(self):
        import contextlib
        import io

        from cooke.agents.openrouter_provider import CostUnknown

        for name, shown in (("gemini-openrouter", True), ("sol-openrouter", True), ("scripted", False)):
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                owned_control(self, Rig("yam"), name, provider=Replies([]), robot="yam", max_cost_usd=10.0)
            self.assertEqual("spend cap $10" in text.getvalue(), shown, name)
        rig = Rig("yam")
        provider = Replies([CostUnknown("OpenRouter returned no cost for a call; the run stops (cost_unknown)")])
        control = owned_control(self, rig, "gemini-openrouter", provider=provider, robot="yam")
        rig.step(control, 0.05)
        self.assertEqual(control.run.stopped, "cost_unknown")
        self.assertTrue(control.finished)


class GeminiCacheModeTest(unittest.TestCase):
    def setUp(self):
        from cooke.agents import openrouter_provider as orp

        patcher = mock.patch.object(orp, "call_with_retry", lambda once: once())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def reply(self):
        args = json.dumps(Replies.give_up()[0])
        return {"id": "g", "model": "google/gemini-4-argon",
                "choices": [{"finish_reason": "tool_calls",
                             "message": {"tool_calls": [{"function": {"name": "act", "arguments": args}}]}}],
                "usage": {"prompt_tokens": 9000, "prompt_tokens_details": {"cached_tokens": 6000},
                          "completion_tokens": 200, "cost": 0.02}}  # fmt: skip

    def test_implicit_and_explicit_fixed_requests(self):
        from cooke.agents.openrouter_provider import CachedPrompt

        conversation = ex.Conversation("the recipe")
        conversation.observe("state 1", 0, {c: b"\xff\xd8jpeg" for c in me.CAMERAS})
        conversation.answer({"tool": "move_eef"}, "Accepted.")
        conversation.observe("state 2", 5, {c: b"\xff\xd8jpeg" for c in me.CAMERAS})
        blocks, index, jpegs = conversation.render()
        schema = ex.act_schema(ex.bounds({"left": (-0.3, -0.45, 0.765), "right": (0.3, -0.45, 0.765)}, 0.765))
        bodies = {}
        for mode in ("implicit", "explicit-fixed"):
            server = FakeServer([(200, self.reply())])
            self.addCleanup(server.close)
            provider = mp.make_provider("gemini-openrouter", Path(self.tmp.name) / mode, max_cost_usd=0.5,
                                        cache_mode=mode, key=KEY, base_url=server.url)  # fmt: skip
            self.assertEqual(provider.metadata["cache_mode"], mode)
            args, meta = provider.decide("system", CachedPrompt(blocks, index, [len(blocks) - 1]), jpegs, schema)
            self.assertEqual(args, Replies.give_up()[0])
            self.assertEqual(meta["tokens"]["cached_input"], 6000)
            bodies[mode] = server.seen[0]["body"]
        for mode, body in bodies.items():
            self.assertNotIn("prompt_cache_breakpoint", json.dumps(body), mode)
            self.assertNotIn("prompt_cache_options", body, mode)
            self.assertEqual(body["usage"], {"include": True})
        implicit = bodies["implicit"]["messages"][1]["content"]
        images = ["image_url"] * len(jpegs)
        self.assertEqual([p["type"] for p in implicit], ["text"] + images)
        self.assertEqual(implicit[0]["text"], str(CachedPrompt(blocks, index, [])))
        fixed = bodies["explicit-fixed"]["messages"][1]["content"]
        self.assertEqual([p["type"] for p in fixed], ["text", "text"] + images)
        self.assertEqual(fixed[0], {"type": "text", "text": "Goal: the recipe", "cache_control": {"type": "ephemeral"}})
        self.assertEqual(fixed[0]["text"] + "\n" + fixed[1]["text"], implicit[0]["text"])
        with self.assertRaises(ValueError):
            mp.make_provider("astra", Path(self.tmp.name), cache_mode="explicit-fixed", key=KEY, base_url=server.url)


class FakeServer:
    """OpenRouter on localhost: answers each POST with the next reply and records the bodies."""

    def __init__(self, replies):
        import http.server
        import threading

        self.replies, self.seen = list(replies), []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append(dict(headers=dict(self.headers), body=body))
                status, reply = outer.replies.pop(0)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/api/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def completed(args, cost=0.05, cached=3000, write=500):
    return {
        "id": "gen-1",
        "model": "openai/gpt-6-astra",
        "status": "completed",
        "output": [{"type": "function_call", "name": "act", "namespace": "embodied", "arguments": json.dumps(args)}],
        "usage": {
            "input_tokens": 5000,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": write},
            "output_tokens": 300,
            "output_tokens_details": {"reasoning_tokens": 120},
            "cost": cost,
        },
    }


class AstraProviderTest(unittest.TestCase):
    def setUp(self):
        from cooke.agents import openrouter_provider as orp

        patcher = mock.patch.object(orp, "call_with_retry", lambda once: once())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_request_caching_fields_cost_and_cap(self):
        from cooke.agents.openrouter_provider import CachedPrompt, SpendCapReached

        give_up = Replies.give_up()[0]
        server = FakeServer([(200, completed(give_up, cost=0.3)), (200, completed(give_up, cost=0.3))])
        self.addCleanup(server.close)
        folder = Path(self.tmp.name)
        provider = mp.AstraProvider(folder / "inputs", max_cost_usd=0.5, key=KEY, base_url=server.url,
                                    history=mp.WINDOW_HISTORY)
        provider.requests_dir = folder / "requests"
        conversation = ex.Conversation("goal")
        conversation.observe("state 1", 0, {c: b"\xff\xd8jpeg" for c in me.CAMERAS})
        blocks, index, jpegs = conversation.render()
        schema = ex.act_schema(ex.bounds({"left": (-0.3, -0.45, 0.765), "right": (0.3, -0.45, 0.765)}, 0.765))
        args, meta = provider.decide("system", CachedPrompt(blocks, index, [1]), jpegs, schema)
        self.assertEqual(args, give_up)
        body = server.seen[0]["body"]
        self.assertEqual(server.seen[0]["headers"]["Authorization"], f"Bearer {KEY}")
        self.assertEqual(body["model"], "openai/gpt-6-astra")
        self.assertEqual(body["reasoning"], {"effort": "medium"})
        self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})
        self.assertEqual(body["prompt_cache_key"], body["session_id"])
        self.assertEqual(body["tools"][0]["name"], "embodied")
        self.assertEqual(body["tools"][0]["tools"][0]["description"], ex.ACT_DESCRIPTION)
        content = body["input"][0]["content"]
        self.assertEqual([p["type"] for p in content], ["input_text"] * 3 + ["input_image"] * 3)
        self.assertEqual([k for k, p in enumerate(content) if "prompt_cache_breakpoint" in p], [1])
        self.assertEqual(content[2]["text"], index)
        self.assertEqual(meta["tokens"], dict(input=5000, cached_input=3000, cache_write=500, output=300,
                                              reasoning=120, cost_usd=0.3))  # fmt: skip
        self.assertEqual(sorted(p.name for p in (folder / "inputs").iterdir())[0], "astra_input_00001.jpg")
        recorded = (folder / "requests" / "first_request.json").read_text()
        self.assertNotIn(KEY, recorded)
        self.assertNotIn("base64,", recorded)
        provider.decide("system", CachedPrompt(blocks, index, [1]), jpegs, schema)
        with self.assertRaises(SpendCapReached):
            provider.decide("system", CachedPrompt(blocks, index, [1]), jpegs, schema)
        self.assertEqual(len(server.seen), 2)
        self.assertAlmostEqual(provider.spend_summary()["cost_usd"], 0.6)
        for text in (json.dumps(provider.metadata), json.dumps(meta), json.dumps(provider.spend_summary())):
            self.assertNotIn(KEY, text)


class LaunchOptionsTest(unittest.TestCase):
    def test_model_robot_options(self):
        mr.model_robot_options("arx5", "model", provider="scripted", timing="free")
        mr.model_robot_options("panda", "hold", provider="nope", timing="nope")
        with self.assertRaises(ValueError):
            mr.model_robot_options("panda", "model", provider="scripted", timing="free")
        with self.assertRaises(ValueError):
            mr.model_robot_options("yam", "model", provider="scripted", timing="fixed")
        with self.assertRaises(ValueError):
            mr.model_robot_options("yam", "model", provider="gpt", timing="free")


if __name__ == "__main__":
    unittest.main()
