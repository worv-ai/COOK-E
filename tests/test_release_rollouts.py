"""Regression checks for recording, cancellation, configuration and fresh submission hosts."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest
import yaml

from cooke.evaluation.hrc_metrics import __main__ as metrics
from cooke.human.gr1_inside_grasp.trace import load_state
from cooke.robot import model_robot_vla as vla
from cooke.robot.vla_robot_seat import cleanup_fact_words
from cooke.runtime.replay_source import Source
from cooke.runtime.run_spec import load_experiment, write_evaluation
from cooke.submission import evaluate, robot_spec
from scripts.run.canape.collab_partner import CollabPartner
from scripts.run.cleanup import benchmark as cleanup
from scripts.run.fruit_skewer import benchmark as fruit
from scripts.tools.validate_docs import validate_docs
from scripts.tools.validate_portability import scan_personal_paths

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("planner", ["planner", "astra"])
def test_planner_answers_replay_at_original_issues(tmp_path, planner):
    from cooke.robot.vla_robot_seat import SeatBrainPlanner
    from cooke.robot import eef_interface

    folder = tmp_path / "recorded/model_policy/layout_0"
    folder.mkdir(parents=True)
    control = object.__new__(vla.VlaAgentControl)
    control.timing, control.talk, control.hold_s = ("charged", None), False, 1.0
    control.provider_name, control.on_applied, control._result = planner, None, Mock()
    control.vla = SimpleNamespace(instruction="", calls=0)
    run = control.run = SimpleNamespace(t0=0, generation=1, decisions=[], calls=0, log_dir=folder,
                                        conversation=eef_interface.Conversation("test"), history=[])
    control.data = SimpleNamespace(time=0)
    if planner == "planner":
        provider = SeatBrainPlanner(standin=True, steps=["pick up a cracker"])
        provider.bind(control)
        provider.attach(SimpleNamespace(summary=lambda: {"task": "canape"}))
        provider.tool_description = vla.INSTRUCT_DESCRIPTION
    replay = Source(tmp_path / "recorded", tmp_path / "replay")
    with (folder / "trace.jsonl").open("w") as trace:
        run.trace = trace
        run.write = lambda handle, row: handle.write(json.dumps(row) + "\n")
        for issue in (0, 2):
            run.conversation.observe(eef_interface.Observation("Instruction: test", "", ""), issue, {})
            result = (dict(tool="instruct_vla", instruct_vla=dict(text="pick up a cracker", duration_s=2)), {})
            if planner == "planner":
                result = provider.decide("robot", None, [], vla.instruct_schema())
            run.pending = dict(t_issue=issue, issue=issue, latency=0.123456789, wall_issue=123.0,
                               generation=1, result=result, observed="test")
            control._collect(issue + 0.2)
    for issue in (0, 2):
        (args, meta), latency = replay.decision(folder, issue)
        assert args == run.decisions[issue // 2]["args"]
        assert latency == 0.123456789
    assert replay.decision(folder, 1)[0][0] is None


def test_expired_slice_waits_for_health_before_buying_another_plan():
    control = object.__new__(vla.VlaAgentControl)
    control.run = SimpleNamespace(pending=None)
    control.subtask_t0, control.deadline, control.subtask_start_calls = 0, 1, 0
    control.paused, control._ask = False, Mock()
    control.vla = SimpleNamespace(calls=0, pending=object(), error_streak=0, tick=Mock(return_value=None))
    control._step({}, 2)
    control.vla.tick.assert_called_once_with({}, 2, wanted=False)
    control.vla.pending, control.vla.error_streak = None, 1
    control._step({}, 3)
    control.vla.tick.assert_called_with({}, 3, wanted=True)
    control._ask.assert_not_called()


def test_action_outage_and_instruction_at_issue(tmp_path):
    run = SimpleNamespace(t0=0, trace=None, stopped=None, write=Mock(), decisions=[])
    control = SimpleNamespace(run=run, timing=("charged", None))
    stream = object.__new__(vla._VlaStream)
    stream.control, stream.calls, stream.errors = control, 0, 0
    stream.instruction, stream.error_streak = "new message", vla.mr.MAX_ERROR_STREAK - 1
    pending = dict(t_issue=0, latency=0.1, issue=0, instruction="original", result=(None, {"error": "offline"}))
    stream.pending = pending
    with pytest.raises(vla.mr.ActionServiceError, match="0 successful chunks"):
        stream._collect(2)
    assert run.stopped == "vla_service_error"
    assert run.write.call_args.args[1]["instruction"] == "original"
    control.vla, control.on_applied = stream, None
    vla.VlaRobotControl._vla_decision(control, 2, pending, {})
    assert run.decisions[0]["args"]["instruction"] == "original"
    (tmp_path / "episode.json").write_text('{"success": true}')
    failure = tmp_path / "robot/model_policy/layout_0/vla_service_error.json"
    failure.parent.mkdir(parents=True)
    failure.write_text('{"error":"offline"}')
    assert evaluate.episode_status(tmp_path) == "incomplete"


def test_submission_workers_share_private_broker_token(tmp_path):
    assert evaluate.campaign_parallel("fruit-skewer", 5, 5) == 3
    assert evaluate.campaign_parallel("fruit-skewer", 5, 1) == 1
    assert evaluate.campaign_parallel("cleanup", 5, 5) == 5
    env = {}
    with patch("subprocess.Popen") as spawn, patch("requests.get"):
        broker = evaluate.Queue("python", tmp_path, env)
        broker.stop()
    assert env["COOKE_INFERENCE_TOKEN"]
    assert spawn.call_args.kwargs["env"]["COOKE_INFERENCE_TOKEN"] == env["COOKE_INFERENCE_TOKEN"]
    robot = {"track": "vla", "vla": {"profile": "pi05", "endpoint": "url", "timeout_s": 420}}
    assert not evaluate.needs_queue(robot, "standin")
    assert evaluate.needs_queue(robot, "qwen")
    robot["vla"]["with"] = "astra"
    assert evaluate.needs_queue(robot, "standin")
    assert not evaluate.needs_queue(robot, "local")
    settings = robot_spec.run_environment(robot, "x")
    arm = SimpleNamespace(spec=SimpleNamespace(base_body="base"))
    control = SimpleNamespace(render=Mock(), executor=SimpleNamespace(tracker=SimpleNamespace(arms=[arm])))
    with patch.dict(os.environ, settings), patch.object(vla.vm, "VlaCameras"), patch.object(vla.vm, "JointStreamExecutor"):
        stream = vla._VlaStream(control, "url", "native", 30)
    assert stream.client.timeout == 420


def test_effective_configs_and_robot_information(tmp_path):
    spec = load_experiment(write_evaluation("cleanup", "latency-free-comm-off", "astra", tmp_path))
    spec.update(scenario="/custom/scene.yaml", script="/custom/task.yaml")
    config = cleanup.evaluation_config(spec)
    assert (config["layout"], config["task"]) == (spec["scenario"], spec["script"])
    task = yaml.safe_load((ROOT / "configs/tasks/cleanup/engine/task.yaml").read_text())
    assert "near the person" in cleanup_fact_words(task, "swept near_left")
    assert "near the robot" in cleanup_fact_words(task, "clean stain_4")
    partner = object.__new__(CollabPartner)
    provider = SimpleNamespace(task_summary=None)
    partner.robot = SimpleNamespace(instructions="", goal_override="", schema={}, _provider=provider)
    partner.resolved = {"benchmark_setting": "shared"}
    assert not partner.information_audit()["state_engine_to_robot"]
    provider.task_summary = object()
    assert partner.information_audit()["state_engine_to_robot"]
    for agent in ("molmoact2", "pi05+planner", "pi05+astra"):
        experiment = load_experiment(write_evaluation("fruit-skewer", "latency-free-comm-off", agent, tmp_path))
        _, _, record = fruit.command("collab", 7, tmp_path, experiment, environ={})
        assert record["transport"] == f"openrouter-qwen-and-{agent}"
        assert "efficiently" in vla.settings()["instructions"]["fruit-skewer"]
    path = tmp_path / "custom.yaml"
    path.write_text("version: 1\ntask:\n  setup: types2x2\n")
    assert load_experiment(path)["task_setup"] == "types2x2"


def test_fruit_uses_captured_inputs_after_live_files_change(tmp_path):
    from cooke.runtime.run_source import freeze_source

    live = tmp_path / "live"
    config = live / "configs"
    config.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(live)], check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org",
                    "commit", "-qm", "fixture", "--allow-empty"], cwd=live, check=True)
    experiment = write_evaluation("fruit-skewer", "latency-free-comm-off", "molmoact2", tmp_path)
    data = yaml.safe_load(experiment.read_text())
    files = [data["task"]["scene"], data["task"]["recipe"], data["task"]["flags"], data["agents"]["robot"]["prompt"]]
    for file in files:
        dest = live / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / file).read_bytes())
    reference = tmp_path / "reference/seed-7"
    reference.mkdir(parents=True)
    timing = reference / "episode.json"
    timing.write_text('{"sim_s": 12}')
    data["limits"].update(simulation_solo_x=2, solo_reference=str(reference.parent))
    experiment.write_text(yaml.safe_dump(data))
    source = freeze_source(live, tmp_path / "source", experiment)
    for file in files:
        (live / file).write_text("changed")
    timing.write_text('{"sim_s": 50}')
    spec = load_experiment(source / "experiment.yaml", root=source)
    argv, env, _ = fruit.command("collab", 7, tmp_path, spec, environ={}, root=source)
    used = [env["FRUIT_SCENARIO"], env["FRUIT_SCRIPT"], spec["task_flags"], argv[argv.index("--robot-prompt") + 1]]
    assert [Path(path) for path in used] == [source / file for file in files]
    assert [Path(path).read_bytes() for path in used] == [(ROOT / file).read_bytes() for file in files]
    assert argv[argv.index("--sim-cap-s") + 1] == "24.0"


def test_compiled_pi05_warms_up_before_serving(monkeypatch):
    from scripts.vla_servers import serve_pi05 as server

    events = []
    monkeypatch.setattr(sys, "argv", ["server", "--model-dir", ".", "--tokenizer-dir", ".", "--compile"])
    monkeypatch.setattr(server, "ThreadingHTTPServer", Mock())
    monkeypatch.setattr(server, "Policy", Mock())
    monkeypatch.setattr(server, "smoke", lambda policy, n, *args: events.append(("warmup", n)))
    monkeypatch.setattr(server, "serve", lambda *args: events.append(("serve",)))
    server.main()
    assert events == [("warmup", 1), ("serve",)]


def test_grasp_restore_round_trips_integration_state():
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    data.qpos[0], data.time = 0.24, 2.5
    flags = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(model, flags))
    mujoco.mj_getState(model, data, before, flags)
    data.qpos[0], data.time = 1, 10
    load_state(model, data, {"integration_flags": int(flags), "integration": before})
    assert data.qpos[0] == 0.24 and data.time == 2.5


def test_five_seed_scoring_and_guide_validation(tmp_path):
    for seed in range(5):
        folder = tmp_path / f"seed-{seed}"
        folder.mkdir()
        (folder / "case.json").write_text('{"task":"fruit-skewer"}')
    args = SimpleNamespace(runs=None, run_dirs=[tmp_path], task=None)
    assert [r[2] for r in metrics.run_list(args)] == list(range(5))
    args.run_dirs = [tmp_path / "seed-2"]
    assert metrics.run_list(args)[0][2] == 2
    (tmp_path / "SUBMISSION.md").write_text("[adapter](missing.md)")
    assert "missing.md" in validate_docs(tmp_path)[0]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/task.yaml").write_text("file: /mnt/" + "home/example/config")
    assert scan_personal_paths(tmp_path)


def test_supervised_fruit_worker_stops_with_its_group(tmp_path):
    launcher = tmp_path / "run_detached.sh"
    shutil.copy2(ROOT / "scripts/run/run_detached.sh", launcher)
    worker = 'echo ready > "$1/ready"; exec sleep 120'
    env = dict(os.environ, RESERVE_GB="0", COOKE_LAUNCH_FOREGROUND="1")
    proc = subprocess.Popen([str(launcher), "case", str(tmp_path), "90", "1", "--",
                             "sh", "-c", worker, "worker", str(tmp_path)], env=env, start_new_session=True)
    try:
        for _ in range(400):
            if (tmp_path / "ready").exists() or proc.poll() is not None:
                break
            time.sleep(0.1)
        log = tmp_path / "case.log"
        assert (tmp_path / "ready").exists(), log.read_text() if log.exists() else "no launcher log"
        os.killpg(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=10) != 0
        assert int((tmp_path / "case.exit").read_text()) != 0
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
