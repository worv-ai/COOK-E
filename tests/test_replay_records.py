"""Records for replays and the manifest: wall-clock budget outcomes, the replay source (robot, VLA, person and chat
replies), the VLA request digest and seed, the model identity of robot.yaml, the evaluate-run count, the machine
record, the state comparison of replay-check and the team's video render. No physics, no model, no network."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.runtime import replay_source as rs  # noqa: E402
from cooke.robot import vla_molmoact2 as vm  # noqa: E402
from cooke.runtime import wall_clock  # noqa: E402
from cooke.submission import replay_check as rc  # noqa: E402
from cooke.submission import robot_spec  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in (wall_clock.RECORD, wall_clock.REPLAY, rs.FROM, rs.HERE, rs.SAVE, rs.CHAT_LOG):
        monkeypatch.delenv(name, raising=False)
    wall_clock.reset()
    rs._source = None
    yield
    wall_clock.reset()
    rs._source = None


def test_wall_clock_is_a_plain_comparison_without_records(tmp_path):
    assert wall_clock.expired("x", 2.0, 2.0) and not wall_clock.expired("x", 2.0, 2.0, strict=True)
    assert not wall_clock.expired("x", 1.0, 2.0) and wall_clock.expired("x", 3.0, 2.0, strict=True)
    assert not list(tmp_path.iterdir())


def test_wall_clock_records_fires_and_a_replay_repeats_them(tmp_path, monkeypatch):
    log = tmp_path / "wall_events.jsonl"
    monkeypatch.setenv(wall_clock.RECORD, str(log))
    outcomes = [wall_clock.expired("plan", e, 1.0) for e in (0.1, 0.5, 1.5, 0.2)]
    outcomes.append(wall_clock.expired("cap", 9.0, 5.0))
    worker = []
    thread = threading.Thread(target=lambda: worker.append(wall_clock.expired("plan", 2.0, 1.0)), name="worker-1")
    thread.start()
    thread.join()
    assert outcomes == [False, False, True, False, True] and worker == [True]
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert {(r["name"], r["thread"], r["index"]) for r in rows} == {
        ("plan", "MainThread", 2),
        ("cap", "MainThread", 0),
        ("plan", "worker-1", 0),
    }
    wall_clock.reset()
    monkeypatch.delenv(wall_clock.RECORD)
    monkeypatch.setenv(wall_clock.REPLAY, str(log))
    replayed = [wall_clock.expired("plan", e, 1.0) for e in (99.0, 99.0, 0.0, 99.0)]
    replayed.append(wall_clock.expired("cap", 0.0, 5.0))
    assert replayed == outcomes


def test_vla_request_digest_and_seed():
    images = [np.full((4, 6, 3), v, np.uint8) for v in (1, 2, 3)]
    state = np.arange(14, dtype=np.float32)
    a = vm.request_arrays(images, state, "pick", 7)
    b = vm.request_arrays(images, state, "pick", 7)
    assert vm.request_digest(a) == vm.request_digest(b)
    assert a["seed"].dtype == np.int64 and int(a["seed"]) == 7
    assert vm.request_digest(vm.request_arrays(images, state, "pick", 8)) != vm.request_digest(a)
    assert "seed" not in vm.request_arrays(images, state, "pick")
    changed = [im.copy() for im in images]
    changed[0][0, 0, 0] = 9
    assert vm.request_digest(vm.request_arrays(changed, state, "pick", 7)) != vm.request_digest(a)
    with pytest.raises(ValueError):
        vm.request_arrays(images, state, "pick", 2**31)


def test_the_stand_in_server_takes_a_seeded_request():
    from http.server import ThreadingHTTPServer

    from cooke.submission import mock_servers

    server = ThreadingHTTPServer(("127.0.0.1", 0), mock_servers.make_handler("molmoact2", mock_servers.Stats()))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = vm.MolmoAct2Client(f"http://127.0.0.1:{server.server_address[1]}/act")
        images = [np.zeros((360, 640, 3), np.uint8)] * 3
        actions, _, _ = client.act(images, np.zeros(14, np.float32), "hold", seed=5)
        assert actions.shape[1] == 14
    finally:
        server.shutdown()
        server.server_close()


def _recorded_rollout(folder: Path) -> Path:
    log_dir = folder / "results/run-1/model_policy/layout_0"
    log_dir.mkdir(parents=True)
    rows = [
        dict(kind="decision", issue=0, args={"tool": "move_eef"}, meta={"model": "m"}, latency_s=1.234, latency_exact=1.2345678),
        dict(kind="decision", issue=2, args=None, meta={"error": "x"}, latency_s=0.5, latency_exact=0.5),
        dict(kind="vla_call", issue=0, actions=[[0.125] * 14] * 3, infer_s=0.04, wall_s=0.05, latency_exact=0.16,
             request_sha256="will-not-match"),
        dict(kind="vla_call", issue=1, error="boom", latency_exact=0.16),
    ]  # fmt: skip
    (log_dir / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    person = folder / "human/decision-003"
    person.mkdir(parents=True)
    (person / "raw_response.json").write_text(json.dumps({"answer_text": "{}", "id": "gen-1"}))
    (person / "raw_response.repair.json").write_text(json.dumps({"answer_text": "{}", "id": "gen-2"}))
    chat = [
        dict(chat="run.py#0", n=0, body_sha256=rs.body_digest({"a": 1}), payload={"choices": []}),
        dict(chat="run.py#0", n=1, body_sha256="x", error=dict(type="APITimeoutError", message="t", code="timeout")),
    ]
    (folder / rs.CHAT_FILE).write_text("".join(json.dumps(r) + "\n" for r in chat))
    return log_dir


def test_replay_source_answers_from_the_records(tmp_path, monkeypatch):
    recorded, here = tmp_path / "recorded", tmp_path / "here"
    _recorded_rollout(recorded)
    monkeypatch.setenv(rs.FROM, str(recorded))
    monkeypatch.setenv(rs.HERE, str(here))
    monkeypatch.setenv(rs.SAVE, "1")
    source = rs.source()
    my_log = here / "other-run-id/model_policy/layout_0"
    (args, meta), latency = source.decision(my_log, 0)
    assert args == {"tool": "move_eef"} and meta == {"model": "m"} and latency == 1.2345678
    assert source.vla_seed(my_log, 0) is None and source.vla_seed(my_log, 7) is None
    (args, meta), latency = source.decision(my_log, 1)
    assert args is None and "dropped" in meta["error"] and latency == 0.0
    arrays = vm.request_arrays([np.zeros((2, 2, 3), np.uint8)] * 3, np.zeros(14, np.float32), "t", 3)
    actions, meta, latency = source.vla_call(my_log, 0, arrays)
    assert actions.dtype == np.float32 and actions.shape == (3, 14) and latency == 0.16 and meta["infer_s"] == 0.04
    assert not (here / "vla_requests").exists()
    actions, meta, _ = source.vla_call(my_log, 1, None)
    assert actions is None and meta["error"] == "boom"
    assert source.person(here / "human/decision-003", 0)["id"] == "gen-1"
    assert source.person(here / "human/decision-003", 1)["id"] == "gen-2"
    assert source.chat("run.py#0", 0, {"a": 1}) == {"choices": []}
    from cooke.agents import openrouter_chat as oc

    with pytest.raises(oc.APITimeoutError):
        source.chat("run.py#0", 1, {"a": 2})
    with pytest.raises(rs.ReplayMissing):
        source.chat("run.py#0", 2, {})
    events = [json.loads(line) for line in (here / "replay_events.jsonl").read_text().splitlines()]
    assert [(e["kind"], e["match"]) for e in events] == [
        ("decision", True),
        ("decision", False),
        ("vla_request", False),
        ("chat_request", True),
        ("chat_request", False),
    ]


def test_a_matching_vla_request_is_saved_for_the_model_check(tmp_path, monkeypatch):
    recorded, here = tmp_path / "recorded", tmp_path / "here"
    log_dir = _recorded_rollout(recorded)
    arrays = vm.request_arrays([np.ones((2, 2, 3), np.uint8)] * 3, np.ones(14, np.float32), "t", 11)
    rows = [json.loads(line) for line in (log_dir / "trace.jsonl").read_text().splitlines()]
    rows[2]["request_sha256"] = vm.request_digest(arrays)
    rows[2]["seed"] = 11
    (log_dir / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv(rs.FROM, str(recorded))
    monkeypatch.setenv(rs.HERE, str(here))
    monkeypatch.setenv(rs.SAVE, "1")
    assert rs.source().vla_seed(here / "model_policy/layout_0", 0) == 11
    rs.source().vla_call(here / "model_policy/layout_0", 0, arrays)
    with np.load(here / "vla_requests/00000.npz", allow_pickle=False) as z:
        assert vm.request_digest({k: z[k] for k in z.files}) == rows[2]["request_sha256"]


def test_chat_replies_are_recorded(tmp_path, monkeypatch):
    log = tmp_path / rs.CHAT_FILE
    monkeypatch.setenv(rs.CHAT_LOG, str(log))
    rs.record_chat("p#0", 0, {"q": 1}, payload={"id": "gen-9"})
    rs.record_chat("p#0", 1, {"q": 2}, error=TimeoutError("slow"))
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[0]["payload"] == {"id": "gen-9"} and rows[0]["body_sha256"] == rs.body_digest({"q": 1})
    assert rows[1]["error"]["type"] == "TimeoutError" and "utc" in rows[1]


def test_rollout_env(tmp_path):
    env = {"COOKE_RECORD": "1"}
    rs.rollout_env(env, tmp_path / "seed-4", 4)
    assert env["COOKE_WALL_EVENTS"].endswith("seed-4/wall_events.jsonl") and env[rs.CHAT_LOG].endswith(rs.CHAT_FILE)
    env = {"COOKE_REPLAY_ROOT": str(tmp_path / "rec")}
    rs.rollout_env(env, tmp_path / "out/seed-4", 4)
    assert env[rs.FROM] == str(tmp_path / "rec/seed-4") and env[rs.HERE] == str(tmp_path / "out/seed-4")
    assert env[wall_clock.REPLAY] == str(tmp_path / "rec/seed-4/wall_events.jsonl")
    env = {}
    rs.rollout_env(env, tmp_path, 1)
    assert env == {}


IDENTITY = """identity:
  checkpoint:
    url: https://huggingface.co/team/vla
    revision: 0123456789abcdef0123456789abcdef01234567
    weights:
      - {file: model.safetensors, sha256: %s}
  inference_code: {repository: https://github.com/team/server, commit: %s}
""" % (
    "a" * 64,
    "b" * 40,
)


def test_robot_identity_is_checked_and_recorded():
    head = "version: 1\nname: x\ntrack: vla\nvla: {endpoint: 'http://127.0.0.1:8202/act', profile: pi05}\n"
    spec = robot_spec.parse(head + IDENTITY, ROOT)
    described = robot_spec.describe(spec)
    assert described["identity"]["checkpoint"]["weights"] == [dict(file="model.safetensors", sha256="a" * 64)]
    assert described["identity"]["inference_code"]["commit"] == "b" * 40
    hosted = robot_spec.parse(head + "identity: {api_model: vendor/model-x}\n", ROOT)
    assert robot_spec.describe(hosted)["identity"] == {"api_model": "vendor/model-x"}
    for bad in (
        IDENTITY.replace("a" * 64, "A" * 64),
        IDENTITY.replace("b" * 40, "b" * 12),
        IDENTITY.replace("https://huggingface.co/team/vla", "http://x.org/v"),
        IDENTITY.replace("model.safetensors", "../model.safetensors"),
        "identity: {weights: x}\n",
        "identity: {}\n",
    ):
        with pytest.raises(robot_spec.RobotSpecError):
            robot_spec.parse(head + bad, ROOT)
    assert "identity" not in robot_spec.describe(robot_spec.parse(head, ROOT))


def test_evaluate_runs_are_counted(tmp_path):
    from cooke.submission import evaluate

    assert evaluate.invocations(tmp_path) == dict(count=0, total=0, runs=[])
    rows = [dict(utc="a", resume=False, pack_only=False), dict(utc="b", resume=True, pack_only=False)]
    rows.append(dict(utc="c", resume=False, pack_only=False))
    (tmp_path / evaluate.INVOCATIONS).write_text("".join(json.dumps(r) + "\n" for r in rows))
    counted = evaluate.invocations(tmp_path)
    assert counted["count"] == 2 and counted["total"] == 3 and counted["runs"] == rows


def test_the_machine_record_and_its_check():
    from cooke.submission import common, verify

    machine = common.hardware()
    assert set(common.ENVIRONMENT_KEYS) <= set(machine) and machine["os"]
    manifest = dict(hardware=machine, runtime=dict(packages={"numpy": "1.26.4"}), evaluate_invocations=dict(count=1))
    assert verify.environment_problems(manifest) == []
    assert verify.environment_problems({}) == ["the manifest has no machine record (hardware)"]
    partial = dict(manifest, hardware={k: v for k, v in machine.items() if k != "os"}, runtime={})
    problems = verify.environment_problems(dict(partial, evaluate_invocations=None))
    assert problems == [
        "the machine record lacks os",
        "the manifest has no package versions (runtime.packages)",
        "the manifest has no count of evaluate runs (evaluate_invocations)",
    ]


def _states(folder: Path, frames: int, nudge: int | None = None) -> Path:
    folder.mkdir(parents=True)
    arrays = dict(
        time=np.arange(frames) * 0.1,
        qpos=np.zeros((frames, 3)),
        qvel=np.zeros((frames, 3)),
        act=np.zeros((frames, 0)),
        ctrl=np.ones((frames, 2)),
        mocap_pos=np.zeros((frames, 1, 3)),
        mocap_quat=np.zeros((frames, 1, 4)),
        eq_active=np.zeros((frames, 1), np.uint8),
    )
    if nudge is not None:
        arrays["qpos"][nudge, 1] = 1e-12
    half = frames // 2
    np.savez(folder / "chunk-00000.npz", **{k: v[:half] for k, v in arrays.items()})
    np.savez(folder / "chunk-00001.npz", **{k: v[half:] for k, v in arrays.items()})
    (folder / "manifest.json").write_text(json.dumps(dict(chunks=["chunk-00000.npz", "chunk-00001.npz"])))
    return folder


def test_states_are_compared_bit_for_bit(tmp_path):
    a = _states(tmp_path / "a", 10)
    assert rc.compare_states(a, _states(tmp_path / "b", 10))["identical"]
    diff = rc.compare_states(a, _states(tmp_path / "c", 10, nudge=7))
    assert (
        not diff["identical"]
        and diff["first_differing_frame"] == 7
        and diff["first_differing_time"] == pytest.approx(0.7)
    )
    assert diff["arrays"]["qpos"]["max_abs_diff"] == 1e-12
    shorter = rc.compare_states(a, _states(tmp_path / "d", 8))
    assert not shorter["identical"] and shorter["frames_replayed"] == 8


def test_the_replayed_rollouts_are_chosen_reproducibly():
    counted = [dict(attempt_id=f"a{n:04d}.x") for n in range(1, 21)]
    one, two = rc.choose(counted, 5, None, 42), rc.choose(counted, 5, None, 42)
    assert one == two and len(one) == 5 and rc.choose(counted, 5, None, 43) != one
    assert rc.choose(counted, 50, None, 1) == sorted(counted, key=lambda r: r["attempt_id"])
    assert rc.choose(counted, None, ["a0003.x"], 0) == [counted[2]]
    with pytest.raises(ValueError):
        rc.choose(counted, None, ["a9999.x"], 0)


def test_replay_events_are_counted(tmp_path):
    (tmp_path / "s").mkdir()
    events = [
        dict(kind="vla_request", match=True),
        dict(kind="vla_request", match=False),
        dict(kind="chat_request", match=True),
        dict(kind="decision", match=True),
    ]
    (tmp_path / "s/replay_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert rc.replay_events(tmp_path) == dict(
        vla_requests=2,
        vla_requests_matching=1,
        chat_requests=1,
        chat_requests_matching=1,
        decisions=1,
        decisions_matching=1,
        vla_requests_unanswered_at_end=0,
        person_replies=0,
        person_replies_matching=0,
    )


def _recorded_trace(folder, issues):
    trace = folder / "robot/model_policy/layout_1/trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text("".join(json.dumps(dict(kind="vla_call", issue=i, request_sha256=f"r{i}")) + "\n" for i in issues))


def test_a_trailing_request_in_flight_at_the_end_is_unanswered_not_a_mismatch(tmp_path):
    (tmp_path / "s").mkdir()
    _recorded_trace(tmp_path / "rec", range(3))
    events = [dict(kind="vla_request", issue=i, match=i < 3) for i in range(4)]
    (tmp_path / "s/replay_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    out = rc.replay_events(tmp_path / "s", tmp_path / "rec")
    assert out["vla_requests"] == 4 and out["vla_requests_matching"] == 3
    assert out["vla_requests_unanswered_at_end"] == 1


def test_a_missing_or_different_request_before_the_end_is_a_mismatch(tmp_path):
    (tmp_path / "s").mkdir()
    _recorded_trace(tmp_path / "rec", [0, 2, 3])
    events = [dict(kind="vla_request", issue=i, match=i not in (1, 3)) for i in range(4)]
    (tmp_path / "s/replay_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    out = rc.replay_events(tmp_path / "s", tmp_path / "rec")
    assert out["vla_requests"] == 4 and out["vla_requests_matching"] == 2
    assert out["vla_requests_unanswered_at_end"] == 0


def test_prompt_records_are_compared(tmp_path):
    for name, rows in (("rec/run-1", [1, 2, 3]), ("rep/run-9", [1, 2, 4])):
        folder = tmp_path / name / "model_policy/layout_0"
        folder.mkdir(parents=True)
        (folder / "prompts.jsonl").write_text("".join(json.dumps(dict(k=r)) + "\n" for r in rows))
    assert rc.compare_prompts(tmp_path / "rec", tmp_path / "rep") == dict(prompts=3, prompts_matching=2)


def test_render_team_packs_the_counted_rollouts(tmp_path, monkeypatch):
    from cooke.submission import attempts as at
    from cooke.submission import render

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    ledger = at.Ledger(eval_dir)
    first = ledger.reserve("smores", "m", 1, 0, "c0001-smores-m.aaaaaaaaaaaa")
    ledger.finish(first["attempt_id"], 1, "incomplete")
    second = ledger.reserve("smores", "m", 1, 0, "c0002-smores-m.bbbbbbbbbbbb")
    ledger.finish(second["attempt_id"], 0, "complete")
    (eval_dir / "evaluation-plan.json").write_text(json.dumps(dict(cells=[["smores", "m", 1, 0]])))

    def fake_run(argv, **kwargs):
        seed = Path(argv[-1])
        (seed.parent / f"{seed.parent.name}_{seed.name}_composite.mp4").write_bytes(b"video")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(render.subprocess, "run", fake_run)
    for name in ("c0001-smores-m.aaaaaaaaaaaa", "c0002-smores-m.bbbbbbbbbbbb"):
        (eval_dir / "runs" / name / "seed-0").mkdir(parents=True)
    report = render.render_team(eval_dir, tmp_path / "videos")
    assert [e["attempt"] for e in report["videos"]] == [second["attempt_id"]]
    video = report["videos"][0]["videos"][0]
    assert video["file"] == f"{second['attempt_id']}_smores_m_r1_composite.mp4" and len(video["sha256"]) == 64
    import tarfile

    with tarfile.open(report["archive"]) as tar:
        assert sorted(tar.getnames()) == sorted(["videos/videos.json", f"videos/{video['file']}"])
    assert os.path.getsize(report["archive"]) > 0 and len(report["archive_sha256"]) == 64


def _rollout_result(**counts):
    base = dict(identical=True, vla_requests=3, vla_requests_matching=3, vla_requests_unanswered_at_end=0,
                decisions=2, decisions_matching=2, prompts=2, prompts_matching=2, chat_requests=1,
                chat_requests_matching=1)  # fmt: skip
    base.update(counts)
    base["records_consistent"] = rc.records_consistent(base)
    return base


def test_identical_states_with_consistent_records_pass():
    one = _rollout_result()
    trailing = _rollout_result(vla_requests=4, vla_requests_unanswered_at_end=1)
    every_chat = _rollout_result(chat_requests_recorded=1)
    assert one["records_consistent"] and trailing["records_consistent"] and every_chat["records_consistent"]
    assert rc.exit_status(dict(rollouts=[one, trailing])) == 0


@pytest.mark.parametrize("changed", [dict(prompts_matching=1), dict(decisions_matching=1), dict(chat_requests_matching=0),
                                     dict(vla_requests_matching=2), dict(chat_requests_recorded=2),
                                     dict(person_replies=1)])  # fmt: skip
def test_a_changed_request_fails_the_replay_even_with_identical_states(changed):
    bad = _rollout_result(**changed)
    assert bad["identical"] and not bad["records_consistent"]
    assert rc.exit_status(dict(rollouts=[_rollout_result(), bad])) == 1
    assert rc.exit_status(dict(rollouts=[_rollout_result(identical=False)])) == 1
    assert rc.exit_status(dict(rollouts=[])) == 1


def test_key_env_must_name_a_key_variable_outside_the_benchmark_prefixes():
    assert rc.check_key_env("MY_ENDPOINT_KEY") == "MY_ENDPOINT_KEY"
    for name in ("PATH", "PYTHONPATH", "LD_PRELOAD", "HRC_ROBOT_KEY", "PAIR_KEY", "my_key", "KEY", None):
        with pytest.raises(ValueError, match="agent.key_env"):
            rc.check_key_env(name)
