"""The model-submission kit (cooke/submission): robot adapters, the attempt ledger, the
bundle's safe unpacking, the 3b result, the stand-in servers, the endpoint hooks and the checker on synthetic
bundles. No physics, no model call (the stand-in servers listen on localhost only)."""

import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import threading
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.submission import attempts as at  # noqa: E402
from cooke.submission import bundle as bd  # noqa: E402
from cooke.submission import robot_spec as rs  # noqa: E402
from cooke.submission import replay_check as rc  # noqa: E402
from cooke.submission import results as res  # noqa: E402
from cooke.submission.common import load_protocol, official_plan  # noqa: E402

LIMITS = dict(max_total_bytes=1 << 20, max_file_bytes=1 << 18, max_members=100, max_json_bytes=1 << 20)


def test_every_reference_adapter_is_valid():
    names = sorted(p.parent.name for p in (ROOT / "robots").glob("*/robot.yaml"))
    assert set(names) == {"argon", "astra", "opus-5.5", "fable-5.2", "demo-vla", "demo-agent"} | {
        f"{b}{p}" for b in ("molmoact2", "pi05") for p in ("", "+planner", "+astra")
    }
    for name in names:
        spec, sha = rs.load(ROOT / "robots" / name / "robot.yaml", ROOT)
        assert spec["name"] == name and len(sha) == 64


def test_adapters_map_to_the_evaluation_agents():
    load = lambda n: rs.load(ROOT / "robots" / n / "robot.yaml", ROOT)[0]  # noqa: E731
    assert rs.evaluation_agent(load("argon")) == ("argon", None)
    assert rs.evaluation_agent(load("molmoact2")) == ("molmoact2", None)
    for name in ("molmoact2+planner", "molmoact2+astra", "pi05", "pi05+planner", "pi05+astra"):
        assert rs.evaluation_agent(load(name)) == (name, None)
        assert rs.paid_robot(load(name)) == ("+" in name)
    assert rs.evaluation_agent(load("demo-agent")) == (
        "demo-agent",
        dict(model="astra", api_model="cooke/demo-hold-still", cost_usd=1000.0),
    )
    spec = rs.parse(
        "version: 1\nname: x\ntrack: agent\nagent: {openrouter_model: anthropic/claude-x, cost_usd: 9}\n", ROOT
    )
    assert rs.evaluation_agent(spec) == (
        "x",
        dict(model="opus-openrouter", api_model="anthropic/claude-x", cost_usd=9.0),
    )
    assert rs.paid_robot(spec) and not rs.paid_robot(load("demo-vla"))


@pytest.mark.parametrize(
    "text, why",
    [
        ("version: 2\nname: x\ntrack: vla\nvla: {endpoint: 'http://h:1/act', profile: molmoact2}", "version"),
        ("version: 1\nname: x\ntrack: vla\nvla: {endpoint: 'http://h:1/act', profile: pi05, with: x}", "vla.with"),
        ("version: 1\nname: X Y\ntrack: vla\nvla: {endpoint: 'http://h:1/act', profile: molmoact2}", "name"),
        ("version: 1\nname: x\ntrack: vla\nvla: {endpoint: 'http://u:p@h:1/act', profile: molmoact2}", "credentials"),
        ("version: 1\nname: x\ntrack: vla\nvla: {endpoint: 'http://h:1/predict', profile: molmoact2}", "/act"),
        ("version: 1\nname: x\ntrack: vla\nvla: {endpoint: 'http://h:1/act', profile: gr00t}", "profile"),
        ("version: 1\nname: x\ntrack: vla\nvla: {endpoint: 'http://h:1/act', profile: molmoact2}\nagent: {}", "track"),
        ("version: 1\nname: x\ntrack: agent\nagent: {settings_agent: molmoact2}", "OpenRouter agents"),
        ("version: 1\nname: x\ntrack: agent\nagent: {openrouter_model: a/b}", "cost"),
        ("version: 1\nname: x\ntrack: agent\nagent: {openrouter_model: a/b, endpoint: 'http://h/v1'}", "exactly one"),
        ("version: 1\nname: x\ntrack: agent\nagent: {endpoint: 'http://h/v1', model: m}", "vendor/model"),
        ("version: 1\nname: x\ntrack: agent\nagent: {endpoint: 'http://h/v1', model: a/m, key_env: 'sk-123'}", "NAME"),
        ("version: 1\nname: x\ntrack: agent\nkey: secret\nagent: {settings_agent: argon}", "unknown"),
        ("!!python/object/apply:os.system ['true']", "YAML"),
    ],
)
def test_bad_adapters_are_refused(text, why):
    with pytest.raises(rs.RobotSpecError, match=why):
        rs.parse(text, ROOT)


def test_an_endpoint_key_goes_to_a_private_file_never_to_the_record(tmp_path):
    spec = rs.parse(
        "version: 1\nname: x\ntrack: agent\nagent: {endpoint: 'https://h/v1', model: a/m, key_env: TEAM_KEY}", ROOT
    )
    env = rs.run_environment(spec, "ab" * 32, tmp_path / "s", environ={"TEAM_KEY": "sk-secret"})
    assert env["HRC_ROBOT_ENDPOINT"] == "https://h/v1" and env["HRC_ROBOT_SPEC_SHA256"] == "ab" * 32
    key = Path(env["HRC_ROBOT_KEY_FILE"])
    assert key.read_text() == "sk-secret" and oct(key.stat().st_mode & 0o777) == "0o600"
    assert "sk-secret" not in json.dumps(rs.describe(spec))
    from cooke.runtime.run_env import environment_record

    assert "HRC_ROBOT_KEY_FILE" not in environment_record(env)
    with pytest.raises(rs.RobotSpecError, match="empty"):
        rs.run_environment(spec, "ab" * 32, tmp_path / "t", environ={})


def test_a_submitted_robot_gets_the_evaluations_experiment():
    from cooke.runtime.run_spec import evaluation_experiment

    robot = dict(model="astra", api_model="team/agent", cost_usd=50.0)
    doc = evaluation_experiment("canape", "latency-aware-comm-on", "team-agent", robot)
    paper = evaluation_experiment("canape", "latency-aware-comm-on", "astra")
    assert doc["agents"]["robot"]["model"] == "astra" and doc["agents"]["robot"]["api_model"] == "team/agent"
    assert doc["limits"]["robot_cost_usd"] == 50.0 and doc["evaluation"]["agent"] == "team-agent"
    for key in ("benchmark", "task", "schedule", "timing", "recording"):
        assert doc[key] == paper[key]
    assert doc["agents"]["human"] == paper["agents"]["human"] and doc["agents"]["human"]["reasoning"] == "off"
    with pytest.raises(ValueError, match="may not take the name"):
        evaluation_experiment("canape", "latency-aware-comm-on", "argon", robot)


def test_ledger_chain_and_tampering(tmp_path):
    ledger = at.Ledger(tmp_path)
    a = ledger.reserve("canape", "latency-free-comm-on", 1, 0, "c0001-canape-latency-free-comm-on.0123456789ab")
    b = ledger.reserve("canape", "latency-free-comm-on", 2, 1, "c0001-canape-latency-free-comm-on.0123456789ab")
    ledger.finish(a["attempt_id"], 0, "complete")
    lines = at.read_lines(tmp_path / at.LEDGER)
    rows = at.attempts(at.verify_chain(lines))
    assert [r["status"] for r in rows] == ["complete", "aborted"] and rows[1]["attempt_id"] == b["attempt_id"]
    assert at.Ledger(tmp_path).seq == 2
    for broken in (
        lines[1:],
        [lines[1], lines[0], lines[2]],
        [lines[0], lines[1].replace(b'"seed":1', b'"seed":2'), lines[2]],
    ):
        with pytest.raises(at.LedgerError):
            at.verify_chain(broken)


def test_resume_recovers_completed_sibling_before_reserving_again(tmp_path):
    from cooke.submission import evaluate

    mode = "latency-free-comm-on"
    campaign = "c0001-sandwich.123456789abc"
    plan = [("sandwich", mode, 1, 204), ("sandwich", mode, 2, 205)]
    ledger = at.Ledger(tmp_path)
    for task, chosen_mode, rollout, seed in plan:
        ledger.reserve(task, chosen_mode, rollout, seed, campaign)
    seed_folder = tmp_path / "runs" / campaign / "seed-204"
    seed_folder.mkdir(parents=True)
    (seed_folder / "episode.json").write_text(json.dumps({"sim_s": 12.0, "success": False}))

    for _ in range(2):
        ledger = at.Ledger(tmp_path)
        evaluate.reconcile_episodes(tmp_path, ledger)
        rows = at.attempts(ledger.events)
        assert [row["status"] for row in rows] == ["complete", "aborted"]
        assert evaluate.pending(plan, rows) == [plan[1]]
        assert rows[0]["exit_code"] is None


def test_first_complete_rule():
    plan = [("smores", "m", 1, 0), ("smores", "m", 2, 1)]
    row = lambda n, r, s, st: dict(
        attempt_id=f"a{n:04d}.{'0' * 24}",
        task="smores",
        mode="m",
        rollout=r,
        seed=s,  # noqa: E731
        status=st,
        campaign="c",
    )
    chosen, problems = at.counted(
        [row(1, 1, 0, "incomplete"), row(2, 1, 0, "complete"), row(3, 2, 1, "complete")], plan
    )
    assert not problems and chosen[("smores", "m", 1)]["attempt_id"].startswith("a0002")
    _, problems = at.counted([row(1, 1, 0, "complete"), row(2, 1, 0, "complete"), row(3, 2, 1, "complete")], plan)
    assert any("after the complete attempt" in p for p in problems)
    _, problems = at.counted([row(1, 1, 0, "complete")], plan)
    assert any("gap" in p for p in problems)
    _, problems = at.counted([row(1, 1, 5, "complete"), row(2, 2, 1, "complete")], plan)
    assert any("seed 5" in p for p in problems)


def test_retry_rule_is_fixed_first_finished_counts(tmp_path):
    from cooke.submission import common

    assert common.RETRY_RULE == "first-complete" and load_protocol(ROOT)["retry_rule"] == common.RETRY_RULE
    text = (ROOT / common.PROTOCOL).read_text()
    assert not re.search(r"\bOPEN\b|provisional", text)
    assert not re.search(r"\bOPEN\b|provisional", (ROOT / "SUBMISSION.md").read_text())
    (tmp_path / common.PROTOCOL).parent.mkdir(parents=True)
    (tmp_path / common.PROTOCOL).write_text(text.replace("retry_rule: first-complete", "retry_rule: best-of"))
    with pytest.raises(ValueError, match="retry_rule must be first-complete"):
        load_protocol(tmp_path)

    plan = [("fruit-skewer", "m", 1, 7)]
    row = lambda n, st: dict(  # noqa: E731
        attempt_id=f"a{n:04d}.{'0' * 24}", task="fruit-skewer", mode="m", rollout=1, seed=7, status=st, campaign="c"
    )
    chosen, problems = at.counted(
        [row(1, "incomplete"), row(2, "aborted"), row(3, "invalid"), row(4, "complete")], plan
    )
    assert not problems and chosen[("fruit-skewer", "m", 1)]["attempt_id"].startswith("a0004")
    for later in ("complete", "invalid", "incomplete", "aborted"):
        chosen, problems = at.counted([row(1, "complete"), row(2, later)], plan)
        assert chosen[("fruit-skewer", "m", 1)]["attempt_id"].startswith("a0001")
        assert problems == [
            f"('fruit-skewer', 'm', 1): attempt(s) a0002.{'0' * 24} after the complete attempt a0001.{'0' * 24}"
        ]
    chosen, problems = at.counted([row(1, "invalid")], plan)
    assert chosen[("fruit-skewer", "m", 1)] is None and problems == [
        "('fruit-skewer', 'm', 1): no complete attempt (invalid)"
    ]


def _tar(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, kind, data in members:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif kind == "symlink":
                info.type, info.linkname = tarfile.SYMTYPE, data
                tar.addfile(info)
            elif kind == "hardlink":
                info.type, info.linkname = tarfile.LNKTYPE, data
                tar.addfile(info)
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                tar.addfile(info)
    return path


@pytest.mark.parametrize(
    "members, why",
    [
        ([("b/x", "symlink", "/etc/passwd")], "not a regular file"),
        ([("b/x", "hardlink", "/etc/passwd")], "not a regular file"),
        ([("b/x", "fifo", None)], "not a regular file"),
        ([("b/../x", "file", b"1")], "plain relative"),
        ([("/b/x", "file", b"1")], "plain relative"),
        ([("b/x y", "file", b"1")], "characters"),
        ([("b/x", "file", b"1"), ("b/x", "file", b"2")], "twice"),
        ([("a/x", "file", b"1"), ("b/x", "file", b"2")], "top folder"),
        ([("b/x", "file", b"0" * (LIMITS["max_file_bytes"] + 1))], "bytes"),
        ([(f"b/{i}", "file", b"0" * 200000) for i in range(6)], "size limits"),
        ([(f"b/{i}", "file", b"") for i in range(101)], "members"),
    ],
)
def test_hostile_archives_are_refused(tmp_path, members, why):
    archive = _tar(tmp_path / "x.tar.gz", members)
    with pytest.raises(bd.BundleError, match=why):
        bd.safe_extract(archive, tmp_path / "out", LIMITS)


def test_pack_and_extract_round_trip_and_run_copy(tmp_path):
    run = tmp_path / "run"
    for rel in (
        "campaign.json",
        "source/source.json",
        "source/experiment.yaml",
        "source/scripts/x.py",
        "seed-1/episode.json",
        "seed-1/states/chunk-0.npz",
        "seed-1/states/physics.mjb.gz",
        "seed-1/human/frames/f.jpg",
        "seed-1/robot/model_policy/inputs/i.jpg",
        "seed-1/final_state.npz",
    ):
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        (run / rel).write_text(rel)
    (run / "seed-1/link").symlink_to("/etc")
    protocol = load_protocol(ROOT)
    skipped = bd.copy_run(run, tmp_path / "b/runs/c", protocol["bundle"]["exclude"], protocol["bundle"]["keep_source"])
    kept = sorted(str(p.relative_to(tmp_path / "b/runs/c")) for p in (tmp_path / "b/runs/c").rglob("*") if p.is_file())
    assert kept == [
        "campaign.json",
        "seed-1/episode.json",
        "seed-1/final_state.npz",
        "seed-1/robot/model_policy/inputs/i.jpg",
        "seed-1/states/chunk-0.npz",
        "source/experiment.yaml",
        "source/source.json",
    ]
    assert skipped == ["seed-1/link"]
    archive = bd.pack(tmp_path / "b", tmp_path / "b.cooke.tar.gz", top="b1")
    top = bd.safe_extract(archive, tmp_path / "x", protocol["bundle"])
    assert top.name == "b1" and bd.file_list(top) == bd.file_list(tmp_path / "b")


def test_three_b_aggregation():
    tasks = list(official_plan(ROOT)[i][0] for i in range(0, 100, 20))
    rows = []
    for k, task in enumerate(tasks):
        for r in range(1, 6):
            rows.append(
                dict(
                    task=task,
                    mode="m",
                    rollout=r,
                    S=float(k + r),
                    B=None if r == 5 else 1.0,
                    W=0.5,
                    C=0.25,
                    success=r != 1,
                )
            )
    out = res.aggregate(rows, ["S", "B", "W", "C"], ["m"], ROOT)["modes"]["m"]
    assert out["tasks"][tasks[0]]["S"] == 3.0 and out["tasks"][tasks[0]]["n"]["B"] == 4
    assert out["tasks"][tasks[0]]["success"] == dict(k=4, n=5)
    assert out["overall"]["S"] == pytest.approx(sum(k + 3.0 for k in range(5)) / 5)
    assert out["overall"]["success"] == dict(k=20, n=25)
    partial = res.aggregate(rows[:5], ["S"], ["m"], ROOT)["modes"]["m"]["overall"]
    assert partial["S"] is None and "not every task" in partial["note"]
    assert res.compare({"a": 1.0, "b": [1, None]}, {"a": 1.0, "b": [1, None]}, 0) == []
    assert res.compare({"a": 1.0}, {"a": 1.0 + 1e-12}, 0) and not res.compare({"a": 1.0}, {"a": 1.0 + 1e-12}, 1e-9)
    assert res.compare({"x": True}, {"x": 1}, 0)


@pytest.fixture(scope="module")
def mock_url():
    from cooke.submission.mock_servers import serve

    ready = threading.Event()
    threading.Thread(target=serve, args=(0, "molmoact2", "127.0.0.1", ready), daemon=True).start()
    assert ready.wait(10)
    return f"http://127.0.0.1:{ready.port}"


def test_mock_vla_and_check_robot_interface(mock_url):
    from cooke.submission.check_robot import check_vla

    spec = rs.parse(f"version: 1\nname: d\ntrack: vla\nvla: {{endpoint: '{mock_url}/act', profile: molmoact2}}", ROOT)
    problems, info = check_vla(spec)
    assert not problems and len(info["calls"]) == 3 and info["calls"][0]["steps"] == 30
    wrong = rs.parse(f"version: 1\nname: d\ntrack: vla\nvla: {{endpoint: '{mock_url}/act', profile: pi05}}", ROOT)
    assert any("backend" in p for p in check_vla(wrong, calls=1)[0])


def test_mock_agent_answers_a_valid_act_call(mock_url):
    from cooke.submission.check_robot import act_tool, check_endpoint, validate

    spec = rs.parse(f"version: 1\nname: d\ntrack: agent\nagent: {{endpoint: '{mock_url}/api/v1', model: c/m}}", ROOT)
    problems, info = check_endpoint(spec)
    assert not problems and info["arguments"]["tool"] == "move_eef"
    assert all(v is None for v in info["arguments"]["move_eef"]["targets"].values())
    schema = act_tool()["function"]["parameters"]
    assert validate({"tool": "jump"}, schema)


def test_mock_person_answers_its_schema(mock_url):
    schema = {
        "type": "object",
        "properties": {"command": {"type": "string", "enum": ["wait", "pick"]}, "say": {"type": ["string", "null"]}},
        "required": ["command", "say"],
        "additionalProperties": False,
    }
    body = json.dumps(
        dict(
            model="q",
            messages=[],
            response_format=dict(
                type="json_schema", json_schema=dict(name="human_decision", strict=True, schema=schema)
            ),
        )
    ).encode()
    request = urllib.request.Request(
        mock_url + "/api/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as reply:
        payload = json.loads(reply.read())
    assert json.loads(payload["choices"][0]["message"]["content"]) == {"command": "wait", "say": None}


def test_robot_endpoint_hook_uses_the_teams_key_never_openrouters(tmp_path, monkeypatch):
    from cooke.agents import openrouter_provider as orp

    key = tmp_path / "k"
    key.write_text("team-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-never-sent")
    monkeypatch.setenv("HRC_ROBOT_ENDPOINT", "https://team.example/v1/")
    monkeypatch.setenv("HRC_ROBOT_KEY_FILE", str(key))
    policy = orp.OpenRouterPolicy(model="team/agent", api="chat", tool_namespace=None)
    assert policy.base_url == "https://team.example/v1" and policy._key == "team-key"
    assert policy.metadata["provider"] == "team-endpoint" and "team-key" not in json.dumps(policy.metadata)
    monkeypatch.delenv("HRC_ROBOT_ENDPOINT")
    policy = orp.OpenRouterPolicy(model="team/agent", api="chat", tool_namespace=None)
    assert policy.base_url == orp.API_BASE and policy._key == "sk-or-never-sent"
    with pytest.raises(ValueError, match="only ever sent to openrouter.ai"):
        orp.OpenRouterPolicy(model="m/x", api="chat", base_url="https://evil.example/v1")


def test_local_standin_person_hook(monkeypatch):
    from cooke.agents import openrouter_chat as orc

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-never-sent")
    monkeypatch.setenv("HRC_PERSON_URL", "http://127.0.0.1:8302/api/v1")
    chat = orc.OpenRouterChat()
    assert chat.base_url == "http://127.0.0.1:8302/api/v1" and chat.endpoint == "local-standin"
    assert chat._key != "sk-or-never-sent"
    from cooke.robot.vla_robot_seat import _QwenBrain

    planner = _QwenBrain(5).chat
    assert planner.base_url == orc.API_BASE and planner.endpoint == "openrouter"
    assert planner._key == "sk-or-never-sent"
    monkeypatch.setenv("HRC_PERSON_URL", "https://example.com/v1")
    with pytest.raises(ValueError, match="local"):
        orc.OpenRouterChat()
    monkeypatch.delenv("HRC_PERSON_URL")
    assert orc.OpenRouterChat().base_url == orc.API_BASE


def test_score_worker_rows_are_json_safe():
    from cooke.submission.score_worker import finite

    assert finite({"S": float("nan"), "x": [float("inf"), 1.0], "ok": True}) == {
        "S": None,
        "x": [None, 1.0],
        "ok": True,
    }


def _fake_out(tmp_path, robot_name="demo-vla", overrides=None):
    """An evaluate folder for the whole protocol with fake episodes (no simulator); ``overrides``: extra recorded
    caller variables of every rollout ({name: value}, also listed as environment_overrides)."""
    from cooke.runtime.run_spec import evaluation_experiment
    from cooke.submission.common import code_state, repo_root
    from cooke.submission.verify import captured_experiment, pinned_scene, pinned_source_hashes
    import yaml

    root = repo_root()
    out = tmp_path / "out"
    out.mkdir()
    shutil.copyfile(root / "robots" / robot_name / "robot.yaml", out / "robot.yaml")
    spec, sha = rs.load(out / "robot.yaml", root)
    agent, block = rs.evaluation_agent(spec)
    ledger = at.Ledger(out)
    commit = code_state(root)["commit"]
    plan = official_plan(root)
    source_hashes = pinned_source_hashes(root)
    groups = {}
    for cell in plan:
        groups.setdefault(cell[:2], []).append(cell)
    for n, ((task, mode), cells) in enumerate(groups.items(), 1):
        campaign = f"c{n:04d}-{task}-{mode}.{at.token(6)}"
        reserved = [ledger.reserve(task, mode, c[2], c[3], campaign) for c in cells]
        folder = out / "runs" / campaign
        (folder / "source").mkdir(parents=True)
        experiment = evaluation_experiment(task, mode, agent, block)
        captured = yaml.safe_dump(captured_experiment(experiment), sort_keys=False)
        (folder / "source/experiment.yaml").write_text(captured)
        from cooke.submission.common import sha256_bytes
        hashes = dict(source_hashes)
        hashes["experiment.yaml"] = sha256_bytes(captured.encode())
        external = {}
        raw_scene = (experiment.get("task") or {}).get("compiled_scene")
        if raw_scene:
            hashes["runtime_inputs/scene.xml"], assets = pinned_scene(root, raw_scene, root)
            external["task.compiled_scene"] = dict(assets_sha256=assets)
        (folder / "source/source.json").write_text(json.dumps(dict(
            code_revision=commit, dependency_root=str(root), untracked_files=[], tracked_diff_sha256=res_empty(),
            source_sha256=hashes, external_inputs=external, changed_shared_files=[],
        )))
        (folder / "campaign.json").write_text("[]")
        for row, (_, _, rollout, seed) in zip(reserved, cells):
            seed_folder = folder / f"seed-{seed}"
            seed_folder.mkdir()
            (seed_folder / "episode.json").write_text(json.dumps(dict(sim_s=100.0 + rollout)))
            (seed_folder / "case.json").write_text(
                json.dumps(dict(task=task, condition="collab", evaluation=dict(mode=mode, agent=agent)))
            )
            environment = dict(HRC_ROBOT_SPEC_SHA256=sha, HRC_VLA_URL=spec["vla"]["endpoint"], **(overrides or {}))
            record = dict(seed=seed, environment=environment)
            if overrides:
                record["environment_overrides"] = sorted(overrides)
            (seed_folder / ("process.json" if task == "fruit-skewer" else "benchmark.json")).write_text(json.dumps(record))
            ledger.finish(row["attempt_id"], 0, "complete")
    return root, out, spec, sha, plan


def res_empty():
    from cooke.submission.common import sha256_bytes

    return sha256_bytes(b"")


def _fake_scores(runs, references, root=None, **kw):
    out = []
    for r in runs:
        seed_folder = Path(r["run_dir"])
        sim = json.loads((seed_folder / "episode.json").read_text())["sim_s"]
        out.append(
            dict(
                attempt_id=r["attempt_id"],
                task=r["task"],
                seed=r["seed"],
                status="scored",
                S=sim / 200.0,
                B=0.75,
                W=0.1,
                W_blocked=0.0,
                W_waiting=0.1,
                W_fixing=0.0,
                C=0.5,
                R=2.0,
                AUC=0.5,
                success=True,
                run_dir=str(seed_folder),
                robot_timing=dict(calls=3, decisions=3, vla_calls=0, thinking_s=1.5, problems=[], n_problems=0),
                states=dict(folders={"states": dict(frames=10, physics_sha256="0" * 64)}, problems=[]),
            )
        )
    return out


def test_runtime_inventory_checks_actual_installed_versions(tmp_path):
    from importlib.metadata import version
    from cooke.submission.common import lock_problems, runtime_record

    runtime = runtime_record()
    lock = tmp_path / "requirements.txt"
    actual = version("pytest")
    lock.write_text(f"pytest=={actual}\n")
    assert lock_problems(runtime, lock) == []
    lock.write_text("pytest==0.0.0\n")
    assert lock_problems(runtime, lock) == [f"pytest must be 0.0.0 (found {actual})"]
    lock.write_text("pytest @ git+https://example.test/pytest@1\nno-such-package @ git+https://example.test/x@1\n")
    assert lock_problems(runtime, lock) == ["no-such-package must be installed from git+https://example.test/x@1"]


@pytest.fixture
def synthetic_protocol(tmp_path, monkeypatch):
    from importlib.metadata import version
    from cooke.submission import scoring, verify

    lock = tmp_path / "synthetic-requirements.txt"
    lock.write_text(f"pytest=={version('pytest')}\n")
    protocol = dict(load_protocol(ROOT), env_lock=str(lock))
    monkeypatch.setattr(verify, "load_protocol", lambda root: protocol)

    monkeypatch.setattr(scoring, "run_worker", _fake_scores)
    monkeypatch.setattr(
        scoring,
        "check_references",
        lambda refs, root=None, published=None: dict(
            passed=True,
            published="configs/references/refs-8f1f8d5b9.json",
            published_sha256="0",
            summary="fake",
            output_tail=[],
        ),
    )
    monkeypatch.setattr(scoring, "reference_rows", lambda refs, work, needed=None: [])
    monkeypatch.setattr(scoring, "checked_reference_rows",
                        lambda refs, work, needed, root: (scoring.check_references(refs, root), []))

    return protocol


def _pack(root, out, spec, sha, plan, protocol, person="qwen"):
    from cooke.submission import evaluate as ev
    from cooke.submission.common import code_state

    code = code_state(root)
    code["dirty"] = False
    return ev.pack_and_score(
        root,
        out,
        protocol,
        spec,
        sha,
        plan,
        [] if person == "qwen" else [person],
        ev.person_record(root, person, None),
        dict(passed=True),
        [],
        code,
        [],
    )


def _verify(root, archive, tmp_path, dev=False):
    from cooke.submission import verify as vf
    from cooke.submission.common import code_state

    work = tmp_path / f"w{len(list(tmp_path.glob('w*')))}"
    work.mkdir()
    return vf.verify(archive, tmp_path, root, code_state(root)["commit"], 0.0, dev, work)


def _checks(verdict):
    return {c["check"]: c["ok"] for c in verdict["checks"]}


def test_a_full_bundle_is_checked_and_passed(tmp_path, synthetic_protocol, monkeypatch):
    from cooke.submission import verify as vf

    monkeypatch.setattr(vf, "git", lambda root, *a: "" if a[0] == "status" else _git(root, *a))
    root, out, spec, sha, plan = _fake_out(tmp_path)
    archive = _pack(root, out, spec, sha, plan, synthetic_protocol)
    result = json.loads((out / "bundle" / archive.name.split(".")[0] / "result.json").read_text())
    assert not result["problems"] and len(result["rows"]) == 100
    overall = result["aggregate"]["modes"]["latency-free-comm-on"]["overall"]
    assert overall["S"] == pytest.approx(103.0 / 200.0) and overall["success"] == dict(k=25, n=25)
    verdict = _verify(root, archive, tmp_path)
    assert verdict["passed"] is True, verdict["reasons"]
    assert all(_checks(verdict).values())


def _git(root, *args):
    from cooke.submission.common import git

    return git(root, *args)


def _repack(archive, tmp_path, edit):
    """Unpack, apply ``edit(top)``, refresh nothing, pack again (a tampered bundle)."""
    work = tmp_path / f"t{len(list(tmp_path.glob('t*')))}"
    top = bd.safe_extract(archive, work, load_protocol(ROOT)["bundle"])
    edit(top)
    return bd.pack(top, work.parent / f"{work.name}.cooke.tar.gz", top=top.name)


def _relist(top):
    manifest = json.loads((top / "manifest.json").read_text())
    manifest["files"] = bd.file_list(top)
    (top / "manifest.json").write_text(json.dumps(manifest))


def test_tampered_bundles_fail(tmp_path, synthetic_protocol, monkeypatch):
    from cooke.submission import verify as vf

    monkeypatch.setattr(vf, "git", lambda root, *a: "" if a[0] == "status" else _git(root, *a))
    root, out, spec, sha, plan = _fake_out(tmp_path)
    archive = _pack(root, out, spec, sha, plan, synthetic_protocol)

    def missing_asset_check(top):
        path = next((top / "runs").glob("*/source/source.json"))
        source = json.loads(path.read_text())
        del source["changed_shared_files"]
        path.write_text(json.dumps(source))
        _relist(top)

    verdict = _verify(root, _repack(archive, tmp_path, missing_asset_check), tmp_path)
    assert not _checks(verdict)["settings"] and _checks(verdict)["files"]

    def better(top):
        result = json.loads((top / "result.json").read_text())
        result["rows"][0]["S"] += 0.01
        (top / "result.json").write_text(json.dumps(result))
        _relist(top)

    verdict = _verify(root, _repack(archive, tmp_path, better), tmp_path)
    assert not _checks(verdict)["rescore"] and _checks(verdict)["files"] and verdict["passed"] is False

    def silent_edit(top):
        (top / "result.json").write_text((top / "result.json").read_text().replace('"B": 0.75', '"B": 0.5', 1))

    assert not _checks(_verify(root, _repack(archive, tmp_path, silent_edit), tmp_path))["files"]

    def drop_attempt(top):
        lines = (top / "attempts.jsonl").read_bytes().split(b"\n")
        (top / "attempts.jsonl").write_bytes(b"\n".join(lines[:3] + lines[4:]))
        _relist(top)

    assert not _checks(_verify(root, _repack(archive, tmp_path, drop_attempt), tmp_path))["attempts"]

    def extra_run(top):
        campaign = next((top / "runs").iterdir())
        shutil.copytree(next(campaign.glob("seed-*")), campaign / "seed-999")
        _relist(top)

    assert not _checks(_verify(root, _repack(archive, tmp_path, extra_run), tmp_path))["attempts"]

    def person_thinking(top):
        campaign = next((top / "runs").iterdir())
        path = campaign / "source/experiment.yaml"
        path.write_text(path.read_text().replace("reasoning: 'off'", "reasoning: 'on'"))
        _relist(top)

    assert not _checks(_verify(root, _repack(archive, tmp_path, person_thinking), tmp_path))["settings"]


def test_a_development_bundle_never_passes(tmp_path, synthetic_protocol, monkeypatch):
    from cooke.submission import verify as vf

    monkeypatch.setattr(vf, "git", lambda root, *a: "" if a[0] == "status" else _git(root, *a))
    root, out, spec, sha, plan = _fake_out(tmp_path)
    archive = _pack(root, out, spec, sha, plan, synthetic_protocol, person="standin")
    strict = _verify(root, archive, tmp_path)
    assert strict["integrity_ok"] and not strict["eligible"] and strict["passed"] is False
    dev = _verify(root, archive, tmp_path, dev=True)
    assert dev["integrity_ok"] and dev["passed"] is False


def test_the_kits_record_switches_are_not_caller_options(tmp_path, synthetic_protocol, monkeypatch):
    """A rollout that recorded the kit's own record switches (evaluate's COOKE_RECORD and the record files it names)
    passes the settings check; any other recorded caller option is still rejected."""
    from cooke.submission import verify as vf

    monkeypatch.setattr(vf, "git", lambda root, *a: "" if a[0] == "status" else _git(root, *a))
    switches = dict(COOKE_RECORD="1", COOKE_CHAT_LOG="out/chat_calls.jsonl", COOKE_WALL_EVENTS="out/wall_events.jsonl")
    assert set(switches) == vf.RECORD_SWITCHES
    for name, overrides, ok in (("ok", switches, True), ("bad", dict(switches, COOKE_FOO="1"), False)):
        folder = tmp_path / name
        folder.mkdir()
        root, out, spec, sha, plan = _fake_out(folder, overrides=overrides)
        archive = _pack(root, out, spec, sha, plan, synthetic_protocol)
        dev = _verify(root, archive, folder, dev=True)
        assert _checks(dev)["settings"] is ok, dev["reasons"]
        unexpected = [r for r in dev["reasons"] if "unexpected caller options" in r]
        assert all("['COOKE_FOO']" in r for r in unexpected) and bool(unexpected) is not ok


def test_the_protocol_file_and_plan():
    protocol = load_protocol(ROOT)
    plan = official_plan(ROOT)
    assert len(plan) == 100 and protocol["person"]["reasoning"] == "off"
    assert len({c[:3] for c in plan}) == 100
    import yaml

    settings = yaml.safe_load((ROOT / "configs/benchmark/settings.yaml").read_text())
    assert set(protocol["modes"]) == set(settings["modes"]) and settings["human"]["reasoning"] == "off"
    assert os.path.isfile(ROOT / protocol["references"]) and os.path.isfile(ROOT / protocol["env_lock"])


def _trace(folder, rows):
    path = folder / "robot/model_policy/layout_1/trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_robot_timing_rules(tmp_path):
    from cooke.submission.records import timing_summary

    call = lambda k, t, a, lat, mode: dict(
        kind="decision", k=k, t_issue=t, t_apply=a, latency_s=lat, timing=[mode, None]
    )  # noqa: E731
    free = tmp_path / "free"
    _trace(free, [call(0, 0.0, 0.0, 3.2, "free"), dict(kind="result", sim_t=0.5), call(1, 2.0, 2.0, 1.1, "free")])
    out = timing_summary(free, "free")
    assert out["calls"] == 2 and out["n_problems"] == 0 and out["thinking_s"] == pytest.approx(4.3)
    assert timing_summary(free, "charged")["n_problems"] == 4
    late = tmp_path / "late"
    _trace(late, [call(0, 0.0, 0.5, 0.2, "free")])
    assert "after it was asked" in timing_summary(late, "free")["problems"][0]
    charged = tmp_path / "charged"
    vla = dict(kind="vla_call", k=0, t_issue=4.0, t_apply=4.16, latency_s=0.16, timing=["charged", None], infer_s=0.1)
    _trace(charged, [call(0, 0.0, 3.3, 3.2, "charged"), vla])
    out = timing_summary(charged, "charged")
    assert out["n_problems"] == 0 and out["vla_calls"] == 1 and out["max_wait_past_due_s"] == pytest.approx(0.1)
    early = tmp_path / "early"
    _trace(early, [call(0, 0.0, 1.0, 3.2, "charged")])
    assert "before its due time" in timing_summary(early, "charged")["problems"][0]


def _states(folder, times, sim_s, extra=None, origin=0.5):
    import numpy as np

    states = folder / "episode/states"
    states.mkdir(parents=True, exist_ok=True)
    (folder / "episode/episode.json").write_text(json.dumps(dict(sim_s=sim_s)))
    chunks = []
    for n, part in enumerate(np.array_split(np.asarray(times, float), 2)):
        name = f"chunk-{n:05d}.npz"
        arrays = dict(
            time=part, qpos=np.zeros((len(part), 3)), qvel=np.zeros((len(part), 3)), ctrl=np.zeros((len(part), 2)),
            act=np.empty((len(part), 0)), mocap_pos=np.empty((len(part), 0, 3)),
            mocap_quat=np.empty((len(part), 0, 4)), eq_active=np.empty((len(part), 0))
        )
        arrays.update((extra or {}).get(n, {}))
        np.savez(states / name, **arrays)
        chunks.append(name)
    (states / "manifest.json").write_text(
        json.dumps(
            dict(
                format=1,
                state_hz=10.0,
                time_origin_s=origin,
                chunks=chunks,
                data_fields=["qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "eq_active"],
                frames=len(times),
            )
        )
    )
    return states


def test_states_are_read_without_pickle_and_checked(tmp_path):
    import numpy as np

    from cooke.submission.records import states_summary, timing_against_states

    times = [0.5 + 0.1 * i for i in range(21)]
    good = tmp_path / "good"
    _states(good, times, sim_s=2.0)
    out = states_summary(good, 10.0)
    assert not out["problems"] and out["folders"]["episode/states"]["frames"] == 21
    again = tmp_path / "again"
    _states(again, times, sim_s=2.0)
    assert out["folders"] == states_summary(again, 10.0)["folders"]
    short = tmp_path / "short"
    _states(short, times, sim_s=9.0)
    assert any("span" in p for p in states_summary(short, 10.0)["problems"])
    pickled = tmp_path / "pickled"
    _states(pickled, times, sim_s=2.0, extra={1: dict(qpos=np.array([object()] * 10, dtype=object))})
    assert states_summary(pickled, 10.0)["problems"]
    calls = [dict(kind="decision", k=0, t_apply=1.0), dict(kind="decision", k=1, t_apply=30.0)]
    assert len(timing_against_states(calls, out)) == 1


def test_render_model_compatibility():
    from cooke.submission.render import compatible

    ours = dict(nq=40, nmocap=2, ngeom=500, render_nq=40)
    assert compatible(ours, dict(nq=40, nmocap=2, max_geom_index=1999)) == []
    assert len(compatible(ours, dict(nq=41, nmocap=1, max_geom_index=2000))) == 3


def test_manifest_hardware_has_no_host_name():
    import platform

    from cooke.submission.common import hardware

    out = hardware()
    assert out["cpus"] and "gpus" in out and platform.node() not in json.dumps(out)


@pytest.mark.parametrize("name", ["HF_TOKEN", "MY_API_TOKEN", "PATH", "HRC_ROBOT_KEY", "PAIR_KEY", "my_key", "KEY"])
def test_key_env_is_refused_by_the_team_check_as_by_replay(name):
    text = f"version: 1\nname: x\ntrack: agent\nagent: {{endpoint: 'https://h/v1', model: a/m, key_env: {name}}}"
    with pytest.raises(rs.RobotSpecError, match="NAME_KEY"):
        rs.parse(text, ROOT)
    with pytest.raises(ValueError, match="agent.key_env"):
        rc.check_key_env(name)
