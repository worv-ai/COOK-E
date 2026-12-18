"""Campaign routing must isolate assistance and capture external scene inputs."""

import json
import subprocess

import pytest
import yaml

from scripts.run.canape import campaign
from scripts.run.canape.launch import experiment_spec
from cooke.runtime.run_source import freeze_source


def command(condition, layout, out, validate=False, pnp_fallback=False, seed=None, experiment=None, setting=None):
    return campaign.command(
        condition, layout, out, validate, pnp_fallback, seed, experiment, setting, experiment_spec(experiment)
    )


def experiment(tmp_path):
    asset = tmp_path / "mesh.obj"
    asset.write_text("v 0 0 0\n")
    scene = tmp_path / "scene.xml"
    scene.write_text(f'<mujoco><asset><mesh file="{asset}"/></asset></mujoco>')
    spec = tmp_path / "experiment.yaml"
    spec.write_text(yaml.safe_dump({
        "version": 1, "task": {"family": "canape", "compiled_scene": str(scene)},
        "limits": {"simulation_s": 71, "wall_minutes": 8}, "recording": {"state_hz": 5},
    }))
    return spec, scene, asset


@pytest.mark.parametrize("condition,people", [("solo", "1"), ("pair", "2")])
def test_human_only_route_preserves_limits_and_clears_inherited_overrides(tmp_path, monkeypatch, condition, people):
    spec, _, _ = experiment(tmp_path)
    monkeypatch.setenv("PAIR_CANAPE_ATOMIC", "H1")
    monkeypatch.setenv("COOKE_ORIGINAL_PNP_DIRECT", "1")
    argv, env, meta = command(condition, None, tmp_path / "out", validate=True, seed=7, experiment=spec)
    assert env["CANAPE_PEOPLE"] == people
    assert env["HUMAN_CHOICE_MODE"] == "engine"
    assert env["PAIR_STATE_HZ"] == "5"
    assert env["PAIR_CAP"] == "71" and env["PAIR_WALL_CAP"] == "480"
    assert "--validate" in argv and argv[argv.index("--seed") + 1] == "7"
    assert "PAIR_CANAPE_ATOMIC" not in env and "COOKE_ORIGINAL_PNP_DIRECT" not in env
    assert meta["task_family"] == "canape"
    assert argv[argv.index("--out") + 1] == str(tmp_path / "out/episode")


@pytest.mark.parametrize("condition", ["solo", "pair"])
def test_requested_physics_workers_survive_campaign_sanitizing(tmp_path, monkeypatch, condition):
    spec, _, _ = experiment(tmp_path)
    monkeypatch.setenv("PAIR_PHYSICS_THREADS", "3")
    monkeypatch.setenv("PAIR_PHYSICS_DT", ".1")
    _, env, meta = command(condition, None, tmp_path / "out", experiment=spec)
    assert env["PAIR_PHYSICS_THREADS"] == "3"
    assert "PAIR_PHYSICS_DT" not in env
    assert meta["configuration"]["physics_worker_threads"] == 3


def test_negative_physics_workers_are_rejected_before_launch(tmp_path, monkeypatch):
    spec, _, _ = experiment(tmp_path)
    monkeypatch.setenv("PAIR_PHYSICS_THREADS", "-1")
    with pytest.raises(ValueError, match="nonnegative"):
        command("solo", None, tmp_path / "out", experiment=spec)


def test_explicit_temporal_plan_reuses_shared_dispatch_without_leaking_shell_plan(tmp_path, monkeypatch):
    spec, _, _ = experiment(tmp_path)
    monkeypatch.setenv("PAIR_PLAN", "inherited-unrelated-plan.yaml")
    _, env, _ = command("pair", None, tmp_path / "out", experiment=spec)
    assert "PAIR_PLAN" not in env
    plan = tmp_path / "plan.yaml"
    plan.write_text("version: 1\ntasks: []\n")
    data = yaml.safe_load(spec.read_text())
    data["schedule"] = {"human": {"plan": str(plan)}}
    spec.write_text(yaml.safe_dump(data))
    _, env, _ = command("pair", None, tmp_path / "out", experiment=spec)
    assert env["PAIR_PLAN"] == str(plan)


@pytest.mark.parametrize("overrides", [dict(layout="long"), dict(pnp_fallback=True)])
def test_robot_and_unmatched_layout_cannot_receive_human_snap(tmp_path, overrides):
    spec, _, _ = experiment(tmp_path)
    kwargs = dict(condition="solo", layout=None, out=tmp_path / "out", experiment=spec)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match="human-only"):
        command(**kwargs)


def test_canape_collab_requires_an_explicit_benchmark_setting(tmp_path):
    spec, _, _ = experiment(tmp_path)
    with pytest.raises(ValueError, match="--setting private, shared or shared_talk"):
        command("collab", None, tmp_path / "out", experiment=spec)


def test_external_compiled_scene_is_copied_and_assets_fingerprinted(tmp_path):
    spec, scene, asset = experiment(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "scripts").mkdir()
    (root / "scripts/entry.py").write_text("pass\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], cwd=root, check=True)
    frozen = freeze_source(root, tmp_path / "frozen", spec)
    assert (frozen / "runtime_inputs/scene.xml").read_bytes() == scene.read_bytes()
    manifest = json.loads((frozen / "source.json").read_text())
    assert str(asset) in manifest["external_inputs"]["task.compiled_scene"]["assets_sha256"]
    scene.write_text("changed")
    assert (frozen / "runtime_inputs/scene.xml").read_text().startswith("<mujoco>")
    assert yaml.safe_load((frozen / "experiment.yaml").read_text())["task"]["compiled_scene"] == "runtime_inputs/scene.xml"




@pytest.mark.parametrize("condition", ["solo", "pair"])
def test_success_hold_reaches_the_human_runtime(tmp_path, monkeypatch, condition):
    """limits.success_hold_s (2 s on every task) replaces the V47 runtime's 30 s; unset keeps it."""
    spec, _, _ = experiment(tmp_path)
    monkeypatch.setenv("CANAPE_SUCCESS_HOLD_S", "99")
    _, env, _ = command(condition, None, tmp_path / "out", experiment=spec)
    assert "CANAPE_SUCCESS_HOLD_S" not in env
    data = yaml.safe_load(spec.read_text())
    data["limits"]["success_hold_s"] = 2
    spec.write_text(yaml.safe_dump(data))
    _, env, _ = command(condition, None, tmp_path / "out", experiment=spec)
    assert env["CANAPE_SUCCESS_HOLD_S"] == "2"


def test_human_visible_run_sets_the_hold_for_pair_run(monkeypatch):
    import runpy
    from contextlib import nullcontext
    from scripts.run.canape import human_episode, human_visible_run

    seen = []
    monkeypatch.setattr(human_episode, "main", lambda people, run: run(object()))
    monkeypatch.setattr(human_visible_run, "human_stack_scope", nullcontext)
    monkeypatch.setattr(runpy, "run_module", lambda name, *a, **k: seen.append(__import__("os").environ.get("PAIR_SUCCESS_HOLD_S")))
    monkeypatch.setenv("CANAPE_PEOPLE", "1")
    monkeypatch.setenv("PAIR_SUCCESS_HOLD_S", "30")
    monkeypatch.setenv("CANAPE_SUCCESS_HOLD_S", "2")
    human_visible_run.main()
    assert seen == ["2"]
