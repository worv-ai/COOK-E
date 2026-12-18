"""Build fruit benchmark commands for the existing campaign executor."""

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SUPPORTED = {
    "scenario", "script", "task_information", "qwen_endpoint", "qwen_model", "qwen_url",
    "robot_model", "sim_cap_s", "wall_cap_min", "robot_calls", "timing", "human_timing", "state_hz", "task_setup",
    "robot_api_model", "robot_replan_s", "robot_image_max_bytes", "robot_prompt",
    "benchmark_setting",
    "sim_cap_solo_x", "solo_reference", "end_when_done",
    "qwen_reasoning", "human_max_tokens", "qwen_sampling", "qwen_provider", "qwen_send_seed", "qwen_max_cost_usd",
    "human_decisions", "dialogue_enabled", "evaluation_mode", "evaluation_agent", "task_flags", "person_views",
    "idle_ask_s", "wake_skill_end", "human_wake_message", "robot_wake_message", "initial_order", "initial_gap_s",
    "robot_image_window", "robot_text_trim", "robot_reasoning_trim", "robot_text_window", "robot_infra_retries",
    "robot_max_cost_usd",
    "at_robot_call_cap", "success_hold_s",
}
ROBOT_ROUTES = {"gemini-openrouter": "google/gemini-4-argon",
                "astra": "openai/gpt-6-astra", "opus-openrouter": "anthropic/claude-opus-5.5",
                "fable-openrouter": "anthropic/claude-fable-5.2"}  # fmt: skip
PAID_ROUTES = ("astra", "gemini-openrouter", "opus-openrouter", "fable-openrouter")
OPENROUTER_HUMAN = "qwen/qwen3.5-27b"


def human_arguments(spec):
    """The fruit runner's human flags: the local server, or every OpenRouter setting explicit."""
    decisions = ["--human-decisions", str(spec["human_decisions"])] if spec.get("human_decisions") else []
    if spec.get("qwen_endpoint") != "openrouter":
        return ["--qwen-url", spec["qwen_url"], *decisions]
    return [
        "--human-endpoint", "openrouter", "--human-model", spec["qwen_model"],
        "--human-reasoning", spec.get("qwen_reasoning", "off"),
        "--human-max-tokens", str(spec.get("human_max_tokens", 400)),
        "--human-sampling", json.dumps(spec.get("qwen_sampling")),
        "--human-provider", json.dumps(spec.get("qwen_provider")),
        "--human-send-seed" if spec.get("qwen_send_seed", True) else "--no-human-send-seed",
        "--human-max-cost-usd", f"{spec.get('qwen_max_cost_usd', 0):g}",
        *decisions,
    ]  # fmt: skip


PAIR_QWEN_FLAGS = ROOT / "configs/tasks/fruit-skewer/pair_qwen_profile.yaml"


def pair_qwen_flags(path=PAIR_QWEN_FLAGS):
    """The FRUIT_PAIR_* flags of the two-person Qwen host (the pair scene, person 1's sticks), from their profile."""
    import yaml

    flags = (yaml.safe_load(path.read_text()) or {}).get("fruit_flags") or {}
    if not flags or any(not k.startswith("FRUIT_PAIR_") or not isinstance(v, str) for k, v in flags.items()):
        raise ValueError(f"{PAIR_QWEN_FLAGS.name} must hold string FRUIT_PAIR_* flags only")
    return dict(flags)


def command(condition, seed, out, spec, *, environ=None, root=ROOT):
    """Return argv, environment and provenance without importing a simulator."""
    if condition not in ("solo", "pair", "collab", "robot-alone", "pair-qwen"):
        raise ValueError("fruit benchmarks support solo, pair, collab, robot-alone and pair-qwen")
    unsupported = set(spec) - SUPPORTED
    if unsupported:
        raise ValueError(f"unsupported fruit experiment settings: {sorted(unsupported)}")
    if not {"scenario", "script", "sim_cap_s", "wall_cap_min"} <= set(spec):
        raise ValueError("fruit experiment requires task.scene, task.recipe and both time limits")
    if spec["sim_cap_s"] <= 0 or spec["wall_cap_min"] <= 0:
        raise ValueError("fruit time limits must be positive")
    if spec.get("state_hz", 10) != 10:
        raise ValueError("existing fruit runners record at 10 Hz; other rates are not implemented")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    scene, recipe = Path(spec["scenario"]).resolve(), Path(spec["script"]).resolve()
    if not scene.is_file() or not recipe.is_file():
        raise ValueError("fruit scene and recipe must exist")
    env = dict(os.environ if environ is None else environ)
    for key in ("COOKE_INFERENCE_URL", "COOKE_INFERENCE_TOKEN", "COOKE_EPISODE"):
        env.pop(key, None)
    env.update(FRUIT_SCENARIO=str(scene), FRUIT_SCRIPT=str(recipe), BENCHMARK_SEED=str(seed))
    if condition == "pair-qwen":
        env.update(pair_qwen_flags(root / PAIR_QWEN_FLAGS.relative_to(ROOT)))
    runner = {"pair": "pair_run.py", "pair-qwen": "pair_qwen.py"}
    argv = [sys.executable, str(root / "scripts/run/fruit_skewer" / runner.get(condition, "episode.py"))]
    if condition not in runner:
        argv += ["--condition", {"collab": "robot", "robot-alone": "robot-alone"}.get(condition, "solo")]
    sim_cap = spec["sim_cap_s"]
    if spec.get("sim_cap_solo_x"):
        ref = root / (spec.get("solo_reference") or "") / f"seed-{seed}" / "episode.json"
        if not spec.get("solo_reference") or not ref.is_file():
            raise ValueError(f"limits.simulation_solo_x needs limits.solo_reference with seed-{seed}/episode.json")
        sim_cap = min(sim_cap, round(float(spec["sim_cap_solo_x"]) * float(json.loads(ref.read_text())["sim_s"]), 1))
    elif spec.get("solo_reference"):
        raise ValueError("limits.solo_reference is used only with limits.simulation_solo_x")
    argv += ["--seed", str(seed), "--out", str(out), "--sim-cap-s", str(sim_cap),
             "--wall-cap-min", str(spec["wall_cap_min"])]
    if spec.get("task_setup"):
        argv += ["--task-setup", spec["task_setup"]]
    if condition not in ("collab", "robot-alone", "pair-qwen") and set(spec) & {"robot_api_model", "robot_replan_s",
                                                                                "robot_image_max_bytes", "robot_prompt"}:
        raise ValueError("robot settings apply to fruit collab and robot-alone only")
    if condition == "robot-alone":
        route = spec.get("robot_model")
        if route not in ROBOT_ROUTES or spec.get("robot_api_model") != ROBOT_ROUTES[route]:
            raise ValueError(f"fruit robot-alone implements {', '.join(ROBOT_ROUTES)} by name")
        if set(spec) & {"qwen_endpoint", "qwen_model", "qwen_url"}:
            raise ValueError("fruit robot-alone has no human model; remove agents.human")
        if not spec.get("robot_calls") or not spec.get("robot_prompt"):
            raise ValueError("fruit robot-alone requires an explicit robot call limit and prompt profile")
        argv += ["--robot-model", route, "--robot-calls", str(spec["robot_calls"]),
                 "--timing", spec.get("timing", "free"),
                 "--task-information", spec.get("task_information", "private-recipe"),
                 "--at-robot-call-cap", "freeze"]
    if condition == "pair-qwen":
        if spec.get("qwen_endpoint") != "openrouter" or spec.get("qwen_model") != OPENROUTER_HUMAN or spec.get("qwen_url"):
            raise ValueError(f"fruit pair-qwen requires the OpenRouter human {OPENROUTER_HUMAN}")
        if spec.get("timing", "free") == "charged":
            raise ValueError("fruit pair-qwen runs latency-free only (a person's thinking is free)")
        argv += [*human_arguments(spec), "--task-information", spec.get("task_information", "private-recipe"),
                 "--talk", "on" if spec.get("dialogue_enabled", True) else "off"]
        if spec.get("success_hold_s") is not None:
            argv += ["--success-hold-s", f"{spec['success_hold_s']:g}"]
        if env.get("HRC_REHEARSAL") == "1":
            argv += ["--human-rehearsal"]
    if condition == "collab":
        from cooke.robot.model_robot_vla import agent_route, is_vla

        route = spec.get("robot_model")
        vla_free = is_vla(route) and agent_route(route) is None
        route = agent_route(route) if is_vla(route) and not vla_free else route
        openrouter_human = spec.get("qwen_endpoint") == "openrouter"
        if not (openrouter_human or spec.get("qwen_endpoint") == "local") or (route not in ROBOT_ROUTES and not vla_free):
            raise ValueError(f"fruit collab implements local Qwen + {', '.join(ROBOT_ROUTES)}, "
                             "without the API queue")
        submitted = bool(env.get("HRC_ROBOT_SPEC_SHA256")) and route in PAID_ROUTES and spec.get("robot_api_model")
        if not vla_free and not submitted and spec.get("robot_api_model") != ROBOT_ROUTES[route]:
            raise ValueError(f"fruit collab {route} requires robot api_model {ROBOT_ROUTES[route]}")
        if openrouter_human:
            if spec.get("qwen_model") != OPENROUTER_HUMAN or spec.get("qwen_url"):
                raise ValueError(f"fruit collab on OpenRouter requires {OPENROUTER_HUMAN} and no local URL")
        elif spec.get("qwen_model") != "qwen3.5-9b-local" or not spec.get("qwen_url"):
            raise ValueError("fruit collab requires qwen3.5-9b-local and its local service URL")
        if not spec.get("robot_calls"):
            raise ValueError("fruit collab requires an explicit robot call limit")
        argv += ["--robot-model", spec["robot_model"], *human_arguments(spec),
                 "--robot-calls", str(spec["robot_calls"]), "--timing", spec.get("timing", "free"),
                 "--task-information", spec.get("task_information", "private-recipe"),
                 "--at-robot-call-cap", "freeze"]
        if spec.get("benchmark_setting"):
            from cooke.runtime.run_spec import benchmark_setting

            setting, information, _ = benchmark_setting(spec["benchmark_setting"])
            if spec.get("task_information", information) != information:
                raise ValueError(f"benchmark setting {setting} requires task.information {information}")
            argv[argv.index("--task-information") + 1] = information
            argv += ["--setting", setting]
        if spec.get("end_when_done"):
            argv += ["--end-when-done"]
        if env.get("HRC_REHEARSAL") == "1":
            argv[argv.index("--robot-model") + 1] = "scripted"
            argv += ["--human-rehearsal"]
        elif env.get("HRC_IDLE_ROBOT") == "1":
            argv[argv.index("--robot-model") + 1] = "scripted"
        elif env.get("HRC_HUMAN_STANDIN") == "1":
            argv += ["--human-rehearsal"]
        if spec.get("evaluation_mode"):
            argv += ["--end-when-done", "--success-hold-s", f"{spec['success_hold_s']:g}"]
            if not spec["dialogue_enabled"]:
                argv += ["--setting", "shared", "--talk", "off"]
            env["ROBOT_TALK"] = "on" if spec["dialogue_enabled"] else "off"
            argv += ["--robot-image-window", str(spec["robot_image_window"])] if spec.get("robot_image_window") else []
            argv += ["--robot-infra-retries", str(spec["robot_infra_retries"]),
                     "--robot-max-cost-usd", f"{spec['robot_max_cost_usd']:g}"]
            argv += ["--robot-text-trim"] if spec.get("robot_text_trim") else []
            argv += ["--robot-reasoning-trim"] if spec.get("robot_reasoning_trim") else []
            argv += ["--robot-text-window", str(spec["robot_text_window"])] if spec.get("robot_text_window") else []
    elif spec.get("benchmark_setting"):
        raise ValueError("fruit benchmark.setting applies to collab only")
    if spec.get("end_when_done") and condition != "collab":
        raise ValueError("fruit limits.end_when_done applies to collab only")
    if condition in ("solo", "pair") and spec.get("success_hold_s") is not None:
        argv += (["--end-when-done"] if condition == "solo" else []) + ["--success-hold-s", f"{spec['success_hold_s']:g}"]
    if condition in ("collab", "robot-alone"):
        if spec.get("robot_api_model"):
            argv += ["--robot-api-model", spec["robot_api_model"]]
        if spec.get("robot_replan_s"):
            argv += ["--robot-replan-s", str(spec["robot_replan_s"])]
        if spec.get("robot_image_max_bytes"):
            argv += ["--robot-image-max-bytes", str(spec["robot_image_max_bytes"])]
        if spec.get("robot_prompt"):
            prompt = Path(spec["robot_prompt"]).resolve()
            if not prompt.is_file():
                raise ValueError("fruit robot prompt profile must exist")
            argv += ["--robot-prompt", str(prompt)]
    if condition == "collab":
        robot = spec["robot_model"]
        if "--robot-model" in argv and argv[argv.index("--robot-model") + 1] == "scripted":
            robot = "scripted"
        elif not is_vla(robot):
            robot = "endpoint-robot" if env.get("HRC_ROBOT_ENDPOINT") else "openrouter-robot"
        person = "openrouter-qwen" if openrouter_human else "local-qwen"
        if "--human-rehearsal" in argv:
            person = "standin"
        elif env.get("HRC_PERSON_URL"):
            person = "local-qwen"
        transport = f"{person}-and-{robot}"
    else:
        transport = {"pair-qwen": "openrouter-qwen-x2", "robot-alone": "openrouter-robot"}.get(condition, "state-engine")
    provenance = dict(
        task="fruit-skewer", condition=condition, seed=seed, settings=spec,
        scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
        recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
        controller_flags={key: value for key, value in env.items() if key.startswith("FRUIT_")},
        transport=transport,
        recording_state_hz=10, simulation_success=None,
    )
    return argv, env, provenance


def save_provenance(out, provenance, experiment):
    out = Path(out)
    (out / "resolved_experiment.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (out / "experiment.yaml").write_bytes(Path(experiment).read_bytes())
