"""Canape condition adapter; campaign_run remains the sole process owner."""

import json
import os
from pathlib import Path
import sys

from cooke.human import contact_rules

ROOT = Path(__file__).resolve().parents[3]
from scripts.run.canape.recipe_script import RECIPE, SCRIPTS

RECIPES = SCRIPTS


def recipe_of(spec):
    """The scenario script an experiment names (task.recipe), relative to the repository; the benchmark's by default."""
    if "script" not in spec:
        return RECIPE
    for relative in RECIPES:
        if Path(spec["script"]).resolve() == (ROOT / relative).resolve():
            return relative
    raise ValueError(f"Current canape assistance requires one of {RECIPES}")


MACHINE_SETTINGS = ("COOKE_MODEL_CACHE", "PAIR_FFMPEG", "PAIR_FONT")
TASK_PREFIXES = ("PAIR_", "COOKE_", "CANAPE_")


def inherited_env(environ, keep=()) -> dict:
    """``environ`` without the inherited task settings (TASK_PREFIXES), keeping the machine settings, ``keep`` and the
    submission kit's own record and replay switches (run_env.KIT_SWITCHES) and the machine and run plumbing
    (run_env.RUN_PLUMBING)."""
    from cooke.runtime.run_env import KIT_SWITCHES, RUN_PLUMBING

    kept = set(MACHINE_SETTINGS) | set(keep) | KIT_SWITCHES | RUN_PLUMBING
    return {key: value for key, value in environ.items() if not key.startswith(TASK_PREFIXES) or key in kept}
COLLAB_KEYS = {
    "qwen_model": "HUMAN_MODEL", "robot_model": "ROBOT_MODEL", "robot_api_model": "ROBOT_API_MODEL",
    "robot_calls": "ROBOT_CALLS", "human_decisions": "HUMAN_DECISIONS", "robot_replan_s": "ROBOT_REPLAN_S",
    "idle_ask_s": "HUMAN_IDLE_S", "initial_order": "INITIAL_ORDER",
    "robot_image_max_bytes": "ROBOT_IMAGE_MAX_BYTES",
    "robot_max_cost_usd": "EPISODE_MAX_USD", "qwen_max_cost_usd": "HUMAN_MAX_USD", "qwen_reasoning": "HUMAN_REASONING",
    "human_max_tokens": "HUMAN_MAX_TOKENS", "qwen_send_seed": "HUMAN_SEND_SEED", "robot_infra_retries": "ROBOT_INFRA_RETRIES",
    "robot_prompt": "ROBOT_POLICY", "success_hold_s": "SUCCESS_HOLD_S",
    "robot_image_window": "ROBOT_IMAGE_WINDOW", "robot_text_window": "ROBOT_TEXT_WINDOW",
    "robot_text_trim": "ROBOT_TEXT_TRIM", "robot_reasoning_trim": "ROBOT_REASONING_TRIM",
}
EVALUATION_KEYS = {"dialogue_enabled", "task_information", "evaluation_mode", "evaluation_agent", "person_views",
                   "wake_skill_end", "human_wake_message", "robot_wake_message", "initial_gap_s",
                   "at_robot_call_cap", "qwen_sampling", "qwen_provider"}


def collab_command(out, validate, seed, experiment, setting, spec, partner="robot"):
    """Qwen human + YAM model robot on the V47 human runtime (collab_visible_run.py). ``partner="person"``: the Qwen
    H-H condition (pair-qwen), two model persons, each the H+R person, and no robot; latency-free only."""
    pair = partner == "person"
    if setting not in (("shared", "shared_talk") if pair else ("private", "shared", "shared_talk")):
        raise ValueError("Canape collaboration requires --setting private, shared or shared_talk"
                         + (" (pair-qwen: shared or shared_talk)" if pair else ""))
    if pair and spec.get("timing", "free") == "charged":
        raise ValueError("pair-qwen runs latency-free only (human thinking is free; there is no robot)")
    if validate:
        raise ValueError("Canape collaboration validation runs as a short capped pilot, not --validate")
    allowed = {"task_family", "compiled_scene", "script", "sim_cap_s", "wall_cap_min", "state_hz", "qwen_endpoint",
               "timing", "human_timing", "robot_plate_guard", *COLLAB_KEYS, *EVALUATION_KEYS}
    if set(spec) - allowed:
        raise ValueError(f"Unsupported canape collaboration settings: {sorted(set(spec) - allowed)}")
    if spec.get("qwen_endpoint", "openrouter") != "openrouter" or spec.get("timing", "free") not in ("free", "charged"):
        raise ValueError("Canape collaboration uses the OpenRouter human; the robot is freeze or charged")
    if "compiled_scene" not in spec or not Path(spec["compiled_scene"]).is_file():
        raise ValueError("Canape requires task.compiled_scene pointing to the approved compiled XML")
    guard = spec.get("robot_plate_guard") or os.environ.get("PAIR_ROBOT_PLATE_GUARD_KIND") or "legacy"
    if guard not in ("legacy", "mesh"):
        raise ValueError(f"robot_plate_guard must be legacy or mesh, not {guard!r}")
    env = inherited_env(os.environ, keep=("CANAPE_COLLAB_LIVE_VIEWS",))
    seed = int(env.get("BENCHMARK_SEED", "0")) if seed is None else seed
    env.update(CANAPE_PEOPLE="2" if pair else "1", BENCHMARK_SEED=str(seed), CANAPE_COLLAB_SETTING=setting,
               CANAPE_SCRIPT=recipe_of(spec), PAIR_PHYSICS_THREADS=str(int(os.environ.get("PAIR_PHYSICS_THREADS", "0"))),
               PAIR_ROBOT_PLATE_GUARD_KIND=guard)
    if pair:
        env["CANAPE_COLLAB_PARTNER"] = "person"
    for key, name in COLLAB_KEYS.items():
        if key in spec and spec[key] is not None:
            env["CANAPE_COLLAB_" + name] = str(spec[key])
    env["CANAPE_COLLAB_ROBOT_TIMING"] = "charged" if spec.get("timing") == "charged" else "freeze"
    if spec.get("evaluation_mode"):
        env.update(CANAPE_COLLAB_ROBOT_MAX_TURNS="0", CANAPE_COLLAB_ROBOT_END="still",
                   CANAPE_COLLAB_CALL_RESERVATION_USD="0",
                   CANAPE_COLLAB_HUMAN_SAMPLING=json.dumps(spec["qwen_sampling"]),
                   CANAPE_COLLAB_HUMAN_PROVIDER=json.dumps(spec["qwen_provider"]))
    sim_cap = str(spec.get("sim_cap_s", 900))
    wall_cap = str(spec.get("wall_cap_min", 480) * 60)
    argv = [sys.executable, "-m", "scripts.run.canape.collab_visible_run",
            "--scene", spec["compiled_scene"], "--out", str(out / "episode"),
            "--seed", str(seed), "--sim-cap-s", sim_cap, "--wall-cap-s", wall_cap]
    requested = {k: v for k, v in env.items() if k.startswith("CANAPE_COLLAB_")}
    if pair:
        return argv, env, dict(
            task_family="canape", condition="pair-qwen", setting=setting, layout="approved-compiled-scene",
            configuration={"people": 2, "robot": None, "human": "the H+R model person, twice (person seats)",
                           "human_assistance": "V47 human-only (actors person, person:other)"},
            executor="shared HumanTaskExecutor (both persons)", seed=seed, argv=argv,
            experiment=str(experiment), experiment_settings=spec, requested_collab_env=requested,
            collision_policy=contact_rules.describe(),
            caveat="Human-only V47 certificates do not qualify a collaboration rollout",
        )
    return argv, env, dict(
        task_family="canape", condition="collab", setting=setting, layout="approved-compiled-scene",
        configuration={"people": 1, "robot": "YAM model policy", "human_assistance": "V47 human-only (actor person)",
                       "robot_plate_guard": guard},
        executor="shared HumanTaskExecutor (human) + ModelRobotControl EEF (robot)", seed=seed, argv=argv,
        experiment=str(experiment), experiment_settings=spec, requested_collab_env=requested,
        collision_policy=contact_rules.describe(),
        caveat="Human-only V47 certificates do not qualify a collaboration rollout",
    )


def command(condition, layout, out, validate, pnp_fallback, seed, experiment, setting, spec):
    if condition == "collab" and layout is None and not pnp_fallback:
        return collab_command(out, validate, seed, experiment, setting, spec)
    if condition == "pair-qwen" and layout is None and not pnp_fallback:
        return collab_command(out, validate, seed, experiment, setting, spec, partner="person")
    if condition not in ("solo", "pair") or layout is not None or pnp_fallback or setting is not None:
        raise ValueError("Canape uses the supplied scene and human-only solo/pair; layout/PnP/collab overrides are unsupported")
    allowed = {"task_family", "compiled_scene", "script", "sim_cap_s", "wall_cap_min", "state_hz", "human_plan",
               "success_hold_s"}
    if set(spec) - allowed:
        raise ValueError(f"Unsupported canape experiment settings: {sorted(set(spec) - allowed)}")
    if "compiled_scene" not in spec or not Path(spec["compiled_scene"]).is_file():
        raise ValueError("Canape requires task.compiled_scene pointing to the approved compiled XML")
    recipe = recipe_of(spec)
    seed = int(os.environ.get("BENCHMARK_SEED", "0")) if seed is None else seed
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    physics_threads = int(os.environ.get("PAIR_PHYSICS_THREADS", "0"))
    if physics_threads < 0:
        raise ValueError("PAIR_PHYSICS_THREADS must be nonnegative")
    env = inherited_env(os.environ)
    env.update(
        CANAPE_PEOPLE="1" if condition == "solo" else "2",
        HUMAN_CHOICE_MODE="engine", BENCHMARK_SEED=str(seed),
        PAIR_SCRIPT=str(ROOT / recipe), CANAPE_SCRIPT=recipe,
        PAIR_CAP=str(spec.get("sim_cap_s", 1800)),
        PAIR_WALL_CAP=str(spec.get("wall_cap_min", 40000 / 60) * 60),
        PAIR_STATE_HZ=str(spec.get("state_hz", 10)), PAIR_TABLE_EDGE="1.30",
        PAIR_PHYSICS_THREADS=str(physics_threads),
    )
    if spec.get("success_hold_s") is not None:
        env["CANAPE_SUCCESS_HOLD_S"] = str(spec["success_hold_s"])
    if "human_plan" in spec:
        env["PAIR_PLAN"] = spec["human_plan"]
    argv = [sys.executable, "-m", "scripts.run.canape.human_visible_run",
            "--scene", spec["compiled_scene"], "--out", str(out / "episode"),
            "--seed", str(seed), "--sim-cap-s", env["PAIR_CAP"], "--wall-cap-s", env["PAIR_WALL_CAP"]]
    if validate:
        argv.append("--validate")
    return argv, env, dict(
        task_family="canape", condition=condition, layout="approved-compiled-scene",
        configuration={"people": int(env["CANAPE_PEOPLE"]), "human_assistance": "visible stack assistance",
                       "physics_worker_threads": physics_threads},
        table={"table_edge_x": 1.30}, executor="shared HumanTaskExecutor with human-only V47 assistance",
        validation_only=validate, seed=seed, argv=argv, experiment=str(experiment),
        experiment_settings=spec, collision_policy=contact_rules.describe(),
        atomic_case=None, neighbors=None,
        caveat="Historical solo/atomic certificates do not qualify this merged source",
    )
