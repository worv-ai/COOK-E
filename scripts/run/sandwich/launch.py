"""Sandwich's launch adapter: its episode command and campaign hooks, on the shared task interface.

Solo and pair run the State Engine people (scripts/run/two_human/pair_run.py), collab the H+R runner
(scripts/run/hybrid_run.py) and pair-qwen two model persons (scripts/run/pair_qwen_run.py). The model calls of
collab and pair-qwen go through the local inference queue (cooke/agents/inference_queue.py): QUEUE_CONDITIONS.
"""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/tasks/sandwich/table_conditions.json"
PAIR_QWEN = "pair-qwen"
CONDITIONS = (PAIR_QWEN,)
EVAL_CONDITIONS = (PAIR_QWEN,)
MODEL_PERSON = ("collab", PAIR_QWEN)
QUEUE_CONDITIONS = MODEL_PERSON
SETUP_COMMAND = ("scripts/tools/make_sandwich_condiments.py", "yellow_cheese", "eggs")


def add_arguments(parser, robot_model=True):
    """Sandwich takes its settings from --experiment, --setting, --layout and --pnp-fallback."""


def sandwich_command(
    condition, layout, out, validate=False, pnp_fallback=False, seed=None, experiment=None, setting=None
):
    """One episode's argv, environment and metadata: the State Engine people (two_human/pair_run.py) for solo and
    pair, the H+R runner (hybrid_run.py) for collab, two model persons (pair_qwen_run.py) for pair-qwen."""
    if condition in MODEL_PERSON and experiment is None:
        raise ValueError(f"{condition} needs an experiment (campaign_run --eval-mode builds it)")
    from cooke.runtime.run_spec import task_paths

    scene, recipe = task_paths("sandwich")
    config = json.loads(CONFIG.read_text())
    case = config["conditions"][condition]
    layout = layout or case["layout"]
    if condition != "solo" and layout != case["layout"]:
        raise ValueError(f'{condition} is fixed to {case["layout"]}')
    env = os.environ.copy()
    seed = int(env.get("BENCHMARK_SEED", "0")) if seed is None else seed
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    env["BENCHMARK_SEED"] = str(seed)
    for name in list(env):
        if name.startswith(("COOKE_ORIGINAL_PNP_", "GR1_")) or name in (
            "COOKE_PNP_ROUTE",
            "PAIR_ENGINE_SMOKE",
            "PAIR_PHYSICS_DT",
            "PAIR_CONTACT_DT",
            "PAIR_SKILL_PRIORITY",
            "PAIR_TASK_TIMES",
            "PAIR_PLAN",
            "PAIR_SCHEDULE_ORDER",
            "COOKE_TASK",
            "COOKE_TASK_DIR",
        ):
            env.pop(name, None)
    env.update(
        PEOPLE=str(case["people"]),
        HUMAN_CHOICE_MODE="engine",
        PAIR_TABLE_EDGE=str(config["layouts"][layout]["table_edge_x"]),
        PAIR_OUTPUT_ROOT=str(out),
        PAIR_CAP="300",
        PAIR_WALL_CAP="21000",
        PAIR_SUCCESS_HOLD_S="0",
    )
    if pnp_fallback:
        env.update(
            COOKE_PNP_ROUTE="fallback",
            COOKE_ORIGINAL_PNP_OUTPUT=str(out / "pnp"),
            COOKE_ORIGINAL_PNP_DIRECT="0",
            COOKE_PNP_SHARED="1",
        )
    if condition in ("solo", "pair"):
        argv = [sys.executable, str(ROOT / "scripts/run/two_human/pair_run.py")]
        if validate:
            env["PAIR_ENGINE_SMOKE"] = "1"
    else:
        human_endpoint = "local"
        if experiment is not None:
            sys.path.insert(0, str(ROOT))
            from cooke.runtime.run_spec import load_experiment

            human_endpoint = load_experiment(experiment).get("qwen_endpoint", human_endpoint)
        runner = "pair_qwen_run.py" if condition == "pair-qwen" else "hybrid_run.py"
        argv = [
            sys.executable,
            str(ROOT / "scripts/run" / runner),
            "--scenario",
            str(scene),
            "--script",
            str(recipe),
            "--robot-model",
            "scripted",
            "--robot-calls",
            "150",
            "--robot-max-cost-usd",
            "0",
            "--qwen-endpoint",
            human_endpoint,
            "--qwen-model",
            "qwen/qwen3.5-27b" if human_endpoint == "openrouter" else "qwen3.5-9b-local",
            "--qwen-max-cost-usd",
            "0",
            "--seed",
            str(seed),
            "--mode",
            "candidates",
            "--human-scheduler",
            "greedy",
            "--task-information",
            "public-recipe",
            "--timing",
            "free",
            "--sauce-clearance",
            "--decision-images-only",
            "--sim-cap-s",
            "300",
            "--wall-cap-min",
            str(21000 / 60),
            "--out",
            str(out),
        ]
        argv += ["--robot-replan-s", "0", "--obstruction-mode", "policy"]
        if pnp_fallback:
            argv += ["--pnp-fallback"]
        if human_endpoint == "local" and os.environ.get("QWEN_URL"):
            argv += ["--qwen-url", os.environ["QWEN_URL"]]
        if validate:
            argv += ["--validate-only"]
    experiment_settings = None
    if experiment is not None:
        sys.path.insert(0, str(ROOT))
        from cooke.runtime.run_spec import load_experiment

        experiment_settings = load_experiment(experiment)
        if condition in ("solo", "pair"):
            allowed = {
                "scenario",
                "script",
                "sim_cap_s",
                "wall_cap_min",
                "state_hz",
                "preview_hz",
                "human_task_times",
                "human_plan",
                "human_schedule_order",
                "success_hold_s",
            }
            if set(experiment_settings) - allowed:
                raise ValueError("State Engine solo/pair accept task, time limits and recording; use baseline.yaml")
            if "human_plan" in experiment_settings:
                env["PAIR_PLAN"] = experiment_settings["human_plan"]
            if "human_schedule_order" in experiment_settings:
                env["PAIR_SCHEDULE_ORDER"] = ",".join(experiment_settings["human_schedule_order"])
            if "human_task_times" in experiment_settings:
                env["PAIR_TASK_TIMES"] = experiment_settings["human_task_times"]
            for key, reference in (("scenario", scene), ("script", recipe)):
                if key in experiment_settings and Path(experiment_settings[key]) != reference.resolve():
                    raise ValueError("Solo/pair scene and recipe must match configs/tasks/sandwich/task.yaml")
            for key, variable, scale in (
                ("sim_cap_s", "PAIR_CAP", 1),
                ("wall_cap_min", "PAIR_WALL_CAP", 60),
                ("state_hz", "PAIR_STATE_HZ", 1),
                ("preview_hz", "PAIR_PREVIEW_HZ", 1),
                ("success_hold_s", "PAIR_SUCCESS_HOLD_S", 1),
            ):
                if key in experiment_settings:
                    env[variable] = str(experiment_settings[key] * scale)
        else:
            if {"human_plan", "human_schedule_order", "preview_hz"} & set(experiment_settings):
                raise ValueError("temporal plans and preview_hz currently apply to State Engine solo/pair only")
            names = {"--" + key.replace("_", "-") for key in experiment_settings}
            filtered, i = [], 0
            while i < len(argv):
                if argv[i] in names:
                    i += 2
                else:
                    filtered.append(argv[i])
                    i += 1
            argv = filtered + ["--experiment", str(Path(experiment).resolve())]
    if condition == "pair-qwen":
        if (experiment_settings or {}).get("timing", "free") != "free":
            raise ValueError("pair-qwen runs latency-free only (comm-on or comm-off): a person's thinking is free")
        if os.environ.get("HRC_REHEARSAL") == "1":
            argv += ["--human-rehearsal"]
    elif condition == "collab" and os.environ.get("HRC_REHEARSAL") == "1":
        argv += ["--robot-model", "scripted", "--human-rehearsal"]
    elif condition == "collab" and os.environ.get("HRC_IDLE_ROBOT") == "1":
        argv += ["--robot-model", "scripted"]
    from cooke.human import contact_rules

    if setting is not None:
        if condition not in MODEL_PERSON:
            raise ValueError("benchmark setting applies to collab and pair-qwen only")
    from cooke.runtime.run_spec import benchmark_setting

    resolved_setting, information, dialogue = benchmark_setting(
        setting or (experiment_settings or {}).get("benchmark_setting"),
        (experiment_settings or {}).get("task_information"),
        (experiment_settings or {}).get("dialogue_enabled"),
    )
    if condition in MODEL_PERSON:
        argv.extend(["--benchmark-setting", resolved_setting])
    metadata = dict(
        benchmark_setting=resolved_setting if condition in MODEL_PERSON else None,
        experiment=str(experiment) if experiment else None,
        experiment_settings=experiment_settings,
        condition=condition,
        layout=layout,
        configuration={
            **case,
            **(
                {"robot": (experiment_settings or {}).get("robot_model", "scripted")}
                if condition == "collab"
                else {}
            ),
        },
        collision_policy=contact_rules.describe(),
        table=config["layouts"][layout],
        executor="human skills with shared-world PnP fallback" if pnp_fallback else "dedicated human recipe skills",
        validation_only=validate,
        seed=seed,
        seed_scope=(
            "human model sampling"
            if condition in MODEL_PERSON
            else "Python and NumPy RNG; fixed scene and deterministic scheduler"
        ),
        argv=argv,
        communication=("on" if dialogue else "off") if condition in MODEL_PERSON else "state_engine",
        human_obstruction_response="wait_and_request" if condition in MODEL_PERSON else "yield",
        caveat="Layouts differ: compare each against its matching solo baseline.",
    )
    return argv, env, metadata


def command(args):
    """benchmark_run's task hook: one episode's argv, environment and metadata."""
    return sandwich_command(
        args.condition,
        args.layout,
        args.out,
        args.validate,
        args.pnp_fallback,
        args.seed,
        args.experiment,
        args.setting,
    )


def before_episode(args, env, meta):
    """benchmark_run's hook after benchmark.json, before the runner starts. The State Engine runner of solo and pair
    writes no resolved.yaml or usage.json of its own: they are written here."""
    if args.condition not in ("solo", "pair"):
        return
    from types import SimpleNamespace

    from cooke.runtime import shared_physics
    from cooke.runtime.run_spec import save_resolved, task_paths
    from cooke.runtime.run_usage import RunUsage

    scene, recipe = task_paths("sandwich")
    settings = dict(
        scenario=str(scene),
        script=str(recipe),
        seed=args.seed,
        condition=args.condition,
        layout=meta["layout"],
        sim_cap_s=float(env["PAIR_CAP"]),
        wall_cap_min=float(env["PAIR_WALL_CAP"]) / 60,
        state_hz=float(env.get("PAIR_STATE_HZ", 10)),
        preview_hz=float(env.get("PAIR_PREVIEW_HZ", 2)),
        human_recipe_engine=True,
        physics_dt=shared_physics.settings()["timestep_s"],
        table_edge_x=float(env["PAIR_TABLE_EDGE"]),
        pnp_fallback=args.pnp_fallback,
    )
    save_resolved(args.out, SimpleNamespace(**settings), {}, {})
    RunUsage(args.out)


def campaign_prepare(args, parser):
    experiment = args.experiment or (args.variants or [None])[0]
    if experiment:
        from cooke.runtime.run_spec import load_experiment

        if load_experiment(experiment).get("qwen_endpoint", "openrouter") != "openrouter":
            parser.error("API campaigns require an OpenRouter human endpoint")
    return {}


def campaign_env(args, context, env):
    return None


def campaign_args(args, context):
    return []


def campaign_record(args, context, out):
    return {}


def campaign_finish(args, context, out):
    return None
