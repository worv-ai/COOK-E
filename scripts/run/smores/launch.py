"""S'mores task entry on the common campaign/benchmark launch contracts."""

import json
import os
from pathlib import Path
import sys

from cooke.runtime.run_spec import ROOT, load_experiment, task_paths

TASK_DIR = "configs/tasks/smores/engine"
PAIR_QWEN = "pair-qwen"
CONDITIONS = (PAIR_QWEN,)
EVAL_CONDITIONS = (PAIR_QWEN,)
FOREIGN = ("FRUIT_", "CANAPE_", "CLEANUP_", "PAIR_", "SMORES_", "COOKE_", "GR1_")


def without_foreign(environ) -> dict:
    """``environ`` without other tasks' and inherited task settings (FOREIGN), keeping the submission kit's own record
    and replay switches (run_env.KIT_SWITCHES) and the machine and run plumbing (run_env.RUN_PLUMBING)."""
    from cooke.runtime.run_env import KIT_SWITCHES, RUN_PLUMBING

    return {key: value for key, value in environ.items()
            if not key.startswith(FOREIGN) or key in KIT_SWITCHES or key in RUN_PLUMBING}


def add_arguments(parser, robot_model=True):
    """No S'mores-only launch options (the S'mores branch's joint budget needed its own transports; the experiment's
    per-actor cost limits apply, as on every task)."""


def experiment_spec(path):
    spec = load_experiment(path or ROOT / "configs/tasks/smores/solo.yaml")
    config = json.loads((ROOT / "configs/tasks/smores/horizons.json").read_text())
    if spec.get("task_family") != "smores":
        raise ValueError("smores requires task.family: smores")
    for key, expected in zip(("scenario", "script"), task_paths("smores")):
        if Path(spec.get(key, "")).resolve() != expected.resolve():
            raise ValueError(f"smores {key} must match its task registry")
    from scripts.run.smores.common_horizon import recipe_options, resolve_horizon, variant_of
    horizon = resolve_horizon(config, variant_of(spec))
    if spec.get("sim_cap_s") != horizon["simulation_s"] or spec.get("sim_cap_solo_x") is not None:
        raise ValueError("smores uses its fixed task horizon, without per-seed overrides")
    spec["smores_recipe_options"] = recipe_options(spec)
    spec["smores_horizon"] = horizon
    from cooke.runtime import shared_physics
    selected = shared_physics.settings()
    spec["physics_dt_s"] = selected["timestep_s"]
    spec["shared_physics"] = dict(setting=selected["name"],
        **{key:value for key,value in selected.items() if key != "name"})
    return spec


def command(args):
    if getattr(args, "layout", None) or getattr(args, "pnp_fallback", False):
        raise ValueError("smores scene and motions come from its task package")
    if args.condition not in ("solo", "pair", "collab", PAIR_QWEN):
        raise ValueError("smores supports solo, pair, collab and pair-qwen")
    path = args.experiment or ROOT / "configs/tasks/smores/solo.yaml"
    spec = experiment_spec(path)
    if args.condition in ("collab", PAIR_QWEN) and not spec.get("evaluation_mode"):
        raise ValueError("smores collab and pair-qwen require the shared --eval-mode evaluation experiment")
    if args.condition == PAIR_QWEN and not str(spec["evaluation_mode"]).startswith("latency-free-"):
        raise ValueError("pair-qwen runs latency-free only (comm-on or comm-off): a person's thinking is free")
    seed = args.seed if args.seed is not None else 0
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    env = {key: value for key, value in without_foreign(os.environ).items()
           if key not in ("COOKE_TASK", "COOKE_TASK_DIR", "BENCHMARK_LAYOUT", "COOKE_ROBOT_API_PROVIDER",
                          "ROBOT_OPENROUTER_PROVIDER")}
    env.update(COOKE_TASK="smores", COOKE_TASK_DIR=TASK_DIR, BENCHMARK_SEED=str(seed))
    if args.condition == "collab":
        env.update(ROBOT_TALK="on" if spec["dialogue_enabled"] else "off")
    argv = [sys.executable, str(ROOT / "scripts/run/smores/run.py"),
            "--condition", args.condition, "--seed", str(seed), "--out", str(args.out),
            "--experiment", str(Path(path).resolve())]
    if getattr(args, "validate", False):
        argv.append("--validate-only")
    return argv, env, dict(task="smores", task_id="smores_flat", condition=args.condition,
                           seed=seed, fixed_horizon_s=spec["sim_cap_s"], horizon=spec["smores_horizon"],
                           recipe_options=spec["smores_recipe_options"], resolved=spec, argv=argv,
                           validation_only=getattr(args, "validate", False))


def campaign_prepare(args, parser):
    try:
        spec = experiment_spec(args.experiment)
        if args.condition in ("collab", PAIR_QWEN) and not spec.get("evaluation_mode"):
            raise ValueError("smores collab and pair-qwen require --eval-mode")
    except ValueError as error:
        parser.error(str(error))
    return {"spec": spec}


def campaign_env(args, context, env):
    kept = without_foreign(env)
    for key in list(env):
        if key not in kept:
            env.pop(key)
    env.update(COOKE_TASK="smores", COOKE_TASK_DIR=TASK_DIR)


def campaign_args(args, context):
    return []


def campaign_record(args, context, out):
    return dict(task_id="smores_flat", fixed_horizon_s=context["spec"]["sim_cap_s"],
                recipe_options=context["spec"]["smores_recipe_options"], horizon=context["spec"]["smores_horizon"],
                scoring="native success; uncalibrated AUC/S/B unavailable")


def campaign_finish(args, context, out):
    from cooke.evaluation.run_metrics import write_metrics

    write_metrics(out)
