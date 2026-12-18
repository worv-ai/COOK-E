"""Canapé's launch adapter: its episode command and campaign hooks, on the shared task interface."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("pair-qwen",)
EVAL_CONDITIONS = ("pair-qwen",)


def add_arguments(parser, robot_model=True):
    """Canapé takes its settings from --experiment and --setting."""


def experiment_spec(path):
    sys.path.insert(0, str(ROOT))
    from cooke.runtime.run_spec import load_experiment

    if not path:
        raise ValueError("canape needs --experiment")
    spec = load_experiment(path)
    if spec.get("task_family") != "canape":
        raise ValueError("canape needs an experiment with task.family: canape")
    return spec


def evaluation_setting(spec):
    """Canapé's name for an evaluation mode's communication, which keeps the public recipe; None outside the evaluation."""
    if not spec.get("evaluation_mode"):
        return None
    return "shared_talk" if spec["dialogue_enabled"] else "shared"


def command(args):
    """benchmark_run's task hook: one episode's argv, environment and metadata."""
    from scripts.run.canape import campaign

    spec = experiment_spec(args.experiment)
    setting = evaluation_setting(spec) or args.setting
    argv, env, meta = campaign.command(
        args.condition, args.layout, args.out, args.validate, args.pnp_fallback, args.seed, args.experiment,
        setting, spec,
    )  # fmt: skip
    return argv, env, dict(meta, validate_only=False)


def campaign_prepare(args, parser):
    try:
        spec = experiment_spec(args.experiment)
    except ValueError as error:
        parser.error(str(error))
    args.setting = evaluation_setting(spec) or args.setting
    if args.condition in ("collab", "pair-qwen") and not args.setting:
        parser.error(f"canape {args.condition} requires --setting private, shared or shared_talk")
    if args.condition not in ("solo", "pair", "collab", "pair-qwen"):
        parser.error("canape supports solo, pair, collab and pair-qwen")
    return {}


def campaign_env(args, context, env):
    return None


def campaign_args(args, context):
    return ["--setting", args.setting] if args.setting else []


def campaign_record(args, context, out):
    return dict(setting=args.setting, note="Process exit is not task success; inspect episode.json and metrics.json.")


def campaign_finish(args, context, out):
    return None
