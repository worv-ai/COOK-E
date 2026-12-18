"""Fruit Skewer's launch adapter: its campaign options and episode command, on the shared task interface."""

import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("robot-alone", "fruit-coverage", "pair-qwen")
RUN_CONDITIONS = ("solo", "pair", "collab", "robot-alone", "pair-qwen")
EVAL_CONDITIONS = ("pair-qwen",)
RUN_TIMEOUT_S = 20000
COVERAGE_TIMEOUT_S = 1800


def add_arguments(parser, robot_model=True):
    from scripts.run.fruit_skewer.campaign import FRUIT_BOWLS

    if robot_model:
        return
    parser.add_argument("--fruit-profile", type=Path, help="fruit-coverage: a YAML of fruit_flags (FRUIT_* settings)")
    parser.add_argument(
        "--detached-launcher",
        type=Path,
        help="Episode launcher; default: a copy of scripts/run/run_detached.sh in OUT/state/detached",
    )
    kinds = parser.add_mutually_exclusive_group()
    kinds.add_argument("--fruit-kinds", nargs="+", choices=FRUIT_BOWLS)
    kinds.add_argument("--fruit-serving-halves", nargs="+", choices=("a", "b"), help="Complementary 16-piece episodes")
    parser.add_argument("--fruit-pieces", nargs="+", help="Exact piece IDs for focused coverage")
    parser.add_argument("--fruit-video", action="store_true", help="Record coverage cases")
    parser.add_argument(
        "--case-timeout-s",
        type=int,
        help=f"Wall seconds per episode; default {RUN_TIMEOUT_S} for runs, {COVERAGE_TIMEOUT_S} for fruit-coverage",
    )
    parser.add_argument("--stop-at", help="Coverage deadline, ISO timestamp with timezone")


def load_profile(path):
    """FRUIT_* flags of a profile. They replace inherited FRUIT_* settings, so a run records exactly what it used."""
    from scripts.run.fruit_skewer.campaign import load_fruit_profile

    return load_fruit_profile(path)[0]


def command(args):
    """benchmark_run's task hook: one episode's argv, environment and metadata."""
    sys.path.insert(0, str(ROOT))
    from scripts.run.fruit_skewer import benchmark as fruit_benchmark
    from cooke.runtime.run_spec import load_experiment

    if not args.experiment:
        raise ValueError("fruit needs --experiment")
    spec = load_experiment(args.experiment)
    environ, flags = dict(os.environ), {}
    profile = spec.get("task_flags")
    if profile:
        environ = {k: v for k, v in environ.items() if not k.startswith("FRUIT_")}
        flags = load_profile(profile)
        environ.update(flags)
    argv, env, provenance = fruit_benchmark.command(args.condition, args.seed, args.out, spec, environ=environ)
    flags = {key: env.get(key, value) for key, value in flags.items()}
    return argv, env, dict(
        provenance, condition=args.condition, seed=args.seed, fruit_flags=flags, argv=argv, validate_only=args.validate
    )


def campaign_route(args, parser, spec):
    """Coverage and the local launcher run their own episodes; None sends the rest through the shared campaign."""
    from scripts.run.fruit_skewer import campaign as fruit_campaign

    if getattr(args, "case_timeout_s", None) is None:
        args.case_timeout_s = COVERAGE_TIMEOUT_S if args.condition == "fruit-coverage" else RUN_TIMEOUT_S
    if args.condition == "fruit-coverage":
        return fruit_campaign.fruit_coverage(args, parser)
    if args.fruit_profile:
        parser.error("--fruit-profile is for --condition fruit-coverage; a run takes its experiment's task.flags")
    if args.detached_launcher is None and (args.fruit_kinds or args.fruit_serving_halves or args.fruit_pieces
                                           or args.fruit_video or args.stop_at):
        return None
    if args.fruit_kinds or args.fruit_serving_halves or args.fruit_pieces or args.fruit_video or args.stop_at:
        parser.error("coverage options apply to --condition fruit-coverage")
    if args.setting or args.layout or args.pnp_fallback:
        parser.error("fruit takes its setting, layout and executor from its experiment")
    args.fruit_profile = Path(spec["task_flags"]) if spec.get("task_flags") else None
    run = args.condition in RUN_CONDITIONS and not getattr(args, "validate_only", False)
    if args.detached_launcher is None and run:
        args.detached_launcher = default_launcher(Path(args.out))
    if args.detached_launcher:
        return fruit_campaign.fruit_local_benchmark(args, parser, spec)
    return None


def default_launcher(out):
    """A copy of scripts/run/run_detached.sh in OUT/state/detached, as evaluate and the reference check make it."""
    launcher = out.resolve() / "state/detached/run_detached.sh"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "scripts/run/run_detached.sh", launcher)
    launcher.chmod(0o755)
    return launcher


def campaign_prepare(args, parser):
    from scripts.run.fruit_skewer import benchmark as fruit_benchmark
    from cooke.runtime.run_spec import load_experiment

    if args.condition not in RUN_CONDITIONS or not args.experiment:
        parser.error(f"fruit benchmarks require --experiment and one of {', '.join(RUN_CONDITIONS)}")
    if args.fruit_kinds or args.fruit_serving_halves or args.fruit_pieces or args.fruit_video or args.stop_at:
        parser.error("coverage options apply to --condition fruit-coverage")
    try:
        spec = load_experiment(args.experiment)
        args.fruit_profile = Path(spec["task_flags"]) if spec.get("task_flags") else None
        if args.fruit_profile:
            load_profile(args.fruit_profile)
        fruit_benchmark.command(args.condition, args.seeds[0], args.out / "seed-preview", spec)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    humans = {"collab": spec.get("qwen_model"), "robot-alone": "none (parked, inactive)",
              "pair-qwen": f"{spec.get('qwen_model')} x 2"}
    return dict(human_model=humans.get(args.condition, "engine (RulePerson)"))


def campaign_env(args, context, env):
    if args.fruit_profile:
        for name in [k for k in env if k.startswith("FRUIT_")]:
            env.pop(name)


def campaign_args(args, context):
    return []


def campaign_record(args, context, out):
    meta = json.loads((out / "benchmark.json").read_text()) if (out / "benchmark.json").is_file() else {}
    return dict(
        benchmark=str(out / "benchmark.json"),
        fruit_profile=str(args.fruit_profile.resolve()) if args.fruit_profile else None,
        validate_only=args.validate_only,
        simulation_success=None,
        transport=meta.get("transport"),
        human_model=context["human_model"],
        seed_scope="fruit target sampling and human starting-pose jitter",
        note="Process exit is not task success; inspect episode.json and physical evidence.",
    )


def campaign_finish(args, context, out):
    """Fruit's runners write their own scored episode.json; the campaign keeps what each episode resolved."""
    from scripts.run.fruit_skewer import benchmark as fruit_benchmark

    if (out / "benchmark.json").is_file():
        fruit_benchmark.save_provenance(out, json.loads((out / "benchmark.json").read_text()), args.experiment)
