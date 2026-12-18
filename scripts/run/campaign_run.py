"""Run independent benchmark processes; ``--task`` selects the task's launch adapter (run_spec.TASK_BUILDERS)."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
QUEUED_MODELS = {"astra", "sol-openrouter", "gemini-openrouter", "opus-openrouter", "fable-openrouter"}


def main():
    sys.path.insert(0, str(ROOT))
    from cooke.runtime.run_env import caller_overrides, pin_blas_threads, pin_cpu_dispatch, warn_overrides

    pin_blas_threads()
    pin_cpu_dispatch()
    from cooke.runtime.run_spec import task_module, task_names

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=task_names(), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--experiment", type=Path, help="default for solo and pair: configs/tasks/<task>/<condition>.yaml"
    )
    parser.add_argument(
        "--variants", type=Path, nargs="+", help="Experiment YAMLs crossed with --seeds; file stems name output groups"
    )
    parser.add_argument("--setting", choices=("private", "shared", "shared_talk"))
    parser.add_argument("--eval-mode", help="An H+R evaluation mode of configs/benchmark/settings.yaml; replaces --experiment")
    parser.add_argument("--robot-agent", default="argon", help="With --eval-mode: the robot agent")
    parser.add_argument(
        "--robot-file",
        type=Path,
        help="With --eval-mode: a submitted robot, robots/<name>/robot.yaml (robots/README.md), instead of --robot-agent",
    )
    parser.add_argument(
        "--recovery-case", help="Controlled HumanTaskExecutor perturbation; runs one automatic-recovery case per seed"
    )
    parser.add_argument("--recovery-scene", type=Path, help="Compiled current scene for controlled recovery probes")
    parser.add_argument("--recovery-tag", help="Recovery report directory name (must be unique for each campaign)")
    parser.add_argument("--layout", choices=("short", "long"))
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="default: the task's reference seeds (configs/benchmark/references.yaml)"
    )
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument(
        "--inference-url", help="a running inference queue (default: the run starts its own, OUT/queue/queue.log)"
    )
    parser.add_argument("--robot-model", default="gemini-openrouter")
    parser.add_argument("--robot-api-model", default=None)
    parser.add_argument("--human-model", default="qwen/qwen3.5-27b")
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Run the task-specific short validation episode. Cleanup advances for up to 20 sim seconds with the selected controllers. "
             "Use benchmark_run.py --print-command to inspect the native command without starting an episode.",
    )
    parser.add_argument("--pnp-fallback", action="store_true")
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--experiment", type=Path)
    preliminary.add_argument("--variants", type=Path, nargs="+")
    preliminary.add_argument("--eval-mode")
    preliminary.add_argument("--robot-agent", default="argon")
    preliminary.add_argument("--robot-file", type=Path)
    preliminary.add_argument("--task", choices=task_names())
    preliminary.add_argument("--condition")
    selected, _ = preliminary.parse_known_args()
    if selected.task is None:
        parser.parse_known_args()
    if selected.eval_mode:
        warn_overrides(caller_overrides(os.environ), "campaign_run --eval-mode")
        if selected.experiment or selected.variants:
            parser.error("--eval-mode replaces --experiment and --variants")
        for name in ("BENCHMARK_VALIDATE", "BENCHMARK_PNP_FALLBACK"):
            if os.environ.get(name):
                parser.error(f"{name} is set: an evaluation run takes no legacy launcher switch (unset it)")
        from cooke.runtime.run_spec import write_evaluation

        robot_block = None
        if selected.robot_file:
            from cooke.submission import robot_spec

            if any(a == "--robot-agent" or a.startswith("--robot-agent=") for a in sys.argv[1:]):
                parser.error("--robot-file replaces --robot-agent")
            try:
                robot, robot_sha256 = robot_spec.load(selected.robot_file, ROOT)
                selected.robot_agent, robot_block = robot_spec.evaluation_agent(robot)
                os.environ.update(robot_spec.run_environment(robot, robot_sha256))
            except (OSError, ValueError) as error:
                parser.error(f"--robot-file: {error}")
            sys.argv += ["--robot-agent", selected.robot_agent]
        try:
            selected.experiment = write_evaluation(
                selected.task,
                selected.eval_mode,
                selected.robot_agent,
                tempfile.mkdtemp(prefix="hrc-evaluation-"),
                robot_block,
            )
        except ValueError as error:
            parser.error(str(error))
        sys.argv += ["--experiment", str(selected.experiment)]
    if not (selected.eval_mode or selected.experiment or selected.variants) and selected.condition in ("solo", "pair"):
        default = ROOT / "configs/tasks" / selected.task / f"{selected.condition}.yaml"
        if default.is_file():
            selected.experiment = default
            sys.argv += ["--experiment", str(default)]
    task = task_module(selected.task)
    conditions = ("solo", "pair", "collab", "recovery", *getattr(task, "CONDITIONS", ()))
    parser.add_argument("--condition", choices=conditions, default="collab")
    task.add_arguments(parser, robot_model=False)
    if selected.experiment and selected.variants:
        parser.error("Choose --experiment or --variants")
    if selected.variants:
        selected.experiment = selected.variants[0]
    spec = {}
    if selected.experiment:
        sys.path.insert(0, str(ROOT))
        from cooke.runtime.run_spec import load_experiment

        spec = load_experiment(selected.experiment)
        if spec.get("evaluation_mode") and not selected.eval_mode:
            parser.error("an evaluation experiment (evaluation.mode) runs only through --eval-mode")
        parser.set_defaults(
            **{
                key: spec[source]
                for key, source in (
                    ("robot_model", "robot_model"),
                    ("robot_api_model", "robot_api_model"),
                    ("human_model", "qwen_model"),
                )
                if source in spec
            }
        )
    args = parser.parse_args()
    if args.seeds is None:
        from cooke.evaluation.references import reference_seeds

        args.seeds = reference_seeds(args.task)
    if args.eval_mode and args.condition not in ("collab", *getattr(task, "EVAL_CONDITIONS", ())):
        parser.error("--eval-mode is for the collab and pair-qwen conditions")
    if args.condition == "pair-qwen" and not (args.eval_mode or "").startswith("latency-free-"):
        parser.error("pair-qwen runs with --eval-mode latency-free-comm-on or latency-free-comm-off")
    if args.experiment or args.variants:
        for key, source in (
            ("robot_model", "robot_model"),
            ("robot_api_model", "robot_api_model"),
            ("human_model", "qwen_model"),
        ):
            if source in spec and getattr(args, key) != spec[source]:
                parser.error(f"Set {source} in the experiment YAML; conflicting campaign flag {key}")
    if args.robot_file and not args.eval_mode:
        parser.error("--robot-file runs with --eval-mode")
    if args.robot_api_model and "robot_api_model" not in spec:
        parser.error("Set agents.robot.api_model in the experiment YAML instead of --robot-api-model")
    variants = [(None, args.experiment, spec)]
    if args.variants:
        if args.condition != "collab":
            parser.error("--variants currently supports collaboration experiments")
        if len({p.stem for p in args.variants}) != len(args.variants):
            parser.error("Variant YAML stems must be unique")
        from cooke.runtime.run_spec import OPTIONS, PATHS
        import yaml

        def relative_inputs(data, prefix=""):
            for key, value in data.items():
                field = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    relative_inputs(value, field)
                elif OPTIONS.get(field) in PATHS and Path(value).is_absolute():
                    parser.error(f"Variant inputs must be relative to the captured source: {field}")

        variants = []
        for path in args.variants:
            path = path.resolve()
            if not path.is_relative_to(ROOT):
                parser.error("Variant YAMLs must be inside the source tree")
            variant_spec = load_experiment(path)
            if variant_spec.get("evaluation_mode"):
                parser.error("an evaluation experiment (evaluation.mode) runs only through --eval-mode")
            relative_inputs(yaml.safe_load(path.read_text()))
            if variant_spec.get("qwen_endpoint") != spec.get("qwen_endpoint"):
                parser.error("Variants must share model transport: qwen_endpoint")
            robot_model = variant_spec.get("robot_model", args.robot_model)
            if robot_model not in QUEUED_MODELS:
                parser.error("Variants must use compatible OpenRouter robot routes")
            for key in PATHS & variant_spec.keys():
                if not Path(variant_spec[key]).is_relative_to(ROOT):
                    parser.error(f"Variant input must be inside the source tree: {key}")
            variants.append((path.stem, path, variant_spec))
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("seeds must be in [0, 2**32)")
    if args.parallel < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("parallel must be positive and seeds unique")
    if args.condition == "recovery":
        if not args.recovery_case or not args.recovery_tag:
            parser.error("recovery requires --recovery-case and --recovery-tag")
        if args.experiment or args.layout or args.pnp_fallback:
            parser.error("recovery uses its probe scene; experiment/layout/PnP overrides are unsupported")
    elif args.recovery_case or args.recovery_tag or args.recovery_scene:
        parser.error("--recovery-case, --recovery-tag and --recovery-scene require --condition recovery")
    os.environ.setdefault("SLURM_JOB_ID", "local")
    os.environ.setdefault("COOKE_MODEL_CACHE", str(ROOT / ".cache/canape"))
    Path(os.environ["COOKE_MODEL_CACHE"]).mkdir(parents=True, exist_ok=True)
    if hasattr(task, "campaign_route"):
        code = task.campaign_route(args, parser, spec)
        if code is not None:
            raise SystemExit(code)
    context = task.campaign_prepare(args, parser)
    queued = args.condition in getattr(task, "QUEUE_CONDITIONS", ())
    queued = queued and os.environ.get("HRC_REHEARSAL") != "1"
    queued = queued and not os.environ.get("COOKE_REPLAY_ROOT")
    from cooke.robot.model_robot_vla import agent_route, is_vla

    free_vla = is_vla(args.robot_model) and agent_route(args.robot_model) is None
    queued = queued and not (free_vla and os.environ.get("HRC_HUMAN_STANDIN") == "1")
    queued = queued and not os.environ.get("HRC_PERSON_URL")
    queued = queued and not (os.environ.get("HRC_ROBOT_ENDPOINT") and os.environ.get("HRC_HUMAN_STANDIN") == "1")
    live, stopping = set(), threading.Event()

    def forward(signum, frame):
        stopping.set()
        for process in list(live):
            if process.poll() is None:
                process.send_signal(signum)

    for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), forward)
    if queued and args.validate_only and args.inference_url is None:
        args.inference_url = "http://127.0.0.1:8099"
    if queued and not args.validate_only:
        if args.inference_url is None:
            import atexit

            from cooke.submission.evaluate import Queue

            args.out.mkdir(parents=True, exist_ok=True)
            queue = Queue(sys.executable, args.out.resolve(), os.environ)
            atexit.register(queue.stop)
            args.inference_url = queue.url
        health = requests.get(args.inference_url + "/health", timeout=10)
        health.raise_for_status()
        if health.json()["mode"] != "standard":
            parser.error("Current vision rollouts use inline images; campaign requires standard mode")
        if args.condition == "collab" and args.robot_model not in QUEUED_MODELS and not is_vla(
            args.robot_model
        ):
            parser.error("Choose an OpenRouter robot route")
    args.out.mkdir(parents=True, exist_ok=True)
    args.out = args.out.resolve()
    sys.path.insert(0, str(ROOT))
    from cooke.runtime.run_source import freeze_source, source_environment

    source = freeze_source(ROOT, args.out / "source", args.experiment)
    captured = [
        (name, source / path.relative_to(ROOT) if name else source / "experiment.yaml" if path else None, path, profile)
        for name, path, profile in variants
    ]
    for _, experiment, _, _ in captured:
        if experiment and not experiment.is_file():
            parser.error(f"Experiment was not captured: {experiment}")

    def run(seed, variant, experiment, original, profile):
        if stopping.is_set():
            return dict(seed=seed, variant=variant, exit_code=1, error="not started: the campaign was signalled")
        out = (args.out / variant if variant else args.out) / f"seed-{seed}"
        out.mkdir(parents=True, exist_ok=False)
        from cooke.runtime.run_spec import write_case

        write_case(out, args.task, args.condition, experiment)
        env = source_environment(os.environ, ROOT, source)
        task.campaign_env(args, context, env)
        from cooke.runtime.replay_source import rollout_env

        rollout_env(env, out, seed)
        robot_model = profile.get("robot_model", args.robot_model)
        robot_api_model = profile.get("robot_api_model", args.robot_api_model)
        human_model = profile.get("qwen_model", args.human_model)
        if not queued:
            for key in ("COOKE_INFERENCE_URL", "COOKE_INFERENCE_TOKEN", "COOKE_EPISODE"):
                env.pop(key, None)
        else:
            env.update(COOKE_INFERENCE_URL=args.inference_url, COOKE_EPISODE=str(out.relative_to(args.out)))
        argv = [
            sys.executable,
            str(source / "scripts/run/benchmark_run.py"),
            "--condition",
            args.condition,
            "--seed",
            str(seed),
            "--out",
            str(out),
        ]
        if experiment:
            argv.extend(["--experiment", str(experiment)])
        if args.setting:
            argv.extend(["--setting", args.setting])
        if args.layout:
            argv.extend(["--layout", args.layout])
        if args.pnp_fallback:
            argv.append("--pnp-fallback")
        if args.validate_only:
            argv.append("--validate")
        argv.extend(["--task", args.task, *task.campaign_args(args, context)])
        commands = [argv]
        if args.condition == "recovery":
            base = [
                sys.executable,
                str(source / "scripts/run/human_recovery_bench.py"),
                "--case",
                args.recovery_case,
                "--seed",
                str(seed),
                "--tag",
                args.recovery_tag,
            ]
            if args.recovery_scene:
                base.extend(["--scene", str(args.recovery_scene.resolve())])
            commands = [base]
        start = time.time()
        codes = []
        with (out / "process.log").open("w") as log:
            for argv in commands:
                if args.condition == "recovery" and args.validate_only:
                    log.write(json.dumps(argv) + "\n")
                    codes.append(0)
                    continue
                process = subprocess.Popen(argv, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
                live.add(process)
                try:
                    codes.append(process.wait())
                except BaseException:
                    process.terminate()
                    process.wait()
                    raise
                if codes[-1]:
                    break
        code = next((c for c in codes if c), 0)
        task.campaign_finish(args, context, out)
        record = dict(seed=seed, exit_code=code, wall_s=time.time() - start, output=str(out), argv=argv)
        if args.condition == "recovery":
            record.update(
                commands=commands, exit_codes=codes, recovery_case=args.recovery_case, recovery_tag=args.recovery_tag
            )
        record.update(
            variant=variant,
            experiment=str(original) if original else None,
            source_manifest=str(source / "source.json"),
            condition=args.condition,
            benchmark_setting=args.setting or (profile.get("benchmark_setting") if original else None),
            layout=args.layout,
            seed_scope=(
                "controlled scene perturbation; automatic skill recovery"
                if args.condition == "recovery"
                else (
                    "human model sampling"
                    if args.condition in ("collab", "pair-qwen")
                    else "Python and NumPy RNG; fixed scene and deterministic scheduler"
                )
            ),
            robot_model=robot_model if args.condition == "collab" else None,
            robot_api_model=robot_api_model if args.condition == "collab" else None,
            human_model=human_model if args.condition in ("collab", "pair-qwen") else None,
            inference_url=args.inference_url if queued else None,
            robot_file=str(args.robot_file) if args.robot_file else None,
            robot_spec_sha256=os.environ.get("HRC_ROBOT_SPEC_SHA256") if args.robot_file else None,
        )
        record.update(task=args.task, **task.campaign_record(args, context, out))
        (out / "process.json").write_text(json.dumps(record, indent=2))
        return record

    results = []

    def save_results():
        temporary = args.out / "campaign.json.tmp"
        temporary.write_text(
            json.dumps(sorted(results, key=lambda row: (row.get("variant") or "", row["seed"])), indent=2)
        )
        temporary.replace(args.out / "campaign.json")

    save_results()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(run, seed, variant, experiment, original, profile): (seed, variant)
            for variant, experiment, original, profile in captured
            for seed in args.seeds
        }
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as exc:
                seed, variant = futures[future]
                record = dict(seed=seed, variant=variant, exit_code=1, error=f"{type(exc).__name__}: {exc}")
            results.append(record)
            save_results()
    raise SystemExit(int(any(r["exit_code"] for r in results)))


if __name__ == "__main__":
    main()
