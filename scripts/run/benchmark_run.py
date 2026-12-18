"""One episode of a task: ``--task`` selects its launch adapter (cooke.runtime.run_spec.TASK_BUILDERS), which builds the
runner's command; benchmark.json records it, then this process becomes the runner."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(ROOT))
    from cooke.runtime.run_env import (
        caller_overrides,
        environment_record,
        pin_blas_threads,
        pin_cpu_dispatch,
        warn_overrides,
    )

    pin_blas_threads()
    pin_cpu_dispatch()
    from cooke.runtime.run_spec import task_module, task_names

    ap = argparse.ArgumentParser(description=__doc__)
    selected = argparse.ArgumentParser(add_help=False)
    selected.add_argument("--task", choices=task_names())
    name = selected.parse_known_args()[0].task
    task = task_module(name) if name else None
    ap.add_argument("--task", choices=task_names(), required=True)
    ap.add_argument(
        "--condition",
        choices=("solo", "pair", "collab", *getattr(task, "CONDITIONS", ())),
        default=os.environ.get("BENCHMARK_CONDITION", "solo"),
    )
    ap.add_argument("--layout", choices=("short", "long"), default=os.environ.get("BENCHMARK_LAYOUT") or None)
    ap.add_argument(
        "--out", type=Path, default=Path(os.environ["BENCHMARK_OUTPUT"]) if os.environ.get("BENCHMARK_OUTPUT") else None
    )
    ap.add_argument(
        "--validate", action="store_true", default=os.environ.get("BENCHMARK_VALIDATE") == "1",
        help="Run the task-specific short validation episode. Cleanup advances for up to 20 sim seconds with the selected controllers. "
             "Use benchmark_run.py --print-command to inspect the native command without starting an episode.",
    )
    ap.add_argument("--pnp-fallback", action="store_true", default=os.environ.get("BENCHMARK_PNP_FALLBACK") == "1")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("BENCHMARK_SEED", "0")))
    ap.add_argument("--print-command", action="store_true")
    ap.add_argument("--experiment", type=Path)
    ap.add_argument("--setting", choices=("private", "shared", "shared_talk"))
    if task is not None:
        task.add_arguments(ap)
    args = ap.parse_args()
    if args.out is None:
        ap.error(f"--task {args.task} needs --out")
    args.out = args.out.resolve()
    try:
        argv, env, meta = task.command(args)
    except ValueError as error:
        ap.error(str(error))
    overrides = caller_overrides(os.environ, env)
    meta = {**meta, "task": args.task, "environment": environment_record(env), "environment_overrides": overrides}
    warn_overrides(overrides, f"benchmark_run --task {args.task}")
    if args.print_command:
        print(json.dumps(meta, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(meta, indent=2))
    if meta.get("validate_only"):
        return
    if hasattr(task, "before_episode"):
        task.before_episode(args, env, meta)
    sys.stdout.flush()
    os.chdir(ROOT)
    os.execve(argv[0], argv, env)


if __name__ == "__main__":
    main()
