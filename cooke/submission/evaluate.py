"""``evaluate``: run the official COOK-E protocol for one robot and pack a submission bundle.

    python scripts/run/cooke_submission.py evaluate --robot robots/<name>/robot.yaml --refs REFS --out OUT

The protocol is fixed (configs/benchmark/submission.yaml): every mode x every task x every rollout, rollout r on the
task's r-th public reference seed, with the evaluation's person (settings.yaml ``human``, thinking off). For each
task and mode one ``campaign_run.py --eval-mode <mode> --robot-file <robot.yaml>`` runs its rollouts. Every rollout
gets an attempt id in ``OUT/attempts.jsonl`` before its campaign starts (attempts.py); failed and aborted attempts
stay in the list. ``--resume`` runs again only the rollouts that have no complete attempt yet.

At the end the run records are packed into ``OUT/bundle/<name>/`` (bundle.py), scored there with the pinned scorer
against the reference set ``REFS`` (scoring.py: a ``verify_refs`` set that passes ``verify_refs check`` against the
frozen reference file), and written as ``OUT/<name>.cooke.tar.gz`` with ``manifest.json`` and ``result.json``.

Development options (``--tasks``, ``--modes``, ``--rollouts``, ``--person standin|local``, ``--allow-dirty``) run a
smaller or free version; the manifest then says ``official: false`` with the reasons, and the checker never passes
such a bundle.
"""

from __future__ import annotations

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import yaml

from cooke.submission import attempts as at
from cooke.submission import bundle as bd
from cooke.submission import robot_spec
from cooke.submission import scoring
from cooke.submission.common import (
    code_state,
    hardware,
    load_protocol,
    official_plan,
    read_json,
    repo_root,
    lock_problems,
    runtime_record,
    sha256_file,
    utc_now,
    write_json,
)
from cooke.submission.results import aggregate, claimed_row

FORMAT = "cooke-submission/1"
PERSON_MODES = ("qwen", "standin", "local")
REFERENCE_SETTINGS = dict(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PAIR_PHYSICS_THREADS="1",
    RESERVE_GB="0",
    COOKE_DISK_FLOOR_GIB="15",
    PYTHONDONTWRITEBYTECODE="1",
    GIT_LFS_SKIP_SMUDGE="1",
)
INVOCATIONS = "invocations.jsonl"
STANDIN_SWITCHES = ("HRC_REHEARSAL", "HRC_HUMAN_STANDIN", "HRC_IDLE_ROBOT", "HRC_PERSON_URL")


def read_env_file(path: Path) -> dict:
    """KEY=VALUE lines of a site file (the verify_refs ``--env-file`` format; # comments, optional quotes, no shell
    expansion)."""
    out = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line[len("export ") :] if line.startswith("export ") else line
        key, sep, value = line.partition("=")
        if not sep or not key.isidentifier():
            raise ValueError(f"{path}:{n}: not KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key] = value
    return out


def run_environment(root: Path, out: Path, args, robot: dict) -> tuple[dict, list[str]]:
    """The campaigns' environment: the caller's, without any behaviour switch (run_env.RESULT_PREFIXES, kept: the
    machine settings), plus the site file, the reference settings and the person choice. Returns (env, removed)."""
    from cooke.runtime.run_env import MACHINE_SETTINGS, recorded

    env, removed = {}, []
    for key, value in os.environ.items():
        if (recorded(key) and key not in MACHINE_SETTINGS) or key in STANDIN_SWITCHES:
            removed.append(key)
            continue
        env[key] = value
    if args.env_file:
        for key, value in read_env_file(args.env_file).items():
            if key in STANDIN_SWITCHES or (recorded(key) and key not in MACHINE_SETTINGS):
                raise ValueError(f"{key}: site.env is for machine settings; select the protocol through the CLI")
            env[key] = value
    if env.get("PY") and not args.python:
        args.python = env["PY"]
    env.update(REFERENCE_SETTINGS)
    env["COOKE_RECORD"] = "1"
    env["PYTHONPATH"] = f"{root}{os.pathsep}{root / 'scripts/run'}"
    env.setdefault("SLURM_JOB_ID", "local")
    cache = out / ".cache"
    (cache / "canape").mkdir(parents=True, exist_ok=True)
    env.setdefault("COOKE_MODEL_CACHE", str(cache / "canape"))
    env["XDG_CACHE_HOME"] = str(cache / "xdg")
    if args.person == "standin":
        env["HRC_HUMAN_STANDIN"] = "1"
    elif args.person == "local":
        env["HRC_PERSON_URL"] = args.person_url
    if args.person != "qwen" and not robot_spec.paid_robot(robot):
        key = cache / "no-key"
        key.write_text("not-a-real-key")
        key.chmod(0o600)
        env["OPENROUTER_KEY_FILE"] = str(key)
    return env, sorted(removed)


def invocations(out: Path) -> dict:
    """The evaluate runs recorded in the output folder: ``count`` (new runs, not --resume or --pack-only), ``total``
    and every run's time and kind."""
    rows = []
    path = Path(out) / INVOCATIONS
    if path.is_file():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    new = [r for r in rows if not r.get("resume") and not r.get("pack_only")]
    return dict(count=len(new), total=len(rows), runs=rows)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def campaign_parallel(task, requested, seeds):
    return min(requested, 3, seeds) if task == "fruit-skewer" else requested


def needs_queue(robot, person):
    if person == "local":
        return False
    if person == "qwen":
        return True
    return robot_spec.kind(robot) in ("settings-agent", "openrouter") or (
        robot_spec.kind(robot) == "vla" and robot["vla"].get("with") == "astra"
    )


class Queue:
    """The OpenRouter request queue (inference_queue.py) of the tasks whose collab runs send their model calls through
    it (the launch adapter's QUEUE_CONDITIONS)."""

    def __init__(self, python: str, out: Path, env: dict):
        env["COOKE_INFERENCE_TOKEN"] = secrets.token_urlsafe(32)
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        folder = out / "queue"
        folder.mkdir(exist_ok=True)
        self.log = open(folder / "queue.log", "ab")
        self.process = subprocess.Popen(
            [
                python,
                "-m",
                "cooke.agents.inference_queue",
                "--database",
                str(folder / "q.sqlite"),
                "--port",
                str(self.port),
                "--mode",
                "standard",
            ],
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        import requests

        for _ in range(120):
            try:
                if requests.get(self.url + "/health", timeout=2).ok:
                    return
            except requests.RequestException:
                pass
            if self.process.poll() is not None:
                break
            time.sleep(1)
        self.stop()
        raise RuntimeError(f"the inference queue did not start (see {folder / 'queue.log'})")

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.log.close()


def episode_status(seed_folder: Path) -> str:
    """``complete`` (episode.json, physics fine), ``invalid`` (physics failed) or ``incomplete`` (no episode)."""
    from cooke.evaluation.validity import invalid_reason

    from cooke.submission.records import action_service_failed, episode_folder

    if not seed_folder.is_dir() or action_service_failed(seed_folder):
        return "incomplete"
    folder = episode_folder(seed_folder)
    if folder is None:
        return "incomplete"
    try:
        episode = json.loads((folder / "episode.json").read_text())
        if not isinstance(episode, dict) or not episode:
            return "incomplete"
    except (OSError, ValueError):
        return "incomplete"
    return "invalid" if invalid_reason(episode) else "complete"


def plan_cells(root: Path, args, protocol: dict) -> tuple[list, list[str]]:
    """The (task, mode, rollout, seed) cells to run and the deviations from the official protocol."""
    plan, deviations = official_plan(root), []
    tasks = sorted({c[0] for c in plan}, key=[c[0] for c in plan].index)
    if args.tasks:
        unknown = set(args.tasks) - set(tasks)
        if unknown:
            raise SystemExit(f"--tasks: unknown {sorted(unknown)} (tasks: {tasks})")
        plan = [c for c in plan if c[0] in args.tasks]
        deviations.append(f"tasks {args.tasks} only")
    if args.modes:
        unknown = set(args.modes) - set(protocol["modes"])
        if unknown:
            raise SystemExit(f"--modes: unknown {sorted(unknown)} (modes: {protocol['modes']})")
        plan = [c for c in plan if c[1] in args.modes]
        deviations.append(f"modes {args.modes} only")
    if args.rollouts:
        plan = [c for c in plan if c[2] in args.rollouts]
        deviations.append(f"rollouts {args.rollouts} only")
    if not plan:
        raise SystemExit("nothing to run")
    return plan, deviations


def run_campaign(
    root: Path,
    out: Path,
    args,
    env: dict,
    ledger: at.Ledger,
    task: str,
    mode: str,
    cells,
    number: int,
    queue_url: str | None,
    stop: threading.Event,
) -> None:
    """One campaign_run for a task and mode: reserve an attempt per rollout, run, then record how each ended."""
    if stop.is_set():
        return
    campaign = f"c{number:04d}-{task}-{mode}.{at.token(6)}"
    reserved = [ledger.reserve(task, mode, rollout, seed, campaign) for _, _, rollout, seed in cells]
    folder = out / "runs" / campaign
    argv = [
        args.python,
        str(root / "scripts/run/campaign_run.py"),
        "--task",
        task,
        "--condition",
        "collab",
        "--eval-mode",
        mode,
        "--robot-file",
        str(out / "robot.yaml"),
        "--seeds",
        *[str(seed) for *_, seed in cells],
        "--parallel",
        str(campaign_parallel(task, args.parallel, len(cells))),
        "--out",
        str(folder),
    ]
    if task == "fruit-skewer":
        argv += ["--detached-launcher", str(out / "state/detached/run_detached.sh"), "--case-timeout-s", "20000"]
    if queue_url:
        argv += ["--inference-url", queue_url]
    (out / "logs").mkdir(exist_ok=True)
    log_path = out / "logs" / f"{campaign}.log"
    print(
        f"[{utc_now()}] start {campaign}: seeds {[c[3] for c in cells]}, attempts "
        f"{[r['attempt_id'] for r in reserved]}",
        flush=True,
    )
    with open(log_path, "w") as log:
        log.write(" ".join(shlex.quote(a) for a in argv) + "\n")
        log.flush()
        process = subprocess.Popen(
            argv, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
            pass_fds=(args.output_lock,), start_new_session=True,
        )
        while process.poll() is None:
            if stop.is_set():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(600)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                break
            time.sleep(5)
        code = process.wait()
    records = {}
    try:
        for record in json.loads((folder / "campaign.json").read_text()):
            records[int(record.get("seed", -1))] = record
    except (OSError, ValueError, TypeError):
        pass
    for row, (_, _, _, seed) in zip(reserved, cells):
        status = episode_status(folder / f"seed-{seed}")
        exit_code = int((records.get(seed) or {}).get("exit_code", code))
        if stop.is_set() and status == "incomplete":
            continue
        ledger.finish(row["attempt_id"], exit_code, status)
        print(
            f"[{utc_now()}] {row['attempt_id']} {task} {mode} rollout {row['rollout']} seed {seed}: {status} "
            f"(exit {exit_code})",
            flush=True,
        )


def reconcile_episodes(out, ledger):
    """Recover terminal episode records written before the evaluator could append its finish event."""
    for row in at.attempts(ledger.events):
        if row["status"] != "aborted":
            continue
        folder = out / "runs" / row["campaign"] / f"seed-{row['seed']}"
        if row["task"] == "fruit-skewer":
            detached = out / "state/detached"
            registry = detached / "registry.tsv"
            if registry.exists():
                for line in registry.read_text().splitlines():
                    fields = line.split("	")
                    if len(fields) == 5 and Path(fields[3]) == folder and not (detached / (fields[0] + ".exit")).is_file():
                        raise SystemExit(f"{row['attempt_id']}: previous Fruit worker has no exit receipt; "
                                         f"wait for {fields[0]} or establish its exit before resuming")
        status = episode_status(folder)
        if status != "incomplete":
            ledger.finish(row["attempt_id"], None, status)


def pending(plan, rows) -> list:
    """The cells that still need a run: no complete attempt yet (the fixed rule: first finished counts)."""
    done = {(r["task"], r["mode"], r["rollout"]) for r in rows if r["status"] == "complete"}
    return [c for c in plan if (c[0], c[1], c[2]) not in done]


def person_record(root: Path, person: str, url: str | None) -> dict:
    human = yaml.safe_load((root / "configs/benchmark/settings.yaml").read_text())["human"]
    record = {
        k: human.get(k)
        for k in ("endpoint", "model", "reasoning", "sampling", "provider", "send_seed", "views", "max_tokens")
    }
    record["mode"] = person
    if person == "standin":
        record["note"] = "free stand-in person (HRC_HUMAN_STANDIN): not the evaluation's person"
    elif person == "local":
        record.update(url=url, note="local stand-in person server (HRC_PERSON_URL): not the evaluation's person")
    return record


def pack_and_score(
    root: Path,
    out: Path,
    protocol: dict,
    robot: dict,
    robot_sha: str,
    plan,
    deviations,
    person: dict,
    references: dict,
    reference_rows: list,
    code: dict,
    removed: list,
    runtime: dict | None = None,
) -> Path:
    """Copy the records into the bundle folder, score them there, write result.json and manifest.json, archive."""
    name = f"{robot['name']}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}".replace("+", "_").replace(".", "_")
    staging = out / "bundle" / name
    staging.mkdir(parents=True)
    shutil.copyfile(out / "robot.yaml", staging / "robot.yaml")
    shutil.copyfile(out / at.LEDGER, staging / at.LEDGER)
    lines = at.read_lines(staging / at.LEDGER)
    rows = at.attempts(at.verify_chain(lines))
    skipped = {}
    for campaign in sorted({r["campaign"] for r in rows}):
        source = out / "runs" / campaign
        if source.is_dir():
            skipped[campaign] = bd.copy_run(
                source, staging / "runs" / campaign, protocol["bundle"]["exclude"], protocol["bundle"]["keep_source"]
            )
    chosen, problems = at.counted(rows, plan)
    runs = []
    for (task, mode, rollout), row in chosen.items():
        if row is not None:
            runs.append(
                dict(
                    attempt_id=row["attempt_id"],
                    task=task,
                    seed=row["seed"],
                    mode=mode,
                    run_dir=str(staging / "runs" / row["campaign"] / f"seed-{row['seed']}"),
                    vla_profile=(robot.get("vla") or {}).get("profile"),
                )
            )
    print(f"[{utc_now()}] scoring {len(runs)} counted attempts", flush=True)
    scored = scoring.run_worker(runs, reference_rows, root) if runs else []
    by_id = {r["attempt_id"]: r for r in scored}
    claimed = []
    for (task, mode, rollout), row in chosen.items():
        if row is None:
            continue
        line = dict(by_id[row["attempt_id"]], mode=mode, rollout=rollout)
        claimed.append(claimed_row(line))
    write_json(
        staging / "references.json",
        dict(references, runs=[{k: r[k] for k in ("task", "seed", "condition")} for r in reference_rows]),
    )
    from cooke.submission.verify import timing_problems

    problems.extend(f"{r['attempt_id']}: scorer returned {r['status']}: {r['error']}"
                    for r in claimed if r["status"] != "scored")
    problems.extend(f"timing: {p}" for p in timing_problems(claimed)[0])
    modes = [m for m in protocol["modes"] if any(c[1] == m for c in plan)]
    result = dict(
        format=FORMAT,
        robot=robot["name"],
        rows=claimed,
        aggregate=aggregate(claimed, protocol["metrics"], modes, root),
        problems=problems,
    )
    write_json(staging / "result.json", result)
    lock = root / protocol["env_lock"]
    runtime = runtime or runtime_record()
    official = not deviations and not code["dirty"] and person["mode"] == "qwen" and not problems
    manifest = dict(
        format=FORMAT,
        cooke_version=protocol["cooke_version"],
        commit=code["commit"],
        dirty=code["dirty"],
        tracked_diff_sha256=code["tracked_diff_sha256"],
        env_lock=dict(path=protocol["env_lock"], sha256=sha256_file(lock)),
        runtime=runtime,
        robot=dict(file="robot.yaml", sha256=robot_sha, **robot_spec.describe(robot)),
        person=person,
        hardware=hardware(),
        protocol=dict(
            official=official,
            deviations=deviations,
            modes=modes,
            cells=[list(c) for c in plan],
            retry_rule=protocol["retry_rule"],
        ),
        references=dict(references),
        attempts=rows,
        evaluate_invocations=invocations(out),
        environment_removed=removed,
        links_skipped=skipped,
        created_utc=utc_now(),
        files=bd.file_list(staging),
    )
    write_json(staging / bd.MANIFEST, manifest)
    archive = bd.pack(staging, out / f"{name}.cooke.tar.gz", top=name)
    return archive


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--robot", type=Path, required=True, help="robots/<name>/robot.yaml")
    ap.add_argument(
        "--refs",
        type=Path,
        required=True,
        help="a verify_refs run set (run + score) holding the H and H-H of every seed",
    )
    ap.add_argument("--out", type=Path, required=True, help="a new folder (or an earlier one with --resume)")
    ap.add_argument("--resume", action="store_true", help="continue OUT: run only rollouts without a complete attempt")
    ap.add_argument("--parallel", type=int, default=5, help="episodes at once in each campaign (default 5)")
    ap.add_argument("--jobs", type=int, default=1, help="campaigns (task x mode) at once (default 1)")
    ap.add_argument("--env-file", type=Path, help="machine settings, KEY=VALUE lines (the verify_refs site file)")
    ap.add_argument("--python", help="the benchmark interpreter (default: this one, or PY of --env-file)")
    ap.add_argument("--pack-only", action="store_true", help="run nothing: score and pack what OUT holds")
    dev = ap.add_argument_group("development (the bundle is then not official)")
    dev.add_argument("--tasks", nargs="+", help="only these tasks")
    dev.add_argument("--modes", nargs="+", help="only these modes")
    dev.add_argument("--rollouts", nargs="+", type=int, help="only these rollouts (1-based)")
    dev.add_argument(
        "--person",
        choices=PERSON_MODES,
        default="qwen",
        help="qwen: the evaluation's person (paid, OpenRouter); standin: the free stand-in; local: a "
        "local stand-in server at --person-url",
    )
    dev.add_argument("--person-url", help="with --person local: http://127.0.0.1:<port>/api/v1")
    dev.add_argument("--allow-dirty", action="store_true", help="run from a checkout with local changes")
    args = ap.parse_args(argv)
    root = repo_root()
    protocol = load_protocol(root)
    if args.person == "local" and not (args.person_url or "").startswith(("http://127.0.0.1:", "http://localhost:")):
        ap.error("--person local needs --person-url http://127.0.0.1:<port>/...")
    if args.parallel < 1 or args.jobs < 1:
        ap.error("--parallel and --jobs must be positive")
    settings = yaml.safe_load((root / "configs/benchmark/settings.yaml").read_text())
    if str(settings["human"]["reasoning"]) != str(protocol["person"]["reasoning"]):
        ap.error(
            f"settings.yaml human.reasoning is {settings['human']['reasoning']!r}; the official person runs "
            f"with {protocol['person']['reasoning']!r}"
        )
    code = code_state(root)
    if code["dirty"] and not args.allow_dirty:
        ap.error("the checkout has local changes in its code, configs or tracked runtime assets; commit or use --allow-dirty")
    try:
        robot, robot_sha = robot_spec.load(args.robot, root)
    except (OSError, ValueError) as error:
        ap.error(f"--robot: {error}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".evaluate.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f"{out}: an evaluation or its campaign is still active")
        import tempfile
        args.output_lock = lock.fileno()
        with tempfile.TemporaryDirectory(prefix="cooke-reference-inputs-") as ref_work:
            return run_locked(args, ap, root, out, protocol, code, robot, robot_sha, Path(ref_work))


def run_locked(args, ap, root, out, protocol, code, robot, robot_sha, ref_work):
    plan, deviations = plan_cells(root, args, protocol)
    identity = dict(commit=code["commit"], robot_sha256=robot_sha, cooke_version=protocol["cooke_version"],
                    retry_rule=protocol["retry_rule"], cells=[list(c) for c in plan],
                    person=args.person, person_url=args.person_url)
    identity_file = out / "evaluation-plan.json"
    if args.resume or args.pack_only:
        if not identity_file.is_file() or read_json(identity_file, 1 << 20) != identity:
            ap.error(f"{out}: resume requires the original evaluation plan, person, robot and commit")
        if not (out / at.LEDGER).is_file() and args.pack_only:
            ap.error(f"{out}: no attempts to pack")
        if sha256_file(out / "robot.yaml") != robot_sha:
            ap.error(f"{out}: was run with another robot.yaml")
    else:
        if any(p.name != ".evaluate.lock" for p in out.iterdir()):
            ap.error(f"{out} exists and is not empty (use a new folder, or --resume)")
        shutil.copyfile(args.robot, out / "robot.yaml")
        write_json(identity_file, identity)
    with open(out / INVOCATIONS, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(utc=utc_now(), resume=bool(args.resume), pack_only=bool(args.pack_only))) + "\n")
    if code["dirty"]:
        deviations.append("checkout with local changes")
    if args.person != "qwen":
        deviations.append(f"person: {args.person}")
    needed = {(c[0], c[3]) for c in plan}
    print(f"[{utc_now()}] reference set {args.refs}: verify_refs check against the frozen file", flush=True)
    references, reference_rows = scoring.checked_reference_rows(args.refs, ref_work, needed, root)
    print(f"  {references['summary']}", flush=True)
    env, removed = run_environment(root, out, args, robot)
    args.python = args.python or sys.executable
    runtime = runtime_record(args.python)
    differences = lock_problems(runtime, root / protocol["env_lock"])
    if differences:
        ap.error("episode interpreter differs from the benchmark lock: " + "; ".join(differences))
    if removed:
        print(f"  not passed to the runs (behaviour switches of the caller): {', '.join(removed)}", flush=True)
    ledger = at.Ledger(out)
    reconcile_episodes(out, ledger)
    todo = [] if args.pack_only else pending(plan, at.attempts(ledger.events))
    queue = None
    stop = threading.Event()
    try:
        if todo:
            if any(c[0] == "fruit-skewer" for c in todo):
                (out / "state/detached").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / "scripts/run/run_detached.sh", out / "state/detached/run_detached.sh")
                (out / "state/detached/run_detached.sh").chmod(0o755)
            from cooke.runtime.run_spec import task_module

            adapters = {task: task_module(task) for task in dict.fromkeys(c[0] for c in todo)}
            for adapter in adapters.values():
                if getattr(adapter, "SETUP_COMMAND", None):
                    subprocess.run(
                        [args.python, *adapter.SETUP_COMMAND],
                        cwd=root,
                        env=env,
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
            queued = {task for task, adapter in adapters.items()
                      if "collab" in getattr(adapter, "QUEUE_CONDITIONS", ())}
            if queued and needs_queue(robot, args.person):
                queue = Queue(args.python, out, env)
            groups = {}
            for cell in todo:
                groups.setdefault((cell[0], cell[1]), []).append(cell)
            start = 1 + len({r["campaign"] for r in at.attempts(ledger.events)})

            def handler(signum, frame):
                stop.set()

            for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
                signal.signal(getattr(signal, name), handler)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                futures = [
                    pool.submit(
                        run_campaign,
                        root,
                        out,
                        args,
                        env,
                        ledger,
                        task,
                        mode,
                        cells,
                        start + i,
                        queue.url if queue and task in queued else None,
                        stop,
                    )
                    for i, ((task, mode), cells) in enumerate(groups.items())
                ]
                for future in futures:
                    future.result()
    finally:
        if queue is not None:
            queue.stop()
    if stop.is_set():
        print("stopped: resume with --resume", flush=True)
        return 2
    if not args.allow_dirty:
        from cooke.runtime.run_source import changed_shared_files

        changed = changed_shared_files(root)
        if changed:
            ap.error(f"tracked runtime assets changed during evaluation: {changed[:5]}")
    person = person_record(root, args.person, args.person_url)
    archive = pack_and_score(
        root, out, protocol, robot, robot_sha, plan, deviations, person, references, reference_rows, code, removed, runtime
    )
    result = read_json(archive.parent / "bundle" / archive.name.split(".")[0] / "result.json", 1 << 30)
    print(
        json.dumps(
            dict(
                bundle=str(archive),
                problems=result["problems"],
                overall={m: v["overall"] for m, v in result["aggregate"]["modes"].items()},
            ),
            indent=1,
        )
    )
    return 0 if not result["problems"] else 1
