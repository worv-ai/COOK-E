"""Fruit Skewer's own campaign routes: bounded coverage diagnostics and episodes through the local detached launcher."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import threading
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DISK_FLOOR_GIB = float(os.environ.get("COOKE_DISK_FLOOR_GIB", "15"))


FRUIT_BOWLS = (
    "strawberry",
    "grape_green",
    "grape_red",
    "banana",
    "pineapple",
    "melon",
    "kiwi",
    "olive_green",
)


KNOWN_FRUIT_FLAGS = frozenset((
    "FRUIT_ARM_STIFFNESS", "FRUIT_CHECK_WALL_S", "FRUIT_PERSON_ABSOLUTE_GOALS", "FRUIT_PERSON_ACTIVITY",
    "FRUIT_PERSON_APPROACH_REACH_CHECK", "FRUIT_PERSON_APPROACH_ROUTE_SEARCH", "FRUIT_PERSON_ASSIST_APPROACH_IK",
    "FRUIT_PERSON_ASSIST_AXIAL", "FRUIT_PERSON_ASSIST_FOOT_SPACING", "FRUIT_PERSON_ASSIST_POSE",
    "FRUIT_PERSON_ASSIST_POSE_FALLBACK", "FRUIT_PERSON_ASSIST_REQUEST", "FRUIT_PERSON_ASSIST_THREAD_FINGERS",
    "FRUIT_PERSON_ASSIST_TIP_GUIDE", "FRUIT_PERSON_ASSIST_TIP_ORIENTATION", "FRUIT_PERSON_ATTACH",
    "FRUIT_PERSON_ATTACH_CAPTURE_M", "FRUIT_PERSON_ATTACH_FOREARM_FORWARD_M", "FRUIT_PERSON_ATTACH_FREE_HAND_UP",
    "FRUIT_PERSON_ATTACH_TAKEOFF", "FRUIT_PERSON_ATTACH_THREADED_CONTACTS", "FRUIT_PERSON_BIMANUAL",
    "FRUIT_PERSON_BOARD_PIECES", "FRUIT_PERSON_CARRIED_NOT_CLUTTER", "FRUIT_PERSON_CLOSE_STANCE",
    "FRUIT_PERSON_CLOSE_STANCE_GAP_M", "FRUIT_PERSON_COMPACT_FINGERS", "FRUIT_PERSON_CONTACT_POLICY",
    "FRUIT_PERSON_DESCENT_SEARCH", "FRUIT_PERSON_EXEC_VIEW", "FRUIT_PERSON_FAIL_GUARD", "FRUIT_PERSON_FAIL_MASK_S",
    "FRUIT_PERSON_FAIL_REPEAT", "FRUIT_PERSON_FAIL_REPEAT_MASK_S", "FRUIT_PERSON_FAST_ALIGN", "FRUIT_PERSON_FIXES",
    "FRUIT_PERSON_FOOT_CLEARANCE", "FRUIT_PERSON_FOOT_SWING_OUTWARD_M", "FRUIT_PERSON_FRUIT_TILT_DEG",
    "FRUIT_PERSON_GEOMETRIC_STANCE", "FRUIT_PERSON_GRASP_FIXES", "FRUIT_PERSON_GRASP_SEARCH",
    "FRUIT_PERSON_GRIP_EXTRA_CLEARANCE_M", "FRUIT_PERSON_GUARDED_SKEWER_CLEARANCE", "FRUIT_PERSON_HANDLE_RETREAT_M",
    "FRUIT_PERSON_HANDOFFS", "FRUIT_PERSON_HELD_PUTDOWN", "FRUIT_PERSON_HELD_RECOVER", "FRUIT_PERSON_HOLDER_MAX_LEAN_DEG",
    "FRUIT_PERSON_HOLDER_PROBE_HOME", "FRUIT_PERSON_HOLDER_STANCE_FINE", "FRUIT_PERSON_HOLDER_STANCE_FORWARDS",
    "FRUIT_PERSON_HOLDER_STANCE_MAX_LEAN", "FRUIT_PERSON_HOLDER_STANCE_SEARCH", "FRUIT_PERSON_HOLDER_WIDE",
    "FRUIT_PERSON_HOLD_ON_FAILURE", "FRUIT_PERSON_HOLD_PITCH_DEG", "FRUIT_PERSON_HUMAN", "FRUIT_PERSON_HYBRID_PACE",
    "FRUIT_PERSON_KNOCK_LOGGED", "FRUIT_PERSON_LAST_PIECE_TRADE", "FRUIT_PERSON_LEVEL_FROM_STATION",
    "FRUIT_PERSON_LINEUP_STICK", "FRUIT_PERSON_LIVE_PACE", "FRUIT_PERSON_LOW_REACH", "FRUIT_PERSON_LOW_TRANSIT",
    "FRUIT_PERSON_NATURAL_GRASP", "FRUIT_PERSON_NATURAL_PACE", "FRUIT_PERSON_NATURAL_PLAN", "FRUIT_PERSON_NATURAL_REACH",
    "FRUIT_PERSON_NO_DIRECTING", "FRUIT_PERSON_ORDER_GUARD", "FRUIT_PERSON_PAIRED_ALIGNMENT", "FRUIT_PERSON_PAIRED_CENTRE",
    "FRUIT_PERSON_PAIRED_PIERCE", "FRUIT_PERSON_PALM_APPROACH", "FRUIT_PERSON_PIERCE_KEEP_WRISTS",
    "FRUIT_PERSON_PIERCE_RETRY", "FRUIT_PERSON_PITCH_SEARCH", "FRUIT_PERSON_POSE", "FRUIT_PERSON_PREALIGN_WRISTS",
    "FRUIT_PERSON_PRECISE_IK_RECOVERY", "FRUIT_PERSON_PROGRESS", "FRUIT_PERSON_QWEN_STICKS", "FRUIT_PERSON_REACH_FALLBACK",
    "FRUIT_PERSON_RECOVERY", "FRUIT_PERSON_RELEASE_CHECK", "FRUIT_PERSON_RELEASE_OPEN_DELTA", "FRUIT_PERSON_RELEASE_REQUIRED",
    "FRUIT_PERSON_RETURN_WRIST_RESET", "FRUIT_PERSON_ROBOT_BOARD_PIECES", "FRUIT_PERSON_ROBOT_BOARD_REACH_M",
    "FRUIT_PERSON_ROBOT_OBSERVED", "FRUIT_PERSON_RULE_PAUSE_S", "FRUIT_PERSON_SCHEDULE", "FRUIT_PERSON_SEATED_RELEASE",
    "FRUIT_PERSON_SELF_CLEARANCE", "FRUIT_PERSON_SERVE_FAIL_MASK_S", "FRUIT_PERSON_SERVE_STEP_FALLBACK",
    "FRUIT_PERSON_SERVE_STEP_TO_SPOT", "FRUIT_PERSON_SERVE_WAIT_S", "FRUIT_PERSON_SERVE_YAW_DEG", "FRUIT_PERSON_SKEWER_ORDER",
    "FRUIT_PERSON_SKILL_RECOVERY", "FRUIT_PERSON_SPACE_GUARD", "FRUIT_PERSON_SPACE_MARGIN_M",
    "FRUIT_PERSON_STATION_BOWL_GAP_MM", "FRUIT_PERSON_STATION_GRIP_GAP_M", "FRUIT_PERSON_STATION_LOCAL",
    "FRUIT_PERSON_STATION_PARK", "FRUIT_PERSON_STATION_PLAN_BUDGET_S", "FRUIT_PERSON_STATION_POSE",
    "FRUIT_PERSON_STATION_PUSH_WINDOW", "FRUIT_PERSON_STATION_TIP_MARGIN_M", "FRUIT_PERSON_STATION_TURN_MAX_DEG",
    "FRUIT_PERSON_STICKS_FALLBACK", "FRUIT_PERSON_SUPERSEDED", "FRUIT_PERSON_SYNC_POSE", "FRUIT_PERSON_TABLE_PICK",
    "FRUIT_PERSON_THREAD_ADAPTIVE_HEIGHT", "FRUIT_PERSON_THREAD_FORWARD_M", "FRUIT_PERSON_THREAD_LEAN_FALLBACK",
    "FRUIT_PERSON_THREAD_LIFT_M", "FRUIT_PERSON_THREAD_LOCAL", "FRUIT_PERSON_THREAD_POSITION_EXTENDED",
    "FRUIT_PERSON_THREAD_POSITION_SEARCH", "FRUIT_PERSON_THREAD_REACH_CHECK", "FRUIT_PERSON_THREAD_RETREAT_M",
    "FRUIT_PERSON_THREAD_ROLL_SEARCH", "FRUIT_PERSON_THREAD_STATION", "FRUIT_PERSON_THREAD_TIP_DETOUR",
    "FRUIT_PERSON_THREAD_VIA_HIGH", "FRUIT_PERSON_TIP_CAPACITY_GAP", "FRUIT_PERSON_TRAJECTORY_GUARD",
    "FRUIT_PERSON_TRANSIT_ABOVE_ITEM_M", "FRUIT_PERSON_TRANSIT_ABOVE_TABLE_M", "FRUIT_PERSON_TURN_ROUTE_SEARCH",
    "FRUIT_PERSON_WALK", "FRUIT_PERSON_WALK_FA", "FRUIT_PERSON_WALK_TRY_LEAN", "FRUIT_PERSON_WITHDRAW_HELD",
    "FRUIT_PERSON_WRONG_BOWL", "FRUIT_PERSON_YIELD", "FRUIT_DEBUG", "FRUIT_EMPTY_NOT_SERVED", "FRUIT_ORDER_COUNTED",
    "FRUIT_PAIR_HONEST_STOP", "FRUIT_PAIR_PLACE_OWN", "FRUIT_PAIR_PX", "FRUIT_PAIR_QWEN_STICKS_A",
    "FRUIT_PAIR_QWEN_STICKS_B", "FRUIT_PAIR_RESERVE", "FRUIT_PAIR_STICKS", "FRUIT_PAIR_TAKEOVER",
    "FRUIT_PICK_FIRST_NATURAL", "FRUIT_PIERCE_ANY", "FRUIT_PLAN_DEADLINE_S", "FRUIT_PLAN_PROBE_ITERS",
    "FRUIT_RECORD_STATES", "FRUIT_REC_CAMERA", "FRUIT_RULES", "FRUIT_RULES_LOG", "FRUIT_SCENARIO", "FRUIT_SCORE_ATTACHED",
    "FRUIT_SCRIPT", "FRUIT_SERVE_LANE_SPACING_M", "FRUIT_SERVE_PACK_DENSE", "FRUIT_SERVE_PACK_FAR",
    "FRUIT_SERVE_ROBOT_CLEAR_M", "FRUIT_SERVING_GATE", "FRUIT_SERVING_SKEWERS", "FRUIT_SKILL",
    "FRUIT_STALL_DUMP_S", "FRUIT_STATES_COMPRESS_MODELS", "FRUIT_STATES_SHARED_MODELS", "FRUIT_V4_TEST_SKEWERS",
))


def load_fruit_profile(path):
    """Resolve diagnostic behavior from a complete YAML profile, without ambient flags."""
    import yaml

    raw = Path(path).read_bytes()
    spec = yaml.safe_load(raw)
    flags = spec.get("fruit_flags") if isinstance(spec, dict) else None
    if (not isinstance(flags, dict) or not flags.get("FRUIT_SCENARIO")
            or any(not isinstance(k, str) or not k.startswith("FRUIT_")
                   or not isinstance(v, str) for k, v in flags.items())):
        raise ValueError("fruit profile requires string FRUIT_* flags including FRUIT_SCENARIO")
    unknown = sorted(set(flags) - KNOWN_FRUIT_FLAGS)
    if unknown:
        raise ValueError(f"fruit profile {path} uses a setting this version does not know: {', '.join(unknown)} "
                         "(renamed or removed; see KNOWN_FRUIT_FLAGS in scripts/run/fruit_skewer/campaign.py)")
    return dict(flags), hashlib.sha256(raw).hexdigest()


def _use_profile_flags(flags):
    """A profile's FRUIT_* flags replace every inherited FRUIT_* setting of this process (coverage and the local
    launcher route; one copy)."""
    for key in list(os.environ):
        if key.startswith("FRUIT_"):
            del os.environ[key]
    os.environ.update(flags)


def _wait_detached(registry, name, timeout, start, status, record, stopping=None):
    exit_file = registry / (name + ".exit")
    record.update(status="running", detached_name=name, log=str(registry / (name + ".log")))
    deadline = time.monotonic() + timeout + 60
    while True:
        remaining = deadline - time.monotonic()
        if stopping is not None and stopping.is_set() and not exit_file.exists():
            entries = registry / "registry.tsv"
            for line in entries.read_text().splitlines() if entries.is_file() else ():
                fields = line.split("\t")
                if len(fields) == 5 and fields[0] == name:
                    try:
                        os.kill(int(fields[1]), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            stopping = None
        try:
            raw = exit_file.read_text().strip()
        except FileNotFoundError:
            if remaining <= 0:
                record.update(status="worker_status_missing", exit_code=124)
                return None
        else:
            record.update(status="finished", exit_code=int(raw) if raw.isdigit() else 1, detached_exit=raw)
            return raw
        record.update(wall_s=time.time() - start, last_checked=time.time())
        status.write_text(json.dumps(record, indent=2) + "\n")
        time.sleep(min(10, remaining))


def fruit_coverage(args, parser):
    """Run bounded diagnostics through the configured detached launcher.

    The campaign owns concurrency and status; each simulator receives its own
    memory scope and timeout. Exit status and physical success remain separate.
    """
    if args.experiment or args.setting or args.layout or args.pnp_fallback:
        parser.error(
            "fruit-coverage uses FRUIT_SCENARIO and FRUIT_* settings; sandwich overrides are unsupported"
        )
    profile = getattr(args, "fruit_profile", None)
    profile_hash = None
    if profile:
        try:
            flags, profile_hash = load_fruit_profile(profile)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        _use_profile_flags(flags)
    if not args.detached_launcher or not args.detached_launcher.is_file():
        parser.error("fruit-coverage requires an existing --detached-launcher")
    if args.parallel > 3 or not 1 <= args.case_timeout_s <= 3600:
        parser.error("local fruit coverage permits at most 3 workers and 1..3600 seconds per case")
    if not os.environ.get("FRUIT_SCENARIO"):
        parser.error("fruit-coverage requires FRUIT_SCENARIO")
    if args.fruit_serving_halves and args.fruit_pieces:
        parser.error("serving halves own their complete16-piece stock; fruit-pieces is unsupported")
    args.fruit_kinds = ([f"serving-{half}" for half in args.fruit_serving_halves]
                        if args.fruit_serving_halves else args.fruit_kinds or list(FRUIT_BOWLS))
    pieces_by_kind = {}
    if args.fruit_pieces:
        if len(set(args.fruit_pieces)) != len(args.fruit_pieces):
            parser.error("fruit pieces must be unique")
        for piece in args.fruit_pieces:
            kind, _, index = piece.rpartition("_")
            if kind not in args.fruit_kinds or index not in ("1", "2", "3", "4"):
                parser.error("fruit pieces must name selected v4k bowl pieces (kind_1..kind_4)")
            pieces_by_kind.setdefault(kind, []).append(piece)
        if set(pieces_by_kind) != set(args.fruit_kinds):
            parser.error("provide at least one fruit piece for every selected bowl")
    deadline = None
    if args.stop_at:
        try:
            parsed = datetime.fromisoformat(args.stop_at)
            if parsed.tzinfo is None:
                raise ValueError("timezone required")
            deadline = parsed.timestamp()
        except ValueError:
            parser.error("--stop-at must be an ISO timestamp including timezone")
    args.out.mkdir(parents=True, exist_ok=True)
    launcher = args.detached_launcher.resolve()
    registry = launcher.parent
    jobs = [(seed, kind) for seed in args.seeds for kind in args.fruit_kinds]
    if len(set(jobs)) != len(jobs):
        parser.error("fruit kinds must be unique")
    token = hashlib.sha256(str(args.out.resolve()).encode()).hexdigest()[:10]
    if any((args.out / f"seed-{seed}" / kind).exists() for seed, kind in jobs):
        parser.error("fruit output directories must be fresh")
    if profile:
        (args.out / "experiment.yaml").write_bytes(profile.read_bytes())

    def run(job):
        seed, kind = job
        out = args.out / f"seed-{seed}" / kind
        out.mkdir(parents=True, exist_ok=False)
        name = f"fruitcov_{token}_{seed}_{kind}"
        argv = [
            sys.executable,
            str(ROOT / "scripts/run/fruit_skewer/piece_coverage.py"),
            "--serving-half" if args.fruit_serving_halves else "--kind",
            kind.removeprefix("serving-") if args.fruit_serving_halves else kind,
            "--seed",
            str(seed),
            "--out",
            str(out),
        ]
        if not args.fruit_video:
            argv.append("--no-video")
        if pieces_by_kind:
            argv.extend(("--pieces", ",".join(pieces_by_kind[kind])))
        remaining = int(deadline - time.time()) if deadline is not None else args.case_timeout_s
        timeout = max(1, min(args.case_timeout_s, remaining))
        command = [str(launcher), name, str(out), str(timeout), "8", "--", *argv]
        record = dict(
            seed=seed,
            kind=kind,
            condition="fruit-coverage",
            argv=argv,
            launcher_command=command,
            seed_scope="human starting pose jitter; fixed objects",
            output=str(out),
            memory_cap_gib=8,
            simulation_success=None,
            fruit_profile_sha256=profile_hash,
            fruit_flags={k: v for k, v in os.environ.items() if k.startswith("FRUIT_")},
        )
        status = out / "process.json"
        start = time.time()
        if args.validate_only:
            record.update(exit_code=0, validated_only=True)
        elif remaining < 1:
            record.update(exit_code=75, reason="checkpoint deadline reached; case not launched")
        elif shutil.disk_usage(ROOT).free < DISK_FLOOR_GIB * 1024**3:
            record.update(exit_code=75, reason=f"less than {DISK_FLOOR_GIB:g} GiB disk free; case not launched")
        else:
            launched = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            record.update(launch_stdout=launched.stdout, launch_stderr=launched.stderr)
            if launched.returncode:
                record.update(exit_code=launched.returncode, reason="detached launch failed")
            else:
                raw = _wait_detached(registry, name, timeout, start, status, record)
                result = out / "result.json"
                if raw is not None and result.exists():
                    case = json.loads(result.read_text())
                    record.update(
                        simulation_success=bool(case.get("clean_episode")) and raw == "0",
                        retained=case.get("retained"),
                        clean_pieces=case.get("clean_pieces"),
                        requested=case.get("requested"),
                    )
                    if "clean_practical" in case:
                        record.update(
                            practical_success=bool(case.get("clean_practical")) and raw == "0",
                            practical_clean_pieces=case.get("practical_clean_pieces"),
                        )
        record["wall_s"] = time.time() - start
        status.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        results = list(pool.map(run, jobs))
    (args.out / "campaign.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(r["exit_code"] for r in results))


def fruit_local_benchmark(args, parser, spec):
    """Fruit solo/pair benchmark episodes on this PC (no Slurm here) through the local detached launcher.

    Opt-in by ``--task fruit-skewer --detached-launcher``. The experiment YAML gives the task and limits
    (fruit_skewer.benchmark.command builds each episode's command, as on Slurm); ``--fruit-profile`` gives the person's
    controller flags (FRUIT_*), replacing ambient ones. Each episode owns its process, memory scope and output
    directory. Process exit is not task success.
    """
    from scripts.run.fruit_skewer import benchmark as fruit_commands

    if args.condition not in ("solo", "pair", "collab", "robot-alone", "pair-qwen"):
        parser.error("the local fruit route runs solo, pair, collab (local Qwen + an OpenRouter robot) and "
                     "robot-alone (the model robot alone, the person parked)")
    if not args.detached_launcher.is_file():
        parser.error("--detached-launcher must exist")
    if args.parallel > 3 or not 1 <= args.case_timeout_s <= 8 * 3600:
        parser.error("local fruit benchmarks permit at most 3 workers and 1..28800 seconds per episode")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"seed-{seed}").exists() for seed in args.seeds):
        parser.error("fruit output directories must be fresh")
    launcher = args.detached_launcher.resolve()
    registry = launcher.parent
    token = hashlib.sha256(str(args.out.resolve()).encode()).hexdigest()[:10]
    from cooke.runtime.run_source import freeze_source, source_environment
    from cooke.runtime.run_spec import load_experiment

    source = freeze_source(ROOT, args.out / "source", args.experiment)
    experiment = source / "experiment.yaml"
    spec = load_experiment(experiment, root=source)
    args.fruit_profile = Path(spec["task_flags"]) if spec.get("task_flags") else None
    if args.fruit_profile:
        try:
            flags, profile_hash = load_fruit_profile(args.fruit_profile)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if (source / flags["FRUIT_SCENARIO"]).resolve() != Path(spec["scenario"]).resolve():
            parser.error("the fruit profile's FRUIT_SCENARIO must be the experiment's task.scene")
        (args.out / "fruit_profile.yaml").write_bytes(args.fruit_profile.read_bytes())
        _use_profile_flags(flags)
    else:
        profile_hash = None

    stopping = threading.Event()

    def run(seed):
        if stopping.is_set():
            return dict(seed=seed, exit_code=143)
        out = args.out / f"seed-{seed}"
        out.mkdir(parents=True, exist_ok=False)
        from cooke.runtime.run_spec import write_case

        write_case(out, "fruit-skewer", args.condition, experiment)
        environ = source_environment(os.environ, ROOT, source)
        from cooke.runtime.run_env import caller_overrides, environment_record, warn_overrides

        caller = {k: v for k, v in environ.items() if not (args.fruit_profile and k.startswith("FRUIT_"))}
        argv, env, resolved = fruit_commands.command(args.condition, seed, out, spec, environ=environ, root=source)
        from cooke.runtime.replay_source import rollout_env

        rollout_env(env, out, seed)
        fruit_commands.save_provenance(out, resolved, experiment)
        name = f"fruitbench_{token}_{args.condition}_{seed}"
        command = [str(launcher), name, str(out), str(args.case_timeout_s), "8", "--", *argv]
        record = dict(seed=seed, task="fruit-skewer", condition=args.condition, argv=argv, launcher_command=command,
                      output=str(out), memory_cap_gib=8, transport=resolved["transport"], simulation_success=None,
                      fruit_profile_sha256=profile_hash, source_manifest=str(source / "source.json"),
                      fruit_flags={k: v for k, v in env.items() if k.startswith("FRUIT_")},
                      environment=environment_record(env), environment_overrides=caller_overrides(caller, env),
                      note="Process exit is not task success; inspect episode.json and physical evidence.")
        warn_overrides(record["environment_overrides"], f"fruit seed {seed}")
        status = out / "process.json"
        start = time.time()
        if args.validate_only:
            record.update(exit_code=0, validated_only=True)
        elif shutil.disk_usage(ROOT).free < DISK_FLOOR_GIB * 1024**3:
            record.update(exit_code=75, reason=f"less than {DISK_FLOOR_GIB:g} GiB disk free; episode not launched")
        else:
            env["COOKE_LAUNCH_FOREGROUND"] = "1"
            with (out / "launcher.log").open("w") as log, subprocess.Popen(
                command, cwd=source, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT
            ) as process:
                while process.poll() is None and not stopping.wait(0.25):
                    pass
                if stopping.is_set() and process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                record.update(launch_log=str(out / "launcher.log"), exit_code=process.wait())
            if not process.returncode:
                _wait_detached(registry, name, args.case_timeout_s, start, status, record, stopping)
        record["wall_s"] = time.time() - start
        status.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        return record

    handlers = {sig: signal.signal(sig, lambda *_: stopping.set())
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    try:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            results = list(pool.map(run, args.seeds))
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    (args.out / "campaign.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(r["exit_code"] for r in results))
