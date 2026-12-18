"""``replay-check``: run recorded rollouts of a bundle again on this machine, every model call answered from the
bundle's own records, and compare the simulator states frame by frame.

    python scripts/run/cooke_submission.py replay-check BUNDLE.cooke.tar.gz --sample N --out DIR \\
        [--env-file site.env] [--offline] [--jobs K]

The rollouts: ``--sample N`` counted rollouts chosen at random (seeded by the bundle's sha256, or ``--seed``), or
``--attempts ID ...``. Each one's campaign runs again (``campaign_run.py`` with the bundle's robot.yaml, the rollout's
task, mode and seed, the bundle's person mode) at this checkout, which must be the bundle's commit, with:

- the robot agent's replies, the VLA action chunks, the person's and a planner's replies, all from the rollout's
  records (cooke/runtime/replay_source.py), never from a model or a server;
- the recorded thinking times (a latency-aware answer takes effect at its recorded time);
- the recorded outcomes of the wall-clock budgets (cooke/runtime/wall_clock.py);
- a placeholder key file, and with ``--offline`` no network at all (``unshare --user --map-current-user --net``).

Then, per rollout: the replayed and recorded states (time, qpos, qvel, act, ctrl, mocap_pos, mocap_quat, eq_active)
compared bit for bit (frame counts, the first differing frame and its largest difference); how many VLA requests
and chat requests the replay built equal the recorded ones (sha256; every recorded request of the person must be
built again, and each reply used must equal the recorded chat reply), how many robot decisions it found recorded,
and how many prompt records it wrote again unchanged. ``DIR/replay.json`` holds
the report; ``DIR/<attempt id>/vla_requests/<issue>.npz`` the VLA requests whose digest matched (for model-check).
Nothing from the bundle is executed or unpickled; the runs use this checkout's code only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

from cooke.submission import attempts as at
from cooke.submission import bundle as bd
from cooke.submission import robot_spec
from cooke.submission.common import (
    git,
    load_protocol,
    read_json,
    repo_root,
    utc_now,
    write_json,
)
from cooke.submission.records import CHUNK, MAX_MEMBER_BYTES, PHYSICS_KEYS, _npz_arrays

SETTINGS = dict(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PAIR_PHYSICS_THREADS="1",
    RESERVE_GB="0",
    COOKE_DISK_FLOOR_GIB="15",
    PYTHONDONTWRITEBYTECODE="1",
    GIT_LFS_SKIP_SMUDGE="1",
)
DROPPED_PREFIXES = ("COOKE_", "HRC_", "OPENROUTER_")


def choose(counted: list[dict], sample: int | None, attempts: list[str] | None, seed: int) -> list[dict]:
    """The rollouts to replay: ``attempts`` by id, else ``sample`` of ``counted`` at random (``seed``)."""
    if attempts:
        by_id = {r["attempt_id"]: r for r in counted}
        missing = [a for a in attempts if a not in by_id]
        if missing:
            raise ValueError(f"not counted attempts of this bundle: {missing}")
        return [by_id[a] for a in attempts]
    n = min(int(sample or 0), len(counted))
    return sorted(random.Random(seed).sample(counted, n), key=lambda r: r["attempt_id"])


def states_folder(seed_folder: Path) -> Path | None:
    hits = sorted(
        p.parent
        for p in Path(seed_folder).rglob("states/manifest.json")
        if "source" not in p.relative_to(seed_folder).parts
    )
    return hits[0] if len(hits) == 1 else None


def physics_arrays(states: Path) -> dict:
    """{key: one array over all frames} of a recorded states folder (chunks in manifest order; no pickle)."""
    import numpy as np

    manifest = read_json(states / "manifest.json", 1 << 24)
    parts = {k: [] for k in PHYSICS_KEYS}
    for name in manifest.get("chunks") or []:
        if not isinstance(name, str) or not CHUNK.fullmatch(name):
            raise ValueError(f"bad chunk name {name!r}")
        arrays = _npz_arrays(states / name, MAX_MEMBER_BYTES)
        for key in PHYSICS_KEYS:
            if key in arrays:
                parts[key].append(np.asarray(arrays[key]))
    return {k: np.concatenate(v) for k, v in parts.items() if v}


def compare_states(recorded: Path, replayed: Path) -> dict:
    """Frame-by-frame comparison of two states folders: ``identical`` (every physics array bit for bit), the frame
    counts, and the first differing frame with its time and largest difference per array."""
    import numpy as np

    a, b = physics_arrays(recorded), physics_arrays(replayed)
    out = dict(frames_recorded=int(len(a.get("time", []))), frames_replayed=int(len(b.get("time", []))))
    if set(a) != set(b):
        out.update(identical=False, why=f"arrays differ: {sorted(set(a) ^ set(b))}")
        return out
    n = min(out["frames_recorded"], out["frames_replayed"])
    first, detail = None, {}
    for key in a:
        x, y = a[key][:n], b[key][:n]
        if x.shape[1:] != y.shape[1:]:
            out.update(identical=False, why=f"{key}: shapes {x.shape} and {y.shape}")
            return out
        rows = np.flatnonzero(np.any((x != y).reshape(n, -1), axis=1)) if n else np.array([], int)
        if len(rows):
            k = int(rows[0])
            first = k if first is None else min(first, k)
            diff = np.abs(x.astype(np.float64) - y.astype(np.float64)).reshape(n, -1)
            detail[key] = dict(first_frame=k, max_abs_diff=float(np.max(diff)), frames_differing=int(len(rows)))
    same_length = out["frames_recorded"] == out["frames_replayed"]
    out["identical"] = first is None and same_length
    if first is not None:
        out.update(first_differing_frame=first, first_differing_time=float(a["time"][first]), arrays=detail)
    if not same_length:
        out["why"] = "the replay recorded a different number of frames"
    return out


def last_recorded_vla_issue(recorded_seed: Path) -> int | None:
    """The highest VLA call issue the recording holds (its robot traces, ``model_policy/*/trace.jsonl``)."""
    last = None
    for path in Path(recorded_seed).rglob("trace.jsonl"):
        if "model_policy" not in path.parts:
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("kind") == "vla_call" and row.get("issue") is not None:
                    last = int(row["issue"]) if last is None else max(last, int(row["issue"]))
    return last


def replay_events(seed_folder: Path, recorded_seed: Path | None = None) -> dict:
    """How many VLA and chat requests of the replay equal the recorded ones (replay_source's events).

    A rollout can end while the robot's last VLA request is still in flight: the recording then has no row for it
    (its answer would have applied after the end), and the replay builds the same request again. Such trailing
    requests, above the last issue the recording holds (``recorded_seed``) and after every other request, are counted
    as ``vla_requests_unanswered_at_end``, not as mismatches; any other unmatched request stays a mismatch."""
    out = dict(vla_requests=0, vla_requests_matching=0, chat_requests=0, chat_requests_matching=0, decisions=0)
    out["decisions_matching"] = 0
    out["vla_requests_unanswered_at_end"] = 0
    out.update(person_replies=0, person_replies_matching=0)
    vla = []
    for path in Path(seed_folder).rglob("replay_events.jsonl"):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            kind = {"vla_request": "vla_requests", "chat_request": "chat_requests", "decision": "decisions",
                    "person_reply": "person_replies"}.get(event.get("kind"))  # fmt: skip
            if kind:
                out[kind] += 1
                out[f"{kind}_matching"] += bool(event.get("match"))
            if kind == "vla_requests":
                vla.append(event)
    if recorded_seed is not None:
        out["chat_requests_recorded"] = recorded_chat_requests(recorded_seed)
    last = last_recorded_vla_issue(recorded_seed) if recorded_seed is not None else None
    if last is not None:
        for event in reversed(vla):
            if event.get("match") or event.get("issue") is None or int(event["issue"]) <= last:
                break
            out["vla_requests_unanswered_at_end"] += 1
    return out


def recorded_chat_requests(recorded_seed: Path) -> int:
    """How many of the person's chat requests (rows with ``actor: person``) the rollout's ``chat_calls.jsonl`` files
    record. A planner's or robot agent's rows are not counted: their decisions are replayed from the robot's trace, so
    a replay never sends their requests."""
    total = 0
    for path in Path(recorded_seed).rglob("chat_calls.jsonl"):
        if path.is_symlink() or not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line) if line.strip() else None
            except ValueError:
                row = None
            total += isinstance(row, dict) and row.get("actor") == "person"
    return total


def records_consistent(result: dict) -> bool:
    """Every recorded model request of the rollout was built again unchanged by the replay: VLA requests (a trailing
    request unanswered at the episode end excepted), robot decisions, prompt records and chat requests (each of the
    person's recorded requests built again; the raw replies used equal to the recorded chat replies). The answers
    come from the bundle, so the states can match while a changed request would not; both must hold."""
    vla_expected = result.get("vla_requests", 0) - result.get("vla_requests_unanswered_at_end", 0)
    return (
        result.get("vla_requests_matching", 0) == vla_expected
        and result.get("decisions_matching", 0) == result.get("decisions", 0)
        and result.get("prompts_matching", 0) == result.get("prompts", 0)
        and result.get("chat_requests_matching", 0) == result.get("chat_requests", 0)
        and result.get("chat_requests", 0) == result.get("chat_requests_recorded", result.get("chat_requests", 0))
        and result.get("person_replies_matching", 0) == result.get("person_replies", 0)
    )


def exit_status(report: dict) -> int:
    """0 only when every replayed rollout is IDENTICAL (bit-identical states) and its records are consistent."""
    rollouts = report.get("rollouts") or []
    ok = all(r.get("identical") and r.get("records_consistent") for r in rollouts)
    return 0 if rollouts and ok else 1


def compare_prompts(recorded: Path, replayed: Path) -> dict:
    """How many of the robot agent's recorded prompt records (``prompts.jsonl``, per ``model_policy/<layout>``) the
    replay wrote again unchanged, in order."""
    from cooke.runtime.replay_source import _layout_key

    def lines(root):
        out = {}
        for path in sorted(Path(root).rglob("prompts.jsonl")):
            if "model_policy" in path.parts:
                out[_layout_key(path)] = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        return out

    theirs, mine = lines(recorded), lines(replayed)
    total = sum(len(v) for v in theirs.values())
    same = sum(a == b for key, rows in theirs.items() for a, b in zip(rows, mine.get(key, [])))
    return dict(prompts=total, prompts_matching=same)


def check_key_env(name: str) -> str:
    """The bundle's ``agent.key_env``, accepted only under robot_spec's rule (``NAME_KEY`` outside the benchmark's own
    prefixes): the replay gives it a placeholder value, so it must never name an organiser variable."""
    try:
        return robot_spec.key_env_name(name)
    except robot_spec.RobotSpecError:
        raise ValueError(f"robot.yaml agent.key_env {name!r}: replay-check accepts only a key variable name "
                         "(NAME_KEY, not one of the benchmark's own prefixes); this bundle is refused") from None


def replay_environment(root: Path, out: Path, manifest: dict, robot: dict, env_file: Path | None) -> dict:
    """The replay runs' environment: the caller's without behaviour switches or keys, the site file, the reference
    settings, the bundle's person mode, a placeholder key file."""
    from cooke.runtime.run_env import MACHINE_SETTINGS, RUN_PLUMBING, recorded
    from cooke.submission.evaluate import read_env_file

    env = {
        k: v
        for k, v in os.environ.items()
        if k == "COOKE_KITCHEN_PYTHON"
        or (k in MACHINE_SETTINGS and k in RUN_PLUMBING and not k.startswith("COOKE_INFERENCE"))
        or (not (recorded(k) and k not in MACHINE_SETTINGS) and not k.startswith(DROPPED_PREFIXES))
    }
    env = {k: v for k, v in env.items() if not robot_spec_secret(k)}
    if env_file:
        env.update(read_env_file(env_file))
    env.update(SETTINGS)
    env["PYTHONPATH"] = f"{root}{os.pathsep}{root / 'scripts/run'}"
    env.setdefault("SLURM_JOB_ID", "local")
    cache = out / ".cache"
    (cache / "canape").mkdir(parents=True, exist_ok=True)
    env["COOKE_MODEL_CACHE"] = str(cache / "canape")
    env["XDG_CACHE_HOME"] = str(cache / "xdg")
    key = cache / "no-key"
    key.write_text("not-a-real-key")
    key.chmod(0o600)
    env["OPENROUTER_KEY_FILE"] = str(key)
    agent = robot.get("agent") or {}
    if agent.get("key_env"):
        env[check_key_env(agent["key_env"])] = "not-a-real-key"
    person = manifest.get("person") or {}
    if person.get("mode") == "standin":
        env["HRC_HUMAN_STANDIN"] = "1"
    elif person.get("mode") == "local":
        env["HRC_PERSON_URL"] = str(person.get("url") or "http://127.0.0.1:9/api/v1")
    return env


def robot_spec_secret(name: str) -> bool:
    from cooke.runtime.run_env import SECRET

    return bool(SECRET.search(name))


def replay_one(root: Path, top: Path, out: Path, row: dict, env: dict, python: str, offline: bool) -> dict:
    """Replay one counted rollout ``row`` of the unpacked bundle ``top`` into ``out/<attempt id>``."""
    here = out / row["attempt_id"]
    if here.exists():
        shutil.rmtree(here)
    here.mkdir(parents=True)
    recorded = top / "runs" / row["campaign"]
    campaign = here / "campaign"
    argv = [python, str(root / "scripts/run/campaign_run.py"), "--task", row["task"], "--condition", "collab",
            "--eval-mode", row["mode"], "--robot-file", str(top / "robot.yaml"), "--seeds", str(row["seed"]),
            "--parallel", "1", "--out", str(campaign)]  # fmt: skip
    if row["task"] == "fruit-skewer":
        launcher = here / "state/detached/run_detached.sh"
        launcher.parent.mkdir(parents=True)
        shutil.copyfile(root / "scripts/run/run_detached.sh", launcher)
        launcher.chmod(0o755)
        argv += ["--detached-launcher", str(launcher), "--case-timeout-s", "20000"]
    if offline:
        argv = ["unshare", "--user", "--map-current-user", "--net", "--", *argv]
    run_env = dict(env, COOKE_REPLAY_ROOT=str(recorded), COOKE_REPLAY_SAVE_REQUESTS="1")
    started = time.time()
    with open(here / "replay.log", "w") as log:
        log.write(" ".join(argv) + "\n")
        log.flush()
        code = subprocess.run(argv, cwd=root, env=run_env, stdout=log, stderr=subprocess.STDOUT).returncode
    result = dict(
        attempt=row["attempt_id"], task=row["task"], mode=row["mode"], rollout=row["rollout"], seed=row["seed"],
        exit_code=code, wall_s=round(time.time() - started, 1),
    )  # fmt: skip
    seed_here, seed_there = campaign / f"seed-{row['seed']}", recorded / f"seed-{row['seed']}"
    mine, theirs = states_folder(seed_here), states_folder(seed_there)
    if mine is None or theirs is None:
        result.update(identical=False, why="no replayed states" if mine is None else "no recorded states")
    else:
        try:
            result.update(compare_states(theirs, mine))
        except (OSError, ValueError, KeyError) as error:
            result.update(identical=False, why=f"{type(error).__name__}: {error}")
    result.update(replay_events(seed_here, seed_there))
    result.update(compare_prompts(seed_there, seed_here))
    result["records_consistent"] = records_consistent(result)
    requests = sorted(seed_here.rglob("vla_requests"))
    for folder in requests:
        target = here / "vla_requests"
        target.mkdir(exist_ok=True)
        for item in folder.glob("*.npz"):
            shutil.move(str(item), target / item.name)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py replay-check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("bundle", type=Path, help="the .cooke.tar.gz")
    ap.add_argument("--out", type=Path, required=True, help="the report folder (DIR/replay.json, DIR/<attempt>/...)")
    ap.add_argument("--sample", type=int, help="replay this many counted rollouts, chosen at random")
    ap.add_argument("--attempts", nargs="+", help="replay these attempt ids instead")
    ap.add_argument("--seed", type=int, help="the random choice's seed (default: from the bundle's sha256)")
    ap.add_argument("--env-file", type=Path, help="site.env (KEY=VALUE machine settings, as evaluate)")
    ap.add_argument("--python", default=None, help="the episode interpreter (default: PY of --env-file, else this)")
    ap.add_argument("--jobs", type=int, default=1, help="rollouts replayed at the same time")
    ap.add_argument("--offline", action="store_true", help="run the replays without network (unshare --net)")
    ap.add_argument("--keep-bundle", action="store_true", help="keep the unpacked bundle in DIR/bundle")
    a = ap.parse_args(argv)
    if not a.sample and not a.attempts:
        ap.error("--sample N or --attempts ID ...")
    root = repo_root()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(root)
    limits = protocol["bundle"]
    report = dict(bundle=str(a.bundle), started_utc=utc_now(), commit=git(root, "rev-parse", "HEAD"), rollouts=[])
    with tempfile.TemporaryDirectory(prefix="cooke-replay-", dir=out) as work:
        staged = Path(work) / "received.tar.gz"
        report["bundle_sha256"] = bd.snapshot_archive(a.bundle, staged, limits)
        top = bd.safe_extract(staged, Path(work) / "b", limits)
        manifest = read_json(top / bd.MANIFEST, 1 << 28)
        if manifest.get("commit") != report["commit"]:
            ap.error(f"the bundle ran commit {manifest.get('commit')}; check out that commit to replay it")
        robot, _ = robot_spec.load(top / "robot.yaml", root)
        rows = at.attempts(at.verify_chain(at.read_lines(top / at.LEDGER)))
        cells = [tuple(c) for c in (manifest.get("protocol") or {}).get("cells") or []]
        chosen, _ = at.counted(rows, cells)
        counted = [r for r in chosen.values() if r is not None]
        seed = a.seed if a.seed is not None else int(report["bundle_sha256"][:16], 16)
        try:
            picked = choose(counted, a.sample, a.attempts, seed)
        except ValueError as error:
            ap.error(str(error))
        report.update(choice_seed=seed, counted=len(counted), chosen=[r["attempt_id"] for r in picked])
        try:
            env = replay_environment(root, out, manifest, robot, a.env_file)
        except ValueError as error:
            ap.error(str(error))
        python = a.python or env.get("PY") or sys.executable
        if any(r["task"] == "sandwich" for r in picked):
            subprocess.run([python, "scripts/tools/make_sandwich_condiments.py", "yellow_cheese", "eggs"], cwd=root,
                           env=env, check=True, stdout=subprocess.DEVNULL)  # fmt: skip
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
            results = list(pool.map(lambda r: replay_one(root, top, out, r, env, python, a.offline), picked))
        report["rollouts"] = results
        if a.keep_bundle:
            shutil.copytree(top, out / "bundle", dirs_exist_ok=True)
    report["identical"] = sum(bool(r.get("identical")) for r in report["rollouts"])
    report["records_consistent"] = sum(bool(r.get("records_consistent")) for r in report["rollouts"])
    report["ended_utc"] = utc_now()
    write_json(out / "replay.json", report)
    for r in report["rollouts"]:
        state = ("IDENTICAL" if r.get("identical") else "DIFFERENT") + (
            ", records consistent" if r.get("records_consistent") else ", RECORDS DIFFER"
        )
        print(f"{r['attempt']} {r['task']} {r['mode']} r{r['rollout']}: {state} ({r.get('frames_recorded')} frames, "
              f"VLA requests {r['vla_requests_matching']}/{r['vla_requests']}"
              f"{' (+%d unanswered at end)' % r['vla_requests_unanswered_at_end'] if r.get('vla_requests_unanswered_at_end') else ''}, decisions "
              f"{r['decisions_matching']}/{r['decisions']}, prompts {r['prompts_matching']}/{r['prompts']}, chat "
              f"requests {r['chat_requests_matching']}/{r['chat_requests']} of {r.get('chat_requests_recorded', '?')} "
              f"recorded, person replies {r.get('person_replies_matching', 0)}/{r.get('person_replies', 0)}, "
              f"{r['wall_s']} s)")  # fmt: skip
    print(f"{report['identical']} of {len(report['rollouts'])} replays identical, "
          f"{report['records_consistent']} with consistent records")
    return exit_status(report)


if __name__ == "__main__":
    sys.exit(main())
