"""``verify-submission``: our check of a team's bundle. The bundle is treated as hostile data.

    python scripts/run/cooke_submission.py verify-submission BUNDLE.tar.gz --refs REFS [--out verdict.json]

Checks, in order (each one PASS or FAIL with its reasons):

1. ``archive``: the archive opens safely (bundle.safe_extract: files and folders only, no links, no '..', size
   and count limits).
2. ``files``: every file is listed in manifest.json with its size and sha256, and nothing else is there.
3. ``version``: the manifest's commit is the commit being checked against (this checkout, or ``--expect-commit``),
   its cooke_version and env-lock hash are this checkout's, its run tree had no local changes, and it records the
   machine, the package versions and the evaluate runs (``environment_problems``).
4. ``robot``: robot.yaml is a valid adapter file and its sha256 is the manifest's.
5. ``attempts``: the ledger's hash chain holds, attempt numbers run 1, 2, 3 ... with no gap or duplicate, the
   manifest's attempt list is the ledger's, every condition of the protocol has an attempt and a complete counted
   one (the fixed rule: first finished counts), and every run folder belongs to a reserved attempt.
6. ``settings``: each campaign ran at the commit without changes (source.json), with the evaluation's experiment
   for its task, mode and robot (regenerated here and compared), each episode names the mode and the robot file's
   hash, and the person is the evaluation's (thinking off).
7. ``rescore``: every counted attempt scored again with this checkout's scorer against OUR reference set
   (``--refs``, which must pass ``verify_refs check``); each row and the 3b aggregates must equal the claimed ones
   (``--tolerance``, default 0: bit-identical).
8. ``timing``: every counted rollout has its robot calls' timing records (trace.jsonl: when each call was asked,
   when its answer took effect, the thinking time charged); latency-free answers take effect when asked,
   latency-aware ones no earlier than asked + thinking time; the recorded states (states/*.npz, read without
   pickle) are complete, consistent, at the recording rate and span the episode, and every call falls inside them.
   The timing summary and the states' physics hash are recomputed and must equal the claimed ones (check 7).
9. ``eligible``: the full official protocol with the evaluation's person, no stand-in, no deviation.

The verdict says ``passed: true`` when every check passes (and the bundle is the full official protocol). The
videos are not judged here. Nothing from the bundle is executed, imported or unpickled; this command makes no network
call.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import yaml

from cooke.runtime import replay_source, wall_clock
from cooke.runtime.run_source import SHARED_DIRS, SOURCE_DIRS
from cooke.submission import attempts as at
from cooke.submission import bundle as bd
from cooke.submission import robot_spec
from cooke.submission import scoring
from cooke.submission.common import (
    git,
    load_protocol,
    official_plan,
    read_json,
    repo_root,
    sha256_bytes,
    sha256_file,
    utc_now,
    write_json,
)
from cooke.submission.results import COMPARED, aggregate, compare

FORMAT = "cooke-submission/1"
FORBIDDEN_ENV = ("HRC_REHEARSAL", "HRC_HUMAN_STANDIN", "HRC_IDLE_ROBOT", "HRC_PERSON_URL")
PERSON_KEYS = ("endpoint", "model", "reasoning", "sampling", "provider", "send_seed", "views", "max_tokens")
EMPTY_SHA = sha256_bytes(b"")


RECORD_SWITCHES = frozenset({"COOKE_RECORD", replay_source.CHAT_LOG, wall_clock.RECORD})


def captured_experiment(doc: dict) -> dict:
    """An evaluation experiment as campaign_run's source capture writes it (run_source.freeze_source): a compiled
    scene is copied to ``runtime_inputs/scene.xml`` and named so; other inputs keep their relative paths."""
    doc = yaml.safe_load(yaml.safe_dump(doc, sort_keys=False))
    if (doc.get("task") or {}).get("compiled_scene"):
        doc["task"]["compiled_scene"] = "runtime_inputs/scene.xml"
    return doc


TIMING_KEYS = ("calls", "decisions", "vla_calls", "timing", "thinking_s", "median_latency_s", "max_wait_past_due_s")


def environment_problems(manifest: dict) -> list[str]:
    """The environment record a bundle must carry: the machine (``common.ENVIRONMENT_KEYS``: operating system,
    kernel, CPU, memory, GPUs ...), the episode interpreter's package versions, and the count of evaluate runs."""
    from cooke.submission.common import ENVIRONMENT_KEYS

    problems = []
    machine = manifest.get("hardware")
    if not isinstance(machine, dict):
        return ["the manifest has no machine record (hardware)"]
    missing = [k for k in ENVIRONMENT_KEYS if k not in machine]
    if missing:
        problems.append(f"the machine record lacks {', '.join(missing)}")
    packages = (manifest.get("runtime") or {}).get("packages")
    if not isinstance(packages, dict) or not packages:
        problems.append("the manifest has no package versions (runtime.packages)")
    runs = manifest.get("evaluate_invocations")
    if not isinstance(runs, dict) or not isinstance(runs.get("count"), int):
        problems.append("the manifest has no count of evaluate runs (evaluate_invocations)")
    return problems


def timing_problems(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Check 8: every counted rollout has its robot calls' timing records, each call follows its mode's rule
    (latency-free: applied when asked; latency-aware: no earlier than asked + thinking time), and its recorded states
    are complete, consistent and span the episode."""
    problems, notes = [], []
    for r in rows:
        name = f"{r.get('attempt_id')} {r.get('task')} {r.get('mode')}"
        timing, states = r.get("robot_timing") or {}, r.get("states") or {}
        if not timing.get("calls"):
            problems.append(f"{name}: no robot call record (trace.jsonl decision / vla_call)")
        problems += [f"{name}: {p}" for p in (timing.get("problems") or [])]
        if not states.get("folders"):
            problems.append(f"{name}: no recorded states")
        problems += [f"{name}: states {p}" for p in (states.get("problems") or [])]
        if timing.get("calls"):
            notes.append(
                f"{name}: {timing['calls']} calls, thinking {timing.get('thinking_s')} s, "
                f"largest wait past due {timing.get('max_wait_past_due_s')}"
            )
    return problems, notes


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name: str, problems: list[str], notes: list[str] | None = None) -> bool:
        self.items.append(
            dict(
                check=name, ok=not problems, problems=problems[:200], n_problems=len(problems), notes=(notes or [])[:50]
            )
        )
        mark = "PASS" if not problems else "FAIL"
        print(
            f"{mark:4s} {name}"
            + (f": {problems[0]}" if problems else "")
            + (f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""),
            flush=True,
        )
        return not problems

    def ok(self, *names) -> bool:
        return all(i["ok"] for i in self.items if not names or i["check"] in names)


def _seed_folders(top: Path) -> dict:
    out = {}
    runs = top / "runs"
    if runs.is_dir():
        for campaign in sorted(p for p in runs.iterdir() if p.is_dir()):
            for seed in sorted(p for p in campaign.iterdir() if p.is_dir() and p.name.startswith("seed-")):
                out[(campaign.name, seed.name)] = seed
    return out


def _json_files(folder: Path, name: str, limit: int):
    for path in sorted(folder.rglob(name)):
        if path.is_file() and not path.is_symlink():
            try:
                yield path, read_json(path, limit)
            except (ValueError, OSError):
                yield path, None


def pinned_source_hashes(root):
    import subprocess

    names = subprocess.check_output(["git", "ls-files", "-z", "--", *SOURCE_DIRS], cwd=root).decode().split("\0")
    return {n: sha256_file(root / n) for n in names if n and (root / n).is_file()}


def pinned_scene(root, raw_scene, producer_root):
    import xml.etree.ElementTree as ET

    scene = (root / raw_scene).resolve()
    xml = ET.parse(scene)
    expected_assets = {}
    for element in xml.iter():
        filename = element.get("file")
        if filename:
            asset = (scene.parent / filename).resolve()
            remote = str(producer_root / asset.relative_to(root))
            element.set("file", remote)
            if remote not in expected_assets:
                expected_assets[remote] = sha256_file(asset)
    return sha256_bytes(ET.tostring(xml.getroot())), expected_assets


def check_settings(
    root: Path, top: Path, manifest: dict, robot: dict, robot_sha: str, rows: list, dev: bool, limit: int
) -> tuple[list[str], list[str]]:
    """Problems and notes of check 6 (settings)."""
    from cooke.runtime.run_spec import evaluation_experiment

    problems, notes = [], []
    agent, block = robot_spec.evaluation_agent(robot)
    expected_hashes = pinned_source_hashes(root)
    scenes = {}
    campaigns = {}
    for r in rows:
        campaigns.setdefault(r["campaign"], set()).add((r["task"], r["mode"]))
    for campaign, cells in sorted(campaigns.items()):
        folder = top / "runs" / campaign
        if len(cells) != 1:
            problems.append(f"{campaign}: attempts of several tasks or modes {sorted(cells)}")
            continue
        task, mode = next(iter(cells))
        if not folder.is_dir():
            continue
        try:
            source = read_json(folder / "source/source.json", limit)
        except (ValueError, OSError) as error:
            problems.append(f"{campaign}: source/source.json unreadable ({error})")
            continue
        if source.get("code_revision") != manifest.get("commit"):
            problems.append(f"{campaign}: ran at {source.get('code_revision')}, not the manifest's commit")
        if source.get("tracked_diff_sha256") != EMPTY_SHA or source.get("untracked_files"):
            problems.append(f"{campaign}: ran with local changes or untracked files in the code")
        if source.get("changed_shared_files") != []:
            problems.append(f"{campaign}: missing clean capture of tracked assets and third-party files")
        hashes = source.get("source_sha256") or {}
        if not isinstance(hashes, dict):
            problems.append(f"{campaign}: missing source hash map")
            continue
        expected_doc = evaluation_experiment(task, mode, agent, block)
        raw_scene = (expected_doc.get("task") or {}).get("compiled_scene")
        extra = {"experiment.yaml"} | ({"runtime_inputs/scene.xml"} if raw_scene else set())
        if set(hashes) != set(expected_hashes) | extra:
            problems.append(f"{campaign}: its list of source files differs from the pinned campaign")
        different = [n for n, digest in expected_hashes.items() if hashes.get(n) != digest]
        if different:
            problems.append(f"{campaign}: {len(different)} source hashes differ, including {different[:5]}")
        notes.append(f"{campaign}: {len(expected_hashes)} pinned source files compared")
        captured_path = folder / "source/experiment.yaml"
        if not captured_path.is_file() or hashes.get("experiment.yaml") != sha256_file(captured_path):
            problems.append(f"{campaign}: captured experiment disagrees with source hashes")
        if raw_scene:
            producer_root = Path(str(source.get("dependency_root", "")))
            scene_key = (raw_scene, producer_root)
            if scene_key not in scenes:
                scenes[scene_key] = pinned_scene(root, raw_scene, producer_root)
            expected_xml, expected_assets = scenes[scene_key]
            recorded = (source.get("external_inputs") or {}).get("task.compiled_scene") or {}
            if hashes.get("runtime_inputs/scene.xml") != expected_xml or (
                recorded.get("assets_sha256") != expected_assets
            ):
                problems.append(f"{campaign}: compiled scene or its asset digests differ from the pinned inputs")
        try:
            yaml_limit = min(limit, 2 << 20)
            with (folder / "source/experiment.yaml").open("rb") as stream:
                data = stream.read(yaml_limit + 1)
            if len(data) > yaml_limit:
                raise ValueError("captured experiment exceeds the size limit")
            captured = robot_spec.plain_yaml(data)
            expected = captured_experiment(evaluation_experiment(task, mode, agent, block))
            if captured != expected:
                problems.append(f"{campaign}: its experiment is not the evaluation's for {task} {mode} {agent}")
            human = (captured.get("agents") or {}).get("human") or {}
            person = manifest.get("person") or {}
            for key in PERSON_KEYS:
                if key in human and human.get(key) != person.get(key):
                    problems.append(f"{campaign}: the manifest's person {key} is not the run's")
        except (OSError, ValueError, yaml.YAMLError, AttributeError) as error:
            problems.append(f"{campaign}: source/experiment.yaml unreadable ({type(error).__name__})")
    for r in rows:
        seed_folder = top / "runs" / r["campaign"] / f"seed-{r['seed']}"
        if r["status"] != "complete" or not seed_folder.is_dir():
            continue
        try:
            case = read_json(seed_folder / "case.json", limit)
        except (ValueError, OSError):
            problems.append(f"{r['attempt_id']}: no case.json")
            continue
        evaluation = case.get("evaluation") or {}
        if (case.get("condition") != "collab" or case.get("task") != r["task"]
                or evaluation.get("mode") != r["mode"] or evaluation.get("agent") != agent):
            problems.append(
                f"{r['attempt_id']}: case.json says {case.get('task')} {evaluation.get('mode')} "
                f"{evaluation.get('agent')}, the ledger {r['task']} {r['mode']} {agent}"
            )
        if evaluation.get("substitution") and not dev:
            problems.append(f"{r['attempt_id']}: stand-ins replaced a model: {evaluation.get('substitution')}")
        found = False
        record_name = "process.json" if r["task"] == "fruit-skewer" else "benchmark.json"
        for path, doc in _json_files(seed_folder, record_name, limit):
            environment = (doc or {}).get("environment") if isinstance(doc, dict) else None
            if not isinstance(environment, dict):
                continue
            found = True
            trial_seed = doc.get("seed")
            if type(trial_seed) is not int or trial_seed != r["seed"]:
                problems.append(f"{r['attempt_id']}: {record_name} trial seed {trial_seed!r}, expected {r['seed']}")
            bad = [k for k in FORBIDDEN_ENV if k in environment]
            if bad and not dev:
                problems.append(f"{r['attempt_id']}: stand-in switches set in the run: {bad}")
            from cooke.runtime.run_env import MACHINE_SETTINGS
            permitted = {"HRC_ROBOT_SPEC_SHA256", *RECORD_SWITCHES} | (set(FORBIDDEN_ENV) if dev else set())
            if robot_spec.kind(robot) == "vla":
                permitted.update(("HRC_VLA_URL", "HRC_VLA_TIMEOUT_S"))
                if environment.get("HRC_VLA_TIMEOUT_S") != robot_spec.run_environment(robot, robot_sha).get("HRC_VLA_TIMEOUT_S"):
                    problems.append(f"{r['attempt_id']}: VLA timeout differs from the adapter")
                if environment.get("HRC_VLA_URL") != robot["vla"]["endpoint"]:
                    problems.append(f"{r['attempt_id']}: VLA endpoint differs from the adapter")
            elif robot_spec.kind(robot) == "endpoint":
                permitted.add("HRC_ROBOT_ENDPOINT")
                if environment.get("HRC_ROBOT_ENDPOINT") != robot["agent"]["endpoint"]:
                    problems.append(f"{r['attempt_id']}: agent endpoint differs from the adapter")
            overrides = set(doc.get("environment_overrides") or []) - permitted - MACHINE_SETTINGS
            if overrides:
                problems.append(f"{r['attempt_id']}: unexpected caller options {sorted(overrides)}")
            if environment.get("HRC_ROBOT_SPEC_SHA256") != robot_sha:
                problems.append(f"{r['attempt_id']}: ran with another robot file")
        if not found:
            problems.append(f"{r['attempt_id']}: missing environment record in {record_name}")
    reasoning = (manifest.get("person") or {}).get("reasoning")
    if str(reasoning) != str(load_protocol(root)["person"]["reasoning"]):
        problems.append(f"person thinking {reasoning!r}, the official setting is off")
    return problems, notes


def verify(
    archive: Path,
    refs: Path,
    root: Path,
    expect_commit: str | None,
    tolerance: float,
    dev: bool,
    workdir: Path | None = None,
) -> dict:
    protocol = load_protocol(root)
    limits = protocol["bundle"]
    checks = Checks()
    verdict = dict(
        format="cooke-verdict/1",
        bundle=str(archive),
        bundle_sha256=None,
        checked_utc=utc_now(),
        checker_commit=git(root, "rev-parse", "HEAD"),
        dev=dev,
    )
    work = Path(tempfile.mkdtemp(prefix="cooke-verify-", dir=workdir))
    try:
        try:
            staged = work / "received.tar.gz"
            verdict["bundle_sha256"] = bd.snapshot_archive(archive, staged, limits)
            top = bd.safe_extract(staged, work / "bundle", limits)
            checks.add("archive", [])
        except bd.BundleError as error:
            checks.add("archive", [str(error)])
            return finish(verdict, checks, False)
        problems = []
        try:
            manifest = read_json(top / bd.MANIFEST, limits["max_json_bytes"])
            if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
                raise ValueError(f"not a {FORMAT} manifest")
            listed = manifest.get("files") or {}
            have = bd.file_list(top)
            for name in sorted(set(listed) | set(have)):
                if name not in have:
                    problems.append(f"{name}: listed but missing")
                elif name not in listed:
                    problems.append(f"{name}: present but not listed")
                elif listed[name] != have[name]:
                    problems.append(f"{name}: size or sha256 differs from the manifest")
        except (ValueError, OSError, bd.BundleError) as error:
            checks.add("files", [f"manifest.json: {error}"])
            return finish(verdict, checks, False)
        checks.add("files", problems, [f"{len(have)} files"])
        verdict["robot"] = (manifest.get("robot") or {}).get("name")
        problems = []
        expected = expect_commit or verdict["checker_commit"]
        if not dev and (expected != verdict["checker_commit"] or tolerance != 0):
            problems.append("the official check uses this checkout's commit and exact scores")
        if manifest.get("commit") != expected:
            problems.append(f"commit {manifest.get('commit')}, expected {expected}")
        if manifest.get("cooke_version") != protocol["cooke_version"]:
            problems.append(f"cooke_version {manifest.get('cooke_version')}, expected {protocol['cooke_version']}")
        from cooke.submission.common import lock_problems
        problems.extend(lock_problems(manifest.get("runtime"), root / protocol["env_lock"]))
        lock = sha256_file(root / protocol["env_lock"])
        if (manifest.get("env_lock") or {}).get("sha256") != lock:
            problems.append("the env lock hash is not this checkout's")
        if manifest.get("dirty") and not dev:
            problems.append("the runs came from a checkout with local changes")
        problems.extend(environment_problems(manifest))
        if git(
            root, "status", "--porcelain", "--untracked-files=no", "--", *SOURCE_DIRS, *SHARED_DIRS
        ):
            problems.append("this checker's own checkout has local changes: check from a clean clone")
        checks.add("version", problems)
        problems, robot, robot_sha = [], None, None
        try:
            robot, robot_sha = robot_spec.load(top / "robot.yaml", root)
            if manifest.get("robot") != dict(file="robot.yaml", sha256=robot_sha, **robot_spec.describe(robot)):
                problems.append("the reported robot identity differs from robot.yaml")
            if robot_sha != (manifest.get("robot") or {}).get("sha256"):
                problems.append("robot.yaml's sha256 is not the manifest's")
        except (OSError, ValueError, UnicodeDecodeError) as error:
            problems.append(f"robot.yaml: {error}")
        checks.add("robot", problems)
        problems, rows, chosen = [], [], {}
        try:
            rows = at.attempts(at.verify_chain(at.read_lines(top / at.LEDGER)))
        except at.LedgerError as error:
            problems.append(f"attempts.jsonl: {error}")
        if not rows:
            problems.append("the attempt ledger is empty")
        if manifest.get("attempts") != rows:
            problems.append("the manifest's attempt list is not the ledger's")
        official = official_plan(root)
        cells = [tuple(c) for c in ((manifest.get("protocol") or {}).get("cells") or [])]
        if not cells or len(cells) != len(set(cells)):
            problems.append("the manifest must list distinct protocol cells")
        if not dev and cells != official:
            problems.append("the declared cells differ from the official protocol")
        if (manifest.get("protocol") or {}).get("retry_rule") != protocol["retry_rule"]:
            problems.append("the declared retry rule differs from the verified rule")
        if dev:
            outside = [c for c in cells if c not in set(official)]
            if outside:
                problems.append(f"declared conditions outside the protocol: {outside[:3]}")
            plan = [c for c in official if c in set(cells)]
        else:
            plan = official
        if rows:
            chosen, gaps = at.counted(rows, plan)
            problems.extend(gaps)
            folders = _seed_folders(top)
            reserved = {(r["campaign"], f"seed-{r['seed']}") for r in rows}
            for key in sorted(set(folders) - reserved):
                problems.append(f"runs/{key[0]}/{key[1]}: a run folder no attempt reserved")
            from cooke.evaluation.validity import invalid_reason
            from cooke.submission.records import action_service_failed, episode_folder

            for r in rows:
                folder = folders.get((r["campaign"], f"seed-{r['seed']}"))
                episode = episode_folder(folder) if folder is not None else None
                observed = "incomplete"
                if episode is not None and not action_service_failed(folder):
                    try:
                        doc = read_json(episode / "episode.json", limits["max_json_bytes"])
                    except (OSError, ValueError):
                        doc = None
                    if isinstance(doc, dict) and doc:
                        observed = "invalid" if invalid_reason(doc) else "complete"
                        condition = doc.get("condition")
                        trial_seed = doc.get("seed")
                        if r["task"] == "cleanup" and isinstance(condition, dict):
                            trial_seed = condition.get("seed", trial_seed)
                        if observed == "complete" and trial_seed is not None and (
                            type(trial_seed) is not int or trial_seed != r["seed"]
                        ):
                            problems.append(f"{r['attempt_id']}: episode trial seed {trial_seed!r}, expected {r['seed']}")
                if observed != r["status"] and (r["status"] != "aborted" or observed != "incomplete"):
                    problems.append(f"{r['attempt_id']}: ledger {r['status']}, episode {observed}")
        checks.add(
            "attempts",
            problems,
            [
                f"{len(rows)} attempts, {sum(v is not None for v in chosen.values())} "
                f"counted of {len(plan)} conditions"
            ],
        )
        verdict["attempts"] = dict(
            total=len(rows), by_status={s: sum(r["status"] == s for r in rows) for s in (*at.STATUSES, "aborted")}
        )
        if robot is not None and rows:
            problems, notes = check_settings(root, top, manifest, robot, robot_sha, rows, dev, limits["max_json_bytes"])
            checks.add("settings", problems, notes)
        else:
            checks.add("settings", ["no robot file or no attempts to check"])
        problems, notes, mine = [], [], []
        try:
            claimed = read_json(top / "result.json", limits["max_json_bytes"])
            runs = [
                dict(
                    attempt_id=row["attempt_id"],
                    task=task,
                    seed=row["seed"],
                    mode=mode,
                    run_dir=str(top / "runs" / row["campaign"] / f"seed-{row['seed']}"),
                    vla_profile=((robot or {}).get("vla") or {}).get("profile"),
                )
                for (task, mode, rollout), row in chosen.items()
                if row is not None
            ]
            needed = {(r["task"], r["seed"]) for r in runs}
            ours, reference_rows = scoring.checked_reference_rows(refs, work / "refs", needed, root)
            notes.append(f"our references: {ours['summary']}")
            rescored = {r["attempt_id"]: r for r in scoring.run_worker(runs, reference_rows, root)}
            for (task, mode, rollout), row in chosen.items():
                if row is not None:
                    mine.append(dict(rescored[row["attempt_id"]], mode=mode, rollout=rollout))
            claimed_rows = claimed.get("rows") or []
            theirs = {r.get("attempt_id"): r for r in claimed_rows if isinstance(r, dict)}
            if len(theirs) != len(claimed_rows):
                problems.append("result.json contains duplicate or malformed score rows")
            if claimed.get("robot") != (robot or {}).get("name") or claimed.get("format") != FORMAT:
                problems.append("result.json robot or format differs from the manifest")
            if set(theirs) != {r["attempt_id"] for r in mine}:
                problems.append("result.json's rows are not exactly the counted attempts")
            for r in mine:
                if r.get("status") != "scored":
                    problems.append(f"{r['attempt_id']}: scorer returned {r.get('status')}: {r.get('error')}")
                t = theirs.get(r["attempt_id"]) or {}
                for diff in compare({k: t.get(k) for k in COMPARED}, {k: r.get(k) for k in COMPARED}, tolerance):
                    problems.append(f"{r['attempt_id']} {r['task']} {r['mode']} r{r['rollout']}{diff}")
            modes = [m for m in protocol["modes"] if any(c[1] == m for c in plan)]
            recomputed = aggregate(mine, protocol["metrics"], modes, root)
            for diff in compare(claimed.get("aggregate"), recomputed, tolerance):
                problems.append(f"aggregate{diff}")
            verdict["result"] = recomputed
            notes.append(f"{len(mine)} attempts re-scored")
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            problems.append(f"{type(error).__name__}: {error}")
        checks.add("rescore", problems, notes)
        problems, notes = timing_problems(mine)
        checks.add("timing", problems, notes)
        verdict["robot_timing"] = {
            r["attempt_id"]: {k: (r.get("robot_timing") or {}).get(k) for k in TIMING_KEYS} for r in mine
        }
        verdict["hardware"] = manifest.get("hardware")
        problems = []
        prot = manifest.get("protocol") or {}
        if prot.get("official") is not True or prot.get("deviations") != []:
            problems.append(f"not the official protocol: {prot.get('deviations')}")
        if (manifest.get("person") or {}).get("mode") != "qwen":
            problems.append(f"person: {(manifest.get('person') or {}).get('mode')}, not the evaluation's person")
        if dev:
            problems = [f"(dev) {p}" for p in problems]
        checks.add("eligible", [] if dev else problems, problems if dev else [])
        return finish(verdict, checks, True)
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError, OSError, yaml.YAMLError) as error:
        checks.add("format", [f"invalid submission data ({type(error).__name__})"])
        return finish(verdict, checks, False)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def finish(verdict: dict, checks: Checks, opened: bool) -> dict:
    integrity = [i["check"] for i in checks.items if i["check"] != "eligible"]
    verdict["checks"] = checks.items
    verdict["integrity_ok"] = opened and checks.ok(*integrity)
    verdict["eligible"] = opened and checks.ok("eligible") and not verdict["dev"]
    verdict["passed"] = bool(verdict["integrity_ok"] and verdict["eligible"])
    verdict["reasons"] = [f"{i['check']}: {p}" for i in checks.items if not i["ok"] for p in i["problems"][:20]]
    return verdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py verify-submission",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("bundle", type=Path, help="the team's .cooke.tar.gz")
    ap.add_argument("--refs", type=Path, required=True, help="OUR verify_refs reference set (run + score)")
    ap.add_argument("--out", type=Path, help="write the verdict JSON here")
    ap.add_argument("--expect-commit", help="the commit the bundle must name (default: this checkout's HEAD)")
    ap.add_argument("--tolerance", type=float, default=0.0, help="allowed absolute difference (default 0: exact)")
    ap.add_argument(
        "--dev",
        action="store_true",
        help="check a development bundle (stand-ins, a subset): integrity only, never passed",
    )
    ap.add_argument("--workdir", type=Path, help="where the bundle is unpacked (default: the temporary folder)")
    a = ap.parse_args(argv)
    root = repo_root()
    verdict = verify(a.bundle.resolve(), a.refs.resolve(), root, a.expect_commit, a.tolerance, a.dev, a.workdir)
    if a.out:
        write_json(a.out, verdict)
    print(
        json.dumps({k: verdict.get(k) for k in ("robot", "integrity_ok", "eligible", "passed", "attempts")}, indent=1)
    )
    if verdict["reasons"]:
        print("reasons:\n  " + "\n  ".join(verdict["reasons"][:40]))
    if a.dev:
        return 0 if verdict["integrity_ok"] else 1
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
