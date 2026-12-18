"""Scoring a submission's rollouts with the pinned scorer, against a verify_refs reference set.

The references are a run set of ``scripts/verify_refs/verify_refs run`` (each episode ``<short>-<cond>-s<seed>``
holds ``run.tar`` and ``digest.json``), scored by ``verify_refs score`` and checked against the frozen file
(configs/references/refs-*.json) by ``verify_refs check``. :func:`check_references` runs that check; a set that does
not pass it is not used. :func:`reference_rows` unpacks the episodes the scorer reads.

The rollouts are scored by ``score_worker.py`` (hrc_metrics' own S, B, W, C and R, every run against the H and H-H
of its own seed), in a separate isolated interpreter (``python -I``: no environment paths, no user site, not the
script's or the working folder's folder on the import path) whose working folder is a new empty folder, whose
network is switched off and whose memory and CPU time are limited.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from cooke.submission.common import read_json, repo_root

TASK_SHORT = {"sw": "sandwich", "cn": "canape", "cl": "cleanup", "fr": "fruit-skewer", "sm": "smores"}
REFDIGEST = Path("scripts/verify_refs/refdigest.py")


class ReferenceError(ValueError):
    pass


def robot_timing_rules(root: Path) -> dict:
    """{timing_of: {mode: free | charged}, state_hz}: each evaluation mode's robot timing rule as model_robot names it
    (settings.yaml robot_inference ``freeze`` is model_robot's ``free``) and the recording rate."""
    import yaml

    settings = yaml.safe_load((root / "configs/benchmark/settings.yaml").read_text())
    profiles = yaml.safe_load((root / "configs/benchmark/vla.yaml").read_text())
    base_charge = float(profiles["latency_aware_charge_s"])
    charges = {"molmoact2": base_charge}
    for name, backend in profiles["backends"].items():
        charges[name] = float(backend.get("latency_aware_charge_s", base_charge))
    names = {"freeze": "free", "charged": "charged"}
    return dict(
        timing_of={m: names.get(v["robot_inference"], v["robot_inference"]) for m, v in settings["modes"].items()},
        state_hz=float(settings["recording"]["state_hz"]), vla_charges=charges,
    )


def check_references(refs_dir: Path, root: Path | None = None, published: Path | None = None) -> dict:
    """``verify_refs check --only-present`` of the set against the frozen reference file: {passed, published,
    published_sha256, summary, output_tail}."""
    from cooke.submission.common import load_protocol, sha256_file

    root = root or repo_root()
    published = published or root / load_protocol(root)["references"]
    refs_dir = Path(refs_dir).resolve()
    scores = refs_dir / "scores.json"
    if not scores.is_file():
        raise ReferenceError(f"{refs_dir}: no scores.json (run `verify_refs score` on the set first)")
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            str(root / REFDIGEST),
            "check",
            "--published",
            str(published),
            "--out",
            str(refs_dir),
            "--scores",
            str(scores),
            "--only-present",
            "--commit",
            subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        ],
        capture_output=True,
        text=True,
        timeout=3600,
    )
    lines = (process.stdout + process.stderr).strip().splitlines()
    summary = next((ln for ln in reversed(lines) if "PASS" in ln and "FAIL" in ln), lines[-1] if lines else "")
    return dict(
        passed=process.returncode == 0,
        published=str(published.relative_to(root)),
        published_sha256=sha256_file(published),
        summary=summary.strip(),
        output_tail=lines[-12:],
    )


def checked_reference_rows(refs_dir, workdir, needed, root):
    """Validate and copy the same reference attempts under their shared run-set lock."""
    from scripts.verify_refs.refdigest import set_lock

    try:
        with set_lock(refs_dir):
            checks = check_references(refs_dir, root)
            if not checks["passed"]:
                raise ReferenceError("reference check failed: " + "\n".join(checks["output_tail"]))
            return checks, reference_rows(refs_dir, workdir, needed)
    except SystemExit as error:
        raise ReferenceError(str(error)) from error


def _episode_folder(base: Path, exclude_source=True) -> Path:
    hits = [p for p in base.rglob("episode.json") if not (exclude_source and "source" in p.relative_to(base).parts)]
    if not hits:
        raise ReferenceError(f"no episode.json under {base}")
    return sorted(hits, key=lambda p: (len(p.parts), str(p)))[0].parent


def reference_rows(refs_dir: Path, workdir: Path, needed: set[tuple[str, int]] | None = None) -> list[dict]:
    """[{task, seed, condition, folder}] of the set's finished episodes (those with digest.json), unpacked into
    ``workdir`` (no states or compiled models). ``needed``: (task, seed) pairs that must have both H and H-H."""
    refs_dir, workdir = Path(refs_dir).resolve(), Path(workdir)
    rows = []
    for link in sorted(refs_dir.glob("*-s*")):
        name = link.name
        if name.endswith(".log") or "-" not in name:
            continue
        short, rest = name.split("-", 1)
        cond, _, seed = rest.rpartition("-s")
        if short not in TASK_SHORT or cond not in ("solo", "pair") or not seed.isdigit():
            continue
        attempt = link.resolve()
        if not attempt.is_relative_to(refs_dir) or not (attempt / "digest.json").is_file():
            continue
        target = workdir / name
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(attempt / "run.tar") as tar:
            members = [
                m
                for m in tar.getmembers()
                if (m.isfile() or m.isdir()) and "/states" not in m.name and not m.name.endswith(".mjb")
            ]
            tar.extractall(target, members=members, filter="data")
        folder = _episode_folder(target / f"{short}-{cond}" / f"seed-{seed}")
        rows.append(dict(task=TASK_SHORT[short], seed=int(seed), condition=cond, folder=str(folder)))
    have = {(r["task"], r["seed"], r["condition"]) for r in rows}
    missing = sorted(f"{t} seed {s} {c}" for t, s in (needed or ()) for c in ("solo", "pair") if (t, s, c) not in have)
    if missing:
        raise ReferenceError(f"the reference set {refs_dir} lacks {', '.join(missing)}")
    return rows


def run_worker(
    runs: list[dict],
    references: list[dict],
    root: Path | None = None,
    *,
    memory_gib: int = 24,
    cpu_s: int = 7200,
    timeout_s: int = 14400,
) -> list[dict]:
    """Score ``runs`` ([{attempt_id, task, seed, run_dir}]) in the isolated worker; returns its rows (one per run, in
    order)."""
    root = (root or repo_root()).resolve()
    with tempfile.TemporaryDirectory(prefix="cooke-score-") as work:
        work = Path(work)
        request = work / "request.json"
        request.write_text(json.dumps(dict(runs=runs, references=references, **robot_timing_rules(root))))
        empty = work / "cwd"
        empty.mkdir()
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        from cooke.submission import score_worker

        worker = Path(score_worker.__file__).resolve()
        process = subprocess.run(
            [
                sys.executable,
                "-I",
                str(worker),
                "--root",
                str(root),
                "--request",
                str(request),
                "--out",
                str(work / "rows.json"),
                "--memory-gib",
                str(memory_gib),
                "--cpu-s",
                str(cpu_s),
            ],
            cwd=empty,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if process.returncode != 0 or not (work / "rows.json").is_file():
            tail = "\n".join((process.stdout + process.stderr).strip().splitlines()[-20:])
            raise RuntimeError(f"the scoring worker failed (exit {process.returncode}):\n{tail}")
        return read_json(work / "rows.json", 1 << 30)
