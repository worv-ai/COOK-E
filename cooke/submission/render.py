"""``render-submission``: the videos of a checked bundle's counted rollouts (our side; CPU, MuJoCo osmesa).

    python scripts/run/cooke_submission.py render-submission BUNDLE.cooke.tar.gz --verdict verdict.json \\
        --models MODELS --out VIDEOS [--attempts a0001.<token> ...] [--limit-frames N]

The bundle must be the one ``verify-submission`` passed (``--verdict``: integrity_ok, and the same sha256). Each
counted rollout is replayed from its recorded states (states/*.npz, read without pickle) by the board's video script
(scripts/run/hrc_videos.sh: the three robot cameras with the shared table, dialogue and progress, and the
robot's head camera), into ``VIDEOS/<attempt id>_*.mp4``.

The compiled MuJoCo models are never taken from a bundle (a bundle holds none: binary models are not read from an
untrusted source). ``MODELS`` holds OUR compiled models of each task, ``MODELS/<task>/physics.mjb.gz`` and
``render.mjb.gz``, copied from any of our own H+R runs of that task at the same commit (``--collect-models RUN``
copies them from a campaign folder). A model is used only when its sizes match the rollout's states (joint positions,
mocap bodies, geoms).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from cooke.submission import attempts as at
from cooke.submission import bundle as bd
from cooke.submission.common import (
    load_protocol,
    read_json,
    repo_root,
    official_plan,
    sha256_file,
    utc_now,
    write_json,
)
from cooke.submission.records import CHUNK, MAX_MEMBER_BYTES, _npz_arrays

MODEL_NAMES = ("physics.mjb.gz", "render.mjb.gz")
RECORDED = ("physics", "render")


def _recorded_file(folder: Path, kind: str) -> Path | None:
    """The run's compiled model of ``kind``: ``<kind>.mjb.gz`` (Canapé) or ``<kind>.mjb`` (the other tasks)."""
    for name in (f"{kind}.mjb.gz", f"{kind}.mjb"):
        if (folder / name).is_file() and not (folder / name).is_symlink():
            return folder / name
    return None


def collect_models(run: Path, models: Path) -> dict:
    """Copy each task's compiled models from OUR campaign or evaluate folder ``run`` into ``models/<task>/`` as
    ``physics.mjb.gz`` and ``render.mjb.gz`` (an uncompressed model is gzipped losslessly on the way)."""
    import gzip

    found = {}
    for manifest in sorted(Path(run).rglob("states/manifest.json")):
        folder = manifest.parent
        sources = [_recorded_file(folder, kind) for kind in RECORDED]
        if "source" in manifest.relative_to(run).parts or None in sources:
            continue
        seed = next((p for p in folder.parents if p.name.startswith("seed-")), None)
        case = read_json(seed / "case.json", 1 << 20) if seed and (seed / "case.json").is_file() else {}
        task = case.get("task")
        if not task or task in found:
            continue
        target = Path(models) / task
        target.mkdir(parents=True, exist_ok=True)
        for source, name in zip(sources, MODEL_NAMES):
            if source.suffix == ".gz":
                shutil.copyfile(source, target / name)
            else:
                with open(source, "rb") as raw, gzip.open(target / name, "wb", compresslevel=1) as packed:
                    shutil.copyfileobj(raw, packed, 1 << 24)
        shutil.copyfile(folder / "manifest.json", target / "manifest.json")
        write_json(target / "skin-source.json", {"episode": str(folder.parent.resolve())})
        found[task] = str(folder)
    return found


def model_sizes(folder: Path) -> dict:
    """nq, nmocap and ngeom of our compiled physics and render models (trusted files; loaded with MuJoCo)."""
    from cooke.runtime.recorded_model import load_recorded_model

    physics = load_recorded_model(folder / "physics.mjb.gz")
    render = load_recorded_model(folder / "render.mjb.gz")
    return dict(nq=physics.nq, nmocap=physics.nmocap, ngeom=render.ngeom, render_nq=render.nq)


def state_sizes(states: Path) -> dict:
    """The widths of the rollout's recorded qpos, mocap_pos and geom arrays (first chunk; read without pickle)."""
    import numpy as np

    manifest = read_json(states / "manifest.json", 1 << 24)
    first = (manifest.get("chunks") or [None])[0]
    if not isinstance(first, str) or not CHUNK.fullmatch(first):
        raise ValueError("no recorded chunk")
    arrays = _npz_arrays(states / first, MAX_MEMBER_BYTES)
    out = dict(nq=int(arrays["qpos"].shape[1]), nmocap=int(arrays["mocap_pos"].shape[1]) if "mocap_pos" in arrays else 0)
    if "geom_rgba_index" in arrays and len(arrays["geom_rgba_index"]):
        out["max_geom_index"] = int(np.max(arrays["geom_rgba_index"]))
    return out


def compatible(ours: dict, theirs: dict) -> list[str]:
    problems = []
    if ours["nq"] != theirs["nq"] or ours["render_nq"] != theirs["nq"]:
        problems.append(f"joint positions: our model {ours['nq']}, the states {theirs['nq']}")
    if ours["nmocap"] != theirs["nmocap"]:
        problems.append(f"mocap bodies: our model {ours['nmocap']}, the states {theirs['nmocap']}")
    if theirs.get("max_geom_index", -1) >= 4 * ours["ngeom"]:
        problems.append(f"geom_rgba index {theirs['max_geom_index']} past our model's {ours['ngeom']} geoms")
    return problems


def render_team(eval_dir: Path, out: Path, limit_frames: int | None = None, skinned: bool = False) -> dict:
    """The videos of every counted rollout of the team's own ``evaluate`` folder ``eval_dir`` (its runs keep their
    compiled models), into ``out``: ``<attempt id>_<task>_<mode>_r<rollout>_*.mp4``, ``videos.json`` (each video's
    attempt, task, mode, rollout and sha256) and the archive ``out.videos.tar`` with its sha256."""
    import tarfile

    root, eval_dir, out = repo_root(), Path(eval_dir).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = at.attempts(at.verify_chain(at.read_lines(eval_dir / at.LEDGER)))
    plan = read_json(eval_dir / "evaluation-plan.json", 1 << 24)
    cells = [tuple(c) for c in plan.get("cells") or []]
    chosen, _ = at.counted(rows, cells)
    report = dict(evaluate_folder=str(eval_dir), started_utc=utc_now(), videos=[], skipped=[])
    for (task, mode, rollout), row in sorted(chosen.items(), key=lambda kv: str(kv[0])):
        if row is None:
            continue
        seed = eval_dir / "runs" / row["campaign"] / f"seed-{row['seed']}"
        env = dict(os.environ, PYTHON=sys.executable, REPLAY_SKINNED="1" if skinned else "0")
        if limit_frames:
            env["LIMIT_FRAMES"] = str(limit_frames)
        with open(out / f"{row['attempt_id']}.log", "w") as stream:
            code = subprocess.run(["bash", str(root / "scripts/run/hrc_videos.sh"), str(seed)], cwd=root,
                                  env=env, stdout=stream, stderr=subprocess.STDOUT).returncode  # fmt: skip
        made, prefix = [], f"{seed.parent.name}_{seed.name}_"
        for video in sorted(seed.parent.glob(f"{prefix}*.mp4")):
            target = out / f"{row['attempt_id']}_{task}_{mode}_r{rollout}_{video.name[len(prefix):]}"
            shutil.move(video, target)
            made.append(dict(file=target.name, sha256=sha256_file(target)))
        entry = dict(attempt=row["attempt_id"], task=task, mode=mode, rollout=rollout, exit_code=code, videos=made)
        report["videos" if code == 0 and made else "skipped"].append(entry)
        print(f"{row['attempt_id']} {task} {mode} r{rollout}: exit {code}, {len(made)} videos", flush=True)
    report["ended_utc"] = utc_now()
    write_json(out / "videos.json", report)
    archive = out.parent / f"{out.name}.videos.tar"
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
        for name in ["videos.json"] + [v["file"] for e in report["videos"] for v in e["videos"]]:
            tar.add(out / name, arcname=f"{out.name}/{name}")
    report["archive"] = str(archive)
    report["archive_sha256"] = sha256_file(archive)
    return report


def team_main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py render",
        description="Render the videos of every counted rollout of your evaluate folder (your runs' own compiled "
        "models), write videos.json with each video's sha256, and pack them into OUT.videos.tar.",
    )
    ap.add_argument("--eval", type=Path, required=True, help="your evaluate output folder (eval-<name>)")
    ap.add_argument("--out", type=Path, required=True, help="the video folder; the archive is OUT.videos.tar")
    ap.add_argument("--limit-frames", type=int, help="render only the first N frames of each video (a quick look)")
    ap.add_argument("--skinned", action="store_true", help="draw the person as the skinned avatar")
    a = ap.parse_args(argv)
    report = render_team(a.eval, a.out, a.limit_frames, a.skinned)
    print(f"{sum(len(e['videos']) for e in report['videos'])} videos, {len(report['skipped'])} rollouts not rendered")
    print(f"{report['archive']}  sha256 {report['archive_sha256']}")
    return 0 if report["videos"] and not report["skipped"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py render-submission",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("bundle", type=Path, nargs="?", help="the checked .cooke.tar.gz")
    ap.add_argument("--verdict", type=Path, help="verify-submission's verdict JSON for this bundle")
    ap.add_argument(
        "--models", type=Path, required=True, help="OUR compiled models: MODELS/<task>/{physics,render}.mjb.gz"
    )
    ap.add_argument("--collect-models", type=Path, help="first copy our models from this campaign or evaluate folder")
    ap.add_argument("--out", type=Path, help="where the videos go")
    ap.add_argument("--attempts", nargs="+", help="only these attempt ids (default: every counted rollout)")
    ap.add_argument("--limit-frames", type=int, help="render only the first N frames of each video (a quick look)")
    ap.add_argument("--skinned", action="store_true", help="draw the person as the skinned avatar (the board videos)")
    a = ap.parse_args(argv)
    root = repo_root()
    if a.collect_models:
        print(json.dumps(collect_models(a.collect_models, a.models), indent=1))
        if not a.bundle:
            return 0
    if not (a.bundle and a.verdict and a.out):
        ap.error("BUNDLE, --verdict and --out are needed to render")
    verdict = read_json(a.verdict, 1 << 28)
    if not verdict.get("integrity_ok"):
        ap.error("the verdict is not a passed check of this bundle (integrity_ok and the bundle's sha256)")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(bundle=str(a.bundle), started_utc=utc_now(), videos=[], skipped=[])
    with tempfile.TemporaryDirectory(prefix="cooke-render-") as work:
        limits = load_protocol(root)["bundle"]
        staged = Path(work) / "received.tar.gz"
        if bd.snapshot_archive(a.bundle, staged, limits) != verdict.get("bundle_sha256"):
            ap.error("the bundle's digest does not match the verifier's verdict")
        top = bd.safe_extract(staged, Path(work) / "b", limits)
        manifest = read_json(top / bd.MANIFEST, 1 << 28)
        rows = at.attempts(at.verify_chain(at.read_lines(top / at.LEDGER)))
        cells = [tuple(c) for c in (manifest.get("protocol") or {}).get("cells") or []]
        official = set(official_plan(root))
        if any(cell not in official for cell in cells):
            ap.error("the submitted conditions are outside the supported protocol")
        chosen, _ = at.counted(rows, cells)
        for (task, mode, rollout), row in sorted(chosen.items(), key=lambda kv: str(kv[0])):
            if row is None or (a.attempts and row["attempt_id"] not in a.attempts):
                continue
            seed = top / "runs" / row["campaign"] / f"seed-{row['seed']}"
            states = sorted(
                p.parent for p in seed.rglob("states/manifest.json") if "source" not in p.relative_to(seed).parts
            )
            if len(states) != 1:
                report["skipped"].append(dict(attempt=row["attempt_id"], why=f"{len(states)} recorded episodes"))
                continue
            try:
                theirs, ours = state_sizes(states[0]), model_sizes(a.models / task)
                problems = compatible(ours, theirs)
                if problems:
                    raise ValueError("; ".join(problems))
                recorded = read_json(states[0] / "manifest.json", 1 << 24)
                template = read_json(a.models / task / "manifest.json", 1 << 24)
                for group in ("data_fields", "visual_fields"):
                    if recorded.get(group) != template.get(group):
                        raise ValueError("recording fields differ from the organizer's model")
                if a.skinned:
                    origin = read_json(a.models / task / "skin-source.json", 1 << 20)
                    skin_source = Path(origin["episode"])
                    if not skin_source.is_absolute() or not (skin_source / "states/manifest.json").is_file():
                        raise ValueError("organizer's recorded source for the skinned avatar is unavailable")
                allowed = (*MODEL_NAMES, "physics.mjb", "render.mjb")
                if recorded.get("physics_model") not in allowed or recorded.get("render_model") not in allowed:
                    raise ValueError("the states name models other than physics / render .mjb(.gz)")
                for name in MODEL_NAMES:
                    shutil.copyfile(a.models / task / name, states[0] / name)
                if recorded["physics_model"].removesuffix(".gz") != "physics.mjb":
                    raise ValueError("incompatible physics model role")
                physics_only = recorded["render_model"].removesuffix(".gz") == "physics.mjb"
                recorded["physics_model"] = MODEL_NAMES[0]
                recorded["render_model"] = MODEL_NAMES[0] if physics_only else MODEL_NAMES[1]
                write_json(states[0] / "manifest.json", recorded)
            except (OSError, ValueError, KeyError) as error:
                report["skipped"].append(dict(attempt=row["attempt_id"], why=f"{type(error).__name__}: {error}"))
                continue
            env = dict(os.environ, PYTHON=sys.executable, REPLAY_SKINNED="1" if a.skinned else "0")
            env["COOKE_SUBMISSION_REPLAY"] = "1"
            env.pop("COOKE_TRUSTED_SKIN_SOURCE", None)
            if a.skinned:
                env["COOKE_TRUSTED_SKIN_SOURCE"] = str(skin_source)
            if a.limit_frames:
                env["LIMIT_FRAMES"] = str(a.limit_frames)
            log = out / f"{row['attempt_id']}.log"
            with open(log, "w") as stream:
                code = subprocess.run(["bash", str(root / "scripts/run/hrc_videos.sh"), str(seed)], cwd=root,
                                      env=env, stdout=stream, stderr=subprocess.STDOUT).returncode  # fmt: skip
            made, prefix = [], f"{seed.parent.name}_{seed.name}_"
            for video in sorted(seed.parent.glob(f"{prefix}*.mp4")):
                target = out / f"{row['attempt_id']}_{task}_{mode}_r{rollout}_{video.name[len(prefix):]}"
                shutil.move(video, target)
                made.append(str(target))
            entry = dict(attempt=row["attempt_id"], task=task, mode=mode, rollout=rollout, exit_code=code, videos=made)
            report["videos" if code == 0 and made else "skipped"].append(entry)
            print(f"{row['attempt_id']} {task} {mode} r{rollout}: exit {code}, {len(made)} videos", flush=True)
    report["ended_utc"] = utc_now()
    write_json(out / "render.json", report)
    return 0 if report["videos"] and not report["skipped"] else 1
