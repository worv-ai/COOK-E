"""Copy campaign code once so later imports use the same source as startup."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import yaml

SOURCE_DIRS = ("scripts", "cooke", "configs")
SHARED_DIRS = ("assets", "third_party")


def changed_shared_files(root):
    """Tracked shared inputs that differ from HEAD, including staged additions and deletions."""
    names = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "HEAD", "--", *SHARED_DIRS], cwd=root
    )
    return [os.fsdecode(name) for name in names.split(b"\0") if name]


def dependency_root(root):
    """Original checkout for external runtime paths, also in a frozen campaign."""
    root = Path(root).resolve()
    manifest = root / "source.json"
    if manifest.is_file():
        return Path(json.loads(manifest.read_text())["dependency_root"])
    return root


def source_record(root):
    root = Path(root)
    saved = root / "source.json"
    if saved.is_file():
        return json.loads(saved.read_text()), (root / "source.patch").read_bytes()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD", "--", *SOURCE_DIRS], cwd=root)
    untracked = (
        subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", *SOURCE_DIRS], cwd=root
        )
        .decode()
        .split("\0")
    )
    return dict(code_revision=revision, untracked_files=list(filter(None, untracked))), diff


def freeze_source(root, destination, experiment=None):
    """Capture source/config files; share explicitly named runtime dependencies."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    record, diff = source_record(root)
    names = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *SOURCE_DIRS], cwd=root
        )
        .decode()
        .split("\0")
    )
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in sorted(set(filter(None, names))):
        source = root / name
        if not source.is_file():
            continue
        payload = source.read_bytes()
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        target.chmod(source.stat().st_mode & 0o555)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    shared = {}
    external_inputs = {}
    for name in SHARED_DIRS:
        source = root / name
        if source.exists():
            (destination / name).symlink_to(source.resolve(), target_is_directory=True)
            shared[name] = str(source.resolve())
    if experiment is not None:
        from .run_spec import OPTIONS, PATHS

        data = yaml.safe_load(Path(experiment).read_text())

        def paths(value, prefix=""):
            for key, item in value.items():
                field = f"{prefix}.{key}" if prefix else key
                if isinstance(item, dict):
                    paths(item, field)
                elif field == "limits.solo_reference":
                    source = (root / item).resolve()
                    relative = Path("runtime_inputs/solo_reference")
                    episodes = sorted(source.glob("seed-[0-9]*/episode.json"))
                    if not episodes:
                        raise ValueError(f"No seed episode records in limits.solo_reference={item}")
                    for episode in episodes:
                        name = relative / episode.relative_to(source)
                        target = destination / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        payload = episode.read_bytes()
                        target.write_bytes(payload)
                        target.chmod(0o444)
                        hashes[str(name)] = hashlib.sha256(payload).hexdigest()
                    external_inputs[field] = dict(original=str(source))
                    value[key] = str(relative)
                elif OPTIONS.get(field) in PATHS:
                    source = (root / item).resolve()
                    if field == "task.compiled_scene":
                        payload = source.read_bytes()
                        assets = {}
                        tree = ET.fromstring(payload)
                        relative_assets = False
                        for element in tree.iter():
                            filename = element.get("file")
                            if filename:
                                asset = Path(filename)
                                if not asset.is_absolute():
                                    asset = (source.parent / asset).resolve()
                                    element.set("file", str(asset))
                                    relative_assets = True
                                assets[str(asset)] = hashlib.sha256(asset.read_bytes()).hexdigest()
                        if relative_assets:
                            payload = ET.tostring(tree)
                        relative = Path("runtime_inputs/scene.xml")
                        target = destination / relative
                        target.parent.mkdir(exist_ok=True)
                        target.write_bytes(payload)
                        target.chmod(0o444)
                        hashes[str(relative)] = hashlib.sha256(payload).hexdigest()
                        external_inputs[field] = dict(original=str(source), assets_sha256=assets)
                        value[key] = str(relative)
                        continue
                    if not source.is_relative_to(root):
                        raise ValueError(f"Campaign input must be inside the source tree: {field}={item}")
                    relative = source.relative_to(root)
                    if not (destination / relative).is_file():
                        raise ValueError(f"Campaign input is not captured: {field}={item}")
                    value[key] = str(relative)

        paths(data)
        target = destination / "experiment.yaml"
        target.write_text(yaml.safe_dump(data, sort_keys=False))
        target.chmod(0o444)
        hashes[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    record.update(
        dependency_root=str(dependency_root(root)),
        source_sha256=hashes,
        shared_resources=shared,
        changed_shared_files=changed_shared_files(root),
        external_inputs=external_inputs,
        source_root=str(destination),
        tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
    )
    (destination / "source.patch").write_bytes(diff)
    (destination / "source.json").write_text(json.dumps(record, indent=2) + "\n")
    return destination


def source_environment(env, root, snapshot):
    """Resolve project imports from the capture, retaining external dependencies."""
    env = env.copy()
    root, snapshot = Path(root).resolve(), Path(snapshot).resolve()
    for key in ("PYTHONPATH", "GR1_PNP_PYTHONPATH"):
        if key != "PYTHONPATH" and key not in env:
            continue
        paths = [str(snapshot), str(snapshot / "src"), str(snapshot / "scripts/run"),
                 str(snapshot / "scripts/run/two_human")]
        paths.extend(
            str(Path(value).resolve())
            for value in env.get(key, "").split(os.pathsep)
            if value and not Path(value).resolve().is_relative_to(root)
        )
        env[key] = os.pathsep.join(dict.fromkeys(paths))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
