"""Shared helpers of the submission kit: the repository root, the protocol file, hashes, git facts, bounded JSON."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml

PROTOCOL = Path("configs/benchmark/submission.yaml")
PROTOCOL_KEYS = {
    "version",
    "cooke_version",
    "modes",
    "metrics",
    "person",
    "references",
    "env_lock",
    "retry_rule",
    "bundle",
}
RETRY_RULE = "first-complete"
"""Which attempt of a rollout counts ("first finished counts"; fixed): for each task, mode and rollout, the first
attempt whose episode finished with a record and without a physics failure counts, even when its task failed.
Crashed, killed and physics-failed attempts before it are kept and shown; an attempt after it is refused.
``configs/benchmark/submission.yaml`` must name this rule; the kit accepts no other."""
BUNDLE_KEYS = {"max_total_bytes", "max_file_bytes", "max_members", "max_json_bytes", "exclude", "keep_source"}


def repo_root(start: Path | None = None) -> Path:
    """The checkout that holds ``configs/benchmark/submission.yaml``: the folder of ``start`` (default: this file)
    or the nearest parent that has it. Found by that file, not by folder depth."""
    here = Path(start or __file__).resolve()
    for folder in (here, *here.parents):
        if (folder / PROTOCOL).is_file():
            return folder
    raise FileNotFoundError(f"no checkout with {PROTOCOL} above {here}")


def load_protocol(root: Path | None = None) -> dict:
    """configs/benchmark/submission.yaml, checked."""
    root = root or repo_root()
    doc = yaml.safe_load((root / PROTOCOL).read_text())
    if not isinstance(doc, dict) or doc.get("version") != 1 or set(doc) != PROTOCOL_KEYS:
        raise ValueError(f"{PROTOCOL}: version 1 with exactly {sorted(PROTOCOL_KEYS)}")
    if set(doc["bundle"]) != BUNDLE_KEYS:
        raise ValueError(f"{PROTOCOL}: bundle needs exactly {sorted(BUNDLE_KEYS)}")
    if doc["retry_rule"] != RETRY_RULE:
        raise ValueError(f"{PROTOCOL}: retry_rule must be {RETRY_RULE} (first finished counts; fixed)")
    if not isinstance(doc["modes"], list) or not doc["modes"] or len(set(doc["modes"])) != len(doc["modes"]):
        raise ValueError(f"{PROTOCOL}: modes must be a list of distinct mode names")
    return doc


def official_plan(root: Path | None = None) -> list[tuple[str, str, int, int]]:
    """Every (task, mode, rollout, seed) of the official protocol: all modes x all tasks x all rollouts."""
    from cooke.evaluation.references import load

    root = root or repo_root()
    protocol = load_protocol(root)
    refs = load(root / "configs/benchmark/references.yaml")
    return [
        (task, mode, k + 1, seed)
        for task, entry in refs["tasks"].items()
        for mode in protocol["modes"]
        for k, seed in enumerate(entry["seeds"])
    ]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()


def code_state(root: Path) -> dict:
    """The checkout's commit and whether its tracked files differ from it (``dirty``), as the run records see it."""
    from cooke.runtime.run_source import SOURCE_DIRS, changed_shared_files

    commit = git(root, "rev-parse", "HEAD")
    diff = subprocess.check_output(["git", "-C", str(root), "diff", "--binary", "HEAD", "--", *SOURCE_DIRS])
    untracked = git(root, "ls-files", "--others", "--exclude-standard", "--", *SOURCE_DIRS)
    shared_changes = changed_shared_files(root)
    return dict(
        commit=commit,
        dirty=bool(diff or untracked or shared_changes),
        changed_shared_files=shared_changes,
        tracked_diff_sha256=sha256_bytes(diff),
        untracked_files=[u for u in untracked.splitlines() if u],
    )


def _os_name() -> str:
    """The operating system (``PRETTY_NAME`` of /etc/os-release, else the platform name)."""
    import platform

    try:
        text = Path("/etc/os-release").read_text()
        for line in text.splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform(terse=True)


ENVIRONMENT_KEYS = ("os", "kernel", "machine", "glibc", "python", "cpus", "cpu_model", "memory_gib", "gpus")


def hardware() -> dict:
    """The machine that ran the rollouts: operating system, CPU model and count, memory, GPUs (names only), kernel, C
    library, Python (``ENVIRONMENT_KEYS``). No host name, serial or user name."""
    import platform
    import re
    import sys

    out = dict(
        os=_os_name(),
        kernel=platform.release(),
        machine=platform.machine(),
        glibc=" ".join(platform.libc_ver()),
        python=sys.version.split()[0],
        cpus=os.cpu_count(),
        cpus_usable=len(os.sched_getaffinity(0)),
    )
    try:
        info = Path("/proc/cpuinfo").read_text()
        model = re.search(r"^model name\s*:\s*(.*)$", info, re.M)
        out["cpu_model"] = model.group(1).strip() if model else None
        memory = re.search(r"^MemTotal:\s*(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
        out["memory_gib"] = round(int(memory.group(1)) / 2**20, 1) if memory else None
    except OSError:
        pass
    try:
        query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        done = subprocess.run(query, capture_output=True, text=True, timeout=30)
        lines = done.stdout.splitlines() if done.returncode == 0 else []
        out["gpus"] = [line.strip() for line in lines if line.count(",") == 2]
    except (OSError, subprocess.SubprocessError):
        out["gpus"] = []
    return out


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_json(path: Path, limit: int):
    """A JSON file of at most ``limit`` bytes (a hostile bundle's file is never read whole past the limit)."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: not a regular file")
    if path.stat().st_size > limit:
        raise ValueError(f"{path.name}: {path.stat().st_size} bytes, over the {limit}-byte limit")
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    return json.loads(data.decode("utf-8"))


def write_json(path: Path, doc) -> None:
    """Write JSON atomically (a temporary file renamed over the target)."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp{os.getpid()}")
    temporary.write_text(json.dumps(doc, indent=1, sort_keys=False, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def runtime_record(python=None) -> dict:
    """Read installed distribution versions from the interpreter that executes the episode."""
    import sys

    if not python or os.path.abspath(python) == os.path.abspath(sys.executable):
        version, packages = sys.version.split()[0], runtime_packages()
    else:
        script = ("import json, sys; from importlib.metadata import distributions; "
                  "print(json.dumps([sys.version.split()[0], "
                  "{d.metadata['Name'].lower(): d.version for d in distributions() if d.metadata.get('Name')}]))")
        version, packages = json.loads(subprocess.check_output([python, "-I", "-c", script], text=True))
    return dict(python=version, packages=packages,
                packages_sha256=sha256_bytes(json.dumps(packages, sort_keys=True).encode()))


def lock_problems(runtime, lock):
    """Check direct pins in the supplied benchmark lock, allowing unrelated installed tools. A ``name @ url`` line
    (robosuite from its pinned commit) needs the package installed."""
    import re

    def normal(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    packages = runtime.get("packages") if isinstance(runtime, dict) else None
    if not isinstance(packages, dict):
        return ["the episode interpreter's package versions are missing"]
    problems = []
    if runtime.get("packages_sha256") != sha256_bytes(json.dumps(packages, sort_keys=True).encode()):
        problems.append("the runtime package digest differs from its inventory")
    installed = {normal(k): v for k, v in packages.items()}
    for line in lock.read_text().splitlines():
        pin = line.split("#", 1)[0].strip()
        if " @ " in pin:
            name, source = pin.split(" @ ", 1)
            if normal(name) not in installed:
                problems.append(f"{name} must be installed from {source}")
        elif pin:
            name, version = pin.split("==", 1)
            if installed.get(normal(name)) != version:
                problems.append(f"{name} must be {version} (found {installed.get(normal(name))})")
    return problems


def runtime_packages() -> dict:
    """{distribution: version} of the running interpreter (what the env lock should have installed)."""
    from importlib import metadata

    out = {}
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower()
        if name:
            out[name] = dist.version
    return dict(sorted(out.items()))
