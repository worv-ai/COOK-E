#!/usr/bin/env python3
"""Reject personal paths and validate pinned external dependencies."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS = (
    Path(".github"),
    Path("configs"),
    Path("requirements"),
    Path("scripts"),
    Path("cooke"),
    Path("robots"),
    Path("leaderboard"),
)
SCAN_FILES = (Path(".gitmodules"), Path("Makefile"), Path("pyproject.toml"))
TEXT_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".py",
    ".sbatch",
    ".sh",
    ".toml",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
PERSONAL_PATH_PATTERNS = (
    re.compile(r"/mnt/home/[A-Za-z0-9._-]+"),
    re.compile(r"/mnt/cepheid/users/[A-Za-z0-9._-]+"),
)
PINNED_REVISION = re.compile(r"[0-9a-f]{40}")


def scan_personal_paths(root: Path) -> list[str]:
    errors: list[str] = []
    paths = [root / relative_path for relative_path in SCAN_FILES]
    for relative_root in SCAN_ROOTS:
        scan_root = root / relative_root
        if not scan_root.exists():
            continue
        paths.extend(path for path in scan_root.rglob("*") if path.is_file() and path.suffix in TEXT_SUFFIXES)
    for path in sorted(path for path in paths if path.is_file()):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(lines, start=1):
            for pattern in PERSONAL_PATH_PATTERNS:
                match = pattern.search(line)
                if match:
                    errors.append(
                        f"{path.relative_to(root)}:{line_number}: " f"personal path is not portable: {match.group(0)}"
                    )
    return errors


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root must be an object")
    return value


def validate_external_lock(path: Path) -> list[str]:
    try:
        lock = load_json(path)
    except ValueError as exc:
        return [str(exc)]
    errors: list[str] = []
    if lock.get("schema_version") != 1:
        errors.append(f"{path}: schema_version must be 1")
    dependencies = lock.get("external")
    if not isinstance(dependencies, dict) or not dependencies:
        return errors + [f"{path}: external must be a non-empty object"]
    for name, dependency in dependencies.items():
        if not isinstance(dependency, dict):
            errors.append(f"{path}: dependency {name} must be an object")
            continue
        dependency_type = dependency.get("type")
        if dependency_type in {"git", "huggingface_model"}:
            revision = dependency.get("revision")
            if not isinstance(revision, str) or not PINNED_REVISION.fullmatch(revision):
                errors.append(f"{path}: dependency {name} needs a full pinned revision")
        elif dependency_type == "pypi":
            if not dependency.get("package") or not re.fullmatch(r"\d+\.\d+\.\d+", str(dependency.get("version", ""))):
                errors.append(f"{path}: dependency {name} needs package and exact version")
        else:
            errors.append(f"{path}: dependency {name} has unknown type {dependency_type!r}")
    return errors


def main() -> int:
    errors = scan_personal_paths(ROOT)
    lock_path = ROOT / "requirements" / "lock.json"
    errors.extend(validate_external_lock(lock_path))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Validated portable paths and dependency revisions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
