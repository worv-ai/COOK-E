#!/usr/bin/env python3
"""Validate local links in the maintained Markdown guides."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
MARKDOWN_ROOTS = (Path(".github"), Path("configs"), Path("robots"), Path("leaderboard"))
ROOT_MARKDOWN = (Path("SUBMISSION.md"), Path("README.md"))
LOCAL_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")


def markdown_paths(root: Path) -> list[Path]:
    paths = [root / relative for relative in ROOT_MARKDOWN if (root / relative).is_file()]
    for relative_root in MARKDOWN_ROOTS:
        directory = root / relative_root
        if not directory.exists():
            continue
        paths.extend(path for path in directory.rglob("*.md") if path.is_file())
    return sorted(set(paths))


def _destination(raw: str) -> str:
    value = raw.strip()
    if value.startswith("<") and ">" in value:
        return value[1 : value.index(">")]
    return value.split(maxsplit=1)[0]


def validate_links(root: Path) -> list[str]:
    errors: list[str] = []
    resolved_root = root.resolve()
    for source in markdown_paths(root):
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            for match in LOCAL_LINK.finditer(line):
                destination = _destination(match.group(1))
                parsed = urlsplit(destination)
                if parsed.scheme or destination.startswith(("#", "/api/")):
                    continue
                local_path = unquote(parsed.path)
                if not local_path:
                    continue
                if local_path.startswith("/"):
                    errors.append(
                        f"{source.relative_to(root)}:{line_number}: " f"repository link must be relative: {destination}"
                    )
                    continue
                target = (source.parent / local_path).resolve()
                if not target.is_relative_to(resolved_root) or not target.exists():
                    errors.append(f"{source.relative_to(root)}:{line_number}: " f"broken local link: {destination}")
    return errors


def validate_docs(root: Path = ROOT) -> list[str]:
    return validate_links(root)


def main() -> int:
    errors = validate_docs()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Validated maintained documentation links")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
