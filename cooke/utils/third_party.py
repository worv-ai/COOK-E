"""Upstream revision of a third_party/ checkout: its own git clone, or a vendored copy listed in VENDORED.json.

Standard library only, so the setup scripts can use it before any environment is installed.
"""

import json
from pathlib import Path
import subprocess


def upstream_revision(checkout: Path) -> str | None:
    """HEAD of a nested clone, else the commit ``VENDORED.json`` beside it records for a vendored copy, else None."""
    checkout = Path(checkout)
    if (checkout / ".git").exists():
        result = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    manifest = checkout.parent / "VENDORED.json"
    if manifest.is_file():
        return json.loads(manifest.read_text()).get(checkout.name, {}).get("commit")
    return None


