"""Check out the pinned kitchen sources (RoboCasa ships in third_party/; the Panda model is optional) and download
optional kitchen assets. The kitchen builder runs in the benchmark environment (robosuite is in
requirements/benchmark.txt)."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cooke.utils.third_party import upstream_revision  # noqa: E402


def checkout(name, spec):
    target = ROOT / "third_party" / name
    if target.exists():
        if upstream_revision(target) != spec["commit"]:
            raise RuntimeError(
                f"{target} already exists at another revision. Move it aside or use the documented path overrides; it was not modified."
            )
        print(f"Using existing {name} at {spec['commit']}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{name}-") as folder:
        staging = Path(folder) / "checkout"
        subprocess.run(["git", "init", str(staging)], check=True)
        subprocess.run(["git", "-C", str(staging), "remote", "add", "origin", spec["url"]], check=True)
        subprocess.run(
            ["git", "-C", str(staging), "fetch", "--depth=1", "--filter=blob:none", "origin", spec["commit"]], check=True
        )
        if name == "mujoco_menagerie":
            subprocess.run(["git", "-C", str(staging), "sparse-checkout", "set", "franka_emika_panda"], check=True)
        subprocess.run(["git", "-C", str(staging), "checkout", "--detach", "FETCH_HEAD"], check=True)
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir() or upstream_revision(target) != spec["commit"]:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-assets", action="store_true", help="Download kitchen fixtures and textures (multiple GB)."
    )
    parser.add_argument(
        "--with-objects", action="store_true", help="Also download Objaverse for --object-set grasp-variety."
    )
    parser.add_argument(
        "--assets-only",
        action="store_true",
        help="Skip the source checkouts; download requested assets.",
    )
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Use Python 3.11 (the benchmark environment's Python).")
    if not args.assets_only:
        for name, spec in json.loads((ROOT / "configs/kitchens/dependencies.json").read_text()).items():
            checkout(name, spec)
    if args.download_assets or args.with_objects or args.assets_only:
        command = [sys.executable, str(ROOT / "scripts/tools/download_kitchen_assets.py"), "--type", "kitchen"]
        if args.with_objects:
            command.append("objaverse")
        subprocess.run(command, check=True)
    print("Kitchen sources ready. Run python scripts/tools/check_kitchen_setup.py in the benchmark environment.")


if __name__ == "__main__":
    main()
