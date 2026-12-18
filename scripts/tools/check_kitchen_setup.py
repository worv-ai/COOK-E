"""Check portable kitchen dependencies.

Run in the benchmark environment. Pass --teleop to check the optional hardware-input packages.
"""

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from cooke.kitchen.kitchen_dependencies import kitchen_python, panda_model, robocasa_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teleop", action="store_true", help="Also check optional teleoperation imports.")
    args = parser.parse_args()
    failed = []
    modules = ["mujoco", "numpy", "yaml", "trimesh"]
    if args.teleop:
        modules.extend(["viser", "placo", "xrobotoolkit_sdk"])
    for name in modules:
        ok = importlib.util.find_spec(name) is not None
        print(f"{'OK' if ok else 'MISSING'} Python module: {name}")
        if not ok:
            failed.append(name)
    paths = {
        "Kitchen Python": kitchen_python(),
        "RoboCasa source": robocasa_root() / "robocasa/environments/kitchen/kitchen.py",
        "Kitchen": ROOT / "configs/kitchens/table.yaml",
    }
    for label, path in paths.items():
        ok = path.is_file()
        print(f"{'OK' if ok else 'MISSING'} {label}: {path}")
        if not ok:
            failed.append(label)
    optional = panda_model()
    print(f"{'OK' if optional.is_file() else 'not installed (optional)'} Panda model: {optional}"
          + ("" if optional.is_file() else "; the five tasks do not use it, bash scripts/tools/setup_kitchen.sh fetches it"))
    if kitchen_python().is_file():
        result = subprocess.run(
            [
                str(kitchen_python()),
                "-c",
                "import mujoco, yaml, importlib.util; from pathlib import Path; s=importlib.util.find_spec('robosuite'); assert s is not None, 'robosuite missing'; p=Path(s.origin).parent/'models/assets/bases/omron_mobile_base.xml'; assert p.is_file(), p; print('OK Omron model:', p)",
            ],
            text=True,
            capture_output=True,
        )
        print(result.stdout or result.stderr)
        if result.returncode:
            failed.append("compiler imports / Omron asset")
    if failed:
        print("Missing dependencies:", ", ".join(failed))
        print("Follow the source installation in README.md under Quick start.")
        if args.teleop:
            print("Use an environment with the teleoperation dependencies for --teleop.")
        return 1
    print("Basic checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
