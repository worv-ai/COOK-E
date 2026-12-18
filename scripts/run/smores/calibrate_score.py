"""Build configs/tasks/smores/score.json from the one-human and two-human reference episodes (no simulation).

    python scripts/run/smores/calibrate_score.py SOLO_EPISODE_DIR PAIR_EPISODE_DIR [--horizon-s 422.44]

The horizon defaults to the task time limit (configs/tasks/smores/horizons.json simulation_s, 2 x the one-human time).
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cooke.evaluation import smores_metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solo", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--horizon-s", type=float)
    parser.add_argument("--out", type=Path, default=smores_metrics.SCORE_FILE)
    args = parser.parse_args()
    horizon = args.horizon_s or json.loads((ROOT / "configs/tasks/smores/horizons.json").read_text())["simulation_s"]
    config = smores_metrics.calibrate(args.solo, args.pair, horizon, args.out)
    for name in ("one_human_s", "two_humans_s", "horizon_s", "initial_cost_s", "H_one_human_s", "AUC_one_human",
                 "AUC_two_humans", "B_two_humans"):  # fmt: skip
        print(name, config[name])
    for path in (args.solo, args.pair):
        row = smores_metrics.score_run(path, args.out)["runs"][0]
        print(path, "AUC", row["AUC"], "S", row["S"], "B", row["B"])


if __name__ == "__main__":
    main()
