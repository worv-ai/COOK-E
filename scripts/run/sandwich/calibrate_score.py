"""Calibrate sandwich work costs from a completed solo run and rebuild both references."""

import argparse
import json
from pathlib import Path
from statistics import mean

from cooke.evaluation.run_metrics import CALIBRATION, rows, score_run


def calibrate(solo, pair, *, horizon_multiplier=1.0):
    config = json.loads(CALIBRATION.read_text())
    episode = json.loads((solo / "episode.json").read_text())
    if not episode.get("success"):
        raise ValueError("Calibration requires a successful solo episode")
    profile = episode.get("profile") or episode.get("engine", {}).get("profile", {})
    pair_episode = json.loads((pair / "episode.json").read_text())
    pair_profile = pair_episode.get("profile") or pair_episode.get("engine", {}).get("profile", {})
    if not pair_episode.get("success") or pair_profile != profile:
        raise ValueError("Calibration requires a successful pair with the same recipe")
    if horizon_multiplier <= 0:
        raise ValueError("Horizon multiplier must be positive")
    samples = rows(solo / "engine.jsonl")
    events = rows(solo / "events.jsonl")
    milestones = [
        ("bottom", lambda s: bool(s.get("bottom"))),
        *[
            (ingredient, lambda s, k=ingredient, n=count: s.get("inside", {}).get(k, 0) >= n)
            for ingredient, quantity in {profile["cheese"]: 1, **profile["fillings"]}.items()
            for count in range(1, quantity + 1)
        ],
        ("sauce", lambda s: set(profile["sauces"]).issubset(s.get("sauces", []))),
        ("top", lambda s: bool(s.get("top") and s.get("closed"))),
    ]
    transitions = sorted(
        (next(float(r["t"]) for r in samples if predicate(r["state"]["sandwich"])), name)
        for name, predicate in milestones
    )
    costs, evidence, previous = {}, [], 0.0
    for t, name in transitions:
        if t <= previous:
            raise ValueError("Solo milestone order differs; review calibration rather than guessing costs")
        costs.setdefault(name, []).append(t - previous)
        evidence.append(dict(component=name, start_s=previous, end_s=t, cost_s=t - previous))
        previous = t
    end = float(episode["sim_s"])
    weights = {k: mean(v) for k, v in costs.items()}
    weights["finalize"] = end - previous
    results = [r["result"] for r in events if isinstance(r.get("result"), dict) and r["result"].get("ok")]
    loads = [r["t_end"] - r["t_start"] for r in results if r["task"] == "ToastBread_brown"]
    lever = next(
        r
        for r in events
        if isinstance(r.get("result"), dict)
        and r["result"].get("task") == "PressToasterLever"
        and r["result"].get("ok")
    )
    weights["load"] = mean(loads)
    weights["press"] = lever["result"]["t_end"] - lever["result"]["t_start"]
    toast_at = next(r["t"] for r in samples if any(v == 1 for v in r["state"]["toast_levels"].values()))
    weights["post_press_heat"] = max(0.0, toast_at - lever["t"])
    activity = json.loads((solo / "activity.json").read_text())["actors"]["0"]
    config.update(
        schema="measured_recipe_work_v3",
        status="diagnostic estimate; current solo state-transition calibration",
        horizon_s=end * horizon_multiplier,
        initial_cost_s=end,
        profile={
            k: profile[k]
            for k in ("bread", "toast", "cheese", "sauces", "fillings", "preparation", "layers")
            if k in profile
        },
        solo_active_s=activity["active_work_s"] + activity.get("recovery_s", 0),
        solo_activity_verified=activity["activity_verified"],
        weights_s=weights,
        source=f"Solo {solo.name}: state transition intervals and successful bread skill timings; pair {pair.name} for normalization.",
        cost_evidence=dict(
            solo_path=str(solo),
            pair_path=str(pair),
            intervals=evidence,
            finalize_s=weights["finalize"],
            load_samples_s=loads,
            lever_end_s=lever["t"],
            toast_at_s=toast_at,
        ),
        limitations=[
            "Costs are empirical solo state-transition intervals, not an optimal remaining-time solver. Pickle cost is the mean of two placements.",
            "Solo and pair references use the short table; collab uses the longer table. Normalized scores are diagnostic.",
            "No preparation credit before a valid toasted bottom. In-flight work and current toaster heating progress are not credited.",
            "Recovery/cleanup costs are unmeasured. Finalization uses the measured solo top-to-success interval, not live dwell progress.",
            "B adds estimated completion time to recorded active work; remaining passive heating cannot be separated in this estimate.",
            "Progress decreases are retained; last observed state is held to the common horizon.",
        ],
    )
    refs = []
    for folder, label in [(solo, "Human solo"), (pair, "Two humans")]:
        report = score_run(folder, config)
        run = report["runs"][0]
        if not run["success"] or not run["trace"]:
            raise ValueError(f'Invalid reference: {folder}: {run.get("score_reason")}')
        refs.append(
            dict(run=folder.name.removeprefix("run-"), label=label, observed_s=run["observed_s"], trace=run["trace"])
        )
    config["references"] = refs
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solo", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--horizon-multiplier", type=float, default=1.0)
    args = parser.parse_args()
    CALIBRATION.write_text(
        json.dumps(calibrate(args.solo, args.pair, horizon_multiplier=args.horizon_multiplier), indent=2) + "\n"
    )
