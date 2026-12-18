"""Remaining-time diagnostics for the fixed brown/light sandwich recipe.

This is a calibrated cost estimate, not a new physical evaluator or an optimal
completion policy. Callers supply StateEngine goal/reachability evidence and
measured costs. Missing evidence stays unknown; a partial sandwich alone cannot
establish the state of its second bread slice.
"""

from __future__ import annotations

import math

from . import progress as shared
from cooke.tasks.state_rules import slot_rules

METRIC = "remaining_time_v2"
RECIPE = dict(bread="brown", toast="light", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1})
TAKEOFF_S = 6.05


def _unknown(reason):
    return dict(status="unknown", V_s=None, progress=None, tail_s=None, reason=reason, flags=[])


def _seconds(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def remaining_time(observation, costs):
    """Estimate V and the failure-adjusted burden tail from one full observation.

    Required: profile, sandwich, goal_satisfied, unreachable, bread_states and
    toaster_state. Each bread has colour, toast (0/1/2/3), location, held_by.
    Active heating/popping additionally needs a measured ``remaining_ready_s``.
    ``initial_state=True`` explicitly identifies the calibrated initial state.
    A verified recovery policy may supply ``recovery_remaining_s`` for damaged
    assemblies; otherwise cleanup, wrong ingredients and invalid bread are N/A.

    Costs in seconds: initial, restart, load, press, post_press_heat, remove,
    swiss, pickle, turkey, sauce. ``remove`` includes the full top-bread skill.
    Held raw bread uses the complete loading cost and is flagged conservative.
    """
    profile = observation.get("profile", {})
    if any(profile.get(key) != value for key, value in RECIPE.items()):
        return _unknown("recipe differs from the calibrated fixed recipe")
    if not all(_seconds(costs.get(key)) for key in ("initial", "restart")) or costs["initial"] == 0:
        return _unknown("initial/restart calibration is missing")
    if observation.get("unreachable") is True:
        return dict(
            status="unreachable",
            V_s=None,
            progress=0.0,
            tail_s=costs["restart"],
            reason="verified unreachable state; earlier progress remains in the AUC",
            flags=["burden tail resets to the calibrated restart time"],
        )
    if observation.get("unreachable") is not False:
        return _unknown("reachability evidence is missing")
    sw = observation.get("sandwich")
    if not isinstance(sw, dict) or observation.get("goal_satisfied") not in (True, False):
        return _unknown("sandwich or measured goal evaluation is missing")
    required = ("bottom", "top", "closed", "bread_colours", "toast", "inside", "sauces")
    if any(key not in sw for key in required):
        return _unknown("sandwich state is incomplete")
    inside = sw["inside"]
    try:
        slots = slot_rules(profile, {"sandwich": sw}, "scheduler")
    except (KeyError, TypeError, ValueError):
        return _unknown("recorded contents do not match the State Engine observation schema")
    content_slots = [slots[key] for key in ("cheese", "fillings", "sauces")]
    contents = all(row[2] for row in content_slots)
    valid_pair = sw["bread_colours"] == ["brown", "brown"] and sw["toast"] == ["light", "light"]
    physical_goal = (
        contents
        and valid_pair
        and bool(sw["bottom"] and sw["top"] and sw["closed"])
        and all(
            sw.get(key) is True for key in ("released", "plate_released", "plate_on_fixture", "plate_in_serving_area")
        )
        and sw.get("assembly_settled", True) is True
    )
    if observation["goal_satisfied"]:
        if not physical_goal:
            return _unknown("goal flag contradicts the recorded recipe or physical completion conditions")
        return dict(status="served", V_s=0.0, progress=1.0, tail_s=0.0, reason="verified goal", flags=[])

    def result(value, reason, flags=()):
        return dict(
            status="estimate",
            V_s=float(value),
            progress=shared.progress(value, costs["initial"]),
            tail_s=float(value),
            reason=reason,
            flags=list(flags),
        )

    if physical_goal:
        return _unknown("food appears complete but the measured goal is not satisfied")
    if observation.get("initial_state") is True:
        if sw["bottom"] or sw["top"] or inside or sw["sauces"]:
            return _unknown("initial-state flag contradicts the recorded assembly")
        return result(costs["initial"], "measured initial-state calibration")
    valid_bottom = bool(sw["bottom"]) and sw["bread_colours"][:1] == ["brown"] and sw["toast"][:1] == ["light"]
    unwanted = any(row[3] for row in content_slots)
    if not valid_bottom or unwanted or sw["closed"]:
        repair = observation.get("recovery_remaining_s")
        if _seconds(repair) and repair > 0:
            return result(repair, "remaining time from an explicitly calibrated recovery policy", ["recovery policy"])
        return _unknown("missing/invalid bread or damaged assembly requires an uncalibrated recovery policy")
    keys = ("load", "press", "post_press_heat", "remove", "swiss", "pickle", "turkey", "sauce")
    if not all(_seconds(costs.get(key)) for key in keys):
        return _unknown("required measured skill costs are missing")
    breads, heaters = observation.get("bread_states"), observation.get("toaster_state")
    if not isinstance(breads, dict) or not isinstance(heaters, dict):
        return _unknown("non-stacked bread or toaster state is missing")
    candidates, flags = [], []
    for item, bread in breads.items():
        if item == sw["bottom"] or bread.get("colour") != "brown":
            continue
        if any(key not in bread for key in ("toast", "location", "held_by")):
            return _unknown("a candidate bread observation is incomplete")
        location, toast = bread["location"], bread["toast"]
        if location not in ("bread_shelf", "table") and not location.startswith(("toaster:", "held:")):
            continue
        heater = heaters.get(location.removeprefix("toaster:")) if location.startswith("toaster:") else None
        if location.startswith("toaster:") and heater is None:
            return _unknown("candidate bread's heater state is missing")
        if heater is not None and any(key not in heater for key in ("toasting", "popping", "slices")):
            return _unknown("candidate heater observation is incomplete")
        if heater is not None and item not in heater["slices"]:
            return _unknown("bread location and heater occupancy disagree")
        if toast == 1 and not (heater and (heater["toasting"] or heater["popping"])):
            if not location.startswith("toaster:"):
                return _unknown("toasted bread outside its heater needs a separate recovery/motion calibration")
            candidates.append((costs["remove"], []))
        elif heater and (heater["toasting"] or heater["popping"]):
            ready = heater.get("remaining_ready_s")
            target = heater.get("target_toast")
            if not _seconds(ready) or target != 1:
                return _unknown("active heater's remaining ready time or resulting toast level is unknown")
            candidates.append((ready + costs["remove"], ["measured remaining heater time"]))
        elif toast == 0:
            loading = 0.0 if heater else costs["load"]
            note = ["full loading cost for already-held raw bread"] if bread["held_by"] else []
            candidates.append((loading + costs["press"] + costs["post_press_heat"] + costs["remove"], note))
    if not candidates:
        return _unknown("no reachable brown top slice with a calibrated completion path")
    top_cost, flags = min(candidates, key=lambda pair: pair[0])
    remaining = (
        top_cost
        + costs["swiss"] * max(0, 1 - inside.get("swiss", 0))
        + costs["pickle"] * max(0, 2 - inside.get("pickle", 0))
        + costs["turkey"] * max(0, 1 - inside.get("turkey", 0))
        + costs["sauce"] * ("ketchup" not in sw["sauces"])
    )
    return result(
        remaining,
        "serial calibrated completion estimate; concurrent preparation and in-flight skill progress are not credited",
        flags,
    )


def progress_auc(samples, horizon_s, *, coverage_end_s, terminal_policy="observed"):
    """``progress.progress_auc`` (the shared AUC and its coverage rules) labelled with this work model (METRIC).

    Samples are ``{t, progress, status}``; ``progress=None`` means unknown. ``hold_last`` explicitly enables a
    diagnostic terminal extension. A verified served state may use ``absorbing_success`` as an explicit task
    convention. Progress before the first sample is 0 (the shared rule)."""
    return shared.progress_auc(
        samples, horizon_s, coverage_end_s=coverage_end_s, terminal_policy=terminal_policy, metric=METRIC
    )


def collaboration_score(run, solo, pair, *, pair_estimated=False, allow_unmatched=False):
    """Normalize matching definitions and cohorts; opt-in unmatched scores are diagnostic."""
    for field in ("metric", "horizon_s", "terminal_policy"):
        if any(value.get(field) != run.get(field) for value in (solo, pair)):
            return dict(C=None, reason=f"reference {field} does not match", pair_estimated=pair_estimated)
    required = ("task", "layout", "physics", "timing", "human_policy", "work_model")
    cohort = run.get("cohort")
    compatible = (
        isinstance(cohort, dict)
        and all(cohort.get(key) is not None for key in required)
        and all(value.get("cohort") == cohort for value in (solo, pair))
    )
    if not compatible and not allow_unmatched:
        return dict(C=None, reason="reference cohort is missing or does not match", pair_estimated=pair_estimated)
    values = [value.get("AUC") for value in (run, solo, pair)]
    if any(value is None or not math.isfinite(value) for value in values):
        return dict(C=None, reason="run or reference AUC is unknown", pair_estimated=pair_estimated)
    score = shared.efficiency_score(*values)
    if score is None:
        return dict(C=None, reason="pair reference must improve on solo AUC", pair_estimated=pair_estimated)
    return dict(
        C=score,
        reason="AUC normalization" if compatible else "diagnostic AUC normalization; unmatched cohort",
        pair_estimated=pair_estimated,
        reference_verified=bool(compatible),
    )


def human_burden(active_s, remaining, solo_active_s, *, activity_verified=False, reference_verified=False):
    """B=(H_T+R_T)/H_solo; caller must exclude waits/dialogue from both H values.

    Completed skill spans or the current runner's human_active_s do not alone
    satisfy this contract. R is zero for served, V for reachable unfinished
    states, and calibrated restart time for verified unreachable states.
    """
    if not activity_verified or not reference_verified:
        return dict(B=None, reason="wait/dialogue exclusion or activity coverage is unverified")
    if not _seconds(active_s) or not _seconds(solo_active_s) or solo_active_s == 0:
        return dict(B=None, reason="active time or matching solo activity reference is missing")
    tail = remaining.get("tail_s")
    if not _seconds(tail):
        return dict(B=None, reason="remaining completion workload is unknown")
    return dict(
        B=shared.human_burden(active_s, tail, solo_active_s), H_s=active_s, R_s=tail, denominator_s=solo_active_s
    )


def recorded_work(sandwich, breads, weights, initial, *, required=None, order=None):
    """Empirical solo state-transition costs; success is supplied by State Engine.

    All durations, including raw bread preparation and finalization, come from
    the same calibration. Missing calibration is an error, never an old default.
    """
    sw, inside = sandwich, sandwich.get("inside", {})
    misplaced = 0
    if order:
        layers, correct = list(sw.get("layers") or ()), 0
        while correct < min(len(order), len(layers)) and order[correct] == layers[correct]:
            correct += 1
        inside = {}
        for name in order[:correct]:
            inside[name] = inside.get(name, 0) + 1
        misplaced = len(layers) - correct
    required = required if required is not None else {"swiss": 1, "pickle": 2, "turkey": 1}
    unwanted = any(k not in required or n > required[k] for k, n in inside.items())
    valid = sw.get("bottom") and sw.get("bread_colours", [])[:1] == ["brown"] and sw.get("toast", [])[:1] == ["light"]
    if not valid:
        return initial, "solo calibration: no credit without a valid bottom"
    missing = sum(weights[k] * max(0, n - inside.get(k, 0)) for k, n in required.items())
    missing += weights["sauce"] * ("ketchup" not in sw.get("sauces", []))
    candidates = []
    placed_top = (
        sw.get("top")
        and sw.get("closed")
        and sw.get("bread_colours") == ["brown", "brown"]
        and sw.get("toast") == ["light", "light"]
    )
    for name, bread in breads.items():
        if name not in ("bread_3", "bread_5") or name == sw.get("bottom"):
            continue
        location, toast = bread.get("location", ""), bread.get("toast", 0)
        if location not in ("bread_shelf", "table") and not location.startswith(("toaster:", "held:")):
            continue
        if toast == 1:
            candidates.append(weights["top"])
        elif toast == 0:
            candidates.append(
                weights["top"]
                + weights["press"]
                + weights["post_press_heat"]
                + (0 if location.startswith("toaster:") else weights["load"])
            )
    if placed_top and misplaced:
        placed_top, misplaced = False, misplaced + 1
        candidates.append(weights["top"])
    top = (
        0.0
        if placed_top
        else (
            min(candidates)
            if candidates
            else weights["top"] + weights["load"] + weights["press"] + weights["post_press_heat"]
        )
    )
    value = top + missing + weights["finalize"]
    reason = "solo state-transition estimate including measured finalization"
    extra = misplaced if order else sum(max(0, n - required.get(k, 0)) for k, n in inside.items())
    undo = weights.get("takeoff", TAKEOFF_S)
    charged = bool(extra) and undo is not None
    if charged:
        value += extra * undo
        reason += f"; plus the measured TakeOff cost of {extra} unwanted piece(s), {undo:.2f} s each"
    if (unwanted and not charged) or set(sw.get("sauces", [])) - {"ketchup"}:
        reason += "; excess ingredient recovery is unmeasured; zero cleanup cost assumed"
    return value, reason
