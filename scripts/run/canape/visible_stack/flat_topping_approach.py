"""Human flat-food descent: approach in short guarded steps before a verified snap.

The full low endpoint can be unreachable even when a nearer held pose permits
the copied-state landing. Each command still uses the shared IK and
fixture guard; only the existing release callback can authorize placement.
"""

from functools import wraps

import numpy as np

from cooke.human.bowl_skill_motion import bowl_place as shared_bowl_place

FLAT_TOPPINGS = ("cheese_", "herb_cheese_", "feta_", "salmon_", "ham_")
STEP_CAP_M = 0.040
MAX_STEPS = 12
AXES = ("x", "y", "z")


def wrapped(previous):
    @wraps(previous)
    def bowl_place(scene, item, drop, **kwargs):
        phases = previous(scene, item, drop, **kwargs)
        gate = kwargs.get("release_ready")
        if not (
            str(getattr(scene, "actor_label", "")).startswith("person")
            and item.startswith(FLAT_TOPPINGS)
            and callable(gate)
        ):
            return phases
        prefix = ("raise before the carrying step", "carry above the destination")
        if len(phases) >= 3 and (phases[0].get("name"), phases[2].get("name")) == prefix:
            phases = shared_bowl_place(scene, item, drop)[:3] + phases[3:]
        result = []
        for phase in phases:
            if phase.get("name") != "straight down to place":
                result.append(phase)
                continue
            if len(phase.get("steps", ())) != 1:
                raise ValueError("expected the shared single topping descent command")
            original = phase["steps"][0]
            prior = phase.get("until")

            def points(h, original=original):
                rows = []
                for side, axes in original(h).items():
                    goal = np.array([axes[k] for k in AXES], dtype=float)
                    here = np.asarray(h.frame.point(h.measured_pinch(side)), dtype=float)
                    if not np.isfinite(goal).all() or not np.isfinite(here).all():
                        raise ValueError("flat topping approach requires finite measured targets")
                    rows.append((side, axes, here, goal))
                return rows

            def arrived(h, points=points, prior=prior):
                if gate(h) or (prior is not None and prior(h)):
                    return True
                rows = points(h)
                return bool(rows) and all(
                    np.linalg.norm(goal - here) <= 0.010 for _, _, here, goal in rows
                )

            def approach(h, points=points):
                targets = {}
                for side, axes, here, goal in points(h):
                    delta = goal - here
                    length = float(np.linalg.norm(delta))
                    fraction = min(0.5, STEP_CAP_M / length) if length else 0.0
                    targets[side] = dict(
                        axes, **dict(zip(AXES, map(float, here + fraction * delta)))
                    )
                h._emit(
                    "canape_flat_topping_descent_waypoint",
                    item=item,
                    step_cap_m=STEP_CAP_M,
                    shared_IK_and_fixture_checks_unchanged=True,
                )
                return targets

            result.append(
                dict(
                    phase, steps=[approach for _ in range(MAX_STEPS)], until=arrived, required=True
                )
            )
        return result

    return bowl_place
